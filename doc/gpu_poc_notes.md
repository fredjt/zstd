# GPU match finder (POC) : resource management, fallback, and scope

Status: G8 (POC release scope). The GPU path is opt-in via `--gpu`
(`ZSTD_c_gpuMatchFinder`) and only takes effect for the `ZSTD_fast`
strategy (the level-1 class); every other strategy runs on the CPU.

## One GPU context per process

At most **one** `ZSTD_GpuMatchFinder` exists at a time. The first
compression context that asks for `--gpu` takes the device buffers;
any context created while another one still owns them (for example a
multi-thread worker context, see below) falls back to the CPU match
finder with a one-time stderr warning. The cap is a reference count in
`zstd_cuda_matchfinder.cu` (`g_gpuMFCount`) : it drops when the owning
context is freed, so a later context can take the GPU over again. Rationale: each context owns the full device buffer set below,
and N worker threads must not multiply it.

## Device memory budget (per GPU match finder)

With 128 KB blocks (`ZSTD_BLOCKSIZE_MAX`) and level-1 parameters
(`hashLog = 14`, `chainLog = 13`):

| Buffer                | Size                                  | Notes |
| --------------------- | ------------------------------------ | ----- |
| `d_window`            | srcSize + 128 KB = 256 KB            | sliding window, H2D per block |
| `d_keyA` / `d_keyB`   | 2 x 1 MB = 2 MB                      | composite (hash, position) sort keys, ping-pong |
| `d_slot`              | 512 KB                               | inverse permutation (position -> sorted index) |
| `d_rowStart` / `d_rowEnd` | 2 x 4 x 2^hashLog = 512 KB     | CSR row bounds, one row per hash |
| `d_cand`              | (128 KB + 1) x 8 B = 1 MB            | per-position (offset, matchLength) results |
| `d_blockHist`         | 512 KB                               | radix per-block histogram (512 x 256 x 4 B) |
| `d_digitStart`        | 1 KB                                 | radix per-digit output starts |
| pinned `cand_host`    | 1 MB (page-locked host)              | D2H target for `d_cand` |
| **total**             | **~5.75 MB device + 1 MB pinned**    |

The buffers scale with the block size (linear in `ZSTD_GPU_BLOCKSIZE_MAX`)
and, for the two CSR tables, with `2^hashLog`. The hashLog comes from the
applied level parameters; for the fast strategy class it stays small
(14-17). If any `cudaMalloc` fails, the whole allocation is rolled back
and the context falls back to the CPU match finder (see below).

## Fallback contract

`--gpu` is never a hard error:

1. **No CUDA device** (no driver, `CUDA_VISIBLE_DEVICES=` empty, ...):
   one-time warning on stderr, compression continues on the CPU match
   finder, output is valid and identical in structure.
2. **GPU match finder fails to initialize** (device memory allocation
   failure, process-wide context cap reached): same one-time warning,
   CPU path. The per-block dispatch checks `zc->gpuMF != NULL`, so a
   context that never got a GPU match finder simply never touches CUDA.
3. **Per-block GPU failure** (e.g. `cudaMemcpy` error mid-run): the block
   returns the corresponding `ZSTD_error_GPU_*` code. (POC scope : the
   caller is expected to treat it as a compression failure of that frame;
   transparent per-block CPU fallback is a post-POC item.)

## Multi-threading scope

`--gpu` + `--multi` is **not supported** in the POC. The zstd CLI creates
one compression context per worker thread; with the one-at-a-time cap,
only the context that wins the cap check runs on the GPU while the rest
silently run on the CPU, mixing per-frame behavior. The recommended POC
usage is single-threaded (`--single-thread` or the `ZSTD_compress*` API
without workers). Serializing all blocks through the shared GPU context
is a post-POC design item.

## Leak checking (G8 soak)

- Device side : `compute-sanitizer --tool memcheck` over a 1 MB run
  (2 blocks), a 128 KB run and a 16 MB run (156 blocks) of `zstd --gpu
  -1` : **0 errors** in all runs. The full roundtrip suite
  (`tests/gpu_tests.sh`, 30+ cases incl. the CPU-fallback case) passes.
- Host side : valgrind is not available in the build environment, so the
  create/compress/free cycle was verified with a targeted probe instead :
  after `ZSTD_freeCCtx` the device memory is released and the
  process-wide cap drops (a second context re-acquires the GPU and
  produces the GPU csize, not the CPU one). `ZSTD_freeCCtx` now owns the
  GPU match finder (the CLI FIO layer NULLs `cctx->gpuMF` after freeing
  it, so no double free).

See `tests/perf/` for the G7 benchmark harness and results.


## G5 test suite + two fixes (2026-12-04)

- tests/gpu_tests.sh rewritten for the G5 acceptance: auto-discovers a
  CUDA-capable binary (ZSTD_BIN wins), probes each GPU and auto-selects a
  usable one (skips devices whose VRAM is exhausted), and distinguishes
  three probe outcomes (OK / no device -> contract cases only + SKIP
  notice, never a failure / device present but unusable -> FAIL with
  diagnostics). Strict "fallback = FAIL" inside the matrix so silent
  degradation can never pass on a GPU machine. Matrix: sizes
  1/3/4/128K-1/128K/128K+1/1M/10M/100M; contents same/random/repeated/
  periodic/dictlike; levels 1/3/9/19; stdin vs file; the 128 KB window
  boundary (G4.3); CPU-fallback contract incl. the warning assertion;
  no---gpu baseline + ratio info; independent-decoder cross-check.
  Knobs: ZSTD_BIN, ZSTD_SYS_BIN, ZSTD_GPU_TESTS_QUICK=1,
  ZSTD_GPU_TESTS_KEEP=1.
- fix 981022c18: clamp the GPU pipeline grid to >= 1 block. Tiny batches
  (input < MINMATCH+4) yielded totalPos=0 -> <<<0>>> launch -> invalid
  configuration -> spurious "kernel launch failed" + the MF degraded to
  CPU for the rest of the frame (visible on 4-byte inputs, e.g. a 4-byte
  tail block). compute-sanitizer: 0 errors on 1/3/4/8 B and 128 KB.
- fix (programs/fileio.c): --gpu now forces ZSTD_c_nbWorkers=0. The CLI's
  default worker thread builds a second context whose init fails the
  one-MF-per-process claim (G8 contract) on inputs split into >= 2 jobs
  (~>= 10 MB here): warning + half the file on CPU. Multithreaded --gpu
  is G16 (one shared MF per session, bounded queue).
- verified: local full suite green on the RTX 3060 (auto-selected; the
  3070 is occupied by the resident chat model); DEVBOX0 36/36 green on
  the GTX 1050 Ti (sm_61); independent decode cross-check green on both.

## Ratio matrix + run-to-run nondeterminism (2026-12-04, post-bring-up)

Measured csize of `--gpu -T1` vs CPU `-T1` on the GTX 1050 Ti (sm_61,
CUDA 12.9, official `-DCMAKE_CUDA_ARCHITECTURES=61` build), datasets
`rnd` = urandom, `rep` = 57-byte period:

| lvl | MB  | rnd        | rep (gpu vs cpu)   |
| --- | --- | ---------- | ------------------ |
| 1   | 1   | stored (=) | 169-248 vs 168     |
| 1   | 16  | stored (=) | 1489-1569 vs 1601  |
| 1   | 256 | stored (=) | 22628 vs 24521     |
| 3   | 1   | stored (=) | 168 vs 168         |
| 3   | 16  | stored (=) | 1537 vs 1608       |
| 3   | 256 | stored (=) | 22679 vs 24618     |

(rnd is incompressible on both paths -> identical stored frames; rep 16 MB
and 256 MB are 4-8 % SMALLER on the GPU - the G14 device-window tracking
finds cross-block matches the CPU's per-block table misses.)

Findings:

- The ~5 % ratio acceptance is met at >= 16 MB on rep and trivially on rnd.
  The remaining gap is small-input (1 MB) highly-periodic data at level 1.
- Run-to-run csize nondeterminism on identical input is far larger than the
  ~0.2 % documented for the Volta+ path: 8 runs of 1 MB rep L1 on the
  1050 Ti spanned 169-248 B (best run = CPU parity, worst +47 %); the same
  test on an RTX 3060 (warp-aggregated path, GPU shared with a resident
  workload) spanned 246-478 B. At 16 MB the spread is mild (~5 %) and the
  GPU stays below CPU throughout.
- Conclusion: the nondeterminism is not a pre-Volta-fallback artifact - it
  is inherent to atomic-timing-dependent candidate-slot order (the scatter
  path assigns slots with atomics on every arch) interacting with the
  single-candidate table on highly periodic small inputs; GPU contention
  widens the timing spread. Frames stay valid in all cases. A deterministic
  slot assignment (per-warp segment via ballot/prefix-sum, or an exclusive
  scan over bucket counts) would remove the variance; until then, G7
  benchmarking on small periodic inputs should quote ranges, not points.
