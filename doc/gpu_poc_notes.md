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

## G24 : batch starvation fix - real 16-block batches (2026-12-04)

The G6 speed clause ("per-batch fixed costs") turned out to be a starvation
bug, not a kernel-efficiency problem.

**Root cause.** The CLI streams the file in `ZSTD_CStreamInSize()` (~128 KB)
feeds, and `ZSTD_compressStream_generic` additionally caps every
`ZSTD_compressContinue_public` call at `blockSizeMax` (128 KB). Each feed
becomes one frame chunk; the GPU chunk pipeline's look-ahead is limited to
the current chunk, so every batch degenerated to a SINGLE block. nsys proved
it: 2048 kernel instances for 2048 total blocks (= 1 block/batch), and the
per-batch costs - window slide (~84 us of D2D per batch, 80.7% of all GPU
memcpy time), H2D, ~16 launches, the full rowScan, the greedy launch - were
paid per 128 KB block. The B=16 machinery (G10/G11/G19) had never actually
engaged in any CLI measurement; the profiler's "per batch of 16 blocks"
header printed the configured B, not the real count. (The one-shot library
API - whole input as one chunk - was the only path that ever saw real
batches.)

**Fixes.**

- `zstd_compress.c`: a GPU bulk shortcut in `zcss_load` - when the GPU
  match-finder conditions hold, the flush mode is `e_continue`, and the
  caller's output buffer holds `ZSTD_compressBound(remaining)`, the whole
  remaining input goes to ONE `ZSTD_compressContinue_public` call. The frame
  chunker still splits into identical 128 KB blocks internally, so the
  output is unchanged; only the chunk granularity (and thus the batch
  depth) changes. Without enough output space it falls back to the normal
  per-block path.
- `programs/fileio.c`: with `--gpu`, the CLI feeds 8 MB per stream call
  (`FIO_GPU_FEED_SIZE`) and sizes its output buffer with
  `ZSTD_compressBound` so the shortcut engages. Non-GPU behavior is
  untouched (identical buffer sizes as before).
- `zstd_cuda_matchfinder.{cu,h}`: three pipeline changes that real batches
  require:
  - result D2H (nbSeq + sequences) moved to a dedicated `d2hStream`, so the
    next batch's slide/H2D on `copyStream` is no longer FIFO-ordered behind
    the current batch's compute event;
  - a per-batch `synced` flag skips the redundant `cudaEventSynchronize`
    calls on already-complete events (2 per batch instead of 32);
  - each submit's device writes (blockMeta H2D, window slide, window H2D)
    now wait on the PREVIOUS batch's `evCompute`. At 1 block/batch the host
    waited per block, which hid the race; with real batches the slide could
    rewrite `d_window` bytes the previous batch's kernels are still reading.
    In a host-bound pipeline the wait is free (the event is already
    complete); under device contention it is the difference between correct
    output and a corrupted window.

**Results** (256 MB, RTX 3060 shared with a resident workload - absolute
values are pessimistic, A/B ratios are the meaningful part; min-of-N):

| metric (per 128 KB block) | before | after  |
| ------------------------- | ------ | ------ |
| rep HOSTPROF total        | 0.265  | 0.092  |
| rep submit                | 0.0520 | 0.0008 |
| rep wait                  | 0.205  | 0.078  |
| rnd HOSTPROF total        | 0.234  | 0.123  |
| rep wall (incl. init+IO)  | 985 ms | 555 ms |
| rnd wall (incl. init+IO)  | 1103 ms| 835 ms |

rep is 2.9x faster on the GPU path, rnd 1.9x. `wait` (0.078) now matches
device time (0.083 ms/block): the pipeline is finally DEVICE-bound, which
is the state G19's design intended. Per 16-block batch (rep), device phases:
H2D 0.205, fillHist 0.196, rowScan 0.010, scatter 0.435, search 0.285,
insert 0.154, greedy 0.043, D2H 0.003 ms - total 1.331 ms. rowScan and
greedy fell from ~29% to ~4% of device time (amortized/parallelized across
the batch); the remaining floor is scatter (33%), search (21%), fillHist
(15%), H2D (15%), insert (12%).

G5 suite: 36/36 (first full validation of multi-block batching). 256 MB
rep/rnd roundtrips byte-exact.

**Next levers** (if G6 pursues further): scatter/search kernel efficiency
(the device floor now), recovering H2D/compute overlap lost to the
correctness wait (a ring window would remove the slide entirely), and a
larger adaptive B (G11.2).

## G26 : 3-deep pipeline + two findings (2026-12-05)

Implemented the G25 candidate-2 option: `ZSTD_GPU_DEPTH` 2 -> 3 (all
per-batch state tripled, ring slide source `(buf+DEPTH-1)%DEPTH`, gate
`inFlight < DEPTH`, look-ahead `g + DEPTH*B`). G5 36/36, 256 MB roundtrips
byte-exact. Full write-up in RELEASE_GOALS.md (G26 status); the two findings
worth remembering here:

- **Partial rebuilds after a header change = ABI mismatch.** A stale
  `libzstd.a` wrapper read `chunkMode` from a shifted struct offset, ran the
  sync path over stale pipeline state, and the mid-frame fallback freed the
  MF with device work in flight -> Xid 31 MMU faults. After any matchfinder
  header change: `make zstd` AND `make zstd_gpu_shared` AND relink the bench.
- **Output non-determinism root-caused (pre-existing since G6).** The q1
  in-batch predecessor (`d_sorted[j-1]`) assumes position-ordered rows;
  cross-warp scatter order is scheduling-dependent, so runs pick different
  candidates (16 MB rep flaps 1997-2418 B). Disabling q1 is bit-deterministic
  but collapses the ratio (q2 table candidates are older than windowSize at
  L1). The fix is a deterministic row order (stable scatter or sort) - G27.
  All single-sample benchmarks before G27 are one draw from a flapping
  distribution; compare distributions, not single runs.


## G27 : deterministic rows - stable LSD radix replaces the counting scatter (2026-12-06)

G26 finding 2 (non-deterministic output) root cause: the counting sort's
atomicAdd scatter leaves cross-warp slot order scheduling-dependent, so the
search's q1 = d_sorted[j-1] flapped (16 MB rep 1997-2418 B). G27 restores
the pre-G21 LSD radix over the hash bits: d_posHash is filled in position
order and every pass is stable, so each row comes out in position order and
q1 is exactly the closest previous same-hash position. The scatter's local
rank uses __match_any_sync within the warp plus a per-warp count array
across warps (the G23.2 technique) instead of the old O(blockDim^2) shared
loop; a deterministic quadratic fallback keeps pre-Volta (sm_61) working.
recordSlot inverts the sorted array through the block metadata (the key's
high half is absPos now, not the old low-bit t). The counting-sort row
construction (d_hist row scan, gpuScatter) is removed; the ping-pong is
seeded so an even pass count (hashLog <= 16) lands in d_keyA and d_posHash
is never a scatter target.

Verified (RTX 3060, driver-side llama-server resident, as in all recent
runs): determinism 8/8 bench + 5/5 CLI (16 MB rep) + 3/3 (rnd) bit-identical,
256 MB rep+rnd DET_OK and RT_OK byte-exact, G5 36/36. Ratio (L1, -3):
1 MB rep 423 -> 157 B (cpu 164), 16 MB rep 2247 -> 1477 (cpu 1604),
256 MB rep 30900 -> 22597 (cpu 24644) - the GPU now beats the CPU on
periodic data at every size; the G21 ratio regression is gone. Throughput:
the radix's extra passes cost ~30-45% vs the pre-G25 baseline (16 MB rep
873 -> 470 MB/s, 256 MB rnd 970 -> 704); reducing that is the G28 candidate
(profile first: ZSTD_GPU_PROFILE=1, then fuse hist into the previous
scatter / cut passes).

sm_61 verified (DEVBOX0, GTX 1050 Ti, CUDA 12.9 + g++-13, cmake 4.3.4,
-DZSTD_BUILD_GPU=ON -DCMAKE_CUDA_ARCHITECTURES=61): G5 36/36, 4 MB rep /
1 MB rnd bit-identical across runs, roundtrip OK - the pre-Volta quadratic
rank fallback works. Note: the dev box's cmake places binaries in
build-gpu/programs/zstd and build-gpu/lib/ (not the studio box's nested
build-gpu/build/cmake/... layout).

BUG FOUND AND FIXED DURING G27: the first warp-aggregated scatter put
__ballot_sync(0xFFFFFFFF) inside if (active) - the partially filled last
block (totalPos % 256 != 0) deadlocked the warp (bench hung > 120 s). The
ballot must stay outside the branch; only __match_any_sync takes the
subset mask. G23.1's fillHist had it right; the rewrite did not.

## G28 (2026-12-06) : fuse the slot inversion into the last radix scatter

ZSTD_GPU_PROFILE=1 on the G27 radix (16 MB rep, 2M positions, hashLog 14,
2 passes) ranked the kernels: recordSlot 0.76 ms (rnd 0.83) was the single
biggest radix cost - it re-read the whole sorted array (16 MB) and, because
the slot pattern is scattered on real data, its d_slot store was the
expensive part. The last radix pass already computes each element's sorted
index (dst) and has the word's absPos half in registers, so G28 adds
gpuRadixScatterSlot : identical scatter + a per-element inversion (binary
search the block metadata for the batch index, prefix-sum the position,
write d_slot[t] = dst). gpuRecordSlot is removed.

Verification: the microbench (/tmp/radix_micro.cu pattern) ran the fused
final pass against the separate scatter+recordSlot path on rep and rnd
inputs - key diffs=0, slot diffs=0 (bit-identical). CLI: 16 MB rep csize
1477 (== G27), 3/3 runs identical; rnd csize 16777610, 3/3. Round-trips
byte-exact. G5 suite 36/36. Unit test (tests/gpu_sort_test.cu, now driving
gpuRadixScatterSlot) 9/9. Throughput ~470 -> ~550 MB/s rep.

REVERTED sub-experiment : fusing each pass's histogram into the previous
kernel. fillHist gained a digit-0 atomic histogram + write-back, and
gpuRadixScatter gained a next-digit (bitNext) atomic histogram + write-back,
so no standalone gpuRadixHist launch was needed (~0.11 ms/pass x2 saved).
The counts are order-insensitive so in theory deterministic - but the CLI
went nondeterministic on periodic data (5 runs, 5 md5s; rnd stayed
deterministic). compute-sanitizer racecheck flagged a Write/Read race
INSIDE gpuGreedy (2 errors, thousands of hazards) but nothing in the radix
kernels - i.e. the radix nondeterminism is not a conventional memory race
racecheck sees; a standalone radix determinism probe (8 runs, synthetic
2-hash rep-like input) reproduced it (sorted run0 != run4/run7). Root cause
not found within the session; both hist fusions were reverted (fillHist and
gpuRadixScatter restored to G27, driver back to a standalone gpuRadixHist
per pass) and the committed G28 keeps only the scatterSlot fusion, which is
bit-identical and deterministic. G29 candidate: re-attempt hist fusion only
after the nondeterminism is root-caused (suspect : the fused write-back
interacting with the next pass's scanL1 read of d_blockHist, or an
atomic/s_membar subtlety under extreme digit skew).

sm_61 verified (DEVBOX0, GTX 1050 Ti, HEAD `8ae2c4707`): G5 36/36,
16 MB rep bit-identical across 3/3 runs + 4 MB rnd 2/2 (one md5 each),
roundtrip byte-exact (REP_RT_OK / RND_RT_OK); GPU csize 1483 vs cpu 1609
on 16 MB rep. Cross-architecture: the same 16 MB input (md5
`2abe52b3...`) compressed on the RTX 3060 (sm_86) and on the GTX 1050 Ti
(sm_61) yields the identical frame (md5 `889d4ac1...`, csize 1483 both) -
the fused gpuRadixScatterSlot is architecture-independent, pre-Volta path
included. Wall-clock on the dev box: ~0.21 s per 16 MB rep compress
(~77 MB/s incl. process start; the +17% figure is the 3060 bench).

G29 : hist fusion re-attempted - fillHist digit-0 fusion LANDS, scatter
fusion does not (and now we know why). The G28 note above logged a
nondeterminism mystery; this session root-caused it. The unit test was
hardened first: the old zero-filled window was degenerate (every position
hashed identically, so multi-digit sorting was NEVER exercised), it now
fills a pattern, checks the slot inverse permutation for every case, and
verifies fillHist's fused digit-0 histogram against standalone
gpuRadixHist. On that test the first G29 landing (BOTH fusions : fillHist
digit-0 + scatter next-digit) failed loudly : pass >= 1 scattered into
holes, wild d_slot indices (memcheck : invalid 4-byte write in
gpuRadixScatterSlot; CLI : Xid 31 fault + 5 different md5s on periodic
input).

Root cause - semantic, not a race : a scatter permutes elements ACROSS
CUDA blocks, so the per-block digit counts of its INPUT differ from those
of its OUTPUT (the per-digit totals are identical). The next pass's
blockStartLocal is a prefix ACROSS blocks and must describe the layout
the next pass scatters FROM - i.e. the scatter's output. Fusing the
next-digit histogram into the scatter counts the input layout: same
totals, wrong per-block split, corrupted scans from pass 1 on. (The
fused-vs-standalone histogram check passed because its reference read the
same input array - it validated the wrong pair.) This is also G28's
mystery : the OOB d_slot writes landed in adjacent VALID allocations
(invisible to memcheck) whose contents varied run to run - "nondeterminism
on periodic data", no race racecheck could see.

Fix shipped : gpuRadixScatter reverts to the G28 7-arg form; passes >= 1
keep the standalone gpuRadixHist (launched on the previous scatter's
output). fillHist KEEPS the digit-0 fusion - it writes d_posHash in
position order, so its per-block counts already describe pass 0's layout,
and the fusion is exactly right there. Net : one standalone hist launch
saved per batch (~0.11 ms at 16 MB), plus the hardening above. Unit
test 9/9 including the 1M x B=5 multi-group case. The kernel-header note
now documents the input-vs-output layout rule so the fusion is not
re-attempted blindly.

Verified (studio RTX 3060, worktree build of the G29 commit and of the
G28 control fdbb37388, 16 MB rep input md5 2abe52b3...) : G29 compresses
5/5 to a single frame md5 889d4ac1..., csize 1483 - bit-identical to the
G28 reference frame; rep and 16 MB rnd roundtrips byte-exact; no new
Xids. The G28 control build yields the same frame, so the fusion is
output-neutral on real data. Environment note : device 0 (RTX 3070)
refuses GPU init in fresh worktree builds after the Xid 13/43 storm the
broken probes caused earlier the same day; all verification ran on
device 1 (RTX 3060), the reference GPU.

G29 sm_61 verified (DEVBOX0, GTX 1050 Ti, HEAD `628a0205b`) : G5 36/36,
16 MB rep bit-identical 3/3 + 4 MB rnd 2/2 (one md5 each), roundtrips
byte-exact (REP_RT_OK / RND_RT_OK), no new Xids. The 16 MB rep frame is
still the reference frame - md5 889d4ac1..., csize 1483 (cpu 1609) - so
the fused digit-0 fillHist is architecture-independent, pre-Volta path
included. Environment note : the dev box arrived broken - a 2026-12-06
upgrade had replaced the 550 (proprietary) driver with 620.70.10's
nvidia-kernel-open-dkms, whose open modules need GSP (Turing+) and
refuse Pascal, and the 2026-12-07 reboot moved to kernel 7.2.15 where
no module was built. Repaired in place, no reboot : apt pin of all
*nvidia*/libnv*/libcuda* packages to 580.196.11-1 (the last Pascal
branch) + `apt-get install --allow-downgrades cuda-drivers-580`; the
proprietary DKMS built clean for BOTH 6.18.12 and 7.2.15, modprobe +
nvidia-smi green. See unsloth-tmp/DEV_MACHINE.md for the recipe.

G30 profile (RTX 3060, 16 MB rep, nsys + ZSTD_GPU_PROFILE, post-G29). Per
batch of 16 blocks (2 MB): gpuRadixScatterSlot 784 us (34.5% of ALL kernel
time - 4.4x a plain gpuRadixScatter at 177 us), gpuSearch 279 us (12.3%),
gpuRadixScanL1 3x79 us (10.4%), gpuRadixHist 2x114 us (10.0%), gpuInsert
189 us (8.3%), gpuFillHist 126 us (5.6%), gpuGreedy 47 us, gpuRadixScanL2
3x9.6 us. rnd shifts the balance: search 1.33 ms (35.5%) vs radix 1.87 ms.
Two levers, both measured against the kernel table above :
  A. scatterSlot's fused inversion writes d_slot[s_prefix[found] +
     (a - s_meta[found*2])] - a SCATTERED 4 B store (the pass reads in
     sorted order, so the frame-space index jumps); with the key scatter's
     scattered 8 B stores that is ~48 MB of partial-sector writes per
     batch (RMW amplification). Experiment first : streaming stores
     (__stwt) on both scattered writes. The inversion itself is
     structural (search reads d_slot[t], t = in-batch position - already
     the coalesced side), so no write pattern removes it; only store
     hints or elimination can.
  B. 3 radix passes because nPasses = ceil(hashLog/8) with 8-bit digits
     (hashLog 17-18 at levels 1-5). Mixed digit widths (8+9 bits = 17,
     or 9+8) give 2 passes at ≤512 bins - s_wcnt[8][512] = 16 KB shared,
     fits. A stable LSD sort covering ALL hash bits yields the identical
     final order -> BIT-IDENTICAL output, and drops one whole pass
     (hist 114 + scanL1 79 + scanL2 10 + scatter 177 ~= 380 us/batch,
     ~17% of kernel time; ScanL1 for the 512-bin pass costs ~2x, so net
     ~300 us). 11-bit uniform digits would need s_wcnt[8][2048] = 64 KB
     (dynamic shared opt-in) - mixed 8+9 avoids that.
Environment note : G5 on this host probes device 0 (RTX 3070) with a 64 KB
input, which fits even at 96% llama-server occupancy, so the suite runs on
device 0 and lvl_9/19_1mb fail on VRAM (128 MB window init at 289 MiB
free). Both pass on device 1 - environmental, not code. ZSTD_GPU_PROFILE
was itself broken since G28 (fixed in f0e9aa04d : unrecorded event pair 3
latched cudaErrorInvalidResourceHandle into the next batch's launch check).

G30 lever-A diagnostics (both negative, kept as record). (1) Streaming
stores (__stcs) on the scattered d_slot and d_keysB writes: zero change
(783.3 vs 783.7 us scatterSlot) - L2 policy is not the cost. (2) Throwaway
build with the d_slot store guarded off: scatterSlot 784 -> 155 us, so
~628 us (27.5% of all kernel time) IS the scattered 4 B store alone -
2M partial-sector writes over an 8 MB array (> 3 MB L2) pay DRAM RMW.
The inversion is scattered on one side or the other in every formulation
(tried: input-order writes, gather form, predecessor-in-key, per-warp
sector staging, smaller-B L2 residency) - none removes it without a
deeper restructure (e.g. hiding it on a side stream under the next
batch's radix, which needs the G26 event choreography extended to a
third stream). Lever B (2-pass radix) is therefore G30.

G30 design (lever B, 2-pass radix via <=9-bit digits) - inventory done,
implementation is mechanical. Scheme : nPasses = ceil(hashLog/9); first
(hashLog % nPasses) passes get base+1 bits, rest base (base = hashLog /
nPasses <= 9, so bins <= 512 always). Effects : hashLog 17 -> {9,8} and
18 -> {9,9} = TWO passes instead of three (levels 1-5); 19-24 keep three
passes but with <=7-bit digits (cheaper scans); <=16 unchanged (2x8).
Output is BIT-IDENTICAL : a stable LSD sort covering all hashLog bits in
consecutive LSB-first groups yields the same final order for any width
partition - the frame md5 (889d4ac1... at 16 MB rep) and G5 must not
move. Expected saving ~300 us/batch at hashLog 17 (one hist 114 + one
scatter 177 + one scanL2 10, minus the 512-bin pass-0 scan costing +79).
Touch points (all in lib/compress/zstd_cuda_matchfinder.cu unless noted) :
  1. struct (.h) : unsigned passBits[4] (or maxPasses), keep nPasses;
     buffers d_blockHist/d_blockStartLocal nBlocksMax*512*4 (16 MB each,
     was 8), d_groupTotal/d_groupPrefix groups*512*4, d_digitTotal/Start
     512*4. nBlocksMax unchanged (npos/256 CUDA blocks; groups stay 256
     CUDA blocks - bin count does not change group geometry).
  2. gpuFillHist : digit-0 mask (1<<passBits[0])-1, s_hist[512],
     d_blockHist stride bins0. (G29 fusion keeps working - digit 0 is
     just wider.)
  3. gpuRadixHist : same parameterisation (bitOffset + bins args).
  4. gpuRadixScanL1/L2 : take `bins`; launch with bins threads instead
     of 256 (<=512 fine); strides cb*bins+d / g*bins+d; ScanL2's serial
     prefix loop to `bins`.
  5. gpuRadixScatter / gpuRadixScatterSlot : dd = (key>>bitOffset)&
     (bins-1); s_wcnt[8][512] (16 KB static shared - OK <48 KB, watch
     occupancy on the 3060); digitStart[dd], groupPrefix[g*bins+dd],
     blockStartLocal[cb*bins+dd] strides; BOTH the __CUDA_ARCH__>=700
     path and the pre-Volta O(T^2) path (DEVBOX0 sm_61 exercises the
     latter - s_digit[512], rank loop unchanged).
  6. init : passBits computation above; keep the "even pass count lands
     in d_keyA" seeding comment honest (sortedRow = cur after the loop
     already handles parity - verified line ~1467).
  7. launch loop : bitOffset = cumulative passBits, not pass*8; per-pass
     bins for hist/scan/scatter args; scan launches use bins threads.
  8. tests/gpu_sort_test.cu : its host reference mirrors the scheme
     (line ~56 nPasses=(hashLog+7)/8, 256-bin arrays, fused-vs-
     standalone hist check) - update to the same passBits computation.
  9. Verify : 16 MB rep frame md5 unchanged (levels 1/3/5), rnd
     roundtrip, G5 36/36 (studio device 1 - device 0 is VRAM-starved by
     llama-server), gpu_sort_test 9/9, then DEVBOX0 sm_61 (pre-Volta
     path!) G5 + frame md5.
  10. nsys before/after : scatterSlot unchanged (~784), one hist and one
      scatter instance per batch fewer, ScanL1 pass-0 ~158 us.

G30 result (lever B shipped, 835f51ba8). ZSTD_gpuRadixPlan splits hashLog
over ceil(hashLog/9) passes (<= 9 bits, widest first): 17 -> {9,8}, 18 ->
{9,9}, 22 -> {8,8,6}, 24 -> {8,8,8}. Every radix kernel takes digitMask/
bins; ScanL1/L2 launch with `bins` threads; scratch rows are maxBins wide
(16 MB x2 at hashLog 17-18). Bit-identical by construction (stable LSD over
all hash bits, any consecutive partition) and by measurement: frame md5
889d4ac1... unchanged (3/3), G5 36/36, unit 10/10 on sm_86 AND sm_61.
nsys per batch (16 MB rep): kernel total 2273 -> 2063 us (-9.2%);
scatterSlot 784 -> 749 (unchanged within noise - lever A's scattered store
dominates), scatter(pass 0, 512 bins) 236, ScanL1 172(512)+77(256), hist
113, fillHist 126 -> 168 (512-bin digit 0), search/insert/greedy unchanged.
The 3-pass -> 2-pass saving (~380) is partly eaten back (~194) by the
surviving pass being 512 bins wide - the scan scratch traffic scales with
bins. Next lever candidates if radix is attacked again: (a) shrink the
512-bin scan cost via wider CUDA blocks (512 threads -> nBlocksMax halves),
(b) lever A's side-stream hiding of the d_slot store, (c) B adaptivity
(G11.2, still unimplemented). DEVBOX0 note: nvcc 12.9 rejects gcc > 14 -
unit tests there need -ccbin /usr/bin/g++-13.

## G32 : the nbSeq D2H was queued behind the NEXT batch's compute wait (committed 177e4a8bf)

nsys on 16 MB rep -3 (RTX 3060, PCIe gen3 x16) root-caused the inter-batch
GPU idle: submit() ordered the per-batch nbSeq D2H (64 B) on the shared
d2hStream behind `cudaStreamWaitEvent(d2hStream, evCompute[buf])`. The next
batch's submit enqueues that wait BEFORE waitBlock issues the batch's
sequence D2Hs, so batch 0's 12B x16 D2Hs (issued at 1.65 ms) did not run
until 3.38 ms - after batch 1's compute - and the host's
EventSynchronize(evD2H) blocked 1.72 ms per batch. The host could not stage
or submit ahead, and the GPU idled between batches (5.4 ms of gap per 8
batches, incl. one 3.36 ms starvation gap).

Fix: a dedicated `d2hMetaStream` carries submit's [wait evCompute -> 64 B
nbSeq D2H -> evNbSeq record]. waitBlock's sequence D2Hs + evD2H stay on
d2hStream, which is now touched only by waitBlock (host-synced per batch, so
never queued behind a future wait).

Result: bit-identical output (rep/rnd md5 unchanged), roundtrip OK. 16 MB
gap total 5.4 -> 4.3 ms; B1-B3 spacing tightened ~0.4 ms each; the host
unblocks ~1.7 ms/batch earlier (HOSTPROF wait 99 -> 93 us/block, now mostly
legitimate GPU-bound waiting). End-to-end unchanged (16 MB 0.31-0.33 s,
256 MB 0.62-0.64 s): the pacer is host per-batch work balanced against GPU
compute, not D2H ordering alone.

## G33 : pipeline depth 3 -> 4 (negative result, reverted)

Hypothesis: the inFlight < DEPTH gate delays each submit so the batch's
2 MB H2D (224 us pinned; ~9.4 GB/s is near the gen3 x16 limit) sits on the
critical path at every boundary (gaps 135-384 us). DEPTH=4 verified live
(buf cycles 0-3), bit-identical - but end-to-end unchanged (256 MB
0.64-0.66 s vs 0.62-0.64 s, noise). Reverted.

Refined root cause: slot count is not the pacing constraint. The host
consumes one batch per ~1.8 ms (staging 17.8 us/block + legitimate GPU
wait + encode) while GPU compute is 1.54 ms/batch; the host paces the
system, and extra slots add latency buffering without raising the consume
rate. Closing the remaining gap needs cheaper host per-batch work or
cheaper GPU kernels (the 1.54 ms/batch floor: scatter 450 us, search
316 us, scanL1 235 us, insert 189 us, fillHist 167 us, radixHist 114 us).

## G32 investigation: profile findings worth keeping

- Fixed cost ~0.30 s/process: 207 ms CUDA context init (the first
  cudaMalloc) + ~12 ms cudaHostAlloc x9 + teardown. Irreducible in POC
  scope; dominates files up to ~64 MB (16 MB wall 0.31 s vs ~40 ms
  marginal).
- Marginal throughput (rep -3): ~790-800 MiB/s vs CPU ~1830 MiB/s (256 MB:
  GPU 0.63 s vs CPU 0.14 s). CPU wins on rep data at -3; GPU wins on rnd
  (G19: 1197 vs ~497 MiB/s).
- Per-batch GPU busy (2 MB): kernels 1541 us + H2D 226 us + D2D slide
  ~25 us + memset ~1 us.
- Unexplained anomaly 1: batch 1's copyStream ops enqueue at 0.49 ms but
  run at 1.56 ms - idle copy engine, no pending wait, 1057 us
  enqueue->start (all other H2Ds ~30 us); recurs post-G32 (1106 us).
  One-off ~1 ms/frame; looks driver-level.
- Unexplained anomaly 2: ~2.96 ms of pure host CPU work with zero CUDA API
  calls between batch 3's result and batch 4's submit (pre- and post-G32
  traces alike). Not seq processing (nb=1/block on rep), not staging
  (17.8 us/block measured). One-off per frame.

## G34 (2026-12-07) : staging worker thread - negative, reverted

Goal (G33 follow-up) : move the per-block staging memcpy (chunkSrc ->
h_staging, 12.7-17.8 us/block, ~200-285 us/batch) off the main thread;
batch-boundary critical path would then be encode + wait only.

Implementation (two variants, both bit-identical, G5 36/36) :
- `stageW` in the MF common struct (header layout change -> full rebuild).
  addBlock enqueues instead of memcpy; ZSTD_gpuBatch_submit barriers on
  worker completion right before the H2D that reads h_staging.
- Variant 1 : mutex + cond per job. HOSTPROF showed the enqueue then
  cost ~14.9 us/block - as much as the 12.7 us copy it replaced (futex
  handoff dominates). Wall neutral (256 MB min 0.60 vs OFF 0.61).
- Variant 2 : lock-free SPSC ring, 512 slots (atomic head/tail/doneSeq
  on plain size_t, __atomic builtins, SEQ_CST Dekker pair between the
  producer's head-store/sleeping-load and the worker's sleeping-store/
  head-recheck before cond_wait; worker spins ~30k pauses then parks;
  barrier = pause-spin on doneSeq with a sched_yield escape). Enqueue
  became ~2 atomics, but wall got WORSE (256 MB min 0.64 vs OFF 0.60):
  at ~100 us/block job arrival, worker spin + cache-line ping-pong on
  head/tail costs more than the copy it replaces.
- Kill switch ZSTD_GPU_STAGE_THREAD=0 (or pthread_create failure) ->
  stageW NULL -> inline staging, byte-identical frames either way.
- Safety argument : jobs are enqueued at exactly the points the inline
  memcpy ran, under the same inFlight < DEPTH gating, so slot-reuse is
  untouched (the worker writes strictly LATER than the synchronous copy
  would have, never earlier); every job is barriered by its batch's
  submit; the last partial batch of a frame chunk is always submitted by
  processBlock, so no worker memcpy can reference the caller's input
  after the call returns; resets drain; free stops the worker after the
  stream syncs, before freeing h_staging.

Verdict : the premise was wrong. G33's "GPU 1.54 ms/batch" is the
compute-only kernel floor; event-measured GPU phase total is ~1.78-1.85
ms/batch (radix 0.83 = 45%, search 0.32, H2D 0.23-0.27, insert 0.19,
fillHist 0.18, greedy 0.04) and host consumption is ~1.81 ms/batch -
balanced, not ahead. Removing host staging work widens the host-GPU
margin but moves no wall time. The 256 MB wall marginal (~2.34 ms/batch)
is ~1.85 GPU busy + ~0.5 ms/batch of serialization OUTSIDE the MF call
(wrapper sequence encode / late H2D issue; matches G32's residual 4.3 ms
gap per 8 batches). 16 MB is init-dominated (~0.30 s fixed; staging is
~8 batches ~ 2 ms total) and cannot show a staging win at all.

Reverted to 98b0a4d70; rebuilt; baseline md5 re-verified (889d4ac1...).
Lessons kept : (a) never hand off per-128KB-block work to a thread via
mutex+cond - ~15 us/handoff; (b) at ~100 us arrival spacing, threading a
12.7 us copy loses even lock-free; (c) compare against the EVENT-measured
GPU total (~1.85), not the compute-only floor (1.54), when deciding
whether the host paces.

Next : G34-alt - nsys on 256 MB to locate the ~0.5 ms/batch boundary
serialization (what is the GPU idle ON between batches?) + the two
one-off anomalies (2.96 ms host burst batches 3->4; 1.1 ms batch-1 H2D
stall). Then G35 : radix kernel (0.83 ms/batch, 45% of GPU busy) is now
the fattest kernel.

## G34-alt (2026-12-07) : nsys trace, 256 MB - the boundary gap is the synchronous 8 MB input feed

Trace setup : nsys 2026.3.2, `-t cuda,osrt --sample=none`, CUDA_VISIBLE_DEVICES=1
(RTX 3060), `zstd --gpu -3` on /tmp/g32_rep256m.bin (tmpfs), exported to SQLite.
Output md5 c51a6bff... = baseline; clean (untraced) wall 0.61-0.65 s, min 0.61.

### The shape of the stream

- 128 batches x 2 MB (16 x 128 KB blocks). Kernel order per batch (compute
  stream s13) : FillHist, RadixScanL1/L2/Scatter (pass 1), RadixHist,
  RadixScanL1/L2/Scatter (pass 2), Search, Insert, Greedy.
- Copies : s14 = 128 B blockMeta H2D + 2 MB staging H2D (271 us avg, 7.7 GB/s)
  + 3 MB D2D window slide; s15 = 2048 x 12 B seq D2H (one sequence per block -
  the rep data compresses to ~1 match / 128 KB); s16 = 128 x 64 B nbSeq D2H
  (G32's d2hMetaStream).
- GPU span 335.2 ms; union-busy 218.0 ms (65.0%); idle 117.2 ms.
- Cadence (gpuInsert to gpuInsert) : min 1517 / median 1809 / max 5083 us.
  The max cadences sit at batch idx 3, 7, 11, 15, 19, 23, 27, 31, 39, 51, ...
  - every 4th boundary (with a few misses), i.e. every 8 MB.

### Dissecting one stall boundary (batch 3 -> 4)

GPU timeline around the boundary (us rel. batch-3 gpuInsert) :

      188.9   Greedy(batch 3) ends
      251-313 16 x 12 B seq D2H (waitBlock, s15) + 64 B nbSeq (s16)
      314.5   last host CUDA API (cudaEventSynchronize, 2.6 us)
     ---- 3.1 ms window: NO CUDA API call, NO GPU activity, NO OSRT except:
      353.2   fread starts (OSRT, main thread)
     2392.1   fread ends  (2038.9 us, 8 MB from tmpfs = ~4 GB/s)
     2392-3436 ~1.0 ms of untraced host work (chunk begin + staging + tail)
     3436.7   next CUDA API (cudaStreamWaitEvent) = chunk 1's first submit
     3449.8   batch 4 blockMeta H2D; 3491.3 batch 4's 2 MB staging H2D

So the stall is ~2.0 ms of synchronous file read + ~1.1 ms of host-side
chunk-boundary work, with the GPU fully starved in between. The 31 in-stream
freads (batches 4, 8, ..., 124) each cost 1.90-2.13 ms; total fread time
66.7 ms; plus ~1.1 ms/chunk host work ~= 34 ms; together ~99 ms of the 117 ms
idle (the rest is the 17.9 ms init gap : 9 cudaHostAlloc ~15.3 ms + the first
4.87 ms feed before batch 0).

### Why the pipeline cannot absorb it

FIO_GPU_FEED_SIZE is 8 MB (programs/fileio.c:151, added for G19) : the CLI
reads 8 MB, ZSTD_compressStream2 runs the chunk pipeline over those 4 batches,
returns, and the CLI freads the next 8 MB. The MF can only stage/submit what
the host already holds, so at a chunk end it is data-starved - DEPTH=3 and the
2*B lookahead are irrelevant because the next batch's bytes are not in memory.
The sustained feed need is 2 MB / 1.70 ms = 1.18 GB/s; tmpfs fread (~4 GB/s)
beats that but is fully serialized, so the whole 2 ms lands on the critical
path. Any storage slower than ~1.2 GB/s (SATA, network FS) would stall even
longer - the fix must overlap read and compute, not just read faster.

### Cross-checks

- 16 MB pilot (2 chunks) : cadences 1752/1544/1906/5212/1583/1545/1919 us -
  exactly one stall, at the chunk boundary; its fread is 2.22 ms.
- G32's "residual 4.3 ms per 8 batches" and G33's "2.96 ms host burst between
  batches 3->4" and the "1.1 ms batch-1 H2D stall" are all this phenomenon
  (first chunk boundary / initial feed).
- HOSTPROF is blind to it by construction : it only timestamps inside the MF
  call (gpuCall 99.8%, wait 88%); the fread and the chunk-boundary host work
  happen between calls.

### Levers

1. G35 : prefetch the next chunk (double-buffered CLI reader thread, or async
   I/O) so the 2.0 ms fread overlaps chunk k's ~7.2 ms of GPU compute.
   Expected : stall 3.2 -> ~1.1 ms; 256 MB wall 0.61 -> ~0.55 s; GPU busy
   65% -> ~81%.
2. G35b : keep the MF warm across compressStream2 calls (no per-chunk reset;
   stage chunk k+1 during chunk k's compute) to also hide the ~1.1 ms.
   Expected : wall ~0.51 s; cadence -> ~1.84 ms/batch ~= GPU busy floor;
   GPU busy -> ~92%.
3. Enlarging FIO_GPU_FEED_SIZE alone : partial (read time scales with size;
   serialized read time is the asymptote). Not the fix.
4. After the feed is fixed, the radix kernels (0.83 ms/batch, 45% of GPU
   busy) are the next target (the old G35 candidate).

## G35 (2026-12-07) : input feed prefetch - positive, 256 MB 608 -> 549 ms

> Superseded in part by G42 : the two buffers became a depth-3 ring after
> the chunk fread outgrew a fast chunk on a busy machine.

Goal (G34-alt lever 1) : overlap the synchronous 8 MB fread with chunk
compute so the GPU is never data-starved at a chunk boundary.

Design (programs/fileio.c, FIO_FeedPrefetcher, guarded ZSTD_CUDA + POSIX) :
- buf[2] double buffer + one reader thread. Protocol : main kicks `target`
  (buffer index) via cvKick; reader freads the whole buffer lock-free, sets
  loaded[i]/doneIdx, signals cvReady; main's _next() waits cvReady, takes the
  filled buffer i, and immediately kicks 1-i - which the caller has fully
  consumed (the inner loop ingests the whole chunk), so the ping-pong
  invariant "the kicked buffer is always free" holds by construction. At most
  one fill in flight; strict alternation, no buffer is ever read and written
  concurrently.
- EOF handling mirrors fillBuffer exactly : a short fread sets eof; the next
  _next() returns a zero-size probe (valid pointer, size 0) instead of
  waiting, producing the same final e_end flush iteration as the sync path.
  For a known fileSize the loop exits on readsize==fileSize before the probe
  is needed; a fill kicked just before exit completes at EOF and is joined.
- Errors : reader records ferror; _next() re-throws EXM_THROW(37, "Read
  error") on the calling thread (same code/message as fillBuffer). EXM_THROW
  exits the process, so no lock is held across it (and the unlock happens
  before the throw anyway).
- Lifecycle : start() per file (after pledgedSrcSize init), stop() right
  after the main loop (stop flag + cvKick signal + join; the thread may
  finish one in-flight read first - same blocking semantics as the sync
  path, Ctrl-C interrupts fread as before). pthread_create/malloc/cond init
  failure -> start() returns 0 and the caller keeps the sync path for the
  whole file. pf buffers are independent of FIO_SyncCompressIO (consumeBytes
  is skipped when active; syncIO->src* stays untouched).
- Skips the thread when fileSize <= inCapacity (single chunk : nothing to
  overlap) - small-file batches pay no thread cost. stdin (unknown size)
  always prefetches. ZSTD_GPU_FEED_PREFETCH=0 forces the sync path.
- Non-CUDA and _WIN32 builds : the macro is undefined, the preprocessor
  removes everything; verified fileio.c compiles clean (CI warning set +
  -Werror) in both modes.

Correctness : ON==OFF bit-identical on 16 MB rep (889d4ac1...), 256 MB rep
(c51a6bff..., x3 runs), 16 MB rnd (8c16b120...) - the ON and OFF runs use
the same binary, toggled by env; roundtrips byte-exact; stdin pipe RT; 20 MB
(partial final chunk : 2 full + 4 MB) ON==OFF + RT; 8 MB single chunk
(thread skipped) ON==OFF; G5 36/36 with the new binary; nsys-traced output
md5 == baseline.

Measured (RTX 3060, CUDA_VISIBLE_DEVICES=1, --gpu -3, min-of-5, one session) :
- 256 MB rep : OFF 608 ms, ON 549 ms (-59 ms, -9.7%). The saving matches
  31 hidden freads x ~1.9 ms of critical-path time exactly.
- 16 MB rep : OFF 314, ON 318 - noise. 16 MB has ONE chunk boundary (~3 ms
  hiding potential) inside a ~0.30 s init-dominated run; below the noise
  floor. Prefetch is a large-file lever, as G34-alt predicted.
- nsys trace of the ON path (256 MB, cuda+osrt, same method as G34-alt) :
  GPU span 262.2 ms (was 335.2), union-busy 215.8 ms = 82.3% (was 65.0%;
  prediction ~81%), idle 46.4 ms (was 117.2). Cadence : median 1778 us (was
  1809), p25 1543, max 3746 us; the 31 every-4th-boundary stalls remain but
  shrank from ~5.0 to ~3.1-3.2 ms.
- OSRT : 33 chunk freads ALL on the reader thread (avg 3.1 ms under trace
  inflation; 2.0 ms untraced), plus 2 negligible main-thread reads (18 us).
  Only the 2 stream-start reads (437.8/443.7 ms, before the first kernel -
  host init) and one ramp-up read (38% overlap) do not overlap GPU activity;
  everything else runs fully hidden under compute.

Remaining boundary cost = G35b : the ~1.3 ms/chunk of host-side chunk-boundary
work (chunk begin + first-batch staging + tail handling, pure host - zero CUDA
API calls, see G34-alt dissection) is still on the main thread's critical
path. The fix is library-side : keep the MF pipeline warm across
ZSTD_compressStream2 calls (no per-chunk reset; stage chunk k+1 during chunk
k's compute). Expected : wall ~0.51 s, cadence -> ~1.84 ms/batch ~= GPU busy
floor, busy -> ~92%. After that the radix kernels (0.83 ms/batch, ~45% of
GPU busy) are the next kernel-side target.

## G35b (2026-12-07) : primed next-input look-ahead - positive, 256 MB 545 -> 505 ms

G34-alt attributed the residual boundary cost to the synchronous 8 MB feed ;
G35 hid the fread behind compute, but the ~1.3 ms/chunk of host work at
every ZSTD_compressStream2 boundary (chunk begin + first-batch staging +
tail handling, with the GPU draining meanwhile) remained. G35b keeps the
chunk pipeline warm across calls.

- Library : new ZSTD_CCtx_setGpuNextInput() (zstd.h ; defined
  unconditionally, stores pointers only) hands the GPU match finder the
  buffer the caller is filling for the NEXT frame chunk, with an
  acquire/release `ready` flag and a stable `loaded` byte count.
  ZSTD_compress_frameChunk() copies it to the match finder at each
  ZSTD_gpuChunk_begin() via ZSTD_gpuMatchFinder_setPrime() ; both MF resets
  and the CCtx reinit path clear it.
- gpuChunk_stageLookahead() (zstd_cuda_matchfinder.cu) : when the 3*B
  window reaches the chunk end, it extends into the primed input - blocks
  b >= chunkEndBlock are staged from primeSrc at (b - chunkEndBlock)*BS,
  gated on ready==1 and within *primeLoaded bytes (a partial tail block is
  the stream's last one). Batches spanning the boundary mix both sources ;
  the GPU sees one continuous byte stream, so the output is unchanged.
  ZSTD_gpuChunk_begin() anchors chunkStartBlock at
  min(stagedUpTo, previous chunkEndBlock) : identical without priming
  (stagedUpTo == chunkEnd then), correct when primed blocks were staged
  early.
- CLI : the G35 prefetcher's reader thread publishes loaded/ready with
  release stores ; _next() reports which buffer is being filled (*nextIdx)
  and resets its ready flag before the re-kick ; the feed loop primes with
  that buffer, or clears the prime at EOF / when the prefetcher is off (the
  context is reused across files). ZSTD_GPU_PRIME=0 disables just the
  priming (exact G35 behaviour).

Correctness (--gpu -3) : bit-exact ON vs ZSTD_GPU_PRIME=0 vs
ZSTD_GPU_FEED_PREFETCH=0 on 256 MB rep + roundtrip ; 16 MB rep, 16 MB rnd,
20 MB (partial final chunk : prime across the boundary, then the EOF probe
clear), 8 MB single chunk (no prefetcher -> prime-clear path), stdin pipe :
all ON==OFF + RT. G5 36/36 with the new binary.

Measured (RTX 3060, CUDA_VISIBLE_DEVICES=1, --gpu -3, min-of-5, one session) :
- 256 MB rep : prime ON 505 ms, prime OFF 545 ms (-40 ms, -7.3%), feed
  prefetch OFF 598 ms. The OFF arms reproduce the G35 baselines (549/608)
  within noise. The -40 ms is 31 boundaries x ~1.3 ms : G34-alt's residual
  host work, removed almost exactly. Prediction was ~510 ms ; cumulative
  608 -> 505 ms = -17.0% vs the G34 baseline.
- nsys trace (prime ON, cuda trace, union-of-kernel-intervals method as
  G34-alt/G35) : GPU span 230.2 ms (was 262.2), union-busy 208.3 ms =
  90.5% (was 82.3% ; prediction ~92%), idle 21.9 ms (was 46.4). The
  boundary drains are gone.
- 16 MB : below the noise floor (one boundary inside an init-dominated
  run), as for G35.

Next : the radix kernel floor (0.83 ms/batch, ~45% of GPU busy) is the
remaining kernel-side target ; on the host side the feed and the chunk
boundaries are now both hidden.

## G36 (2026-12-07) : fat radix CUDA blocks - DONE, positive, radix -22%

G35b left "the radix kernel floor (0.83 ms/batch, ~45% of GPU busy)" as the
next target. The nsys per-kernel breakdown of a 2 MB batch (128 batches per
256 MB) showed where the radix time went :

| kernel      | us/batch | note                                          |
|-------------|----------|-----------------------------------------------|
| Scatter x2  | 258.2    | 40 MB/pass DRAM traffic - near the BW floor   |
| ScanL1 x2   | 133.2    | blockHist read + blockStartLocal write, 24 MB |
| RadixHist   |  63.9    | re-reads the 16 MB key array                  |
| ScanL2 x2   |  29.2    | serial over 32 group totals                   |
| fillHist    |  90.3    | posHash 16 MB write + blockHist 16 MB write   |

ScanL1/fillHist/RadixHist traffic is proportional to the CUDA-block count
(8192 one-position-per-thread blocks x 512 bins x 4 B). G36 makes the radix
pipeline's position kernels "fat" : each CUDA block covers ZSTD_GPU_RADIX_E
segments of 256 positions (segment-major, every load/store stays coalesced),
so the grid - and every per-block histogram row - shrinks by E. The sort
RESULT is bit-identical : the fat block's rank counts its whole span, and
the scans prefix over the coarser partition. Scatter's stability across
segments needed the rework : rank = earlier-segment totals (s_prior,
leader-atomicAdd per segment) + this segment's lower warps (s_wcnt, re-zeroed
per segment - a stale-entry bug the unit test caught pre-commit : the leader
writes ONE entry per segment, so previous-segment counts leaked into the
next segment's rank sums) + the intra-warp prefix. 3 syncs/segment; s_wcnt
zeroing vectorized to uint4 stores. search/insert keep the 1:1 grid.

E=4 first (radix 484 -> 389 us), then E=8 (blockHist rows 2048 -> 1024,
scanL1 31 -> 28 us avg, fillHist 61 -> 59) : kept, event total 1006 ->
974 us/batch.

Measured (RTX 3060, --gpu -3, 256 MB rep, nsys per-kernel us/batch) :

| phase     | pre-G36 | G36 (E=8) |
|-----------|---------|-----------|
| fillHist  |  90.3   |  58.9     |
| RadixHist |  63.9   |  46.6     |
| ScanL1    | 133.2   |  55.8     |
| ScanL2    |  29.2   |  24.4     |
| Scatter   | 258.2   | 257.0     |
| kernels   | 899.0   | 769.4     |

Radix pipeline (hist+scans+scatter) 484.5 -> 383.8 (-21%) ; all kernels
-14.4% ; event-profiler total 1127 -> 974 us/batch. Wall min-of-5 0.43 ->
0.40-0.42 s (noise-dominated at this size; the kernel evidence is the
decider). 16 MB rep is init-dominated and unchanged.

Negative result - G36b fused next-pass hist, reverted : fusing passes >= 1's
histogram into the PREVIOUS scatter (atomicAdd keyed on the OUTPUT fat block
- the G29-correct layout - into a memset-zeroed d_blockHist) removed the
48.9 us RadixHist but added +47.6 us to the scatter (2M global RMW atomics
into a 2 MB L2-resident region that competes with the key scatter writes;
warp-aggregating same-cell lanes only helps long rows - this corpus averages
16). Event radix 0.4037 -> 0.3976, total 1.0042 : net zero. Reverted
(commit f4a3027f7 + c3aff7249 stand; the fusion never committed). The
unit test's fused-vs-standalone hist check scaffolding went with it.

Verified : tests/gpu_sort_test 10/10 (incl. 3-pass hashLog 22 and the
partial-last-block cases); G5 36/36; 256 MB rep frame md5
c51a6bff... identical pre/post; 16 MB rep 889d4ac1... ; 20 MB partial final
chunk, 8 MB stdin, random data round-trip; rnd compress deterministic.

Remaining radix targets after G36 : scatter 257 us (BW floor ~222 - little
headroom left at 8 B payload), RadixHist 46.6 (the fusion above is the only
way to remove its read, and it does not pay), scanL1 55.8 (near floor). The
next kernel-side targets are search (173.7 : d_cand 8 B/position -> packed
4 B would halve its 16 MB write and greedy's read) and insert (108.8 :
16 MB posHash re-read + 2M table RMWs).

## G37 (2026-12-07) : cand packing (d_cand 8 B -> 4 B/position) - DONE, positive, search -10%

### The change

The search wrote every position's candidate slot as a pair (offset, cap) = 8 B,
so d_cand was B * 128 KB * 8 B = up to 16 MB of writes per batch. The cap word
was WRITE-ONLY : the greedy's match length starts at the compile-time
ZSTD_GPU_MATCH_CAP and the walk never reads c[1] back (one writer in
gpuSearch, one reader in gpuGreedy, and the reader only reads c[0]). G37
stores the offset alone - one 4-byte word per slot. No bit-packing of
(offset, len) was needed because the length was never consumed : the slot is
just the offset, and a valid candidate always has offset >= 1 (qc < a), so
offset == 0 keeps working as the no-candidate sentinel. The G23.3 fused clear
is unchanged (every valid position still writes its slot unconditionally -
now a 4-byte store), the allocation halves (16 MB -> 8 MB per batch at B=16),
and the memory estimator's cand line follows.

### Numbers (nsys, 256 MB rep, us/batch)

| kernel      | G36 run1/run2 | G37 run1/run2 | delta (mean) |
|-------------|---------------|---------------|--------------|
| Search      | 172.8 / 173.4 | 155.4 / 155.6 | -17.6 (-10.2%) |
| Greedy      |  44.2 /  43.8 |  43.7 /  43.7 |  -0.3        |
| all kernels | 801.2 / 775.5 | 750.3 / 750.4 |  -25 (within G36's scatter run variance, 251-278) |

The search gain is the halved coalesced write traffic (16 MB -> 8 MB per
batch) ; both G37 runs land within 0.2 us of each other, so the -17.6 is
firm against G36's 172.8-173.4.

Greedy did NOT move, correcting the G36 notes' "-15 us predicted" : the
greedy walk never reads the whole d_cand array. Thread 0 strides slot by
slot but only LOADS slots it lands on (jumping pib += len past each emitted
match), and rep data yields ~1 match per 128 KB block - halving the slot
width removes almost nothing from its read path. The packing pays on the
WRITE side only.

Wall min-of-5 0.41 s (G36 : 0.40-0.42 - noise-dominated at this size ; the
kernel evidence is the decider, as usual).

Verified : 256 MB rep frame md5 c51a6bff... identical pre/post (and identical
under the nsys trace) ; 16 MB rep 889d4ac1... ; round-trips byte-exact
(256 MB, 16 MB, a 21.5 MB partial final chunk, 16 MB through a stdin pipe) ;
rnd -9 deterministic (2/2 identical md5) ; G5 36/36 ; tests/gpu_sort_test
10/10.

Remaining targets after G37 : insert 108.8 us (16 MB posHash re-read + 2M
table RMWs, already warp-aggregated), search 155.5 (the random perm-chain
reads and window-prefilter reads are now the bulk), scatter ~256 (BW floor
~222 - little headroom left).

## G38 (2026-12-08): insert off the critical path - side stream, per-slot posHash

**Change.** gpuInsert leaves the compute stream for a new `insStream`.
Ordering, all via events (bit-identical semantics to the old on-stream placement):
- `evInsTrig` recorded on the compute stream **after the greedy launch**, insStream
  waits on it -> the insert still runs strictly after this batch's search (the
  search must read the pre-batch table snapshot), but starts once the greedy has
  been *launched* (not completed - greedy and insert share no buffers:
  greedy = window/cand/seq, insert = posHash/table).
- `evIns[buf]` recorded on insStream after the insert; **every search waits on
  `evIns[(buf-1)%DEPTH]`** before launching (the first table reader of the next
  batch). All `evIns` slots are empty-recorded at creation so the very first
  wait is a no-op.
- `d_posHash` becomes **per-slot** (`[ZSTD_GPU_DEPTH]`, +32 MB; estimator updated):
  fillHist rewrites it every batch, so the side-stream insert of batch k must
  read a slot no later batch writes. Slot reuse is transitively ordered: the
  pre-search wait for batch j+1 lands on s13 before fillHist[j+3] in s13's FIFO.
- **Both reset paths** (`ZSTD_resetGpuMatchFinder` per MT job,
  `ZSTD_gpuMatchFinder_reset` per frame - the former is live via
  `ZSTD_resetCCtx_internal`) order the table memset after every insert enqueued
  so far: record `evTableReset` on insStream, compute stream waits, then memset.
  Mandatory - a reset can run while inserts are still in flight, and an
  unordered memset would race stale atomicMax values onto the zeroed table.
- Profiler: phase-5 (insert) events now record on insStream, which the
  evCompute-based wait does not cover; `gpuProfAccum` Query->Sync->clear for
  that phase so an incomplete event can't latch `NotReady` into the launch
  error check (the G28 failure mode).

**Why after greedy, not after search.** First attempt launched the insert right
after the search on a plain stream: greedy (43.7 us) bloated to 92-101 us -
the insert's 8192 blocks occupy the SMs and greedy's 16 blocks wait behind them.
Stream priority did not help (92.1 us: priority orders block *scheduling*, it
does not preempt running blocks; the cost is occupancy, not bandwidth). Launching
the insert after the greedy instead lets the greedy run alone (41.3 us) while
the insert hides under the next batch's fillHist+radix (~490 us of slack vs
102 us of insert).

**Numbers** (nsys, 256 MB rep, us/batch): search 153.8, scatter 246 (2x123),
insert 102 (**off the critical path**), greedy 41.3, fillHist 59, hist 46.8,
scanL1 56.4 (2x28.2), scanL2 22.6 (2x11.3). Compute-stream critical path
625.9 vs G37's 751.2 (**-125.3 us/batch, -16.7%**); all-kernel sum 727.9 vs
751.2. GPU span 127.8 ms vs G37's 126.2/126.9 - neutral, as expected: at this
size the pipeline is host-paced (wall 0.43-0.47 s, GPU busy ~28% of span), so
s13 savings only show when the GPU is the bottleneck. Wall band unchanged.

**Verified**: 256 MB `c51a6bff...` and 16 MB `889d4ac1...` identical; round-trips
both; determinism 3x + device 1; G5 36/36; sort unit test; `-T4` MT round-trip;
profiler smoke (ZSTD_GPU_PROFILE=1 -> 1.05 ms/block total, no CPU fallback);
**reset-race loop 45/45** - harness feeds 2-3 MB (reset lands 0-8 blocks past
the 2 MB batch submit, insert in flight), `ZSTD_CCtx_reset(session_only)`, then
a fresh frame must be bit-identical to the GPU reference and decode.

**Harness lessons** (cost real time): (1) the POC allows **one GPU match finder
per process** (`g_gpuRefCount`) - a reference context kept alive through the
loop silently starves every iteration ctx to the CPU match finder; free it first.
(2) `grep -c ... && cmake --build` skips the build when the count is 0 (grep
exits 1) - a "rebuilt" profile ran stale code. (3) One `edit_file` call wrote
its own elision placeholder into a source line instead of the new text; the
build then *skipped* (see 2) and a profile measured the stale binary - always
grep for the new text after editing, and rebuild with `;` separators.

## G39 (2026-12-08): CUDA_DEVICE_MAX_CONNECTIONS=1 by default - context init 200 -> 95 ms, 256 MB wall 0.40 -> 0.29 s

**Finding: the wall was never the kernels.** HOSTPROF (total 0.0454 ms/block =
93 ms in-MF over 2048 blocks) could not explain wall 0.43-0.49 s against a
128.7 ms kernel span. Two probes isolated the gap: (1) a 1 MB random file takes
0.30-0.33 s with --gpu vs 0.01 s on the CPU - ~0.3 s is a FIXED per-process
cost; (2) a standalone alloc bench (context + the MF's exact 29 device /
9 pinned allocation sizes) showed the breakdown: **context creation ~200 ms**
(the first cudaFree(0)/cudaMalloc absorbs it), 29 cudaMalloc 1.4-6.9 ms,
9 cudaHostAlloc ~15 ms, frees ~5 ms. The 256 MB wall = ~0.22 s init + ~0.13 s
kernel span + ~0.09 s host tail. cudaMalloc/cudaHostAlloc are NOT the problem;
bringing up the context is.

**Lever.** The CUDA runtime reads CUDA_DEVICE_MAX_CONNECTIONS while
initialising its per-process driver state - and **the first CUDA call in the
process locks it in**: a probe with setenv before any CUDA call gives context
init 96 ms; setenv after a bare cudaGetDeviceCount gives 186 ms (no effect).
Default context creation brings up one hardware channel per connection (~32 on
this driver) = ~200 ms; with 1 connection it costs ~95 ms on both GPUs.

**Change.** One line at the top of `ZSTD_cudaAvailable()` - the single CUDA
entry chokepoint (every cuda* caller in lib/ and programs/ reaches CUDA
through it, or through the MF APIs that call it first):
`setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1", 0)`. overwrite=0: an explicit user
setting always wins (verified: MC=8 -> 0.466 s, md5 identical). An embedding
app that already made CUDA calls before zstd simply does not get the saving
(harmless no-op).

**Cost check (nsys, 256 MB rep, MC=1 vs default).** All 8 kernels within
noise: search 154.8 -> 153.8, greedy 44.0 -> 44.1, insert 111.2 -> 111.0,
scatter 127.2 -> 126.5 us; busy 96.5 -> 95.4 ms. Span 128.7 -> 137.5 ms (+7%:
wider inter-kernel gaps on the single hardware queue) - immaterial next to the
~105 ms init saving, and chunk-boundary gaps >0.5 ms actually DROPPED (15,
23.1 ms -> 6, 6.0 ms). G38's SM-occupancy fear does not resurface: greedy is
unchanged at 44 us.

**Numbers** (min-of-3, --gpu -3, 256 MB rep): dev0 (3070) 0.402 -> 0.290 s,
dev1 (3060) 0.470 -> 0.370 s. 1 MB rnd 0.30-0.33 -> 0.194 s. 16 MB rep
0.163 s. MC=1 env from the shell matches the in-process default exactly.

**Verified**: 256 MB `c51a6bff...` + 16 MB `889d4ac1...` identical (default,
MC=8 override, device 1); round-trip 256 MB; determinism 2x + cross-device;
`-T4` MT round-trip; G5 36/36 (8 s); sort unit test rebuilt from
tests/gpu_sort_test.cu, exit 0 incl. n=1e6 B=5; profiler smoke (1.57 ms/batch
total, no CPU fallback). NOTE: a stale `unsloth-tmp/gpu_sort_test` binary
(pre-G36 source) FAILS its n=1e6 case - always rebuild with the nvcc command
in the test's header comment before trusting it.

**Remaining wall structure** (256 MB, MC=1, ~0.29 s): ~0.10 s context-init
floor (driver-side; only a persistent-GPU-server design would remove it),
~0.14 s kernel span, ~0.05 s host tail. Next candidates: the span itself
(scatter 2x127 us near its BW floor, search 154 us) or the 6 ms of residual
chunk-boundary gaps.

## G40 (2026-12-08) : gpuSearch table-load hoist (MLP) - NULL, reverted

Hypothesis : the `d_table[h]` load is independent of the dependent perm
chain (permA -> permB -> permC -> sorted[j-1]); hoisting it above the chain
should put two random-load streams in flight per thread and hide chain
latency. Result : bit-identical (256 MB rep `c51a6bff...`), search 0.1558 ->
0.1554 ms/batch (noise), wall min-of-3 0.29-0.34 s vs 0.30-0.33 s baseline -
no change. nvcc already schedules the independent load; with ~2M threads per
batch the chain latency is hidden by thread-level parallelism, not by
per-thread instruction order. Reverted; tree clean, binary rebuilt.

Lesson : the search kernel is not load-issue-order-limited. Remaining
search costs are the chain's dependent DRAM round-trips themselves (the
perm arrays and d_sorted are 8-16 MB/batch, far past L2) - attacking those
needs fewer/wider random reads (e.g. fusing the perm composition into the
last scatter pass, trading scatter bandwidth for search reads), not
reordering.

## G41 (2026-12-08) : gpuSearch drops the d_posHash read - search 156 -> 125 us/batch on rep (-20%), bit-identical

G40's prescription was "fewer random reads" via fusing the perm composition
into the last scatter. Traffic analysis rejects that specific move first :
the composed map t -> j is a random permutation, so a flattened single-array
lookup either reads it randomly (what the chain does today) or writes it
scattered - `comp[a - batchStart] = dst` in the last scatter is the G28/G30
d_slot pattern, measured at ~0.6 ms/batch of partial-sector RMW
amplification, far costlier than the 8 MB/batch random-read stream it would
remove from search. Any flattening hits the same duality : one side of the
two orders (input vs sorted) is always the scattered one, and the measured
history says scattered writes lose to scattered reads here. Not attempted.

The audit instead found search's LARGEST stream is coalesced, not random :
`d_posHash[t]` (16 MB/batch, one 8-byte read per position, yielding only
(a, h)) - and both halves are re-derivable for free. (i, a, pib) come from
a walk over the block metadata cached in shared memory (fillHist's G23.1
pattern; warp-consecutive t makes the walk near warp-uniform broadcast),
and h is the CPU fingerprint of the position's own 8 window bytes - the
word the prefilter loads anyway. `gpuHash` splits into `gpuHashU64(word)`
plus a pointer wrapper (bit-identical : for mls == 4 the low 4 bytes of the
little-endian word ARE `gpuRead32(p)`). The search signature loses
`d_posHash` and `batchStart`, gains `d_blockMeta`, `hashLog`, `mls`; the
prefilter now compares against the already-loaded word; the d_cand slot
uses the locate's own (i, pib) - the same values the old
`(a - batchStart) >> 17 / & mask` derivation produced.

**Result** (RTX 3070 dev0, event profiler, 256 MB rep = 128 batches of
2 MB; two independent builds per side) :

- search 156.0 -> 124.9/125.4 us/batch (**-20%**) ; batch total
  1.822 -> 1.754 ms. All other kernels unchanged (fillHist 63.8, radix
  381.2, insert 111, greedy 46 us).
- The G37 slope (d_cand 8 B -> 4 B : -8 MB -> -17.4 us, ~2.2 us/MB)
  predicted -16 MB -> ~-35 us ; measured -31 us. Search time tracks its
  traffic - the kernel is bandwidth-bound, which also confirms G40's null
  was about issue order, not about traffic being irrelevant.
- rnd 16 MB : search 462.8 -> 447.6 us/batch (-3.3%, reproduced
  447.3/447.6). Smaller because rnd search is dominated by the random
  qc/window-prefilter reads and the random perm chain, not the posHash
  stream.
- Wall min-of-3 (256 MB rep, dev0) : 0.31 -> 0.29 s - inside the
  0.29-0.34 noise band; ~4 ms of kernel saving is below the wall's noise
  floor, the per-kernel numbers are the decider (G39 precedent).

Verified : bit-identical frames - 16 MB rep `889d4ac1...`, 256 MB rep
`c51a6bff...` (baseline vs G41 binaries, byte-compared), 16 MB rnd
identical too; cross-device dev1 (3060) 16 MB rep identical; G5 suite
36/36; sort unit test exit 0 (incl. n=1e6 B=5, rebuilt per the stale-binary
note); roundtrips byte-exact (256 MB rep, 16 MB rnd, 1 MB rnd, 20 MB
partial-final-chunk); -9 rnd 16 MB deterministic 2/2; compute-sanitizer
memcheck 0 errors on the new locate/hash path.

Lesson : when a kernel is bandwidth-bound, the first lever is deleting a
stream, not reordering the ones that remain. The "random reads are the
enemy" framing missed that search's coalesced neighbours (posHash,
window[a], permA, cand) are most of its bytes. What is left in search is
the random perm chain + prefilter (~24 MB/batch random reads over the perm
arrays and d_sorted plus the qc gathers), and the only structure that
removes it is the scattered-write flattening analyzed above - which
G28/G30's measurements say loses. Search is close to its floor now;
further kernel-side work belongs elsewhere (the residual chunk-boundary
gaps, scatter's 2x127 us, or the context-init floor).

## G42 (2026-12-08) : feed prefetch ring - chunk-boundary oscillation root-caused and killed, 256 MB rep GPU span 149 -> 131-133 ms, busy 80 -> 91%

Starting point : G39 measured 6 boundary gaps / 6.0 ms on a quiet machine.
The same 256 MB rep traced on a noisy one (2 other GPU tenants, 6.2 +
6.7 GB resident) showed GPU busy 79.9% (119.2 of 149.3 ms) with 15 BIG
gaps (~1.4-1.6 ms each, 16 MB period) plus 13 SMALL ones (~0.2-0.35 ms).
Env-var A/B on the old binary : PRIME=0 -> 31 big gaps (the prime absorbs
about half the boundaries, worth ~8 ms); PREFETCH=0 -> fully exposed
fread; SYNC=1 -> 32 uniform ~0.9 ms gaps and 0 big : the big voids are
specific to the pipelined mode, not to boundaries as such.

Build false alarm, recorded because it will recur : a probe rebuild ran
with nvcc off PATH, and libzstd.mk's CUDA block then silently compiles
the programs WITHOUT -DZSTD_CUDA - prefetch and prime compiled out, and
the output changed 22.1 -> 24.0 KiB, which looks exactly like a
nondeterminism regression. It was not one : the correct build is
`PATH=/usr/local/cuda/bin:$PATH make ZSTD_CUDA=1 ZSTD_CUDA_ARCHS=native`,
and the baseline md5 (c51a6bff...) came back exactly. Verify build flags
before believing a determinism break.

Decomposition (three env-gated probes, zero cost off, reverted after
measuring) : CLI per-iteration timing (feed / cs2 / out / tail) put ALL
of the boundary cost inside ZSTD_compressStream2 (feed ~2 us, out ~0).
The wrapper probe (buildSeqStore_gpu setup | gpu | post) showed host
setup <= 4 us and post <= 14 us - the 15 slow calls are the GPU-wait
segment itself. The frameChunk probe showed chunk totals alternating
strictly 2.0 / 5.1 ms on a 16 MB period, the stall landing on block 1 of
alternating chunks.

Mechanism : a self-sustaining two-chunk oscillation. The G35 two-buffer
protocol authorizes chunk k+1's fread only when chunk k is handed over
(_next(k)), so chunk k+1's fill must fit inside chunk k's own duration.
fread is 3.1 ms per 8 MB on this machine (2.0 ms in the G34-alt era); a
fast chunk takes 2.0 ms. The prime then arrives after the look-ahead has
already crossed the chunk end, chunk k+1 stages batch 0 cold, and its
block 1 stalls ~2 ms (1.4 ms of it a pure host void - no CUDA API, no
long OS runtime call - with the GPU starved behind it). The stalled
chunk is now slow (5.1 ms), which gives the reader slack, so the NEXT
prime is ready and the chunk after that is fast again : oscillation,
period 2 chunks = 16 MB. This explains every signature at once : the
16 MB-period big gaps, the reader's alternating 6.1 / 3.1 ms kick
intervals, PRIME=0 making every boundary big, SYNC=1 making them
uniform.

Fix : the feed becomes a ring of ZSTD_GPU_PF_DEPTH buffers (default 3;
2 restores the G35 timing for an in-binary A/B). _next(k) authorizes the
reader up to chunk k+depth-1, so the reader runs depth-1 chunks ahead and
the prime for chunk k+1 is filled a full chunk before the look-ahead
needs it. Three protocol invariants make the ring safe :

- the handoff waits on a monotone doneSeq >= k, so a stale ready[] can
  never be handed over as a chunk (the old single doneIdx slot could not
  express "two chunks ahead" at all);
- the reader clears ready[i] on pick-up (before the fread) and _next()
  marks the prime not-ready at handover when the reader has not picked
  that buffer up yet, so a stale fill can never be exposed as prime to
  the library's lock-free look-ahead;
- overwrite safety : at _next(k) the reader may reach chunk k+depth-1,
  whose buffer last held chunk k-1 - fully consumed by the caller, and
  its last look-ahead read ended two chunks ago.

**Result** (nsys, 256 MB rep -3, alternating depth-2-control vs depth-3
runs, 2 each, noisy machine - the control reproduces the pre-ring
baseline, so the A/B is internally consistent) :

| arm | GPU span | busy | gaps >1 ms |
|---|---|---|---|
| depth-2 control r1 | 160.1 ms | 77.2% | 15 / 26.9 ms |
| depth-2 control r2 | 148.8 ms | 80.0% | 14 / 21.0 ms |
| ring r1 | 132.8 ms | 89.5% | 1 / 2.0 ms |
| ring r2 | 131.0 ms | 90.9% | 1 / 1.9 ms |

- The one remaining big gap is the chunk-0 warmup fread - nothing is
  prefetched behind it yet; structural, same shape as the old first
  chunk.
- frameChunk totals : 2.0/5.1 ms alternating (mean 3.54) -> uniform
  3.03-3.15 ms per chunk.
- GPU busy is ~119 ms in both arms - identical kernels. The fix removes
  idle, not work, which is exactly what a boundary fix should do.
- Against the G39 quiet-machine measurement (6 gaps / 6.0 ms), the ring
  on a machine with two other GPU tenants leaves 1 big gap.

Verified : 256 MB rep frame md5 c51a6bff... unchanged (22603 B, ring is
output-neutral by construction - the prime only affects when staging can
start, never what is staged), G5 suite 36/36, untraced wall 0.348 s.

Lessons : (1) a pipeline that authorizes prefetch only at consumption
time has zero slack - the refill latency must fit inside ONE unit of
work, and when it does not, the system does not degrade gracefully, it
finds a bistable fast/slow oscillation and parks there; one buffer of
slack (reader 2 chunks ahead) turns a fragile schedule into a robust
one. (2) The 1.4 ms host void inside the old big gaps was never
re-profiled - killing the oscillation made it moot; if boundary work
reappears at another period, the three-level probe recipe (CLI ->
wrapper -> frameChunk) above finds it. (3) What is left at stream start
is structural : the context-init floor (~0.10 s, G39) and the chunk-0
feed.

## G43 (2026-12-08) : persistent-GPU-server - removing the context-init floor (design + Phase 1)

**Target.** The context-init floor (~0.10 s, G39). CUDA context creation is
per-process and driver-side; it dominates small files (1 MB rnd wall
0.194 s, about half of it init). G39 already minimized it in-process
(CUDA_DEVICE_MAX_CONNECTIONS=1, 200 -> 95 ms). The only remaining lever is
to stop paying it per process : a persistent server that brings the context
up once and keeps it warm, so clients connect instead of each initializing.

**Why a server, and why it is not a kernel change.** A CUDA context is
per-process and cannot be shared across processes - CUDA IPC shares device
*memory*, not the context. A client cannot "attach" to a warm context. The
only way a client avoids paying init is to never touch CUDA at all : the
server owns the context and the match finder, does the GPU work, and returns
sequences over IPC. The client stays CUDA-free.

**Architecture (target state).**
- `zstd-gpu-server` daemon : initializes the CUDA context and the MF's
  device/pinned buffers once at startup, stays resident, and serves
  match-finding requests.
- zstd client (lib/CLI) : on first GPU use, connects to the daemon over a
  well-known Unix socket. Connected -> match-finding is routed through the
  daemon and the client never initializes CUDA. Not connected -> fall back
  to today's in-process GPU path (then CPU). Output is bit-identical either
  way : the daemon runs the same deterministic MF code.
- IPC : control channel = Unix domain socket; bulk data = POSIX shared
  memory (client writes input, daemon reads; daemon writes sequences, client
  reads) so the hot path is zero-copy. The Phase 1 PoC uses the socket only.

**Lifecycle.** The daemon is started once (manually, or auto-spawned on first
client use) and kept warm; it exits on an idle timeout or an explicit
shutdown. The saving amortizes across client invocations while the daemon is
alive - a one-shot `zstd file` with no daemon still pays init.

**Phases.**
- Phase 1 (this change) : design + IPC scaffolding + a daemon that holds a
  warm context and serves requests + the client connect/fallback plumbing +
  a measured proof that a CUDA-free client gets GPU service, vs. ~95 ms cold
  init. The default (no-daemon) path is untouched and bit-identical.
- Phase 2a (this change) : host the real GPU match finder in the daemon. The
  MF is too stateful to proxy per-call (window ring, depth-3 batch pipeline,
  chunk pipeline, prime), so the daemon runs the MF and its orchestration
  server-side : the client streams input over IPC and receives sequences.
  Proven bit-identical to the in-process MF with a standalone tool; the
  library is not routed through it yet.
- Phase 2b : route the library's MF calls through the daemon (make
  zstd_compress.c / the wrapper use a remote match finder when a daemon is
  present), so the real encoder benefits, not just a test tool.
- Phase 3 : optimization - shared-memory zero-copy, preserve the pipeline
  overlap across the IPC boundary, multi-client.
- Phase 4 (done 2026-12-10 - result section at the end of this file) :
  verification - bit-identical frames, G5 suite, roundtrips;
  measure the floor removal on small files; refresh the numbers.

**Risks / non-goals.** This sits against the POC's "upstream-friendly API"
non-goal (a daemon + IPC is not upstream-friendly); it is a POC extension to
kill the init floor, not something to upstream as-is. Bit-identity must hold
at every phase. The daemon must not change what is computed, only where it
runs.

**Phase 1 result.** The PoC builds and runs (gpu_server/). A CUDA-free client
gets GPU service from the warm daemon in **0.80 ms** (socket round-trip that
includes the daemon executing a trivial kernel), while a cold in-process CUDA
context init in the same process costs **228 ms** - the persistent server
removes **~227 ms** of per-process floor. The daemon's startup warm-kernel
self-test returns the expected device value (42), proving the warm context can
execute real GPU work. (228 ms is the raw init; the library with G39 applied
pays ~95 ms, so in production the server removes that residual ~95 ms - the
PoC shows the full raw saving.) The default (no-daemon) path is untouched.

**Phase 2a result.** The daemon now hosts the *real* GPU match finder : it
compiles `lib/compress/zstd_cuda_matchfinder.cu` directly (the MF is
self-contained - its only external references are the three host-profiling
helpers, stubbed in `gpu_mf_stubs.c`) and links nothing else from the
library. The Phase-1 line-based protocol is replaced by a binary framed
protocol (`gpu_server_proto.h`) with a match-finder session : `MF_CREATE`
(params), `MF_CHUNK_BEGIN` / `MF_NEXT_BLOCK` (the chunk pipeline),
`MF_BLOCK` (the synchronous single-block path), `MF_RESET`, `MF_FREE`, plus
`PING` / `SHUTDOWN`. Two tools prove the transport : `gpu_mf_local` drives
the in-process MF over an input and dumps the sequences, `gpu_mf_probe` is a
**CUDA-free** client (verified : it links only libc, no cuda symbols) that
drives the daemon's MF over IPC and compares. On an 8 MB input (64 blocks),
the daemon-served sequences are **bit-identical** to the in-process reference
in both chunk mode and synchronous mode, with **0 CUDA calls** in the client.
The client pays no context-init floor : the daemon session for the 8 MB run
is ~15-22 ms and a PING round-trip ~0.5 ms, against the ~220-265 ms a cold
in-process CUDA context costs in the same input. The daemon survives
multiple sequential sessions (a SIGPIPE on write-after-client-disconnect used
to kill it; it now ignores SIGPIPE), and `SHUTDOWN` tears it down cleanly
(replies BYE, removes the socket, exits). Routing the *library* through the
daemon is Phase 2b; the default (no-daemon) path is untouched.

**Phase 2b result.** The library is now a daemon client : when
`ZSTD_GPU_SERVER` is set (non-empty, not `0`), `zstd --gpu` compresses
through the persistent GPU server and the client process **never
initializes CUDA**. The pieces :

- `lib/compress/zstd_gpu_mf_remote.c/.h` - the transport (pure C + POSIX
  sockets, links no CUDA) : connect, `MF_CREATE` / `MF_CHUNK_BEGIN` /
  `MF_NEXT_BLOCK` / `MF_BLOCK` / `MF_RESET` / `MF_FREE`, response framing,
  and error mapping. The match finder grows one field, `remoteFd`
  (-1 local, >= 0 a daemon session) ; `ZSTD_createGpuMatchFinder` dispatches
  to the remote create when the env gate is on, and the `.cu`'s
  free/reset/chunk/process/block paths dispatch on `remoteFd >= 0`. The
  protocol header moved next to the library
  (`lib/compress/zstd_gpu_server_proto.h`) ; `gpu_server/gpu_server_proto.h`
  is now a forwarder so the daemon and tools keep their include.
- **Floor-avoiding gate order** : every gate tests the remote path *before*
  `ZSTD_cudaAvailable()` - its first call pays the per-process context-init
  floor (G39) even on a GPU machine, so a `cudaAvailable() || wanted()`
  order would have kept the ~95-180 ms floor and made the feature moot.
  A remote session now short-circuits every CUDA probe
  (zstd_compress.c x2, fileio.c, the wrapper's `ZSTD_shouldUseGpu`).
- **Daemon parity fix** : `MF_RESET` calls `ZSTD_resetGpuMatchFinder` - the
  library's own per-frame reset - not `ZSTD_gpuMatchFinder_reset` : the
  daemon's state must evolve identically to the in-process path's, quirks
  included (multi-frame streams reuse the match finder).
- **Error contract** : new `ZSTD_error_GPU_serverUnreachable` (125) for
  transport failures (unreachable daemon, session died mid-flight,
  malformed reply) ; the daemon's `ZSRV_EBUSY` (another session owns the
  match finder) maps to `GPU_cudaNotAvailable`. Both land in the existing
  one-time warning + CPU fallback, so a frame is always valid and the
  G8 contract is unchanged. Sends use `MSG_NOSIGNAL` (a daemon death
  mid-session degrades to the fallback instead of killing the client).
- **Build** : the transport compiles into `zstd_gpu_shared` (CMake) and
  into `libzstd.a` (Makefile, `ZSTD_GPU_MATCH` only) - the shared target
  stays self-contained (same pattern as `error_private.c` : the main
  library hides its internal symbols, so the `.cu`'s remote references
  resolve inside the target), and the main library resolves the transport
  at runtime through its `zstd_gpu_shared` dependency (the proven
  `ZSTD_createGpuMatchFinder` pattern). Daemon/tool builds link no-op
  stubs (`gpu_mf_stubs.c`), unreachable by construction : the stub's
  `wanted()` returns 0 and every daemon-side match finder has
  `remoteFd == -1`.

**Verification.** Bit-identity matrix against the local GPU path :
{1 MB rep, 8 MB rep, 2 MB random, 2 MB periodic} x {levels 1, 3, 5} x
{async chunk, sync} = **24/24 bit-identical**, every remote frame passes
`-t` and roundtrips. Multi-frame archive (CCtx/MF reuse -> the reset
path) : identical. Dictionary : file mode and stdin streaming, with and
without `-D` : identical (the G35b prime/prefetch path is
sequence-neutral - the daemon never sees prime input, and priming does
not change the sequences). **`CUDA_VISIBLE_DEVICES=` with the remote env
set : frames identical and no warning** - the client provably never
touches CUDA, which is the point of the phase. Daemon down +
`ZSTD_GPU_SERVER=1` : one-time warning, CPU fallback, valid frame, no
hang. G5 suite : **36/36 local and 36/36 remote** (suite wall 9 s -> 4 s);
the fallback-contract case now runs under `env -u ZSTD_GPU_SERVER` so it
tests the no-service contract even while a daemon is live. The Phase 2a
tools re-verified after the daemon rebuild : 8 MB chunk + sync dumps
still bit-identical with 0 CUDA calls in the client. Timing (min-of-3,
L3 async, rep) : 64 KB 198 -> **33 ms**, 1 MB 183 -> **33 ms** - the
per-process context floor (~95 ms after G39, ~150-180 ms raw) is gone;
what remains is IPC round-trips. Daemon log after the full run : zero
errors, one create/release pair per session.

**Usage.** Build and start the daemon (`sh gpu_server/build.sh`, then
`ZSTD_GPU_SERVER_SOCK=/path/to/sock zstd_gpu_server &`), then compress
with `ZSTD_GPU_SERVER=1 zstd --gpu ...` as usual; `ZSTD_GPU_SERVER_SOCK`
selects a non-default socket. Nothing else changes - no daemon, no env,
no behaviour change.

**Scope / Phase 3 notes.** One session per match finder (the daemon's
one-session cap -> `EBUSY` -> CPU fallback) ; the daemon is
single-threaded (multi-client concurrency is Phase 3). Remote mode needs
no local GPU - the daemon does the work, verified with no visible device.
A daemon death mid-session surfaces as an error -> the one-time CPU
fallback (frame stays valid). The transport's request/response buffers
are static and process-lifetime (single-threaded GPU path, see the file
header). Prime fields are not transferred (sequence-neutral, above).

Phase 3 : persistent-server optimisation (in progress)

Phase 2b moved the GPU's fixed cost out of the client's process, but the
daemon still paid a per-session cost on every invocation. The first step
was measurement : ZSRV_TIME=1 (commit adaf35912) logs per-message marks
(MF_CREATE / MF_CHUNK_BEGIN / MF_FREE, ms since daemon start) and
aggregates NEXT_BLOCK, printed at session close. On the RTX 3070 box
(level 3, min of repeats) the picture was clear :

  input            MF_CREATE   CHUNK_BEGIN   NEXT_BLOCK        MF_FREE    session
  64 KB (sync)       23.2 ms        -        (MF_BLOCK x1)     11.4 ms    34.6 ms
  1 MB (8 blocks)    25.1 ms      2.1 ms     0.8 ms (x8)       15.2 ms    42.4 ms
  8 MB (64 blocks)   22.6 ms     20.8 ms     6.7 ms (x64)      20.9 ms    64.4 ms

The match finder's lifecycle - the cudaMalloc storm at create, the
cudaFree storm at free - is 34-44 ms of every session, more than the
actual GPU work at every size tested. The design doc's phase-3 priorities
(shared-memory zero-copy, pipeline overlap) target the transfer and
staging costs ; the measurement says the bigger lever is the per-session
MF lifecycle, so phase 3a went there first.

Phase 3a : keep-alive - the match finder outlives its session (done)

- The daemon retains g_mf across sessions (commit 30fc82122). An
  MF_CREATE whose parameters match the retained match finder's
  (memcmp of the six u32s of ZSTD_GpuCompressionParameters) reuses it
  after ZSTD_gpuMatchFinder_reset ; different parameters mean different
  pipeline geometry (window buffers, table size, batch geometry), so the
  daemon frees and recreates, logged as "parameters changed".
- Reuse correctness rests on a state-equivalence contract : a freshly
  created match finder is calloc-zero plus a table memset, and
  ZSTD_gpuMatchFinder_reset (the heavy one - unlike the light per-frame
  ZSTD_resetGpuMatchFinder, which keeps the global block index
  continuous across the frames of one CCtx) now restores exactly that
  state, batchInfo[] (buf/count/seqsCopied/synced) included. The heavy
  reset previously left those untouched (hole fixed in commit
  113de2c31) : its only caller, gpu_mf_local, resets a fresh MF where
  calloc already zeroed them, so the hole was never exercised - but a
  match finder reused after a session could carry a synced=1 slot into
  the next one, where ZSTD_gpuBatch_waitBlock skips the D2H sync for it
  and hands back stale sequences. Submit rewrites those fields before
  waitBlock reads them today ; the fresh-state contract should not
  depend on that ordering.
- Ownership : g_mfOwned / g_mfOwner track which active session drives
  the match finder. MF_FREE and any session end release ownership ;
  every MF operation now requires ownership (only the owning session
  may drive the MF). ZSRV_KEEPALIVE=0 restores the phase-2b behaviour
  (free at MF_FREE / disconnect) as an A/B control.
- Orphan bug fixed (latent since phase 2b) : a client that died without
  MF_FREE (crash, kill, protocol error) left g_mf set forever, so every
  later MF_CREATE got EBUSY and the daemon degraded to a permanent CPU
  fallback. Ownership is now released at any session end ; the daemon
  logs "session ended without MF_FREE : match finder retained for
  reuse".

Phase 3a measurements (same box, after) :

- MF_CREATE (reuse) : 23 ms -> 0.04 ms. MF_FREE : 11-21 ms -> ~0 ms
  (ownership release only). The 1 MB server session drops 42.4 ms ->
  2.4 ms (16x) ; NEXT_BLOCK (the real GPU work) was never the cost.
- 8 MB remote wall : 0.02 s vs the local GPU path's 0.19-0.20 s (~10x).
  64 KB remote wall : ~22 ms, of which the daemon now spends ~2.5 ms -
  the rest is client process startup and host-side entropy coding.
- The first run after a parameter change pays the recreate (~23 ms +
  the 8 MB upload) ; repeat runs at the same level are at the floor.
  Alternating compression levels in one daemon therefore alternates
  recreate/reuse - each level keeps its own geometry when it returns.

Phase 3a verification (all bit-identity or contract checks) :

- 24-cell matrix (4 contents x 3 levels x async/sync, local vs remote) :
  24/24 identical, round-trip verified.
- G5 suite with the daemon env : 36/36 passed (4 s).
- Multi-frame archive, dictionary (-D), no-visible-device : all OK.
- 256 MB rep input : remote == local == the documented reference md5
  c51a6bff590dd33be9c87f2a80e1567e.
- Repeat runs (same file, 3x remote) : md5-identical, daemon logs
  "match finder reused (keep-alive)".
- Orphan : a raw-socket client that MF_CREATEs then disconnects without
  MF_FREE no longer bricks the daemon - the next run succeeds with an
  identical frame (before the fix it would EBUSY forever).
- EBUSY : a second session while one is held gets the refusal, falls
  back to CPU, and produces a valid frame ; the session after the hold
  releases reuses the retained MF normally.
- Phase 2a tools (gpu_mf_local vs gpu_mf_probe, chunk and sync modes) :
  PASS - and they exercise the mismatch path from both directions, the
  probe's ZSRV_DEF parameters recreating over the library's retained
  MF and back ("parameters changed" logged 69 times across the test
  session, every frame still identical).

Phase 3b : shared-memory chunk payloads (memfd over SCM_RIGHTS) (done)
--------------------------------------------------------------------

The phase-3a measurement left the 8 MB CHUNK_BEGIN (20.8 ms) as the
dominant server cost - almost all of it socket transfer plus the
daemon-side copy into g_chunkBuf. Phase 3b moves the chunk bytes off
the socket entirely :

- Client : for payloads >= ZSRV_SHM_MIN (default 256 KB), the transport
  writes the chunk into a fresh memfd (MFD_CLOEXEC) and passes the fd
  over SCM_RIGHTS in the same sendmsg that carries the 24-byte header
  and the 8-byte u64 srcSize. An 8 MB chunk crosses the socket as 32
  bytes. The client closes its fd right after the sendmsg ; the daemon
  holds its own SCM_RIGHTS reference.
- Daemon : the session loop reads every message header with recvmsg
  (control buffer), capturing an optional fd ; the 8-byte payload is
  then a plain read. A stray fd on a non-SHM tag is closed (no fd
  leaks). The new ZSRV_TAG_MF_CHUNK_BEGIN_SHM (16) / ZSRV_TAG_MF_BLOCK_SHM
  (17) handlers fstat the memfd (must be >= srcSize), mmap it
  PROT_READ/MAP_PRIVATE, and hand that pointer straight to
  ZSTD_gpuChunk_begin / ZSTD_compressBlock_gpu - no daemon-side copy.
- Protocol : no version bump. The daemon advertises ZSRV_CAP_SHM in the
  MF_CREATE OK reply (u64 payload, length 8) ; an older daemon's empty
  OK reads as caps 0 and a new client degrades to the inline path, and
  an older client ignores the extra OK bytes (it reads exactly
  h.length). ZSRV_SHM=0 (both sides) and ZSRV_SHM_MIN are the A/B knobs.
- Lifetime : ZSTD_gpuBatch_addBlock copies src into the pinned
  h_staging during per-block staging, so the match finder reads the
  chunk across the NEXT_BLOCK calls, not just at CHUNK_BEGIN. The daemon
  therefore keeps the mapping (and the fd) until the next CHUNK_BEGIN
  (either kind), MF_FREE, session end, or shutdown - exactly the
  g_chunkBuf lifetime contract. The sync MF_BLOCK path is fully
  synchronous, so it munmaps + closes right after the call. Draining is
  safe : the last block's D2H-event synchronize orders every H2D of the
  chunk, and the device copies read h_staging, never the mapping.
- Empirical SCM_RIGHTS notes (a small fork test on this box) : the fd is
  delivered with the first recvmsg that consumes bytes from the sendmsg
  that attached it, and a following plain read() is unaffected ; sending
  the fd in a separate zero-payload sendmsg does NOT deliver it. Hence
  header+payload+fd in one sendmsg, header read by recvmsg.
- The client still copies once (src -> memfd page cache). True
  zero-copy would need the producer (G42 feed ring) to allocate
  memfd-backed buffers and pass those - a follow-up, not this phase.

Phase 3b measurements (same box, ZSRV_TIME daemon marks, 8 MB rep) :

- CHUNK_BEGIN : inline 9.4 / 8.6 ms -> SHM 4.8 / 5.0 ms (~45% off).
- 20 MB rep : inline 17.5-28.8 ms -> SHM 11.1-11.4 ms ; session total
  27.2-58.6 ms -> 26.9-32.0 ms.
- NEXT_BLOCK aggregate unchanged (7.7-7.9 ms / 153 blocks) : the
  staging reads simply come from the mapping now - no regression.
- Sync mode with ZSRV_SHM_MIN=0 (153 x 128 KB memfd messages) : 80.1 ms
  vs 32.6 ms local drive - the per-message memfd syscalls and first-touch
  faults do not pay at block size, which is why the 256 KB default
  threshold keeps the sync path inline.

Phase 3b verification (all bit-identity or contract checks) :

- gpu_mf_probe vs gpu_mf_local, chunk and sync modes, random and
  repeated 20 MB inputs, SHM forced on (ZSRV_SHM_MIN=0 for sync) :
  PASS, sequences bit-identical ; probe logs "N shm messages".
- Library matrix (4 contents x 3 levels, local GPU vs remote SHM vs
  round-trip decode) : 12/12 identical.
- G5 suite with the daemon env (remote SHM path) : 36/36 (4 s).
- 256 MB rep (/tmp/g32_rep256m.bin) : local == remote(SHM) == the
  documented reference md5 c51a6bff590dd33be9c87f2a80e1567e.
- Keep-alive / orphan contracts under 65 sessions (126 SHM chunks
  served) : MF_CREATE reuse and orphan release both log correctly, no
  EBUSY, no fd leaks (stray-fd close path exercised by the probe's
  inline runs against the same daemon).

Phase 3 remaining (not started) :

- 3c : multi-client (threaded daemon or a session queue ; G8's one-MF
  rule means concurrent sessions need either a queue or N match
  finders).
- 3d (optional, from 3b) : make the producer's chunk buffers
  memfd-backed (G42 feed ring) so the client-side copy disappears too -
  true end-to-end zero-copy.
- The retained match finder holds its device buffers for the daemon's
  lifetime (~tens of MB of VRAM). Fine for the explicit-start POC
  daemon ; an idle-free timeout would be polite on a shared machine.

## G43 phase 3b + 3c (2026-12-09) : shared-memory chunks, threaded multi-client daemon

### 3b - shm chunk payloads (committed 2f88d05f0)
CHUNK_BEGIN / BLOCK carry the 8 MB payload as a memfd over SCM_RIGHTS
(daemon mmaps it ; the client's copy stays in the producer's ring). The
daemon advertises ZSRV_CAP_SHM in the MF_CREATE OK ; older clients read
the 8 capability bytes and ignore them. Verification then: probe vs
local reference PASS (chunk+sync x random+repeated, SHM forced),
library matrix 12/12 local==remote==roundtrip, G5 36/36 remote, 256 MB
rep frame md5 c51a6bff... == baseline.

### 3c - threaded daemon, session queue, SHUTDOWN
One session thread per connection (up to ZSRV_MAX_SESSIONS = 64), so
PING and SHUTDOWN no longer wait behind an active match-finder session.
G8 still allows ONE match finder, so a second MF_CREATE QUEUES: the
request waits (condvar in 200 ms slices that also poll the owner fd for
hangup) until the owner releases (MF_FREE / disconnect / orphan) and is
then answered. ZSRV_MF_WAITSEC (default 0 = wait forever) bounds the
wait; on timeout the queued client gets ZSRV_EBUSY (-1) and its session
stays usable. ZSRV_TAG_SHUTDOWN (2) answers BYE to the sender, sweeps
every session (the shutdown flag wakes queues and blocks), then drains
the session slots and exits.

### fd bugs found and fixed (the hard part of 3c)
Three fd-lifecycle bugs surfaced under multi-client testing, all in the
daemon:
1. **Session fds were never closed** (a phase-1 wrapper leak): the
   wrapper now closes S->fd after deregistering the slot.
2. **fd 0 circulation**: a daemon launched with stdin closed leaves
   fd 0 free, and it migrates between sessions, CUDA and every
   temporary open - a session whose fd number gets reused sees phantom
   POLLNVAL hangups and dies mid-queue. Fixed with classic daemon
   hygiene: at startup, any of fds 0-2 that is closed is reopened on
   /dev/null.
3. **shmFd uninitialised**: the session struct is calloc'd, so shmFd
   started at 0; the release path closes it on >= 0, so the first
   shm_release of every session closed fd 0 - /dev/null, or the
   session's own connection when fd 0 was the lowest free number.
   Symptom: every SHM session after the first died with EBADF on its
   own fd. Fixed: S->shmFd = -1 at allocation.
Diagnosis aid kept: session_run logs the failing fd and errno when a
recv breaks, and queue waits log why they ended (owner released /
client hung up / shutting down).

### 3c verification
- probe vs local reference 4/4 bit-identical (chunk+sync x rnd+rep,
  SHM forced); fd 0 stays /dev/null across sessions.
- multi-client suite: T1 orphan wake (B's queued MF_CREATE answered
  when A dies without MF_FREE) PASS; T2 EBUSY after exactly
  ZSRV_MF_WAITSEC with the session alive afterwards PASS; T3 SHUTDOWN
  -> BYE, daemon exits, active session cut with EOF PASS.
- concurrent probes: two library clients at once, the second queues
  (27.6 ms) behind the first, both bit-identical.
- 256 MB CLI parity: remote (daemon) frame md5
  c51a6bff590dd33be9c87f2a80e1567e == local == documented baseline;
  round-trip exact. Remote needs BOTH ZSTD_GPU_SERVER=1 and
  ZSTD_GPU_SERVER_SOCK=<path>; setting only the former connects to the
  default socket and silently falls back to CPU.
- session cap: 70 connections -> 64 served, 6 refused ("connection
  refused : 64 sessions open (cap)"), daemon alive.

### Remaining
- Environment note: the programs/lib Makefiles split on spaces in the
  build path ("Unsloth Studio"); the CLI for these tests was built
  from a space-free copy (/tmp/zsrc). Not a code issue.

## G43 phase 3d (2026-12-09) : zero-copy feed ring - the chunk never gets copied

Phase 3b moved the 8 MB chunk off the socket (memfd + SCM_RIGHTS) but the
client still memcpy'd the ring slot into a *fresh* memfd per chunk:
memfd_create + ftruncate + 8 MB write() (fresh page-cache pages : allocate
+ zero + copy) + close. 3d deletes that step - the ring slot itself
becomes a mapping of its own memfd, registered in the library, and the
transport hands the daemon the ring's own fd. The daemon mmaps the very
pages the reader thread filled.

**Pieces.** `lib/compress/zstd_gpu_shm_ring.c` : the registry (16 slots,
lock-free, documented single-threaded GPU-path contract) + `ZSTD_gpuRing_
alloc/release/lookup` declared ZSTDLIB_API in zstd.h (the setGpuNextInput
pattern - unconditional, so every build links them; stubs off-Linux).
`programs/fileio.c` : ring slots come from `ZSTD_gpuRing_alloc` (malloc
fallback per slot); `_stop` releases. Transport : lookup-before-send in
chunkBegin (offset always 0 for a chunk) and block (offset != 0 needs
`ZSRV_CAP_SHM_OFF`, else copy path); `remote_send_shm_borrow` never closes
the fd (the ring owns it; the daemon's SCM_RIGHTS ref is independent).
`ZSRV_BORROW=0` = A/B control back to the 3b copy path. Daemon :
`zsrv_shm_map(fd, offset, len)` (page-rounded, range fstat-validated) +
16-byte payload parse (u64 size [+ u64 offset]); advertises CAP_SHM_OFF.

**Reuse safety.** The daemon may hold a stale mapping of a slot the ring
already refilled, but it only reads [offset, offset+srcSize) of the
current CHUNK_BEGIN's mapping, and the ring protocol guarantees every
block of chunk k is staged before compressStream2(k) returns, while _next()
authorizes a refill only for slot (k-1) % d after chunk k's CHUNK_BEGIN
was sent. The client never closes a borrowed fd, so the daemon's reference
keeps the memfd alive across ring teardown.

**Result** (RTX 3070, 256 MB rep, min-of-3, wall): borrow **235-265 ms**
vs copy **457-549 ms** vs inline **485 ms** - 2.0x vs the 3b path; the
daemon-side CHUNK_BEGIN_SHM work is identical (~1.5-2 ms), the whole delta
is the client's per-chunk fresh-memfd page work (~8 ms/chunk x 32).
Daemon ZSRV_TIME sums : 211 ms (borrow) vs 492 ms (copy) per session.

**Verified.** 16 MB `889d4ac1...` and 256 MB `c51a6bff...` baselines
exact (remote, sync-borrow, sync-copy, sync-inline, old-daemon-compat,
local-no-daemon - all six ways identical); strace memfd_create counts :
borrow 3 (ring startup only) vs copy 35 (256 MB), sync 3 vs 131 (16 MB),
old-daemon sync 129 = 3 + 126 offset-copies + 2 offset-0 borrows exactly
as the caps gate predicts; probe 4/4 PASS vs in-process reference;
roundtrip byte-exact; random-16 MB remote == local; zero memfd fds left
in the daemon after 4x256 MB sessions; multi-client queue under 3d ok
(MF_CREATE queued 233 ms, both frames correct); old 3c daemon + new
client fully compatible (offset-0 chunks borrow against it, offset blocks
fall back to copy).

## G43 phase 3e (2026-12-09) : idle-free - the daemon stops hoarding VRAM

Phase 3's keep-alive match finder held its device buffers for the
daemon's whole lifetime. On a shared machine that VRAM should not stay
taken while no client is around : 3e frees the retained (unowned) MF
after a configurable idle period. `ZSRV_IDLE_SEC` (default **300 s**,
`0` = retain forever, the pre-3e behaviour), parsed in main's env block
next to ZSRV_KEEPALIVE/ZSRV_MF_WAITSEC.

**Pieces.** `zsrv_touch()` stamps a global idle clock (`zsrv_now_ms`,
under `g_mfLock`) ; hooked at accept (every new connection) and at the
top of every request in `zsrv_session_run`, so ANY client activity
resets it. `zsrv_idle_thread` : 500 ms poll ; when `g_mf != NULL &&
!g_mfOwned && idle >= g_idleSec` it frees the MF under `g_mfLock`,
NULLs it, logs `idle Ns without activity : match finder released, VRAM
freed`, and broadcasts `g_mfCond`. Main starts the watcher after the
listener is up and **joins it after the session drain, before the
retained-MF sweep** - the two can never free `g_mf` together. A failed
`pthread_create` logs and sets `g_idleSec = 0` (the state stays honest :
nothing watches, nothing is promised).

**Safety.** An in-flight MF_CREATE is safe against the watcher : it
touched the clock with its request first, and if the MF were freed
mid-negotiation, MF_CREATE treats `g_mf == NULL` as "create fresh" -
exactly the state a new daemon starts in. The cost of a missed window
is one create (~23 ms), which every fresh daemon pays anyway.

**Verified** (RTX 3070, CLI vs a daemon on a test socket, 11 MB corpus,
-19, byte-exact roundtrips in every case):
- A) `ZSRV_IDLE_SEC=3`, one client, 5 s silence -> `idle 3 s without
  activity : match finder released` ; next client creates fresh
  (created x2, reused x0).
- B) `ZSRV_IDLE_SEC=0` -> never releases ; second session logs
  `match finder reused (keep-alive)` (reused x1, idle-lines 0).
- C) `ZSRV_IDLE_SEC=2`, a client every ~1 s -> create-then-reuse-then-
  reuse with zero idle lines during activity, then release after the
  3.5 s silence.

Harness note (cost two debug rounds) : the client needs BOTH
`ZSTD_GPU_SERVER=1` (the enable gate) AND `ZSTD_GPU_SERVER_SOCK=<path>`
(the connect path, which defaults to /tmp/zstd_gpu_server.sock). A
harness that sets only the former makes every run "pass" while the
client silently compresses on the CPU - the daemon log shows the
startup line and no sessions. The phase 3a/3b notes above already
documented the two-variable rule ; the test script predated it.

## Build system status (Dec 9, 2026) : Makefile + CUDA path repaired

- `make ZSTD_CUDA=1 CUDA_HOME=/usr/local/cuda lib` now works end to end :
  nvcc compiles the .cu, the object joins libzstd.a AND libzstd.so (host
  side -fPIC), and the make-built CLI roundtrips with --gpu (byte-identical,
  frame valid). Previously the .cu object was silently dropped : its rule
  ran at include time with an empty ZSTD_STATICLIB_DIR and the += to the
  archive object lists was clobbered by lib/Makefile's `:=`. The rule now
  lives in lib/Makefile's BUILD_DIR branch, before the archive rules parse
  their prerequisites. nvcc is also found via CUDA_HOME when off PATH.
- Spaces in the repository path are NOT supported by the makefiles
  (upstream limitation) : LIB_SRCDIR fragments on the space, the wildcards
  yield nothing, and the build SILENTLY produced an 8-byte empty libzstd.a
  (rc=0) that surfaced as ~200 undefined references at program link - the
  standing "Makefile+CUDA link" loose end was this, not CUDA. libzstd.mk
  now fails loudly at parse time and points to CMake. In this checkout
  (".../Unsloth Studio/...") keep using CMake (build-gpu) or
  gpu_server/build.sh ; plain make works from space-free clones.
- Latent bug fixed on the way : the synchronous GPU fallback
  (ZSTD_GPU_SYNC=0) passed a ZSTD_GpuSequence-sized buffer (12 B entries)
  to ZSTD_compressBlock_gpu as ZSTD_Sequence* (24 B) - heap-overflow risk ;
  the buffer is now sized for the larger type. The cast-site
  -Wstrict-aliasing warning remains (toolkit-header noise class) ; a proper
  fix wants the sync path refactored onto ZSTD_Sequence directly.
- CUDA-build warning hygiene : gpuChunk and the ZSTD_buildSeqStore_gpu
  locals are declared at function heads (the make DEBUGFLAGS enable
  -Wdeclaration-after-statement - a -Werror landmine invisible to CI,
  which never compiles CUDA code), and the match-finder creation no longer
  punning-casts (ZSTD_GpuMatchFinder**)&void*. Remaining warnings in a
  CUDA make build are all inside CUDA toolkit headers.

## G43 phase 4 (2026-12-10) : verification + floor numbers - the daemon arc closes

Final-HEAD verification of the whole G43 arc (phases 1, 2a, 2b, 3a-3e
and the build fixes), plus the floor-removal measurement the design
promised. No code changes in this phase : verification found no
regressions. Machine : dev0 (RTX 3070), shared - llama-server and
studio hold contexts and several GB of VRAM throughout, so every
absolute number below carries that state (the MC A/B quantifies it).

### Build freshness

- CMake GPU lib + CLI : incremental rebuild a no-op - the existing
  binaries already contain the last code commits (the Dec 9 build
  postdates 640afd6bd / a4f409f06).
- gpu_server tools : rebuilt. nvcc's `-arch=native` detection fails in
  this environment ("Cannot find valid GPU for '-arch=native', default
  arch is used"), so the tools were rebuilt with an explicit sm_86 and
  verified with cuobjdump : every cubin sm_86, no default-arch
  fallback in zstd_gpu_server or gpu_mf_local.
- Daemon : fresh start on dev0, ZSRV_IDLE_SEC=0 (retain forever) for
  the verification window; warm-start log "warm CUDA context ...
  kernel result 42" - the one-time init is amortized over all clients.

### Bit-identity matrix (corrected two-env-var harness)

24/24 cells bit-identical, local GPU vs daemon-remote, every remote
frame `-t` checked, round-trip decoded and cmp'd : rep1m/rep8m/rnd2m/
per2m x L1/3/5 x async/sync. Plus :
- L19-OK (beyond the GPU gate : CPU both sides, validity + roundtrip).
- MULTIFRAME-OK (archive of rep1m + rnd2m - CCtx/MF reuse across
  files, exercises the reset path).
- DICT-OK (-D dict.bin on rep1m, local == remote, dict roundtrip).
- NO-VISIBLE-DEVICE : the first harness run flagged BAD on a filename
  collision in the harness itself (the per-cell local reference output
  lacked the content in its name, so the last cell overwrote it).
  Re-checked manually : with CUDA_VISIBLE_DEVICES= empty the daemon
  still serves, the frame md5 equals the local GPU reference
  (1ca644ea...), the daemon logs "match finder reused (keep-alive)",
  and no fallback warning is emitted. Contract holds : a GPU-less
  client gets GPU service. (1 MB of 'A' is 53 B on the GPU path - the
  "suspicious" tiny frame was the right one.)
- The two-env-var trap stays documented : remote needs BOTH
  ZSTD_GPU_SERVER=1 and ZSTD_GPU_SERVER_SOCK=<path>; setting only the
  first connects to the default socket or silently falls back.

### Suites

- G5 local (in-process GPU) : 36/36 (8 s).
- G5 remote (daemon)        : 36/36 (4 s).
- Probe matrix (gpu_mf_local reference vs gpu_mf_probe daemon client,
  20 MB rep + 20 MB rnd x chunk + sync, SHM forced ZSRV_SHM_MIN=0) :
  4/4 sequence dumps bit-identical (153 blocks each), every client
  prints "CUDA calls in this process: 0". Reference-tool context-init
  223.5-235.7 ms; daemon-client ping 0.46-3.19 ms; session 23.1-24.9
  ms (chunk, 1 shm message) / 59.5-62.9 ms (sync, 153 shm messages).
  The reference tool's init path is not the CLI's - the floor numbers
  below are CLI wall, what users actually see.

### The floor, measured (CLI wall, L3, median (min) ms, run 1 / run 2)

Run 1 = 5 iterations, run 2 = 7, same input files both times :

| cell | cpu | gpu-cold (in-process) | daemon |
|---|---|---|---|
| 64KB rep | 6.7 (5.2) / 5.5 (4.9) | 185.2 (182.9) / 176.3 (162.3) | 8.4 (7.8) / 7.5 (6.2) |
| 1MB rep | 8.8 (8.2) / 8.9 (7.1) | 170.7 (169.6) / 176.6 (171.3) | 7.8 (6.5) / 9.8 (7.7) |
| 1MB rnd | 8.6 (8.1) / 9.1 (8.0) | 172.2 (163.3) / 171.9 (161.0) | 11.1 (9.3) / 10.8 (8.9) |
| 8MB rep | 16.7 (15.3) / 15.8 (15.1) | 181.5 (180.6) / 180.2 (159.5) | 20.3 (17.2) / 22.5 (21.4) |

- The in-process GPU floor is FLAT ~170-185 ms across every size - it
  is the per-process context init, nothing else. At 64 KB the GPU path
  is ~27x slower than CPU end-to-end because of it.
- The daemon removes the floor : 64 KB 185 -> 7.5-8.4 ms (~22-24x),
  1 MB rnd 172 -> 10.8-11.1 ms (~16x). Daemon vs CPU end-to-end lands
  at 0.89-1.42x across the two runs and four cells (1 MB rep daemon
  beats CPU outright in run 1, 7.8 vs 8.8). What is left on top is
  process startup (~5-6 ms, present in the cpu column too) plus
  ~2-3 ms of IPC/session.
- First daemon run of a cell spikes to 40-58 ms in both runs (cells
  1/2/4 : 49.7/40.0/-/57.9 and 42.1/41.2/-/54.5; cell 3 shows only a
  mild ~12 ms). The daemon log shows keep-alive reuse for the bench
  sessions - no per-session match-finder creation - so the spikes are
  not daemon-side state; they are consistent with GPU clock ramp /
  contention on the shared machine after the interleaved gpu-cold
  cells churn their own contexts. Steady-state minimums 6.2-21.4 ms.

### Why today's floor is ~180 ms and not G39's 95 ms

G39's CUDA_DEVICE_MAX_CONNECTIONS=1 default IS in effect : the setenv
runs before the first CUDA call in ZSTD_cudaAvailable(), and a code
pass confirmed nothing in lib/ or programs/ touches CUDA earlier. A/B
on 64 KB gpu-cold, 3 runs each : MC unset (code sets 1) 178-191 ms,
MC=1 explicit 172-192 ms, MC=32 1142-1186 ms. Today's ~180 ms vs G39's
95 ms (quiet machine, 2026-12-08) is machine state - context creation
costs more on a device that already holds contexts and allocations.
MC=32 measuring ~1.15 s under contention makes the G39 default worth
more on a shared box, not less. The daemon removes the floor regardless
of which init cost applies.

### 256 MB reference

local == remote == the documented md5 c51a6bff590dd33be9c87f2a80e1567e,
round-trip exact. Wall 334 ms local vs 295 ms remote - the daemon path
is faster at 256 MB too (no per-process init on the client). A later
re-run with the daemon stopped produced the documented G8 behaviour -
fallback warning plus a valid CPU frame - re-confirming the degradation
contract on the final HEAD.

### The arc, closed

Phase 1 (mechanism proof : 0.80 ms warm round-trip vs 228 ms cold init
in the same process) -> 2a (match finder hosted in the daemon) -> 2b
(the library routes through it) -> 3a-3e (keep-alive, shm chunks,
threaded multi-client, zero-copy feed ring, idle-free) -> Phase 4
(this). Every phase's contract held : frames bit-identical at every
step, G5 36/36 on both paths, the client never touches CUDA, and the
per-process init floor - the POC's last structural cost - is gone from
the daemon path.

## Upstream sync + daemon-parity re-verification (2026-12-10)

`dev` merged `upstream/dev` (facebook/zstd) `328e4157b..ec54f30ac`
(12 commits : FCS `2^64-2` rejection, `ZSTD_generateSequences()`
seqCollector reset, legacy split-header decode, skippable-frame
`Frame_Size` fix, dictBuilder merge-fixpoint fix, dibio underflow
guard, clang-cl capability checks, row-MF `restrict`, Windows build +
workflow fixes). Merge `cafd88f7a` : clean, the only overlaps with our
work were `zstd_compress.c` and `zstd.h`, and no GPU/MF file was
touched upstream. CI green (commit + nightly).

Verification on the merged tree : CUDA and non-CUDA builds clean, G5
suite 36/36 local and 36/36 remote (daemon up, wall 9 s -> 4 s),
daemon-down fallback contract (one warning + valid frame), and a
parity sweep re-running the bit-identity claim after the merge :
{same-byte 1 M/3 M, rep 1 M/8 M, random 1 M/2 M/5 M, periodic 2 M/3 M,
base64 1 M/2 M/3 M/4 M} x {levels 1, 3, 5} x {file mode, stdin
streaming} -> **every cell bit-identical** between the daemon path and
the local `--gpu` path, zero warnings, the daemon log showing 37+
sessions each with a clean MF create / retain / release cycle.

### Gotcha that cost a false alarm : `ZSTD_GPU_SERVER=1` alone is inert

`ZSTD_GPU_SERVER` only *routes* the GPU match finder to the daemon ;
`--gpu` is what *enables* it. `ZSTD_GPU_SERVER=1 zstd -3 file` produces
byte-identical output to plain `zstd -3 file` (verified). A parity
script that forgets `--gpu` on the daemon-side invocation compares a
CPU frame against a GPU frame and reports a systematic "divergence"
on every compressible input - which is exactly the phantom this
session chased first : the sweep "divergences" (all-same-byte, periodic
>= 256 KB, base64 >= 3 MB) reproduced identically on the pre-merge
tree once the flags were corrected, because both trees were fine.
Rule : daemon-path invocations are `ZSTD_GPU_SERVER=1 zstd --gpu ...`
- both flags, as in the README.

## G44 (2026-12-10) : honest `--gpu` semantics - every invocation does GPU work or says so

The coverage audit's finding 1 claimed small-buffer streaming callers were
"silently CPU-only". **That was wrong**, and correcting it changed the goal.
The audit traced `ZSTD_compressStream_generic` and found no GPU hook after
the bulk shortcut - true, but the per-block path descends
`ZSTD_compressContinue_public -> ZSTD_compress_frameChunk ->
ZSTD_compressBlock_internal -> ZSTD_buildSeqStore`, and the buildSeqStore
GPU gate (~3341) *is* there. Probed with a 4 KB output buffer on 3 MB of
compressible text (lvl 3) : GPU frame 169,407 B != CPU 93,097 B, round-trips,
no warnings - the GPU runs **per block** in small-buffer streaming, at the
per-batch cost the shortcut comment predicts (~1.7x slower than the bulk
path at 3 MB; the gap grows linearly with block count). The re-probed 1 MB
matrix agrees : every GPU-eligible cell is GPU-active, level 19 cells are
CPU-identical (strategy gate), all frames round-trip.

What ships :

1. **LZDM warning (library, once per process).** `ZSTD_resetCCtx_internal`
   warns when `zc->gpuMF` is live, `enableLdm == ZSTD_ps_enable` and the
   strategy is GPU-eligible (fast/dfast/greedy) : the buildSeqStore GPU hook
   returns before the `ZSTD_ldm_blockCompress` merge, so `--long` would
   otherwise change nothing but the window descriptor. At CPU strategies
   (6+, btopt/btultra2) whole blocks run on the CPU match finder and LZDM
   works - no warning there (`--long -19 --gpu` probes identical to CPU).
   Library-side rather than CLI-side : API callers get the same honesty, and
   only the library knows the match finder actually initialized (daemon down
   -> CPU -> LZDM fine -> no false warning).
2. **Verbose notes for the silent-CPU combos (CLI, `-v`).** fileio notes when
   the applied strategy is outside fast/dfast/greedy (naming the strategy and
   level) or `--target-compressed-block-size` is set. Notes, not warnings :
   scripts legitimately mix flags and the G8 warning budget stays reserved
   for real failures. The block splitter is API-only, so it is documented in
   the `ZSTD_c_gpuMatchFinder` contract in zstd.h instead. (The goals draft's
   "`zstd -ll` output" does not exist in this CLI - the help text is the
   vehicle; `usageAdvanced`'s `--gpu` entry now states the full scope.)
3. **Streaming documented, not changed.** Two GPU streaming modes : the bulk
   shortcut (output buffer >= `compressBound(remaining)`, one staged batch -
   the CLI's mode, what every parity run has used) and per-block GPU for
   smaller buffers (valid frames, real GPU work, per-batch costs per 128 KB
   block). Both are contract-documented in zstd.h; the suite pins the
   per-block behavior (frame != CPU, round-trips, no fallback) with a device
   and inertness (frame == CPU) without one, via `tests/gpu_sb_probe.c`.
   True small-buffer GPU (internal accumulation) stays a future goal with
   numbers, per the audit's own anti-pattern note.

Acceptance matrix (2026-12-10, RTX 3070, 1 MB compressible, dict split off,
sb = 4 KB output buffer) : 36/36 cells round-trip; 27 GPU-active (levels 1/3/5
x {plain, -D, --long} x {file, stdin, sb}); 9 CPU-identical (level 19, by
design, now carrying help text + `-v` notes); 9 LZDM warnings (exactly the
`--long` x GPU-eligible cells); 0 spurious warnings at `-19`.

Commits : G44.1 (lib warning + zstd.h contract), G44.2 (CLI notes + help),
G44.3 (gpu_sb_probe), then the suite cells and this note.

## G45 (2026-12-11) : dictionary-aware GPU matching + on-device residency

### G45.0 : the finding that started it (recon)

`--gpu -D dict` produced frames **bit-identical to the no-dict frames** :
the GPU match finder ignored dict content entirely. The dict reached the
CPU's tables only through paths the device never saw. Verified on 2 MB
recon content before any code was written (and re-verified with
dict-strong content : the CPU does use the dict, 4 022 B vs 187 813 B on
slice-assembled input).

### As-built design (4 pieces, one commit each)

1. **Capture** - `ZSTD_MatchState_t` grew `gpuDictSrc`/`gpuDictSize` :
   the exact content bytes `ZSTD_loadDictionaryContent` is about to put in
   the window (after index-overflow truncation, never the entropy header).
   Set there, cleared by `ZSTD_invalidateMatchState`. Covers raw, trained
   and prefix dicts, and CDict creation (the CDict's own matchState
   records its content at build time).
2. **Injection** - `ZSTD_gpuMatchFinder_loadDict` (zstd_cuda_matchfinder.cu)
   stages the dict's injectable tail - `min(dictSize, windowSize)` ; older
   bytes could never be matched, the CPU's reach is capped the same way -
   through the normal batch pipeline (addBlock + submit) BEFORE the frame's
   first block. The dict occupies absolute positions [0, inject) and the
   frame starts at inject, so a search offset `a - qc` is exactly the
   decoder's offset in the (dict || frame) reference space. The dict
   batch's own sequences are computed and discarded ; only its table
   insert matters. A `dictLoaded` flag (cleared by both resets) makes it
   idempotent per frame. One `cudaStreamSynchronize(copyStream)` after the
   submit drains the staging buffer the dict batch's H2D still reads - the
   dict batch sits outside the inFlight/hist accounting, so the pipeline's
   own slot-reuse gating does not cover it.
3. **Hook** - `ZSTD_gpuMf_primeDictForFrame` (zstd_compress.c - the
   wrapper cannot see `ZSTD_CDict_s`, which is private to that file) runs
   at frame start from both GPU entry points : `ZSTD_compress_frameChunk`
   (chunk pipeline) and the `ZSTD_buildSeqStore` gate (sync per-block
   path ; a C90 comma-operator call keeps the declaration-first rule).
   Resolution order : working matchState's own capture -> `dictMatchState`
   (attach path) -> `zc->cdict->matchState` (the **byCopyingCDict** path -
   the CLI's `loadDictionary_byReference` -> localDict -> CDict route,
   found during verification : neither the working state nor dictMatchState
   carries content there, only the CDict's own matchState does). Failure
   to prime : one-time warning, clean reset, frame continues dict-unaware
   (the G8 contract - `--gpu` is never a hard error).
4. **Remote transport + residency** - protocol tags `MF_DICT` (23 :
   u64 size + tail bytes) and `MF_DICT_REUSE` (24 : size + first/last-8B
   fingerprint), capability `ZSRV_CAP_DICT` (1<<2). The daemon caches the
   last accepted tail **for its lifetime** (MF_CREATE-reuse and MF_RESET
   deliberately do not clear it - that is the residency) and re-injects
   from cache on REUSE. The client caches the tail it last sent (exact
   memcmp proves the content before a REUSE is even attempted ; the
   fingerprint guards the daemon side against same-size cross-client
   collisions) ; ENODICT falls back to a full send, so a daemon restart
   mid-run degrades to transfer, never to wrong data. A daemon without the
   capability leaves remote frames dict-unaware (today's behaviour) and
   warns once. `gpu_mf_stubs.c` grew the eighth unreachable stub.

### Verification

- G5 suite : **48 passed, 0 failed** with the daemon up - three new cells
  (local dict : differs from no-dict AND smaller AND deterministic AND
  round-trips ; sync dict ; remote dict : daemon frame **bit-identical**
  to local, round-trips). The remote cell is opt-in (daemon socket) ; the
  local cell carries a premise guard (the dict must help the CPU frames
  first, or the cell fails as "content generation broken").
- Manual : multi-file single process (1 full send + 31 REUSEs, frames
  identical to per-file local runs) ; daemon restart mid-run (REUSE misses
  -> full-send fallback, frames still identical).

### Benchmark (32 x 1 MB slice-assembled inputs, 1 MB dict, daemon, best of 3)

| variant | total | per frame | daemon marks |
|---|---|---|---|
| A : no dict, 1 process | 625 ms | 19.5 ms | - |
| B : dict, 1 process (residency) | 1016 ms | 31.8 ms | 1 MF_DICT + 31 MF_DICT_REUSE |
| C : dict, 32 processes (re-feed) | 1424 ms | 44.5 ms | 32 MF_DICT |

- Residency saves **12.7 ms/frame (29%)** vs the re-feed variant - and C
  also pays per-file session churn (MF_CREATE/MF_FREE), which is part of
  what B avoids ; the pure transfer saving is the smaller part.
- Dict overhead vs no-dict (B - A) : **+12.3 ms/frame** - the per-frame
  injection compute (search+greedy over the dict batch). Bounded : it
  scales with dict size (window-capped at 1 MB), not frame size.
- Ratio : 5.32 MB vs 10.34 MB total (-48.6%) - the dict is doing real work.

### As-built deviations from the design sketch

- **No dict-generation counter.** The CLI creates a fresh CCtx (and thus a
  fresh session) per file, so a (ptr, size) key misses every file. The
  client cache is keyed by (size + exact memcmp of the tail) instead -
  exact by construction, no mutation points to wire, and the daemon-side
  fingerprint covers the cross-client case.
- **No A/B env toggle** for the benchmark : process-splitting (B vs C) is
  the natural A/B - a fresh process starts with an empty client cache, so
  every file re-feeds.
- The helper lives in zstd_compress.c, not the wrapper (ZSTD_CDict_s is
  private to zstd_compress.c), and gained the third resolution step
  (cdict->matchState) that verification showed the CLI path needs.

### Caveats

- The GPU dict ratio stays far behind the CPU's (suite cell : 188 KB GPU
  vs 1 KB CPU on the same content) - that is the pre-existing GPU-vs-CPU
  match-quality gap (greedy search, smaller hash log), not something the
  dict path introduced.
- The dominant dict cost is the per-frame re-injection compute. Amortising
  it (snapshot/restore the device window+table across same-dict frames, or
  keeping the dict resident across MF_RESETs) is future work, out of POC
  scope.
- Remote dict parity needs client and daemon from the same (new) build :
  the capability gate makes an old daemon leave remote frames dict-unaware
  (warned once), which is exactly today's behaviour.
