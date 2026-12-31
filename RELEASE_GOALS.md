# RELEASE_GOALS.md — GPU-Accelerated zstd: Working POC

Purpose of this fork: a GPU-accelerated version of zstd. This document defines the
goals for the **working proof of concept (POC)**. Every item was investigated and
verified against the code and CI on **2026-11-15** (fork `dev` at `522ffaa49`,
upstream `dev` merged in; GPU skeleton in commit `10902bcdd`).

---

## Definition of the POC ("done" means)

On a machine with an NVIDIA GPU and the CUDA toolkit:

1. The default (non-CUDA) build is **unchanged and fully green** — all CI jobs pass,
   upstream test suite passes, zero GPU code compiled in.
2. A CUDA-enabled build compiles, links, and produces a `zstd` binary where
   `zstd --gpu <file>`:
   - uses the GPU for the **match-finding phase** of compression,
   - produces a **valid zstd frame** that `zstd -d` (and an independent upstream
     binary) decodes back to the **byte-identical** original, for a corpus covering
     edge cases (see G5),
   - is **at least as fast as the CPU** for the match-finding phase on
     block-sized (128 KB) inputs at a comparable cLevel, with compression ratio
     within ~5% of CPU greedy (numbers to be measured in G7 and documented).
3. Graceful behavior without a GPU: clear warning + CPU fallback, never a crash.
4. Documented: how to build, how to use, what the POC does and does not do.

---

## Current state (verified findings)

### CI is red on every job
- `facebook/zstd/commit` (push): `short-tests-0`, `short-tests-1`, `regression-test`
  all fail.
  - With `CFLAGS="-Werror ..."`: `lib/common/error_private.c:22` fails with
    `-Werror=switch-enum` — 4 of the 14 GPU error codes added to `zstd_errors.h`
    have no case in `ERR_getErrorString()`:
    `ZSTD_error_GPU_matchFinder_notInitialized` (121), `ZSTD_error_GPU_cudaMemcpyFailed`
    (122), `ZSTD_error_GPU_kernelLaunchFailed` (123), `ZSTD_error_GPU_blockTooLarge`
    (124).
  - Without `-Werror` (nightly regression): the lib compiles (warnings only), but
    linking the `zstd` program fails:
    `undefined reference to ZSTD_createGpuMatchFinder / ZSTD_cudaAvailable /
    ZSTD_compressBlock_gpu` (see below).
- `facebook/zstd/nightly`: failing daily since the GPU commit landed (first observed
  2026-11-01). Same root causes.

### The program link failure (why a *plain* `make` build breaks)
`programs/Makefile` does **not** link `libzstd.a` — it compiles the library sources
*directly* into the binary:
`ZSTDLIB_COMPRESS_SRC := $(sort $(ZSTD_COMPRESS_FILES))`, and `ZSTD_COMPRESS_FILES`
is a `wildcard` over `lib/compress/*.c` (`lib/libzstd.mk:153`). That automatically
picks up `zstd_cuda_matchfinder_wrapper.c`, which references the `.cu`-defined
symbols. The `.cu` is only compiled when the make variable `ZSTD_CUDA=1` **and**
nvcc exist — so every plain build of the program fails at link.
(Reproduced locally with a clean checkout in a space-free path.)

### The CUDA build path is wired up in both build systems but non-functional
- **make** (`ZSTD_CUDA=1`, nvcc present):
  1. `ZSTD_GPU_MATCH_OBJ` is appended to `ZSTD_STATICLIB_OBJ` via `+=` in
     `lib/libzstd.mk:267`, but `lib/Makefile:126` runs **later** with `:=`
     (`ZSTD_STATICLIB_OBJ := $(addprefix ...)`), clobbering the append. Verified:
     with a stub nvcc, `ar t libzstd.a` contains only the wrapper object, the `.cu`
     object is missing.
  2. Nothing defines the `ZSTD_CUDA` **preprocessor macro** in make builds, so the
     integration code in `zstd_compress.c` (`#ifdef ZSTD_CUDA`, lines 33/2278/3255)
     and `programs/fileio.c` (51/1502/1520) is compiled out. Even with the object
     in the archive, the GPU path would be dead code.
  3. The `.cu` is built with `-arch=sm_50` (`lib/libzstd.mk:231`) — pre-2014
     Maxwell; it will not run on current hardware (e.g. RTX 30xx, sm_86).
- **CMake** (`-DZSTD_BUILD_GPU=ON`):
  1. The `.cu` is built as a separate shared lib `zstd_gpu_shared`; the wrapper is
     added to the main library sources. `ZSTD_CUDA` is a compile definition on
     `zstd_gpu_shared` only (`build/cmake/lib/CMakeLists.txt:87`); for the static
     target it propagates (line 218 `PUBLIC`), for the shared target it is
     `PRIVATE` (line 193) — so the shared build's main library still lacks the
     integration code.
  2. `CMAKE_CUDA_ARCHITECTURES "80;89;90"` omits sm_86 (the local GPUs); sm_80 is
     forward-compatible, but 86 should be added.
  3. The wrapper `zstd_cuda_matchfinder_wrapper.c` is compiled **as C** but contains
     C++ syntax (`constexpr` at line 55, `auto` at line 97). It happens to compile
     on C23-default compilers (local gcc 16; nightly gcc 15.2, with warnings), but
     is a hard error on C17 toolchains — including the CI jobs pinned to gcc-7/gcc-8
     in `dev-short-tests.yml`.

### GPU implementation: not yet correct, and not parallel
Code review of `lib/compress/zstd_cuda_matchfinder.cu` / `_wrapper.c` / `.h`:

1. **Missing stream synchronization (data race).** In `ZSTD_runGpuMatchFinding` the
   comment starting at `.cu:458` (`/* Synchronize stream to ensure kernel is
   complete before copying results`) was never closed and swallows the
   `cudaStreamSynchronize` call. The kernel is launched async on a custom stream and
   the results are read back with a synchronous `cudaMemcpy` on the default stream —
   no ordering between them. Non-deterministic corrupted `nbSeq`/sequences; almost
   certainly the source of the earlier segfaults.
2. **Literals are never stored.** In `ZSTD_buildSeqStore_gpu` (wrapper), the
   `nbSeq > 0` path fills `SeqDef` entries but **never copies any literal bytes**
   into `zc->seqStore.litStart`; `seqStore.lit` is reset to the (untouched) buffer
   start. The compressed frame's literal pool would contain stale/garbage bytes for
   any block containing both matches and literals (i.e., most blocks).
   (The `nbSeq == 0` path does copy all-literals correctly.)
3. **Window constraint not enforced from the CCtx.** The kernel's `maxDistance`
   (`windowLog`) is derived from `srcSize` only (clamped 15..27, `.cu:~352`), not
   from `zc->appliedParams.cParams.windowLog/windowSize`. Offsets can exceed the
   window advertised in the frame header → decoder rejects the block.
4. **Vestigial, incorrect repcode handling.** The wrapper passes the same array as
   both `rep` and `prevRep` and seeds `{1,2,3}`; `ZSTD_convertResultsToSequences`
   updates them as `rep[1] = rep[0]; rep[0] = lastOffset` (shift is wrong). Harmless
   only because the GPU never emits repcodes (`rep = 0`, raw offsets), but it is
   misleading and should be removed or implemented properly.
5. **`ZSTD_estimateGpuMatchFinderMemory` arithmetic is wrong**: after
   `total += (1 << hashLog)` it does `total *= sizeof(unsigned)`, multiplying the
   window bytes too.
6. **Per-block overhead is enormous.** For every 128 KB block the wrapper rebuilds
   the *entire* hash+chain tables on the host (malloc, memset, sequential loop) and
   H2D-copies the whole `2^hashLog` and `2^chainLog` word arrays. Only the ~128 K
   touched entries change per block.
7. **The kernel is sequential.** `ZSTD_gpu_hashChainMatchFinder` does
   `if (threadIdx.x != 0 || blockIdx.x != 0) return;` — one thread does everything,
   byte-by-byte, in global memory. There is no parallelism; with launch + copy
   overhead the GPU path is expected to be **slower** than the CPU. This is the
   core gap the POC must close (G6).
8. **One GPU context per `ZSTD_CCtx`** (`ZSTD_resetCCtx_internal`,
   `zstd_compress.c:~2277`): in multithreaded mode every worker thread's context
   gets its own device tables (2^hashLog·4 B + 2^chainLog·4 B each).

### Local environment notes
- This checkout's path contains a space ("Unsloth **Studio**"), which zstd's
  Makefiles cannot handle: `LIB_SRCDIR = $(dir $(realpath $(lastword $(MAKEFILE_LIST))))`
  (`lib/libzstd.mk:83`) splits the path, the source wildcard yields nothing, and
  `make` silently builds an **empty** `libzstd.a`. **Use CMake for all local builds
  in this checkout** (verified: configures, builds `libzstd` + `zstd`, roundtrip OK).
  (Upstream could later harden this; out of scope for the POC.)
- Local machine: RTX 3070 + RTX 3060 (both sm_86), driver present, **no CUDA
  toolkit installed** — install CUDA 12.x (provides nvcc + headers) before G3.
- Green baseline established: non-GPU CMake build, `zstd` CLI roundtrip verified on
  incompressible data and on compressible data at `-19`.

---

## Goals (in execution order)

### G1. Restore CI to green (unblock everything)
1. Add the 4 missing cases to the `ERR_getErrorString()` switch in
   `lib/common/error_private.c` (with sensible strings, e.g. "GPU match finder:
   not initialized", "GPU match finder: cudaMemcpy failed", "GPU match finder:
   kernel launch failed", "GPU match finder: block too large").
2. Keep the error-code set in `zstd_errors.h` and the switch exhaustive; consider
   a unit test or `static_assert`-style check so they can never drift again.
- **Accept:** `facebook/zstd/commit` fully green on a push; locally
  `make -C lib CFLAGS="-O0 -Werror -pedantic"` (in a space-free checkout) is clean.

### G2. Default (non-CUDA) build stays pristine
1. Make the source list explicitly **exclude** `zstd_cuda_matchfinder_wrapper.c`
   when CUDA is off (fix the wildcard pickup in `lib/libzstd.mk`, and correspond
   `ZSTDLIB_COMPRESS_SRC` in `programs/Makefile`). This is what fixes the plain
   `make -C programs zstd` link failure.
2. Ensure no GPU symbol, warning, or behavior change leaks into non-CUDA builds
   (the `ZSTD_c_gpuMatchFinder` parameter must remain a documented no-op there).
3. Run the upstream test suite in the non-CUDA build.
- **Accept:** all CI jobs green on a plain push; `tests/playTests.sh` passes;
  `zstd` binary from a non-CUDA build is behavior-identical to upstream dev.

### G3. Make the CUDA build actually build, link, and select the GPU path
1. **Wrapper as portable C:** rewrite `zstd_cuda_matchfinder_wrapper.c` in plain C11
   (no `constexpr`/`auto`/other C++-isms) so it compiles on the gcc-7/gcc-8 CI jobs
   and on any C17 toolchain. (Alternatively rename to `.cpp` and build as C++ —
   C11 is the better fit for zstd's codebase.)
2. **make path:** add the wrapper to `ZSTD_LOCAL_SRC` only when CUDA is enabled;
   fix the `+=`/`:=` ordering so `ZSTD_GPU_MATCH_OBJ` survives into
   `ZSTD_STATICLIB_OBJ` (move the append in `lib/Makefile` *after* the `:=`, or use
   `+=`); define the `ZSTD_CUDA` preprocessor macro (`CPPFLAGS += -DZSTD_CUDA`) in
   both lib and programs when enabled; put the `.cu` object in the OBJDIR conf dir
   instead of the source tree; update `-arch=sm_50` to current archs (e.g.
   `sm_52,sm_80,sm_86,sm_90` or `native`).
3. **CMake path:** give the main zstd targets (static and shared) the `ZSTD_CUDA`
   definition when `ZSTD_BUILD_GPU=ON`; add sm_86 to `CMAKE_CUDA_ARCHITECTURES`;
   verify the `zstd_gpu_shared` linkage is actually used by the `zstd` program.
4. Install the CUDA toolkit locally (nvcc) and build both paths end-to-end on this
   machine.
- **Accept:** in a space-free checkout, `make ZSTD_CUDA=1` and
  `cmake -DZSTD_BUILD_GPU=ON` each produce a `zstd` binary in which the GPU code
  paths are compiled in and linked (verify with `nm`/`strings`, and a runtime log
  line when `--gpu` is selected).

### G4. Make the GPU path produce valid frames (correctness)
Fix, in order of severity:
1. **Restore the stream sync** in `ZSTD_runGpuMatchFinding`: close the broken
   comment (`.cu:458`) and keep `cudaStreamSynchronize` (or a synchronous launch)
   before the D→H results copy.
2. **Store the literals:** in `ZSTD_buildSeqStore_gpu`, walk the sequences and copy
   every literal run `[prevEnd, seqPos)` into `zc->seqStore.lit` (mirroring what the
   CPU matchfinder does, including the trailing literals after the last match), and
   set `nbSeq`/pointers consistently. The all-literals (`nbSeq == 0`) path must keep
   working.
3. **Enforce the window:** pass the CCtx's `windowSize`
   (`zc->appliedParams.cParams.windowSize`) into the kernel and skip candidates with
   `pos - matchIndex > windowSize` (replacing the srcSize-derived `maxDistance`).
4. **Repcode hygiene:** either remove the fake repcode plumbing (GPU always emits
   raw offsets, `rep = 0`) or implement repcode emission properly; fix the shift in
   `ZSTD_convertResultsToSequences` if kept.
5. Fix `ZSTD_estimateGpuMatchFinderMemory` (sum the four terms correctly).
6. Verify with `compute-sanitizer` (racecheck/memcheck) that no device race or OOB
   remains.
- **Accept:** `zstd --gpu` output for the G5 corpus roundtrips byte-identical
  through `zstd -d` and through an independent upstream-built binary; `zstd -t`
  passes on every output; sanitizer runs clean.

### G5. GPU correctness test suite
1. Add a GPU test script (e.g. `tests/gpu_tests.sh`, invoked from
   `tests/playTests.sh` when a GPU + CUDA build are present, skipped gracefully
   otherwise) covering:
   - sizes: 1 B, 3 B (MINMATCH-1), 4 B, exactly `ZSTD_BLOCKSIZE_MAX` (128 KB),
     128 KB ± 1, 1 MB, 10 MB, 100 MB (multi-block), stdin streaming vs file;
   - content: all-same-byte (nbSeq==0 blocks), random (incompressible), repeated
     sentence (many short matches), periodic (long matches), dictionary-like;
   - cLevels: 1, 3, 9, 19, and `--gpu` vs `--no-gpu` output both valid (ratio may
     differ); `--gpu` on a CPU-only machine must warn and still produce valid output
     (CPU fallback).
2. For each case: compress (`--gpu`) → `zstd -t` → decompress → `cmp` with original.
- **Accept:** suite passes on this machine (3070/3060); suite is a no-skip-failure
  on non-GPU CI (skipped with a notice).

### G6. Make match finding actually parallel on the GPU (the point of the POC)
The current single-thread kernel cannot beat the CPU. POC design (document
  tradeoffs in a short design note):
1. Keep tables **on device across blocks** (allocate once, update incrementally
   per block — only the ~128 K touched entries, not whole-table H2D copies).
2. Parallelize the search: one thread per candidate position walks a bounded chain
   (depth `2^searchLog`) and counts matches (4-byte compare); emit per-position
   best candidates. Hash/chain **insertion** is inherently sequential; acceptable
   POC options: (a) sequential per-block table build on device (128 K steps —
   fine), (b) parallel first-wins bucket build + chain stitching, (c) host-side
   build of the *delta* only. Pick the simplest that meets G7's speed target.
3. Resolve overlapping candidates into non-overlapping sequences (sequential host
   pass over GPU output, or a small device prefix pass) — must reproduce
   "greedy, non-overlapping, longest-in-chain-order" semantics of the CPU
   `ZSTD_fast`-class strategy.
4. Decide the POC scope: greedy/fast strategy only first (zstd levels 1-3 class);
   document that lazy/bt strategies stay on CPU.
- **Accept:** on a 128 KB block at a comparable level, GPU match finding is
  ≥ 1.0× CPU (target ≥ 1.5×) **and** the full `--gpu` end-to-end speed is ≥ CPU
  for ≥ 1 MB inputs; ratio within ~5% of CPU greedy. (Measurements in G7.)

### G7. Performance harness and published numbers
1. Add a benchmark script (fullbench + a small shell harness): CPU vs `--gpu`
   across cLevels {1, 3, 9, 19} and sizes {1 MB, 16 MB, 256 MB, 1 GB}, reporting
   end-to-end MiB/s **and** the match-finding phase time (timing instrumentation
   or `ZSTD_compressBegin/End` deltas).
2. Record results (GPU model, driver, CUDA version) in `doc/` or README.
- **Accept:** a results table exists in the repo; at least one configuration shows
  GPU ≥ CPU end-to-end; if not, a written analysis of the bottleneck.

### G8. Resource management, robustness, fallback semantics
1. **One shared GPU context** per process (or at least per compression session),
   not per `ZSTD_CCtx`/MT thread; document the device-memory budget
   (window + 2^hashLog·4 B + 2^chainLog·4 B + 786 KB pinned results) and cap
   hashLog/chainLog to what fits (`cudaMalloc` failure → clean fallback, not crash).
2. **Fallback contract:** `--gpu` with no GPU/CUDA → warning on stderr + CPU path,
   identical output validity; never a hard error.
3. **MT scope for the POC:** document that `--gpu` + `--multi` is unsupported
   initially (or serialize GPU blocks); guard against N× device allocation.
4. No leaks: verify with `valgrind` (host) + `compute-sanitizer` (device) over a
   soak of G5.
- **Accept:** soak test passes; memory behavior documented; fallback verified on a
  CPU-only path (e.g. `CUDA_VISIBLE_DEVICES=`).

### G9. Documentation and POC release
1. README section: prerequisites (driver + CUDA toolkit), build instructions for
   CMake and make, usage (`zstd --gpu`), parameter semantics (`ZSTD_c_gpuMatchFinder`),
   POC limitations (G6 scope, no streaming/dictionary/LZDM on GPU, MT restrictions),
   and the G7 results table.
2. Release the POC: tag `dev` (or a dedicated branch + PR to the fork's
   default), with a release note summarizing goals met (G1–G8) and known
   limitations.

   **Fork release tag scheme:** the tag is the upstream version number with
   one extra component, starting at 0: `v<M>.<m>.<r>.<n>` (e.g.
   `v1.5.7.0` on an upstream `v1.5.7` base). `<n>` counts fork releases on
   this upstream version: the first is `.0`, the next `.1`, and so on. When
   upstream releases a new version and the fork rebases onto it, `<n>`
   restarts at 0 (`v1.5.7.3` -> next upstream `v1.5.8` -> first fork release
   is `v1.5.8.0`). The tag is annotated and pushed to the fork's origin.
   `tests/checkTag.c` accepts this scheme: it validates only the first three
   components against `ZSTD_VERSION_STRING` and treats anything beyond as
   free-form.
- **Accept:** a fresh machine with driver + toolkit follows the README to a working
  `--gpu` binary in < 15 minutes.

---

## Next release: improvement targets (v1.6.0.x series)

All POC goals (G1–G9) are met and tagged `v1.6.0.0` on `dev`. The list below
targets the gaps the POC left open, in priority order; every item is about
the GPU path itself (speed, coverage, or measurability). Baseline numbers:
`doc/perf_results.md` (G7).

Headline gaps the series must close:
1. The GPU matchfinder only runs on the `fast` level, and there it is
   7–30× slower than the CPU per 128 KB block. The fixed per-block cost
   (~10 kernel launches, one `cudaStreamSynchronize`, serialized
   H2D → compute → D2H) is ~450–500 µs vs ~40–80 µs on the CPU. G6's
   acceptance clause (GPU ≥ CPU for match finding on 128 KB blocks) is
   therefore not met at the only level where the GPU actually matches.
2. The fixed 128 KB GPU block loses ratio on multi-MB inputs, because the
   CPU context cuts larger blocks and pays the per-block literal/table
   overhead fewer times (1 GB periodic: gpu 573 KB vs cpu 98 KB csize).

### G10. Pipeline the per-block path (overlap copies and compute)
1. Double-buffered pinned staging: while the GPU works on block N,
   asynchronously copy block N+1 in and pick up block N's results out
   (`cudaMemcpyAsync` on a second stream + events).
2. Replace the per-block `cudaStreamSynchronize` with event handoff; the
   host waits only on a results-ready event.
- **Accept:** per-block wall time at level 1 drops ≥ 50% vs the v1.6.0.0
  baseline (G7 harness); output byte-identical to the baseline.

### G11. Batch blocks per kernel launch
1. Process B 128 KB blocks per fill/hash/sort/search launch (grid-stride
   over blocks with per-block table partitioning); one sync per batch
   instead of one per block.
2. Choose B from the device-memory budget at init (e.g. 8/16/64) with a
   B = 1 fallback when allocation fails; document the scaling.
- **Accept:** kernel launches per 1 GB drop ≥ 10×; level-1 end-to-end
  speed improves ≥ 2× vs the v1.6.0.0 baseline; G5 suite passes.

### G12. Prefilter candidates before the per-position count loop
1. 8-byte equality check (two 64-bit loads) at the chain head before the
   device commits to the per-position count loop.
2. Skip chains whose head is older than the window before touching the
   hash bucket at all.
- **Accept:** search-kernel time drops ≥ 30% on both the rnd and rep 1 GB
  sets (phase timing per G17); output identical to the baseline.

### G13. Move the greedy scan onto the device
1. A device kernel consumes the sorted candidates and performs the greedy,
   non-overlapping, longest-in-chain-order selection (with the window),
   writing the final sequences to a device buffer.
2. The host only assembles the `seqStore` from a single D2H of the final
   sequences; no per-candidate scan on the host.
- **Accept:** the candidate-list D2H is eliminated; per-block time drops
  ≥ 30% further; output matches the CPU greedy byte-for-byte on the G5
  corpus.

### G14. Fix the ratio penalty: GPU block size follows the CCtx
1. Drive the GPU matchfinder with the CCtx's applied block size (up to
   1 MB) instead of a fixed 128 KB; a 1 MB GPU block is handled as an
   internal batch of 128 KB sub-blocks (G11) so table state tracks the
   CPU context's block boundaries.
2. Document the device-memory scaling per block size and cap the
   allocation to match.
- **Accept:** on the 1 GB periodic file at level 1, GPU csize is within
  ~5% of CPU csize (baseline: 573 KB vs 98 KB); G5 suite passes with
  large-block inputs.
- **Status (2026-11-20): met.** The 5.8x baseline penalty was closed by the
  G12/G13 window-management work (the device window now tracks the CPU
  context's 1 MB window across blocks, so cross-block matches are found);
  the larger-GPU-block-size item was never needed. Measured, RTX 3070,
  45-byte-periodic data: 1 MB level 1 GPU 106 B vs CPU 113 B (GPU smaller);
  1 GB level 1 GPU 97934 B vs CPU 97853 B (+0.08%); 1 GB level 3
  GPU 98237 B = CPU 98237 B (byte-identical csize).

### G15. Support the greedy strategy (levels 3–4) on the GPU
1. Implement the greedy match search on the device (searchLog/chainLog
   from `appliedParams`) so levels 3–4 exercise the GPU path instead of
   silently running the CPU strategy.
2. Keep lazy/bt on the CPU; document the level → strategy mapping for
   `--gpu` in the README.
- **Accept:** `--gpu` at levels 3–4 provably runs device kernels (nsys);
  ratio within ~5% of CPU greedy; end-to-end speed ≥ CPU on 1 MB+ inputs.

### G16. MT support: one shared GPU matchfinder per session
1. Allow `--multi --gpu`: worker threads submit block jobs to a bounded
   queue against a shared GPU matchfinder; device access serialized via
   one stream + events (or per-worker streams under a documented memory
   budget).
2. One window/table set per compression session (not per thread);
   document the memory budget and the queue depth.
- **Accept:** a 4-worker `--gpu` run passes the G5 suite, device memory
  stays within the documented per-session budget over 100 runs, no
  deadlock; `--multi --gpu` is at least as fast as single-thread `--gpu`.

### G17. Phase-level profiling of the GPU path and refreshed numbers
1. Opt-in `ZSTD_GPU_PHASE_TIMING` env flag: per-block phase times (H2D,
   fill, sort, search, greedy, D2H) via CUDA events, aggregated and
   printed at job end; wire into `tests/perf/` to emit a phase table.
2. Re-run the G7 matrix after G10–G14; publish the phase breakdown and
   updated end-to-end table in `doc/perf_results.md`; update the README
   claims and the release note.
- **Accept:** `doc/perf_results.md` carries a phase table for
  {1 MB, 1 GB} × {rnd, rep} at level 1 plus the updated end-to-end table;
  G6's acceptance clause (GPU ≥ CPU for match finding on 128 KB blocks)
  is met at the `fast` level.

Stretch for the release after the next (still POC non-goals below):
streaming API (`ZSTD_compressStream*`) on the GPU path, dictionaries on
the device, LZDM/long-range mode on the GPU.

(2026-12-10 : all three audited against the code and the built binary -
see "Coverage audit" and the proposed goals G44-G46 at the end of this
document.)

---

## Explicit non-goals for the POC
- GPU acceleration of literals/entropy coding or decompression (match finding only).
- Streaming API (`ZSTD_compressStream*`), dictionary compression, LZDM/long-range
  mode, patch-from on GPU.
- Repcode optimization and non-greedy strategies on GPU.
- Non-CUDA backends (HIP/ROCm/SYCL), Windows, macOS.
- Upstream-friendly API design (public GPU handles are internal for now);
  `ZSTD_c_gpuMatchFinder` stays experimental.

## Immediate next steps (critical path)
G1–G9 are done and tagged `v1.6.0.0` (2026-11-16). Progress on the next
release (2026-11-19):

- **G10–G13 (pipeline / batching / prefilter / device greedy) :** in. The
  on-device greedy had a regression (one thread stepped through every
  position, ~18 ms/block on periodic) - fixed with a jump-optimized walk and
  8-byte extension (~2 ms/block).
- **G14 (ratio) :** the 5.8x baseline penalty (573 KB vs 98 KB on 1 GB) is
  gone. The GPU now matches the CPU within ~4 % on 1 MB and is ~20 % larger
  on 1 GB (per-block overhead paid 8192x). Not yet within the ~5 % 1 GB
  target - the remaining gap is the per-block literal/table overhead, to be
  closed by driving the GPU with the CCtx's larger block size.
- **G15 (greedy strategy) :** levels 3-4 run the device path with ratio
  parity. Note: in this tree levels 3-4 map to the `dfast` strategy (a new
  strategy between `fast` and `greedy`), not `greedy` - the GPU conditions
  had to cover `ZSTD_dfast` as well (previously levels 3-4 silently ran the
  CPU match finder). Verified on both GPUs: 1 GB rep L3 GPU 97838 B vs CPU
  98237 B (5070 Ti); 2 MB rep L3 GPU 236 B on both machines. Speed is still
  below CPU (greedy-extension bottleneck).
- **G16 (MT) :** `--multi --gpu` now produces valid frames (the match finder
  is reset on every context re-init / job) and matches the CPU ratio within
  0.3 %.
- **G17 (profiling + numbers) :** `ZSTD_GPU_PROFILE` per-phase timing is
  fixed (events were read before completion) and the refreshed numbers are in
  `doc/perf_results.md`.
- **G18 (speed bottlenecks) :** the two G6 bottlenecks are attacked:
  - *G18.1 (greedy) :* the single-thread match extension (the ~90 % periodic
    cost) is now a warp-cooperative first-mismatch scan (32 lanes x 8 B per
    round). rep greedy 1.91 -> 0.124 ms (15x).
  - *G18.4 (search) :* the per-candidate global atomic is reduced per CUDA
    block (shared counter + one global atomic). rep search 0.080 -> 0.009 ms
    (9x).
  - *G18.2/G18.5 :* dead `rowBounds`/`d_blockCounter` work removed; the
    profiler now measures all 8 phases (recordSlot/insert were hidden).
  1 GB level 1, RTX 3070: rep 20.3 s -> 3.2 s (52 -> 336 MiB/s, 6.5x); rnd
  2.58 s -> 2.16 s (400 -> 497 MiB/s). Output byte-identical to the baseline
  on both datasets; G5 suite passes.
- **G19 (host-side chunk pipeline) :** the frame chunk loop now stages a
  look-ahead of blocks so the GPU batch pipeline runs ahead of the host
  encoder (2 batches in flight). This exposed three concurrency bugs in the
  G10-G13 infrastructure, now fixed: the `batchStagingOffset` array was
  sized [2] and overlapped `batchSize` (any multi-block batch clobbered the
  per-block sizes - committed bug, single-block path never hit it); `d_seq`/
  `d_nbSeq` and the host metadata buffer are double-buffered per batch
  parity; the device window headroom grew to 2 full batches. The chunk
  pipeline engages only with `--gpu` (a plain compression on a CUDA build
  stays on the CPU path). Measured vs the synchronous path (RTX 3070, L1):
  16 MB 1.4-1.8x, 256 MB 2.5-3.0x (rnd 483 -> 1197, rep 378 -> 1141 MiB/s).
  G5 suite passes; 1 GB rnd/rep roundtrip byte-identical; ratio unchanged.
  Verified on the RTX 5070 Ti (sm_120) as well: G5 passes, 1 GB roundtrip
  byte-identical, ratio +2.3% (100110 B vs 97853 B), chunk 1.7-3.0x vs sync.
  This exposed two build/robustness bugs, now fixed: the default arch lists
  lacked sm_120 (kernels absent from the binary -> every launch failed
  silently -> all-literals output), and kernel-launch failures were never
  checked (now: one-time warning + CPU match-finder fallback).

Remaining for the release: the G6 speed clause (GPU >= CPU) is **not met** -
see the analysis below. The G14 1 GB ratio gap is **closed** (see G14
status: +0.08% at 1 GB level 1, byte-identical csize at level 3).

**G6 speed analysis (why the GPU cannot reach CPU on this architecture).**
The per-128 KB-block GPU compute is algorithmically more expensive than the
CPU's hash-table match finding: the GPU pays a 2-pass radix sort of all
~131 K positions (0.070 ms) plus the search/greedy, whereas the CPU does an
O(1) table lookup per position with no sort. Measured per-block GPU time is
0.252 ms (rep) / 0.123 ms (rnd) vs a CPU total of ~0.018 ms (rep) / ~0.07 ms
(rnd) - so the GPU compute alone is already 7-14x the CPU's whole block, and
no host-side optimization can close that (the GPU compute is the floor).
On top of that, the host submits one 128 KB block per GPU round-trip (the
G10/G11 batch/pipeline infrastructure exists but `ZSTD_compressBlock_gpu`
serializes it), so the fixed per-block overhead (~10 launches + 2 syncs +
H2D/D2H) is paid 8192x per GB with zero overlap between the GPU and the host
encoder. Follow-ups:
  - host-side batching/pipelining: **done (G19)** - measured 1.4-1.8x at
    16 MB and 2.5-3.0x at 256 MB (RTX 3070, L1), more than the ~1.3-1.5x
    estimate, because the look-ahead also hides the H2D latency of the next
    batch behind the current batch's compute;
  - a sort-free device search (per-hash in-batch predecessor without the
    radix sort): **done (G21)** - the radix is replaced by a single-pass
    counting sort (fill+hist, row scan, scatter); per-block GPU time 1.24x
    (rep) / 1.47x (rnd) faster. See G21 for the phase breakdown and the
    known compression-ratio tradeoff on periodic data.

**G20.2 : host-side stage/submit/wait breakdown + the real G6 gap (2026-11-21,
RTX 3070, Ryzen 9 8940HX, L1, -T1, 1 GB).** The G20.2 host profile splits the
per-block `gpuCall` into stage (look-ahead staging memcpy), submit (batch H2D
+ launches) and wait (the per-block wait on the GPU pipeline). On 1 GB rep:
of the 0.0966 ms/block host time, stage is 3.0%, submit 8.6%, **wait 88.3%**
- the host is almost entirely waiting on the GPU pipeline, confirming the
device compute is the G6 floor (the per-block host work is not the
bottleneck).

The end-to-end numbers show the gap is **data-dependent**:

| dataset | CPU (s) | GPU (s) | CPU MiB/s | GPU MiB/s | GPU vs CPU |
| ------- | ------- | ------- | --------- | --------- | ---------- |
| rep     | 0.168   | 1.138   | 6543      | 925       | 7.1x slower|
| rnd     | 6.669   | 0.936   | 156       | 1113      | 7.1x faster|

The GPU's per-block match-finding time is partly data-dependent (B=4):
radix 0.025 (same on both), H2D+D2H 0.011, search+insert+recordSlot+fillKeys
~0.019, and **greedy 0.029 on rep but only 0.0005 on rnd** - the greedy pays
for extending the ~131 KB matches that rep data produces, and is trivial when
there are no matches (rnd). Total: 0.0845 ms/block (rep) vs 0.0579 (rnd). The
CPU's is strongly data-dependent: on rep (a 56-byte period) it finds one
~131 KB match per block and runs at 6.5 GB/s (0.0205 ms/block); on rnd it
does a full hash lookup per position with no matches and runs at 156 MiB/s
(0.814 ms/block). So the GPU wins on rnd (where the CPU is slow) and loses on
rep (where the CPU is trivially fast) - the G6 clause (GPU >= CPU) is met on
rnd but not on rep. The rep gap (0.0845 vs 0.0205 ms/block) is the greedy
(0.029, data-dependent) + the radix (0.025, data-independent) + the
per-position work (0.030); a sort-free device search (removing the radix and
folding the per-position steps) plus a cheaper long-match greedy is the path
to closing it.

Two findings sharpen the fix:
  1. **The CLI frame chunk limits the GPU look-ahead.** The zstd CLI feeds the
     buffered API in 512 KB frame chunks (4 blocks); the G19 chunk pipeline's
     look-ahead is capped at the current chunk, so the CLI runs 4-block
     batches (per-batch overhead amortized over 4 blocks, not 16). The
     one-shot API (whole input = one chunk) gets the full 16-block batches and
     is where G19 measured its 2.5-3.0x. Making the look-ahead span frame
     chunks (stage from the CCtx's buffered input, not just the current chunk)
     is a host-side win for the CLI path.
  2. **The rep gap is the device compute floor.** Even with full 16-block
     batches, the GPU's per-block time (greedy + radix dominate) is above the
     CPU's rep per-block time. Closing it needs the sort-free device search
     (drop the 0.025 ms/block radix) and a cheaper greedy on long matches -
     the only path to GPU >= CPU on rep.

**G21 : sort-free device search - the radix is gone (2026-11-22, RTX 3060,
L1, -T1, 16 MB).** The per-hash in-batch predecessor no longer needs a radix
sort. The batch's positions are grouped into per-hash rows by a single-pass
counting sort: `gpuFillHist` computes each position's fingerprint once and
caches it (packed `(absPos, hash)` in `d_posHash`) plus a per-hash histogram;
a two-level exclusive scan of the histogram gives the row starts; `gpuScatter`
places each position's word into its row (an atomicAdd slot) and records
`d_slot`. The search then takes the candidate = max(in-batch row predecessor,
pre-batch table entry) exactly as before, but reads the predecessor's
`(absPos, hash)` from one 8-byte load and neither the search nor the insert
re-hashes the window or re-runs the block-locate loop (the frame-block index
is derived from the absolute position). This removes the 2-pass radix (8
launches) + `recordSlot` and replaces them with fill+hist, 3-6 small scan
kernels, and the scatter.

Per-batch phase times (B=16, avg over 32 batches; the 3060 is shared with a
llama-server, so absolute numbers run above the 3070 figures - compare
before/after on the same GPU):

| phase      | rep before | rep after | rnd before | rnd after |
| ---------- | ---------- | --------- | ---------- | --------- |
| H2D        | 0.0581     | 0.0596    | 0.0589     | 0.0605    |
| fillKeys   | 0.0384     | -         | 0.0343     | -         |
| radix      | 0.2716     | -         | 0.2717     | -         |
| recordSlot | 0.1252     | -         | 0.1243     | -         |
| fillHist   | -          | 0.0694    | -          | 0.0525    |
| rowScan    | -          | 0.0105    | -          | 0.0103    |
| scatter    | -          | 0.1029    | -          | 0.1559    |
| search     | 0.0575     | 0.0765    | 0.1145     | 0.1137    |
| insert     | 0.0531     | 0.0539    | 0.0349     | 0.0369    |
| greedy     | 0.1274     | 0.2146    | 0.0033     | 0.0033    |
| D2H        | 0.0085     | 0.0082    | 0.0083     | 0.0084    |
| **total**  | **0.7399** | **0.5957**| **0.6503** | **0.4414**|
| /block     | 0.0462     | 0.0372    | 0.0406     | 0.0276    |

The sort phase (fillKeys+radix+recordSlot = 0.435 ms/batch) is replaced by
fillHist+rowScan+scatter = 0.183 ms/batch (rep) / 0.219 (rnd) - a 2.4x/1.9x
reduction. **Per-block GPU time: rep 0.0462 -> 0.0372 ms (1.24x), rnd 0.0406
-> 0.0276 ms (1.47x).**

Two caveats:
  1. **The row order is approximate, not exact.** The scatter's atomicAdd
     order follows warp-schedule order, not position order: on a 57-byte
     period, 49.9% of adjacent row pairs are out of order (max displacement
     ~737 periods). So the in-batch predecessor is usually *not* the closest
     previous same-hash position, and the search falls back to the pre-batch
     table entry (far from `t` mid-batch). A full-hash counting sort can't be
     made stable without the radix's per-digit prefix (the per-block x
     per-hash prefix is too large for shared memory).
  2. **Compression ratio regresses on periodic data** (a consequence of #1):
     rep16M 4507 -> 4616 B (+2.4%), g6b16mb.txt 3905 -> 4504 B (+15%),
     oneMB.txt 539 -> 458 B (-15%), dup.bin unchanged. Random data is
     byte-identical to the old GPU and to the CPU. Note the old GPU was
     already not byte-identical to the CPU on periodic data (the CPU finds
     one file-spanning match; the GPU caps/extends per position) - rep16M
     CPU 1601 B vs old GPU 4507 B - so the "within ~5% of CPU greedy" clause
     was already unmet on purely-periodic inputs before this change.

Correctness: G5 suite passes (all sizes/contents/levels, stdin, CPU
fallback); 16 MB rep/rnd roundtrip byte-identical. End-to-end on 1 GB rep is
unchanged (1.94 -> 1.93 s) because the per-block GPU compute is only ~16% of
the per-block end-to-end (host overhead + H2D/D2H + the CLI's 4-block batches
dominate); the per-block GPU time is the G6 floor and is what this change
targets. The remaining rep gap is the greedy (0.215 ms/batch on rep, vs
0.003 on rnd) - a cheaper long-match greedy is the next step to GPU >= CPU on
rep: **done (G22)**.

**G22 : the cheaper long-match greedy (2026-11-22, RTX 3060, L1, -T1).** The
device greedy's match extension was the data-dependent cost : on rep (a 57-byte
period) it extends one ~131 KB match per block, and the old single-warp walk
(32 lanes x 8 B = 256 B/round, ~512 rounds) paid a dependent load-latency chain
- each round waited on the previous round's coalesced loads before it could
ballot. The extension now uses the whole 256-thread CUDA block (256 x 8 B = 2
KB/round, ~64 rounds for a whole-block match) and pipelines the rounds : the
next round's loads are issued before the current round's ballots are aggregated,
so two rounds are in flight and the chain is broken. The first mismatch is a
block-wide concept (the smallest differing byte) but __ballot_sync is per-warp,
so each warp records its ballot in shared memory and the block scans the 8
ballots for the first non-zero warp, then the first lane within it; that thread
byte-scans its 8-byte chunk to the exact position. The tail (< 2 KB) is checked
cooperatively in one round with range checks (the last thread may be partially
or fully out of range and is treated as "equal").

Per-batch phase times (B=16, 3060 shared with a llama-server - compare
before/after on the same GPU):

| phase  | rep before | rep after | rnd before | rnd after |
| ------ | ---------- | --------- | ---------- | --------- |
| greedy | 0.2199     | 0.059     | 0.0033     | 0.0041    |

**The rep greedy is 3.7x cheaper (0.220 -> 0.059 ms/batch) and is now 12% of
the batch (was 35%). The rep per-block GPU time is 0.0396 -> 0.0301 ms (1.32x).
rnd is unchanged (0.0033 -> 0.0041 ms - rnd has no long matches, so the greedy
was already trivial).** End-to-end on 1 GB (CLI, L1, -T1, 3060): rep 1.89 ->
1.56 s (1.21x, 540 -> 658 MiB/s); rnd ~2.0 s (unchanged, within the shared-GPU
noise). The greedy was the only data-dependent phase, so the win is on rep
(where the CPU is trivially fast and the GPU lost) - exactly the G6 gap.

Correctness: the greedy produces the same sequences as the old greedy for the
same candidate set (verified with a standalone old-vs-new-vs-reference test
over 6 seeds, ~5100 sequences each, all identical to a byte-by-byte reference
extension); the G5 suite passes; 16 MB rep/rnd roundtrip byte-identical. The
compression ratio is unchanged (the extension finds the same first mismatch).
Note the per-block output is still non-deterministic across runs, but that is
the pre-existing scatter atomicAdd order (G21 caveat #1), not the greedy : the
old code is non-deterministic too (rep16 2121-2358 B across runs).

The remaining rep gap (GPU 0.0301 vs CPU 0.0205 ms/block) is now the
data-independent phases (H2D 0.058 + fillHist 0.110 + rowScan 0.014 + scatter
0.105 + search 0.077 + insert 0.054 + D2H 0.007 = 0.425 ms/batch = 0.0265
ms/block), which is above the CPU's 0.0205 ms/block even with a zero-cost
greedy. Closing it needs cheaper fillHist/scatter/search (the per-position
work), not the greedy.

**G23 : per-position device work - warp-aggregated atomics + fused candidate
clear (2026-12-04, RTX 3070, driver 620.70.10, CUDA 13.4, L1, -T1).**
The G22 follow-up, one commit per kernel. The three atomic-heavy per-position
kernels (fillHist/scatter/insert) now aggregate same-hash lanes of a warp with
`__match_any_sync` (up to 32x fewer atomics on same-hash-heavy content), and
the un-instrumented 16 MB-per-batch `d_cand` memset between scatter and search
is fused into the search kernel (every valid position writes its own 8-byte
slot; the greedy walk is bounded by `pib + MATCH_CAP <= size`, the last slot
the search is guaranteed to write, so no tail slot is ever read stale):

- *G23.1 (fillHist, `bcb4f3b53`)* : shared-memory blockMeta (the per-thread
  locate walk was a chain of dependent global loads) + warp-aggregated
  histogram atomicAdd. All-same-byte 16 MB: 0.346 -> 0.032 ms/batch (10.7x).
- *G23.2 (scatter, `f81933269`)* : warp-grouped slot reservation - the group
  leader adds the group size to the row counter in ONE atomicAdd and
  broadcasts the base with `__shfl_sync`; lanes take consecutive slots in
  lane (= position) order. Same effect on the row order: within a warp the
  row is now *exactly* in position order (before: atomic completion order,
  only approximately lane order), so the search sees fewer inversions -
  all-same-byte 16 MB csize improves 708 -> 590 B. Scatter 0.350 -> 0.032
  ms/batch (10.8x) on that content.
- *G23.3 (search, `608638ff5`)* : fused candidate-slot clear (above). The
  memset was a full pass of its own (B x 128 KB x 8 B = 16 MB/batch) outside
  every profiler phase; HOSTPROF wait/block (interleaved A/B vs the
  f9d625b88 binary) : rep256 0.0626 -> 0.0591 ms (-5.6%), rnd256 0.0483 ->
  0.0419 (-13.2%). The search kernel's own phase time is unchanged (the
  writes ride along with it).
- *G23.4 (insert, `8826193eb`)* : warp-aggregated atomicMax - positions rise
  with lane index, so the group's latest position is its last lane's value
  (one `__shfl_sync`) and the leader issues one atomicMax. Singleton groups
  (random data) keep the direct atomic : routing them through the shuffle
  adds a dependent step before the atomic and regressed rnd insert 0.020 ->
  0.033 ms/batch. All-same-byte insert 0.326 -> 0.016 ms/batch (20x).

Series-level controlled A/B (same binary, `libzstd_gpu_shared.so` swapped
between f9d625b88 and HEAD, interleaved runs, min-of-3 phases / min-of-5
HOSTPROF - the machine's GPUs are shared with a llama-server, so absolute
numbers run above the quiet-GPU figures; only the A/B ratios are meaningful):

| dataset  | phase            | G22 base | G23 HEAD | ratio  |
| -------- | ---------------- | -------- | -------- | ------ |
| rep256   | fillHist         | 0.0352   | 0.0353   | 1.00x  |
|          | scatter          | 0.0518   | 0.0520   | 1.00x  |
|          | search           | 0.0446   | 0.0455   | 0.98x  |
|          | insert           | 0.0293   | 0.0295   | 0.99x  |
|          | **total/batch**  | **0.2951** | **0.2952** | 1.00x |
| rnd256   | fillHist         | 0.0255   | 0.0269   | 0.95x  |
|          | scatter          | 0.0509   | 0.0512   | 0.99x  |
|          | search           | 0.0519   | 0.0551   | 0.94x  |
|          | insert           | 0.0178   | 0.0184   | 0.97x  |
|          | **total/batch**  | **0.2227** | **0.2288** | 0.97x |
| zeros16  | fillHist         | 0.3246   | 0.0321   | 10.1x  |
|          | scatter          | 0.3308   | 0.0310   | 10.7x  |
|          | insert           | 0.3087   | 0.0164   | 18.8x  |
|          | **total/batch**  | **1.1466** | **0.2436** | **4.71x** |

HOSTPROF wait/block (min-of-5 interleaved) : rep256 0.0677 -> 0.0656 ms
(-3.1%), rnd256 0.0463 -> 0.0458 (-1.1%).

What this says about the G22 rep gap : the per-position atomic bottleneck was
**content-dependent**, not data-independent as G22 assumed. It only exists
where a warp's 32 consecutive positions share hashes (all-same-byte, periods
<= 32 B, long same-byte runs) - there the series is a 4.7x device-time win
plus a ratio win. rep (57 B period) and rnd have no intra-warp duplicates, so
the aggregations are neutral and the only per-position win is the fused clear
(-3.1% wait on rep). On this 3070 the rep device phase total is now 0.0184
ms/block (0.2951/16) - *below* the CPU's 0.0205 ms/block rep figure - while
the per-block HOSTPROF wait is 0.066 ms : the remaining rep end-to-end gap is
**pipeline latency** (launches, staging, per-batch fixed costs), not device
compute. The next lever is the per-batch fixed cost (fewer/cheaper launches,
deeper batches - G10/G11 territory), not the per-position kernels.

Correctness : G5 suite passes at every commit; 256 MB rep and 1 GB rep
roundtrips byte-identical (`cmp`); 1 GB rep GPU csize unchanged by the series
(309733 B HEAD vs 310765 B base, within the pre-existing cross-run scatter
nondeterminism). Note the 1 GB rep csize on *this* dataset (rep16 x 64, 57 B
period) is ~3.2x the CPU's (98180 B) on base and HEAD alike - a pre-existing
property of this generator (G21 caveat #2), not a G23 regression; the G14
+0.08% figure was measured on a different periodic dataset. rep256 GPU csize
74.1-75.0 KiB vs CPU ~74.5 KiB (parity); zeros16 csize improves 708 -> 590 B.

**G24 : batch starvation fix - real 16-block batches (2026-12-04/05, shared
RTX 3060; commits `bd1b4c92b`, `3cbcebab8`, `26e0f9f13`).** The G6/G10/G11
pipeline had never actually engaged in any CLI measurement: the CLI streams
~128 KB feeds and the streaming loop caps every continue call at
blockSizeMax, so every frame chunk carried one block and every GPU batch
degenerated to B=1 (nsys: 2048 kernel instances for 2048 blocks). All
per-batch fixed costs - the ~84 us window slide D2D (80.7% of GPU memcpy
time), H2D, ~10 launches, full rowScan, greedy - were paid per 128 KB.

- *`bd1b4c92b` (pipeline correctness for real batches)* : result D2H moved
  to a dedicated stream (on copyStream the FIFO ordered the next batch's
  slide/H2D behind the current batch's compute event, serialising the
  pipeline); each submit's device writes now wait on the previous batch's
  evCompute before the window slide rewrites d_window bytes the previous
  batch's kernels may still be reading (with B=1 the per-block host wait
  had hidden this race); a per-batch 'synced' flag skips
  cudaEventSynchronize on already-complete events (2 per batch instead of
  up to 32).
- *`26e0f9f13` (bulk shortcut)* : in zcss_load, when the GPU match-finder
  conditions hold, the flush is e_continue and the caller's output buffer
  holds compressBound(remaining), the whole remaining input goes to ONE
  continue call - the frame chunker still splits into identical 128 KB
  blocks, so output is unchanged; falls back to the per-block path without
  enough output space. fileio.c --gpu feeds 8 MB per stream call into a
  compressBound-sized buffer so the shortcut engages; non-GPU behavior is
  byte-identical.

256 MB on the shared 3060 (min-of-N, HOSTPROF per block): rep total
0.265 -> 0.092 ms (2.9x), wall 985 -> 555 ms; rnd total 0.234 -> 0.123 ms
(1.9x), wall 1103 -> 835 ms. rowScan+greedy fell from ~29% to ~4% of device
time; the floor is now scatter 33%, search 21%, fillHist 15%, H2D 15%,
insert 12%. wait (0.078 ms/block) now matches device time (0.083) : the
pipeline is finally DEVICE-bound, the state G19's design intended. G5 suite
36/36 (first full validation of multi-block batching); 256 MB rep/rnd
roundtrips byte-exact. Details in doc/gpu_poc_notes.md (G24).

**Scan-race fix (commit `16c49fcba`) : a latent G6 bug found on the dev box
(GTX 1050 Ti, sm_61).** Bringing DEVBOX0 current (it was 4 commits behind)
surfaced flaky "GPU match finder: cudaMemcpy failed" CPU fallbacks on
6-100 MB inputs at levels 1/3 in 30-75% of runs - a heisenbug that any
instrumentation hid, and invisible to compute-sanitizer memcheck (which
serializes). Root cause: `gpuBlockScan1024`'s in-place Hillis-Steele synced
only before each step's read, not between the read and the write : across
warps, another warp's write to `s_scan[tid-stride]` can land before this
warp reads it, the step double-counts, `d_rowStart` is wrong, and
`gpuScatter`'s `d_rowStart[h] + base` goes out of bounds -> illegal memory
access surfacing at the next event/copy sync. Latent since G6; the G10/G11
pipeline's busier scheduling on the 6-SM card exposed it. Fix: one extra
`__syncthreads()` per scan step. Verified: racecheck clean (256
hazards/launch before), 40/40 stress runs on DEVBOX0 without fallback
(6/10 MB x lvl 1/3 x 10), G5 suite 36/36 on both machines, 10/10 clean on
the studio 3070. Lesson recorded: keep the small dev box current - its
scheduling is a good exposure test for pipeline races, and memcheck alone
cannot find this class (racecheck can).

**G6 status after G24 (2026-12-05, RTX 3060, HEAD `16c49fcba`).** Full
matrix re-run (`tests/perf/results_20261205_011645.txt`, details in
doc/perf_results.md): 1 GB level 1 rnd 0.52x, rep 0.23x of CPU - versus
0.14x/0.03x on the old synchronous-path 3070 table, i.e. a 3.3-7.4x
improvement on the weaker, shared card. The G6 speed clause is still
**not met**. The remaining gap is now device-side: one-shot rep end-to-end
0.086 ms/block matches G24's device-phase total 0.083 ms/block, and rnd
0.125 matches its 0.123 HOSTPROF total - host overhead is no longer the
floor. Reaching CPU (rep 0.0205, rnd 0.069 ms/block) needs ~4x (rep) /
~1.8x (rnd) less device time; the levers are G24's list: scatter/search
kernel efficiency (54% of device time between them), a ring window to
remove the slide + its serialisation with H2D (H2D is 15%), and a larger
adaptive B (G11.2). Ratio: rep is still +24.5% at 1 GB (was +483% on the
old sync path); rnd byte-identical. The 1 MB rep GPU csize spread
(382-570 B across reruns, old pre-G24 file 570 B, CPU 164 B) is
pre-existing small-input nondeterminism, not a regression.

**G25 status (2026-12-05, RTX 3060, HEAD `5e6512aca`).** Ring window +
overlap attempt. `d_window`/`d_blockMeta` are now per-batch-parity rings:
a submit copies the retained window tail across parities (ONE D2D - the
`d_windowTmp` bounce existed only because src/dst overlapped within one
allocation) and appends there, so the next batch's slide/H2D no longer
wait on the previous batch's compute - the wait narrows to the batch that
last used the same parity slot (`evCompute[buf]`, `batchIdx >= 2`). The
three streams are `cudaStreamNonBlocking` (drops the legacy NULL-stream
coupling; defensive). Measured (L1 256 MB, min-of-3): rep 1403.1 ->
1446.7 MB/s (+3.1%), rnd 969.5 -> 986.9 MB/s (+1.8%); G5 36/36, no
fallbacks. The +3% is the removed tmp bounce and the narrowed wait, **not**
the intended H2D/compute overlap: an nsys trace of the pipeline shows 0%
of memcpy time overlapping the compute kernels, while a synthetic probe
(kernel on one stream, H2D+D2D on another) overlaps perfectly on this
machine - the platform is not the limiter. The copies execute only when
the compute stream is idle, so the host submit cadence (`inFlight` gate +
per-block blocking waits in `processBlock`) or a deeper ordering still
binds them. G26 candidates: correlate the CUDA API trace with the GPU
timeline to find who delays the H2D issue; or go 3-deep (triple the
parity-2 buffers) so the host can submit two batches ahead. The device-
side floor from G24 stands: scatter+search are 54% of device time (75%
for rnd) and remain the big lever. Housekeeping: the dmesg Xid 31 (MMU
fault, `zstd` pids) entries on this host are from Dec 4 - the pre-fix
stress era; no new faults today (G5 + bench + profiled runs all clean).

**G26 status (2026-12-05, RTX 3060).** 3-deep pipeline implemented
(candidate 2 above): `ZSTD_GPU_DEPTH` 2 -> 3; all per-batch state tripled
(d_window/h_staging/d_seq/h_nbSeq/d_blockMeta + per-slot events); the
ring-window slide source is `(buf+DEPTH-1)%DEPTH` (the batch that appended
last); the look-ahead gate is `inFlight < DEPTH` and staging looks ahead
`g + DEPTH*B`. G5 36/36; 256 MB rep/rnd roundtrips byte-exact; no new Xid
faults with a consistent build. Two significant findings came out of
validating it:

1. **Build process - partial rebuilds after a header change cause an ABI
   mismatch.** `libzstd.a` (the C wrapper, which reads `gpuMF->chunkMode`
   directly) and the `.cu.o` (zstd_gpu_shared) ended up compiled against
   different versions of `zstd_cuda_matchfinder.h` (arrays went [2] -> [3],
   shifting field offsets). The wrapper read `chunkMode` from the wrong
   offset: sometimes 0 -> the sync single-block path ran with stale pipeline
   state -> `addBlock` on a full batch -> "allocation failed" -> mid-frame
   fallback **freed the MF while device work was in flight** -> Xid 31 MMU
   faults (dmesg, `gpu_cpu_bench` pids) and poisoned-context errors. It
   masqueraded as a flaky race (one build failed 8/8 runs, the next passed
   10/10). **Lesson: after touching the matchfinder header, always rebuild
   both `make zstd` and `make zstd_gpu_shared` and relink the bench.** (The
   18:49 Xid 13/31 entries from llama-server pids are unrelated.)

2. **Pre-existing correctness bug, now root-caused: compressed output is
   non-deterministic.** 16 MB rep measured 1997-2418 B across runs on G25
   (consistent G26 build: 2006-2339); 1 MB rep 273-574; the CPU path is
   stable (1604/164). This supersedes the G25 block's "pre-existing
   small-input nondeterminism" note - it is not small-input-only, the 16 MB
   spread is ~20%. Root cause: the search's in-batch predecessor q1 =
   `d_sorted[j-1]` assumes rows are in position order; G23.2 made within-warp
   row order exact, but cross-warp slot order (atomicAdd completion) is
   still scheduling-dependent, so j-1 can be a *farther* same-hash position
   that still passes the `prevAbs < a` check - a different candidate per run.
   Verified: a build with q1 disabled is bit-identical across runs (16 MB rep
   7992880 six runs running; 1 MB rep 639433 four). But q1 cannot simply be
   dropped: without it, rep data falls back to the table candidate q2, whose
   age (~one batch = 2 MB) exceeds windowSize at L1, so the age check rejects
   it and the ratio collapses (7.99 MB vs ~2.2 KB). **q1 is load-bearing for
   ratio; the fix must make row order deterministic - a stable scatter
   (per-row rank) or re-introducing a sort - filed as G27.**

**The G26 overlap effect is not cleanly measurable while finding 2 stands**:
G25 and G26 throughput/csize distributions overlap (rep 616-897 vs
616-746 MB/s), and every single-sample baseline in these notes (including
the 011645 reference and the G25 +3.1% claim) is one draw from a flapping
distribution. The G25 synthetic probe still stands (the platform can
overlap copies and kernels); re-run the G25-vs-G26 comparison after G27.


**G27 status (2026-12-06, RTX 3060).** Finding 2 fixed: the counting
scatter is replaced by the stable LSD radix over the hash bits (warp-
aggregated local rank, pre-Volta quadratic fallback), so rows come out in
position order and q1 = d_sorted[j-1] is deterministic. Verified: output
bit-identical across runs (8/8 bench, 5/5 CLI 16 MB rep, 3/3 rnd, 256 MB
rep+rnd DET_OK + RT_OK byte-exact), G5 36/36 - and sm_61 verified on
DEVBOX0 (GTX 1050 Ti, CUDA 12.9): G5 36/36, determinism + roundtrip OK
(pre-Volta quadratic fallback works). Ratio recovered and better
than the CPU at every size (1 MB rep 423 -> 157 B vs cpu 164; 16 MB rep
2247 -> 1477 vs 1604; 256 MB rep 30900 -> 22597 vs 24644). Cost: ~30-45%
throughput (16 MB rep 873 -> 470 MB/s vs the pre-G25 baseline; the radix's
extra passes). G28 candidate: profile (ZSTD_GPU_PROFILE=1) and cut radix
cost (fuse hist into the previous scatter; fewer passes). The G25-vs-G26
overlap comparison can now be re-run cleanly (the flapping distribution is
gone): see doc/gpu_poc_notes.md G27.

**G28 status (2026-12-06, RTX 3060, HEAD `4e2e0f3ca`).** Profiling the G27
radix (ZSTD_GPU_PROFILE=1, 16 MB rep) put gpuRecordSlot on top: 0.76 ms/batch
(0.83 ms rnd) - a separate full re-read of the sorted array plus an expensive
inversion store on scattered slot patterns. G28 folds that inversion into the
last pass's scatter as gpuRadixScatterSlot: the scatter already knows each
element's sorted index (dst) and derives the position from the word's absPos
half via the block metadata (binary search + prefix, the same walk
gpuRecordSlot did), writing d_slot[t] = dst on the way out. The standalone
gpuRecordSlot kernel is gone. Verified bit-identical to the separate path
(microbench key diffs=0 slot diffs=0, rep and rnd), output bit-identical to
G27 (16 MB rep csize 1477, 3/3 runs), round-trips OK, G5 36/36, unit test
9/9. rep throughput ~470 -> ~550 MB/s. A second idea - fusing each pass's
histogram into the previous kernel (fillHist digit-0, scatter next-digit) -
was implemented and then REVERTED: it introduced output nondeterminism on
periodic data (compute-sanitizer flags a downstream gpuGreedy race but not
the radix kernels themselves, so the race is subtle and not yet root-
caused). The histograms stay standalone. Hist fusion is a G29 candidate.

sm_61 verified on DEVBOX0 (HEAD `8ae2c4707`): G5 36/36, determinism (rep
3/3, rnd 2/2) + roundtrip byte-exact, and the RTX 3060 (sm_86) frame is
bit-identical to the GTX 1050 Ti (sm_61) frame - same md5, csize 1483
both (gpu 1483 vs cpu 1609).

**G29 status (2026-12-07, RTX 3060 + DEVBOX0).** The digit-0 histogram is
fused into gpuFillHist (its per-block counts already describe pass 0's
layout, so the fusion is exactly right there); passes >= 1 keep the
standalone gpuRadixHist because a scatter's input layout differs from its
output layout (root cause of G28's "nondeterminism" - see doc/
gpu_poc_notes.md G29). gpu_sort_test.cu hardened (pattern fill, slot
inverse check, fused-vs-standalone hist check); 9/9. Net one hist launch
saved per batch (~0.11 ms at 16 MB), output-neutral: 5/5 runs to the
reference frame md5 889d4ac1..., csize 1483.

sm_61 verified on DEVBOX0 (HEAD `628a0205b`, driver 580.196.11):
G5 36/36, determinism (rep 3/3, rnd 2/2) + roundtrip byte-exact, frame
bit-identical to the sm_86 reference (md5 889d4ac1..., csize 1483 vs
cpu 1609), no new Xids. The dev box had been broken since 2026-12-06
(620.70.10 open-kernel-modules upgrade - Pascal-incompatible - plus a
reboot onto kernel 7.2.15 with no module built); repaired in place by
pinning the nvidia packages to 580.196.11-1 (last Pascal branch) and
rebuilding the proprietary DKMS for the running kernel. Recipe in
unsloth-tmp/DEV_MACHINE.md.

**G30 status (2026-12-07, RTX 3060 + DEVBOX0, HEAD `835f51ba8`).** Lever B
from the G30 profile (doc/gpu_poc_notes.md): the radix now runs
ceil(hashLog/9) LSD passes of <= 9 bits (ZSTD_gpuRadixPlan, widest first)
instead of ceil(hashLog/8) 8-bit ones, so hashLog 17-18 - levels 1-5 - sort
in TWO passes ({9,8} / {9,9}) instead of three. Any stable partition of the
same bits in consecutive LSB-first groups yields the identical final order,
so the frame is bit-identical by construction; kernels take digitMask/bins,
the scans launch with `bins` threads, and the scan scratch rows are maxBins
wide (16 MB each at hashLog 17-18, was 8). Verified: 16 MB rep --gpu -3
frame md5 889d4ac1... == the 3-pass reference (3/3 runs, csize 1483),
roundtrip + rnd 4 MB determinism OK, levels 1/5/9 OK, G5 36/36 (device 1),
gpu_sort_test 10/10 (adds the {9,9} case; 1-, 2- and 3-pass schemes all
covered). Measured (nsys, 16 MB rep): kernel time 2273 -> 2063 us/batch
(-9.2%), radix bucket 1632 -> 1365 (-267): the dropped pass saved hist 114
+ scatter 177 + scans ~89, the surviving 512-bin pass 0 costs back ~194
(scatter +59, scanL1 +93, fillHist +42); scatterSlot is unchanged within
noise (749 vs 784 - the scattered d_slot store dominates it, lever A).

sm_61 verified on DEVBOX0 (HEAD `835f51ba8`): gpu_sort_test 10/10 (the
pre-Volta O(T^2) rank path with the 512-entry s_digit), G5 36/36,
determinism (rep 3/3, rnd 2/2) + roundtrip byte-exact, frame bit-identical
to the sm_86 reference (md5 889d4ac1..., csize 1483), no GPU Xids. Note:
unit tests there need `-ccbin /usr/bin/g++-13` (CUDA 12.9 nvcc rejects
gcc > 14 headers).

**G31 status (2026-12-07, RTX 3060 + DEVBOX0, HEAD `e3a39ab68`).** Lever A
from the G30 profile - the scattered d_slot store (position-indexed 4-byte
writes, ~0.6 ms/batch of DRAM read-modify-write even fused into the last
pass): every pass's scatter now records its OWN permutation in INPUT order
(`d_perm{A,B,C}[inputIdx] = dst` through the scatter's own threads - fully
coalesced), and the search composes the chain, `j = permC[permB[permA[t]]]`
(nPasses <= 3 enforced at init; single pass uses permA alone). Two rejected
routes, recorded so they are not retried blindly: (1) recomputing j in the
search from the last pass's scan state - only locally derivable for a
single-pass radix, because a multi-pass rank runs over the INTERMEDIATE
layout, not position order (the unit test failed every multi-pass case
otherwise); (2) a sorted-order search (thread u reads the adjacent
d_sorted[u-1] as the row predecessor, eliminating the permutation entirely)
- radix did drop 1.64 -> 0.77 ms, but the search regressed 0.28 -> 1.21 ms
on row-strided window-prefilter reads and scattered d_cand writes: a net
LOSS (it stayed bit-identical, so the numbers are trustworthy). Measured
(nsys, 16 MB rep): kernel time 2063 -> 1546 us/batch (-25.0%); the
scatter+slot bucket ~950 -> 449 us (2 passes x 225), search 282 -> 316 us
(+34, the chain reads). Verified: sm_86 - rep frame md5 889d4ac1... == the
reference (3/3 runs, csize 1483), roundtrip + -t OK, level 9 deterministic
(2/2), G5 36/36 (device 1), gpu_sort_test 10/10 (check 2 now verifies the
chain invariant sorted[permC[permB[permA[t]]]] == key[t] across 1-, 2- and
3-pass cases). sm_61 verified on DEVBOX0 (HEAD `e3a39ab68`):
gpu_sort_test 10/10 (pre-Volta O(T^2) rank path), G5 36/36, rep 3/3
bit-identical to the sm_86 reference, roundtrip byte-exact, no GPU Xids.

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

## G34 : staging worker thread (negative result, reverted)

Hypothesis (from G33) : the host paces the pipeline at ~1.8 ms/batch vs
1.54 ms/batch of GPU compute, and the largest removable chunk of
main-thread work is the per-block staging memcpy (chunkSrc -> h_staging,
~12.7-17.8 us/block = ~200-285 us/batch). Move those copies onto a
dedicated worker so the batch-boundary critical path is encode + wait.

Implementation : a `stageW` worker in the match finder (header layout
change -> full rebuild); addBlock enqueues {src,dst,size} jobs, submit
barriers before the H2D that reads h_staging. Two variants tested :
(1) mutex+cond per job, (2) lock-free SPSC ring (atomic head/tail/doneSeq,
worker spin-then-park, futex only when parking). Kill switch
ZSTD_GPU_STAGE_THREAD=0 -> inline staging. Safety : enqueue points are
exactly where the inline memcpy ran, so the slot-reuse invariant is
unchanged (the worker writes strictly later, never earlier); the last
partial batch of a chunk is always submitted before the call returns, so
no job outlives the caller's buffer; resets drain defensively; free stops
the worker after the stream syncs, before any buffer it writes is freed.

Correctness (both variants) : bit-identical - 16 MB rep md5
889d4ac1... == baseline, 256 MB c51a6bff... x3 deterministic, rnd
8c16b120... x2, G5 36/36, roundtrips byte-exact; worker presence
confirmed (6 vs 5 threads). 

Measured (min-of-5, same session) :
- 256 MB rep -3 : mutex-ON 0.60 vs OFF 0.61 (neutral); lock-free-ON 0.64
  vs OFF 0.60 (worse). 16 MB : noise (0.29-0.35 vs 0.31-0.32; 16 MB is
  init-dominated - its staging is only ~8 batches ~ 2 ms).
- HOSTPROF : the staging memcpy ~12.7 us/block (OFF); the mutex enqueue
  ~14.9 us/block - as expensive as the copy it replaced; the lock-free
  stage phase 13.7 us (it also contains the amortized full-batch submit
  stageLookahead triggers). Host total/block ON 113.6 vs OFF 108.4 us.

Why negative - the premise was wrong. G33's "1.54 ms/batch GPU compute"
is the compute-only floor; the event-measured GPU phase total is
~1.78-1.85 ms/batch (radix 0.83, search 0.32, H2D 0.23-0.27, insert 0.19,
fillHist 0.18, greedy 0.04 - kernels ~1.56 + H2D/D2H). Host consumption
(~1.81 ms/batch) is balanced against that, not ahead of it by 285 us, so
removing host staging work only widens the host-GPU margin. The 256 MB
wall marginal is ~2.34 ms/batch = ~1.85 GPU busy + ~0.5 ms/batch of
boundary serialization OUTSIDE the MF call (wrapper sequence encode /
late H2D issue - matches G32's residual 4.3 ms gap per 8 batches). No
host-side staging change can touch that term.

Bonus findings : (a) per-job mutex+cond handoff costs ~15 us - any future
host/worker split here needs a lock-free ring or far more work per
handoff; (b) even the lock-free spin worker made 256 MB worse (~+40 ms
min) - at ~100 us/block arrival spacing, spinning + cache-line
ping-pong costs more than the 12.7 us copy it replaces. At this arrival
rate the copy is simply not worth threading.

Reverted (tree == 98b0a4d70), rebuilt, baseline md5 re-verified. Next
lever : the ~0.5 ms/batch boundary gap (G34-alt - nsys on 256 MB to see
what the GPU idles on between batches, plus the two one-off anomalies :
2.96 ms host burst between batches 3->4, 1.1 ms batch-1 H2D stall).
Then the radix kernel floor (G35).

## G34-alt (2026-12-07) : nsys trace of the boundary gap - root cause is the synchronous 8 MB input feed (diagnosis, no code change)

Method : nsys 2026.3.2 `-t cuda,osrt --sample=none` on `--gpu -3` of the 256 MB
rep file (on tmpfs), export to SQLite, correlate GPU activity (KERNEL/MEMCPY)
with host CUDA API (RUNTIME) and OSRT (fread). Output bit-identical to baseline
(c51a6bff...). 16 MB pilot used as a cross-check.

Findings :
1. GPU span 335.2 ms, busy 218.0 ms (65.0%), idle 117.2 ms. 128 batches of
   2 MB; median insert-to-insert cadence 1.81 ms; GPU busy 1.70 ms/batch.
2. Idle decomposes into 17.9 ms of init (pinned cudaHostAlloc ~15.3 ms + the
   first feed) + ~31 stalls of ~3.2 ms each (~99 ms).
3. The stalls are periodic : every 4th batch boundary = every 8 MB = once per
   FIO_GPU_FEED_SIZE chunk (programs/fileio.c:151). Stall cadence ~5.0 ms vs
   ~1.8 ms normal.
4. Each stall = a ~2.0 ms fread (OSRT, main thread; 8 MB from tmpfs at ~4 GB/s)
   + ~1.1 ms of host-side chunk-boundary work (zero CUDA API calls and zero GPU
   activity in that window - pure host, not further decomposed : chunk begin +
   first-batch staging + tail handling).
5. Mechanism : the driver feeds the MF 8 MB per ZSTD_compressStream2 call; the
   chunk pipeline can only run ahead on data the host already has. At a chunk
   end the MF is data-starved (only 4 batches exist per chunk), the CLI freads
   the next 8 MB synchronously, then spends ~1.1 ms of host work before the
   next chunk's first submit. DEPTH=3 cannot help : the next batch's bytes are
   not in memory yet.
6. The sustained feed need is 2 MB / 1.70 ms = 1.18 GB/s. tmpfs fread (~4 GB/s)
   is FASTER than that, but it is serialized - zero overlap with compute - so
   the full 2 ms lands on the critical path. On real storage the stall is worse
   (SATA ~0.5 GB/s) or similar (NVMe) : this is a harness+library property, not
   a tmpfs artifact.
7. Both known one-offs are explained : G33's "2.96 ms host burst between
   batches 3->4" = the first chunk-boundary fread+setup; the "1.1 ms batch-1
   H2D stall" = the initial feed (4.87 ms fread before batch 0) + allocations.
8. Cross-check : the 16 MB pilot (2 chunks) shows exactly ONE 5.2 ms stall at
   its chunk boundary, everything else 1.5-1.9 ms. G32's "residual 4.3 ms per
   8 batches" was the same phenomenon.

Levers (ordered) :
- G35 (new) : overlap the feed with compute - double-buffered prefetch of
  chunk k+1 while chunk k compresses (CLI reader thread, or async I/O). Hides
  the 2.0 ms fread; stall -> ~1.1 ms. Expected 256 MB wall 0.61 -> ~0.55 s,
  GPU busy 65% -> ~81%.
- G35b : keep the MF pipeline warm across ZSTD_compressStream2 calls (library:
  no per-call chunk reset; stage the next chunk during the current one's
  compute). Hides the remaining ~1.1 ms. Expected wall ~0.51 s, cadence ->
  ~1.84 ms/batch ~= the GPU busy floor; GPU busy -> ~92%.
- Note : simply enlarging FIO_GPU_FEED_SIZE only partially helps (read time
  scales with size; the asymptote is the feed bandwidth itself, serialized).
- The radix kernel floor (0.83 ms/batch, 45% of GPU busy - the old G35
  candidate) remains the next kernel-side target once the feed is fixed.

## G35 (2026-12-07) : double-buffered input feed prefetch - DONE, positive

Implements the G34-alt lever 1 : a reader thread in the CLI reads chunk k+1
while the GPU works on chunk k, hiding the synchronous FIO_GPU_FEED_SIZE fread
(~2.0 ms/chunk on tmpfs, more on real storage) that starved the GPU at every
8 MB boundary.

Implementation (programs/fileio.c, `FIO_FeedPrefetcher`) :
- Two feed buffers + reader thread; mutex+cond handoff per chunk (~15 us vs
  ~7 ms of chunk work - the G34 lesson applies per-block, not per-chunk).
- `_next()` waits for the filled buffer, hands the (fully consumed) other
  buffer back to the reader, and returns the chunk; a zero-size probe at EOF
  mirrors fillBuffer's EOF iteration; read errors re-throw EXM_THROW(37) on
  the calling thread; pthread_create failure degrades to the synchronous
  path; inputs fitting one feed chunk skip the thread; the buffers are
  independent of FIO_SyncCompressIO (consumeBytes skipped when active).
- Guarded by ZSTD_CUDA + POSIX (linux/apple/unix, not _WIN32) : default and
  Windows builds compile to the old code path (verified with the full CI
  warning set + -Werror, both modes). Kill switch ZSTD_GPU_FEED_PREFETCH=0
  forces the synchronous path (A/B in one binary).

Correctness : bit-identical ON==OFF on all three baselines - 16 MB rep
889d4ac1..., 256 MB rep c51a6bff... (x3 deterministic), 16 MB rnd
8c16b120...; roundtrips byte-exact (zstd -d + cmp); stdin pipe; 20 MB
partial-final-chunk; 8 MB single-chunk (thread skipped); G5 36/36; traced
output md5 == baseline.

Measured (RTX 3060, --gpu -3, min-of-5, same session) :
- 256 MB rep : 608 -> 549 ms (-9.7%); prediction was ~0.55 s. hit.
- 16 MB rep : 314 -> 318 ms - noise, as predicted (init-dominated, one
  boundary stall ~3 ms total).
- nsys (same method as G34-alt) : GPU span 335.2 -> 262.2 ms, busy
  65.0% -> 82.3% (predicted ~81%), idle 117.2 -> 46.4 ms. All 33 chunk freads
  now run on the reader thread; only the 2-3 stream-start reads (before any
  GPU work exists) do not overlap - one-off. Median batch cadence 1778 us
  vs the 1700 us GPU busy floor.

Remaining (G35b) : 31 boundary cadences still ~3.1-3.2 ms (were ~5.0) -
the ~1.3 ms/chunk of host-side chunk-boundary work (chunk begin + first-batch
staging + tail) is still serialized on the main thread. Keeping the MF warm
across ZSTD_compressStream2 calls (G34-alt lever 2) targets exactly that :
expected wall ~0.51 s, cadence -> ~1.84 ms/batch, GPU busy -> ~92%.
After that, the radix kernels (0.83 ms/batch, ~45% of GPU busy) remain the
fattest kernel target.

## G35b (2026-12-07) : primed next-input look-ahead - DONE, positive

G35's feed prefetch hid the fread, but the GPU still drained at every 8 MB
boundary (~1.3 ms/chunk of host work : chunk begin + first-batch staging +
tail handling). G35b hands the prefetcher's filling buffer to the library
(new ZSTD_CCtx_setGpuNextInput ; acquire/release ready + loaded-byte flags)
so the chunk pipeline's look-ahead stages the coming chunk's batches across
the current chunk's end - race-free and bit-exact, and ZSTD_gpuChunk_begin()
anchors chunkStartBlock correctly when blocks were staged early.

Measured (RTX 3060, --gpu -3, min-of-5, 256 MB rep) : prime ON 505 ms vs
prime OFF 545 ms (= G35 control ; 549 baseline) vs prefetch OFF 598 ms (=
G34 control ; 608 baseline). The -40 ms is 31 x ~1.3 ms : the predicted
boundary residual, removed. nsys : GPU busy 82.3% -> 90.5% (prediction
~92%), span 262 -> 230 ms, idle 46 -> 22 ms. Cumulative 608 -> 505 ms
(-17.0%). G5 36/36 ; bit-exact across all env toggles incl. the 20 MB
partial-final-chunk and stdin paths ; ZSTD_GPU_PRIME=0 is the exact G35
behaviour.

The ~0.51 s wall prediction : met (0.505). The feed and the chunk
boundaries are now both hidden ; the radix kernel floor (0.83 ms/batch,
~45% of GPU busy) is the next kernel-side target.

## G36 (2026-12-07) : fat radix CUDA blocks - DONE, positive, radix -21%

One CUDA block now covers 8 segments of 256 positions (E=8) instead of 1,
so the per-batch histogram rows shrink 2x (blockHist 2048 -> 1024).
Radix pipeline (hist+scans+scatter) 484.5 -> 383.8 us/batch (-21%), all
kernels -14.4%, event-profiler total 1127 -> 974 us/batch. G36b (fused
next-pass histogram) : negative, reverted - the fused version's extra
pressure cost more than the saved pass. Bit-identical. Details :
`doc/gpu_poc_notes.md` (G36).

## G37 (2026-12-07) : cand packing (d_cand 8 B -> 4 B/position) - DONE, positive, search -10%

The candidate cap word turned out to be write-only; dropping it halves
the candidate traffic (16 -> 8 MB/batch). Search 172.8/173.4 ->
155.4/155.6 us/batch (-10.2%), and the gain tracks the traffic cut
(~2.2 us/MB). Bit-identical. Details : `doc/gpu_poc_notes.md` (G37).

## G38 (2026-12-08) : insert off the critical path - DONE, positive, critical path -16.7%

gpuInsert moves to a side stream (event-ordered after the greedy launch;
every search waits on the *previous* buffer's insert), d_posHash becomes
per-slot (+32 MB), and both reset paths order the table memset after
in-flight inserts (reset-race loop 45/45). Compute-stream critical path
751.2 -> 625.9 us/batch (-16.7%); GPU span neutral at 256 MB (host-paced
there, as expected). Bit-identical. Details : `doc/gpu_poc_notes.md` (G38).

## G39 (2026-12-08) : CUDA_DEVICE_MAX_CONNECTIONS=1 by default - DONE, positive, init 200 -> 95 ms

The 256 MB wall was never the kernels : context creation (~200 ms, one
hardware channel per connection) dominated it. A one-line setenv at the
top of `ZSTD_cudaAvailable()` - the single CUDA choke point, before the
first CUDA call in the process; overwrite=0 so a user setting wins -
takes context init 200 -> 95 ms and the 256 MB wall 0.40 -> 0.29 s; all
kernels unchanged in nsys. Phase 4's A/B re-confirms the default in
effect (MC=32 measures 1.14-1.19 s on a contended device). Details :
`doc/gpu_poc_notes.md` (G39).

## G40 (2026-12-08) : gpuSearch table-load hoist (MLP) - NULL, reverted

Hoisting the independent `d_table[h]` load above the dependent perm chain
changed nothing (search 0.1558 -> 0.1554 ms/batch, noise) : nvcc already
schedules the independent loads, and ~2M threads hide the chain latency.
Lesson recorded - search is not load-issue-order-limited; attacking its
cost needs fewer or wider random reads. G40's prescribed fix
(perm-composition fusion) was analyzed and rejected first : the composed
map is scattered on one side of every order. Details :
`doc/gpu_poc_notes.md` (G40).

## G41 (2026-12-08) : gpuSearch drops the d_posHash read - DONE, positive, search -20%

Search's largest stream was a coalesced 16 MB/batch posHash read whose
value is recomputable from the prefilter's own window word; dropping it
takes search 156 -> 125 us/batch on rep (-20%), rnd 16 MB 462.8 -> 447.6
(-3.3%), batch total 1.822 -> 1.754 ms. Bit-identical. Details :
`doc/gpu_poc_notes.md` (G41).

## G42 (2026-12-08) : feed prefetch ring - DONE, positive, boundary oscillation killed

The 16 MB-period chunk-boundary gaps were a self-sustaining artifact of
the two-buffer feed : chunk k+1's fread (3.1 ms) is authorized only at
chunk k's handover, and it does not fit a fast 2.0 ms chunk - so every
other boundary paid it. A depth-3 ring (`ZSTD_GPU_PF_DEPTH`, =2 restores
G35 timing) takes the 256 MB rep GPU span 149 -> 131-133 ms, busy 80 ->
91%; untraced wall 0.348 s, bit-identical. Details :
`doc/gpu_poc_notes.md` (G42).

## G43 (2026-12-08/10) : persistent-GPU-server - DONE (phases 1-4), the context-init floor is gone

The per-process CUDA context init (~95 ms quiet, ~180 ms on this shared
box) is a floor no in-process path can remove. G43 hosts the context +
match finder in a daemon (`zstd_gpu_server`); clients stream blocks over
a Unix socket (shm memfd payloads >= 256 KB) and never initialize CUDA.
Phases : 1 mechanism proof (0.80 ms warm round-trip vs 228 ms cold init);
2a/2b daemon-hosted MF + library routing (`ZSTD_GPU_SERVER` +
`ZSTD_GPU_SERVER_SOCK`, both needed); 3a-3e keep-alive, shm chunks,
threaded multi-client daemon (64-session cap), zero-copy memfd feed
ring, idle VRAM release (`ZSRV_IDLE_SEC`). Phase 4 verified the final
HEAD : 24/24 bit-identity matrix + L19 + multi-frame + dictionary +
no-visible-device; G5 36/36 local and 36/36 remote; probe 4/4 with "0
CUDA calls" client-side; 256 MB md5 c51a6bff... local == remote (295 vs
334 ms wall). Floor measured : 64 KB rep 185 -> 8 ms (~22x), 1 MB rnd
172 -> 11 ms (~16x), daemon end-to-end 0.89-1.42x of CPU. Daemon + IPC
is against the upstream-friendly-API non-goal - this is the POC
extension, by design. Details : `doc/gpu_poc_notes.md` (G43 + phase 4).

## Build system status (2026-12-09) : Makefile + CUDA path repaired

Makefile CUDA builds : the `.cu` object clobber fixed, CUDA_HOME
detection, space-in-path now fails loudly instead of silently producing
an empty lib (use the CMake GPU build there), and warning hygiene. A
latent heap overflow on the `ZSTD_GPU_SYNC=0` synchronous fallback path
fixed (sequence buffer sized for `ZSTD_Sequence`, not
`ZSTD_GpuSequence`); the commit-CI Test step fixed (license wording,
`_GNU_SOURCE` under strict C). Details :
`doc/gpu_poc_notes.md` (Build system status).

## Coverage audit (2026-12-10) : the three stretch items, verified against the code

The stretch list above (streaming API, on-device dictionaries, LZDM/long-
range on the GPU) got a code + empirical audit at HEAD `6772fd3f6`. Method :
read the three GPU gates in `lib/compress/zstd_compress.c` (the
`buildSeqStore` hook ~3341, the one-shot `gpuChunk` pipeline ~4757, the
streaming bulk shortcut ~6440) and probe the built binary on
**compressible** content (~3 MB generated text, dict = first 150 KB).
Methodology note : the first probe round used base64-of-urandom content,
which is near-incompressible - CPU and GPU frames come out byte-identical
there even when the GPU is active, producing two false "GPU bypassed"
alarms (dictionary, plain -3). Every finding below is on compressible
content, with stderr captured.

Findings :

1. **Streaming (`ZSTD_compressStream*`) : GPU fires only through the bulk
   shortcut.** `ZSTD_compressContinue` hands the whole remaining input to
   `ZSTD_compressContinue_public` (into the one-shot chunk path) when
   `e_continue` + strategy fast/dfast/greedy + `blockSizeMax ==
   ZSTD_BLOCKSIZE_MAX` + no `targetCBlockSize` + no block splitter +
   `inBuffPos == 0` + output buffer >= `ZSTD_compressBound(remaining)`.
   The CLI satisfies all of it (it sizes the buffer with `compressBound`
   when `--gpu` is on), which is why every parity run to date passed.
   A caller with a smaller output buffer falls to the per-block path,
   which has **no GPU hook at all** (no `gpuMF` reference exists after the
   shortcut anywhere in the streaming loop) - silently CPU-only, and the
   GPU match finder created at ctx init (~2313) sits unused in that mode.

   **Correction (2026-12-10, during G44) : finding 1 is wrong.** The audit
   traced `ZSTD_compressStream_generic` only; the per-block path descends
   into `ZSTD_compress_frameChunk` -> `ZSTD_compressBlock_internal` ->
   `ZSTD_buildSeqStore`, where the GPU gate (~3341) *does* fire. Probed
   (4 KB output buffer, 3 MB compressible, lvl 3) : GPU frame 169,407 B !=
   CPU 93,097 B, round-trips, no warnings - small-buffer streaming runs the
   GPU **per block** (valid, at per-batch cost), not "silently CPU-only".
   The 1 MB acceptance matrix (36 cells) confirms : every GPU-eligible cell
   is GPU-active, level 19 cells CPU-identical, all round-trip. G44 item 3
   and its accept line below are updated accordingly; findings 2-5 stand.
2. **Dictionaries work with `--gpu`.** No dict gate in any of the three
   paths; dict content rides in the window prefix like normal input.
   Probed : `-3 -D dict --gpu` frame differs from the CPU frame
   (157,759 vs 86,913 B) and round-trips with `-D`. G35b prime/prefetch
   stays sequence-neutral. The earlier "dict silently bypasses the GPU"
   reading was probe artifact #1 above.
3. **`--long` + `--gpu` silently drops LZDM.** Neither GPU gate checks
   `ldmParams`; the wrapper (`zstd_cuda_matchfinder_wrapper.c`) has zero
   ldm references; and the `buildSeqStore` GPU hook returns before the
   `ZSTD_ldm_blockCompress` merge on the CPU path (~3416). Probed : GPU
   `--long -3` = 161,442 B vs GPU `-3` = 161,443 B - a header-only
   difference (window descriptor), match bodies identical, i.e. `--long`
   changes nothing but the frame header. CPU `--long -3` = 114,335 B, so
   LZDM is very much active without `--gpu`. Frames stay valid (round-trip
   OK) - the flag is a silent no-op on the GPU path.
4. **Levels 6+ and the exotic params are silent CPU, by design.** The
   strategy gate (fast/dfast/greedy only) sends lazy/btopt levels (`-19`
   probes : frames identical to CPU, no warning) and the
   `targetCBlockSize`/block-splitter combos to the CPU with no user
   notice. The code comments document this; the G8 one-time warning
   contract covers runtime failures only, so a user typing `--gpu -19`
   gets no signal at all.
5. CI green on `6772fd3f6` (the CMake `ZSTD_BUILD_GPU_SERVER` opt-in) :
   regression-test + short-tests-0/1 all pass.

## G44 (2026-12-10) : honest `--gpu` semantics - no silent no-op flags - IMPLEMENTED

Make every `--gpu` invocation either do GPU work or say so :

1. `--long` + `--gpu` : warn once ("LZDM is CPU-only; `--long` has no
   effect with `--gpu`") at CLI param resolution, or gate ldm out of the
   GPU path explicitly. Full support is G46.
   **As built : library-side** (`ZSTD_resetCCtx_internal`, once per
   process), condition `zc->gpuMF` live + `enableLdm == ZSTD_ps_enable` +
   strategy fast/dfast/greedy - strictly better than the CLI draft : API
   callers get it too, and a daemon-down fallback (CPU, LZDM works) correctly
   stays silent. Verified : `--long -3 --gpu` warns exactly once; `--long
   -19 --gpu` does not warn (btopt runs on the CPU, LZDM active).
2. Strategy/param combos that cannot use the GPU (levels 6+,
   `targetCBlockSize`, block splitter) : documented line in the `--gpu`
   help / `zstd -ll` output + `doc/gpu_poc_notes.md`, plus a verbose-mode
   note. Preference is doc + verbose over a warning : scripts legitimately
   mix flags, and the G8 warning budget should stay reserved for real
   failures.
   **As built : `-ll` does not exist in this CLI** (draft slip) - the help
   vehicle is `usageAdvanced`'s `--gpu` entry, now stating the full scope.
   fileio prints `-v` notes for non-eligible strategies (naming strategy +
   level) and for `--target-compressed-block-size`; the block splitter is
   API-only, documented in the `ZSTD_c_gpuMatchFinder` contract in zstd.h.
3. Streaming small-buffer callers : document the bulk-shortcut requirement
   (output buffer >= `compressBound`) as the supported streaming GPU mode.
   Per-block GPU is a per-batch-cost anti-pattern (the shortcut comment
   says why) and internal accumulation would change memory behavior; true
   small-buffer streaming GPU, if ever wanted, gets its own goal with
   numbers.
   **As built : premise corrected (see the finding-1 correction above).**
   Small-buffer streaming is not CPU-silent - it runs the GPU per block,
   valid frames, at per-batch cost. So item 3 is document + pin, not
   document + refuse : zstd.h and gpu_poc_notes describe both streaming GPU
   modes (bulk = preferred; per-block = valid but slow), and the suite pins
   per-block GPU (frame != CPU, round-trips, no fallback) with a device and
   inertness (frame == CPU) without one.
- **Accept :** a probe matrix over {plain, `-D`, `--long`} x {levels 1, 3,
  5, 19} x {file, stdin, streaming-small-buffer} shows no silent CPU path :
  every cell is either GPU-active (frame differs from CPU) or carries the
  documented notice (warning or verbose note or help text, per item 2);
  a test pins the small-buffer streaming behavior (valid frames, no GPU
  attempt); G5 suite 36/36 local + remote; all frames round-trip; docs
  updated. (The "no GPU attempt" clause is superseded by the finding-1
  correction : the pin asserts per-block GPU activity with a device and
  inertness without one.)
- **Accept results (2026-12-10, RTX 3070, 1 MB compressible, sb = 4 KB out
  buffer):** matrix 36/36 round-trip; 27 GPU-active (levels 1/3/5 x {plain,
  -D, --long} x {file, stdin, sb}); 9 CPU-identical (level 19 - carries help
  text + `-v` notes per item 2); 9 LZDM warnings (exactly the `--long` x
  GPU-eligible cells, once each); 0 spurious warnings at -19. Docs : zstd.h
  contract, gpu_poc_notes.md G44 section.
- **Commits :** G44.1 lib warning + zstd.h contract; G44.2 CLI notes +
  help; G44.3 tests/gpu_sb_probe.c; G44.4 suite cells; G44.5 docs + goals.
  G5 suite : run results recorded in the commit for G44.4/G44.5.
- **CI (2026-12-11) :** commit workflow red at e1161bc73 - the Test step's
  first command (`tests/test-license.py`, short-tests-0) scans tests/ and
  rejected the new G44.3 `gpu_sb_probe.c` ("Copyright not found! License not
  found!") : the file lacked the dual-license header every sibling carries.
  The rest of the series is invisible to the plain CI build (lib/CLI changes
  are inside `#ifdef ZSTD_CUDA`, zstd.h is comment-only, the suite skips
  itself without a CUDA build), so nothing else ran or failed. Fixed in
  6bf26796f with the same header block as fullbench.c & co (comment-only;
  license checker Pass + `gcc -fsyntax-only` OK) ; rerun fully green :
  short-tests-0/1 + regression-test + nightly. G44 closed.

## G45 (2026-12-10) : dictionary-aware GPU matching + on-device residency - REVISED 2026-12-11 - IMPLEMENTED 2026-12-11

**Premise correction (verified before implementation).** The G45 sketch
below assumed "dicts already work with `--gpu`" meant the GPU match finder
sees dict content and only the re-feed cost was left. Recon + measurement
correct that: **the GPU path never sees the dictionary at all**. `dict`
appears nowhere in the match finder, the wrapper, the remote transport, the
protocol, or the daemon, and on a 2 MB-dict / 2 MB-input run
(`zstd --gpu -3 -D dict.bin in.bin`) the frame is **bit-identical** to the
same input compressed with `--gpu` and no dict (749,355 B both, `cmp`
verified), while the CPU with the dict produces a different frame
(596,284 B vs 588,140 B no-dict). "Dicts work" means only that the frames
are valid (dictID handling, `-D` round-trip) - the GPU emits exactly the
frames it would emit without any dict, so `--gpu -D` silently forgoes every
dictionary match. There is therefore **no current re-feed path to skip**:
G45 is (1) dictionary-awareness in the match-finder interface and (2) the
residency that keeps the per-frame cost of (1) bounded.

**Revised design.**
1. *Capture*: the dict content the CPU actually loads (raw dict as-is, or
   the content section of a trained dict - never the entropy header, or
   offsets would address the wrong bytes) is recorded on the match state by
   `ZSTD_loadDictionaryContent`, the single funnel every dict-load path
   (CCtx, prefix, CDict creation, CDict attach via `dictMatchState`) passes
   through.
2. *Inject*: at frame start, once per frame (a per-MF flag cleared by both
   resets), `ZSTD_gpuMatchFinder_loadDict` stages the last
   `min(dictSize, windowSize)` bytes of the dict through the existing batch
   pipeline (addBlock + submit) before the frame's first block. Only the
   tail is injectable because the search's window-age check caps offsets at
   `windowSize` anyway - older dict bytes can never be matched. Positions:
   the dict occupies absolute `[0, inject)`, frame bytes start at `inject`,
   so `offset = a - qc` is exactly the decoder's offset in the
   `(dict || frame)` reference space; offsets stay `<= windowSize`, which
   the decoder accepts for dict frames (and `ZSTD_validateSequence`'s
   `offsetBound` confirms). The dict batch's own sequences are computed and
   discarded (the host never waits on that batchIdx); the table ends up
   holding dict positions, so the frame's first search finds dict matches.
3. *Residency (daemon)*: a new wire tag carries the dict tail to the daemon
   once per unique dict per session; the daemon caches it and a small
   reuse tag re-injects from the cache on every later frame reset, so the
   "N frames, one dict" case pays transfer once, not per frame. Client-side
   cache key: a dict-generation counter bumped at every dict mutation point
   (`loadDictionary_advanced`, `refCDict`, `refPrefix_advanced`, and the
   explicit-`dict` one-shot begins) plus (ptr, size) and a head/tail content
   fingerprint - exact for the load-once-reuse-many flows, and the
   fingerprint closes the free/realloc-same-address reload case.
4. *Memory*: no new device buffers - injection rides the existing ring
   window and table; the daemon adds one host-side cache buffer (<= the
   dict tail, <= 1 MB after the windowSize cap... in practice <= ZSRV dict
   payload). Documented in the per-session budget.

**Revised accept :**
- `--gpu -D` frames differ from `--gpu` no-dict frames on dict-like content
  (the dict is actually used) and beat the no-dict GPU frame on ratio;
  `-D` round-trip green; GPU frames remain deterministic (repeat runs
  bit-identical) and no-dict GPU frames stay bit-identical to pre-G45
  output (no regression for the 36-cell matrix).
- daemon == local bit-identical with a dict (the G43 invariant extended);
  G5 dict cells green local + remote.
- daemon benchmark, N frames x dict: per-frame wall time with residency
  (reuse) <= no-dict baseline + bounded inject cost, and measurably below
  the per-frame re-feed variant (A/B env toggle); numbers recorded here.
- device/host memory within the documented per-session budget.

**Plan (one commit each, pushed as they land):** G45.0 this correction;
G45.1 local dict-aware matching (capture + inject + hook sites);
G45.2 daemon transport (dict/reuse tags, cache, client key);
G45.3 G5 test cells (local + remote dict);
G45.4 benchmark + close (numbers recorded, marked IMPLEMENTED).

**Status : IMPLEMENTED (2026-12-11).** G45.0 b1fd9e727 ; G45.1 55f80dd33 ;
G45.2 ce0b8f488 ; G45.3 0fc625745 ; G45.4 = this entry + the G45 section of
doc/gpu_poc_notes.md (as-built design, caveats, full numbers). G5 suite :
**48 passed, 0 failed** with the daemon up - new local / sync / remote dict
cells (remote cell opt-in on a listening daemon socket ; the local cell
carries a premise guard : the dict must help the CPU frames first).
Accepts, as met :
- `--gpu -D` frames differ from and beat no-dict frames (suite cell :
  188 053 < 330 625 B ; CPU premise guard 1 082 < 259 924 B), `-D`
  round-trip green, frames deterministic, no-dict GPU frames bit-identical
  to pre-G45 output.
- daemon == local **bit-identical** with a dict (G43 invariant extended);
  multi-file single process : 1 full send + 31 REUSEs, all frames identical
  to their local counterparts ; daemon restart mid-run : REUSE misses fall
  back to full sends, frames still identical.
- benchmark (32 x 1 MB slice-assembled inputs, 1 MB dict, daemon, best of
  3) : no-dict 19.5 ms/frame ; dict **with residency 31.8 ms/frame** ;
  dict re-feed (32 processes) 44.5 ms/frame - residency saves 12.7 ms/frame
  (29%) ; dict overhead over no-dict +12.3 ms/frame = the bounded
  per-frame injection compute (scales with dict size, not frame size) ;
  ratio 5.32 MB vs 10.34 MB total (-48.6%). Memory : no new device
  buffers (injection rides the existing ring window + table) ; daemon adds
  one host cache <= the window-capped dict tail (<= 1 MB).
As-built deviations (detailed in the notes) : **no generation counter** -
the client cache is keyed by size + exact memcmp of the injectable tail
(exact by construction ; the CLI's fresh-CCtx-per-file makes a (ptr,size)
key useless) ; **no A/B env toggle** - process-splitting is the natural
A/B ; the prime helper lives in zstd_compress.c (ZSTD_CDict_s is private
to it) and resolves a third source - cdict->matchState - that the CLI's
byCopyingCDict path needs (found by the first verification run : frames
were still identical until it landed).

<details>
<summary>Original G45 sketch (kept for the record - premise corrected above)</summary>

Finding 2 closes correctness (dicts already work with `--gpu`); the
remaining stretch value is performance. The daemon keeps the CUDA context
alive across frames (G43), but each new frame re-feeds the dictionary
through the host path. Keep dict content resident on the device per daemon
session and skip the re-feed when the same dict is reused across frames -
the common "many files, one dict" case.
- **Accept :** daemon benchmark, N frames x 8 MB dict : per-frame wall time
drops measurably vs the current re-feed path; output stays bit-identical to
today's `--gpu -D` frames; G5 dict cells green local + remote; device
memory within the documented per-session budget.

</details>

## G46 (2026-12-10) : LZDM / long-range on the GPU - DONE as G57, on the host threads

Finding 3 is the one real functional gap in the stretch list. Make
`--long --gpu` actual long-range matching on the device : either a
device-side long-offset hash/search covering the `--long` window (pure-GPU,
preferred for the daemon model), or CPU-LDm candidates merged into the GPU
pipeline (hybrid; interacts with the `buildSeqStore` early-return and needs
care). Design note in `doc/gpu_poc_notes.md` first, then implementation.
- **Accept :** on content with matches beyond the default window, `--long
  --gpu` frames differ from non-long GPU frames and beat them on ratio;
  round-trip OK; daemon == local bit-identical; G5 `--long` cells green;
  the G44 warning (if shipped first) is removed.

Ordering note : G44 is cheap and makes G45/G46 benchmarks honest; G45 is
independent; G46 is the big kernel item and should land after G44's warning
so interim `--long --gpu` users are not silently misled.

## G47 (2026-12-29) : warp-level greedy walk - DONE, positive, real files 1.9x faster

Profiling real files instead of repeated text showed `gpuGreedy` as ~90% of
the GPU work. Numbers in `doc/perf_results.md` (G47).

## G48 (2026-12-29) : ratio on real files - DONE

Shorter matches, backward extension and repcodes : the size gap to the CPU at
-3 goes from +16.7% to +6.5% (`/usr/lib`) and +4.0% to +0.8% (`/usr/share`),
for 25-31% more time. Numbers in `doc/perf_results.md` (G48). Still open : the
GPU loses to the CPU's default multithreaded mode on wall time.

## G49 (2026-12-29) : segmented greedy walk - DONE, positive, -3 1.7x faster

Each block is walked as 8 parallel segments. The GPU no longer limits real
files; startup and the single-threaded host encoder do. Numbers in
`doc/perf_results.md` (G49). Next candidates : encoding on several host
threads, and the daemon's transport on real files.

## G50 (2026-12-29) : multithreaded host encoder - DONE, positive

The GPU context stays single (G8), its output is encoded by N threads. This
delivers the speed goal of G16 without sharing the match finder between
workers. `--gpu -3` passes the CPU's default (4 threads) on real files; `-1`
does not. Numbers in `doc/perf_results.md` (G50). Next candidates : the output
write on the driving thread, the ~0.17 s startup, and the ratio at -3.

## G51 (2026-12-30) : CPU start, writer thread, fallback fixes - DONE, positive

The CPU compresses the start of the frame while CUDA initializes. `--gpu -3` is
~25% faster than the CPU's default at 256 MB and ~40% at 1 GB; `-1` now passes
it at 1 GB. Fixes corrupt frames when the match finder cannot be created, and
when a context is reused at a lower level. Numbers in `doc/perf_results.md`
(G51). Next candidates : the GPU still idles ~25% of its phase, waiting for the
driving thread, and the ratio at -3.

## G52 (2026-12-30) : second hardware queue, eager submission - DONE, positive

~15% faster at 1 GB on the 3070 (6-8% on the 3060), about the same at 256 MB; -T1
pays ~0.03 s more startup. Frames unchanged. Numbers in `doc/perf_results.md`
(G52). Next candidates : `gpuGreedy` and the radix scatter (~70% of the GPU
time), sequence encoding on the host (~20% of the CPU time), and the ratio at -3.

## G53 (2026-12-30) : match lengths from the search, zero-copy sequences - DONE, positive

`gpuGreedy` 3x faster, ~10-14% less wall time at 1 GB on both cards. Frames
unchanged. Numbers in `doc/perf_results.md` (G53). Next candidates : 4-byte keys
in the second radix pass (3060), the driving thread's staging and output copies
(3070), and spending the 3070's idle GPU time on a better ratio at -3.

## G54 (2026-12-30) : better match selection - DONE, positive

Several candidates, lazy matching and repcodes on the GPU. The output is now
smaller than the CPU's at -1, and within -0.3% to +2% at -3 (was +0.7% to +6.7%),
for ~0-10% more time on the 3070 and up to ~30% on the 3060 at -3. Numbers in
`doc/perf_results.md` (G54). Next candidates : the 3060's scatter and search
(4-byte keys in the second radix pass), and a long hash like dfast's at -3.

## G55 (2026-12-30) : search in row order, 4-byte sort keys - DONE, positive

A third less GPU time on the 3060, and 16 candidates per position at no cost : the
output is now about the CPU's size at -3 (-0.9% to +0.1%) and 1-4% smaller at -1.
Numbers in `doc/perf_results.md` (G55). Next candidates : the insert at -5 on the
3060 (61 ms, one atomic per position), long matches (G46), and the CPU start,
whose part of the frame now compresses less well than the GPU's.

## G56 (2026-12-30) : insert and counts on the compute stream - DONE, positive

2-11% less wall time at 1 GB, most on the 3060 at -5, with two streams less. Frames
unchanged. Numbers in `doc/perf_results.md` (G56). The GPU is the limit on both
cards : search (45% of the 3060's time) and scatter (25%), both bound by memory.
Next candidates : long matches (G46), more history than one table entry per hash
from before the batch, and the CUDA startup hidden behind the CPU start (~0.15 s).

## G57 (2026-12-30) : --long with --gpu - DONE, positive

zstd's long-distance matcher on the host threads, next to the GPU, merged with its
sequences (the "hybrid" of G46). Smaller and faster than the CPU's `--long` on
ordinary files. Numbers in `doc/perf_results.md` (G57). Next candidates : skipping
the GPU for data that is nearly all long matches (`vers` : 0.31 s vs 0.12 s), and the
matcher itself, which is now the limit with --long.

## G58 (2026-12-30) : earlier start, shutdown in the background - DONE, positive

25-40 ms less per run at 256 MB, on both cards, for the same output. Numbers in
`doc/perf_results.md` (G58). What remains of the ends : ~160 ms of CUDA startup, hidden
behind the CPU start, and ~25 ms of its shutdown. Next candidates : search and scatter
on the 3060, and the long-distance matcher with --long.

## G59 (2026-12-30) : fewer scattered stores, less for the driving thread - DONE, positive

8-16% less wall time on the 3060, 0-7% on the 3070, for the same size (+0.1% at most).
Fixes corrupt frames after a frame abandoned with its next input announced (library
only). Numbers in `doc/perf_results.md` (G59). The 3070 now waits for the encoder
threads. Next candidates : those running dry at the end of each 8 MB chunk (~100 ms per
GB), ~45 ms of CUDA shutdown at the end, and entropy coding.

## G60 (2026-12-30) : no pause between chunks, faster conversion - DONE, positive

Up to 7% less wall time on the 3070, nothing on the 3060 (GPU-bound), same size. Fixes
hangs and crashes after Ctrl-C, and corrupt frames when the announced input does not come
(library only). Numbers in `doc/perf_results.md` (G60). Next candidates : the same pauses
between the CPU start's chunks, search and scatter for the 3060, and entropy coding.

## G61 (2026-12-30) : the search updates the table - DONE, positive

2-5% less wall time on the 3060, up to 7% on the 3070, same frames. Numbers in
`doc/perf_results.md` (G61), with five ideas that did not work : the kernels are close to
what this design allows. The search's scattered stores are still the 3060's largest cost.

## G62 (2026-12-30) : the GPU server on the library's pipeline - DONE, positive

With the daemon running, 256 MB take ~0.18 s at levels 1-5, about half of before and of
a run without it. Its frames are now those of a local run with ZSTD_GPU_CPU_START=0.
Fixes minutes-long runs at -T1 with little device memory. Numbers in
`doc/perf_results.md` (G62). Tested on the 3070 and 3060 only, from now on. Next
candidates : clients reading their input straight into the shared buffers (one copy
less), and starting the daemon on demand.

## G63 (2026-12-30) : clients read into the server's buffers - DONE, positive

Through the server, ~15% less wall time at 256 MB on the 3070 and 5% on the 3060, a third
less at 16 MB on the 3070. Same frames. Numbers in `doc/perf_results.md` (G63). Next
candidates : starting the daemon on demand, and the encoder threads, which are the limit
with 4 threads.

## G64 (2026-12-30) : ZSTD_GPU_SERVER=auto - DONE, positive

zstd --gpu starts the GPU server when it is needed, and the server leaves when it is idle :
half the time for 256 MB, a third for 64 MB, from the second run on. Off by default.
Numbers in `doc/perf_results.md` (G64). Next candidate : the encoder threads, which are the
limit with 4 threads.

## G65 (2026-12-30) : less work for the encoder threads - DONE, positive

A thread for the checksum, and literals collected and counted by the GPU when it has the
time : through the server 14-22% less wall time with 2 threads, 3-12% with 4 on the 3070,
nothing where the GPU is the limit. Same frames. Numbers in `doc/perf_results.md` (G65).
Next candidate : codes of the sequences from the GPU, for the same reason.

## G66 (2026-12-30) : several files in one command - DONE, positive

One CPU start, one set of buffers, and the GPU for files from 256 KB : 256 files of 1 MB
take 1.4 s instead of 4.4, and 0.8 s with the server (CPU : 4.4 s, 2.1 s with -T1). Numbers
in `doc/perf_results.md` (G66). Next candidate : overlapping the files - each one still
waits until the one before it is written.

## G67 (2026-12-30) : the next file starts while the current one is finished - DONE, positive

The look-ahead from one chunk to the next now also crosses the end of a file. 256 files of
1 MB : 1.05 s instead of 1.44, with the server 0.40 s instead of 0.84. Same frames. Numbers
in `doc/perf_results.md` (G67). Next candidate : files of 1 MB fill only half a GPU batch.

## G68 (2026-12-30) : small files - DONE, positive

256 files of 1 MB : 0.49 s instead of 1.06, with the server 0.25 s instead of 0.41. The GPU
has two files queued, the reader is further ahead, idle encoder threads take the next file's
jobs, and the CPU start is counted in thread time. Numbers in `doc/perf_results.md` (G68).
Next candidate : creating and writing the output takes 0.4 of the ~0.9 ms per file, on the
main thread.

## G69 (2026-12-30) : small output files are written on another thread - DONE, positive

With the server, 256 files of 1 MB : 0.18 s instead of 0.25 (3070). Ctrl-C no longer leaves an
incomplete output now and then, which it did before too. Numbers in `doc/perf_results.md`
(G69).

Measured afterwards on real disks (`doc/perf_results.md`, Real disks) : uncached input is limited by
the disk. Next candidate : have the kernel read the next ~16 files of a series ahead, ~1/3 less for
many uncached files.

## G70 (2026-12-30) : the next small files are loaded ahead - DONE, positive

Many small files that are not in memory : up to 38% less time on an SSD, 33% on a hard disk.
Numbers in `doc/perf_results.md` (G70).

## G71 (2026-12-30) : review of G66 to G70 - DONE

Nine problems found by reading, all in the code for several files, and fixed. See
`doc/perf_results.md` (G71).
