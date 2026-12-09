
# G42 STATE (persisted 2026-12-08, context exhausted mid-investigation)

## Mission
Close the remaining chunk-boundary GPU-idle gaps in the 256MB rep --gpu -3 run.
G39 measured 6 gaps / 6.0ms on a quiet machine. This machine is NOISY now
(2 other GPU tenants, 6.8GB+6.2GB used; fread slowed 2.0->3.1ms per 8MB).

## Trace findings (nsys, /tmp/g42_trace.sqlite, 149.3ms GPU span, 128 batches)
- GPU busy 119.2ms (79.9%), idle 30.1ms (20.1%). Median batch cadence 0.95ms.
- Per-batch GPU: fillHist 64us, radix 381, search 125, insert 111, greedy 46 (G41 numbers hold).
- 15 BIG gaps (~1.4-1.6ms each, ~21ms total) at a 16MB period (every 8 batches),
  13-16 SMALL gaps (~0.2-0.35ms) interleaved (offset 6 batches). 32 gaps total ~ 32 boundaries.
- BIG gap anatomy (main thread): [cond_wait 0.25-0.42ms for prefetch buffer]
  -> [~1.2-1.5ms PURE USER-SPACE void: no CUDA API, no OSRT>20us]
  -> [first submit of next chunk: streamWaitEvent + 3 memcpyAsync + 9 kernel launches].
  Just before the void: cudaEventSynchronize 726us (host waits GPU) -> 16x seq D2H (3.6us each) -> eventSync.
- Main thread tid 305687873062273; reader tid 305687873062297.
- Reader: 33 freads, median 3.18ms (was ~2.0ms in G34-alt era); reader cond_waits alternate
  ~3.0ms / ~0.05ms -> fread starts alternate ~6.2ms / ~3.2ms apart (avg 4.7ms = chunk period).
- Main cond_waits (buffer not ready): 13x ~0.25-0.42ms, every ~9.5ms (every 2nd chunk).
- Ring depth ZSTD_GPU_DEPTH=3 (6MB), B=16 blocks/batch (2MB), block=128KB. 16MB != ring.
- Chunk = 8MB = 4 batches (FIO_GPU_FEED_SIZE). 32 chunks. Gaps NOT at chunk-boundary batches
  (counts 20,28,36.. big = after batches 19,27,35 = EVEN-chunk ends; small after 25,33,41 = mid-chunk).

## A/B experiments (env vars, no rebuild; /tmp/gapsum.py summarizes; trace -o /tmp/g42_$1.sqlite)
- baseline:      span 159.5ms, 15 big(>1ms), tot 27.5ms
- PRIME=0:       span 164.9ms, 31 big, tot 35.6ms  -> prime absorbs ~16 boundaries, saves ~8ms
- PREFETCH=0:    span 210.4ms, 31 big, tot 87.3ms  -> sync fread fully exposed (~2.8ms/chunk)
- SYNC=1:        span 456.6ms, 32 gaps all ~0.7-1.0ms, tot 30.8ms, 0 big
  => big 1.4ms voids are PIPELINE-mode specific; sync-mode boundary cost is uniform ~0.9ms.

## Prime mechanics (read from zstd_cuda_matchfinder.cu:1869-1980)
- gpuChunk_stageLookahead: window = globalBlockIdx + DEPTH*B blocks ahead of processed block;
  extends into prime when upTo==chunkEndBlock AND primeReady==1 (atomic ACQUIRE).
- setGpuNextInput prime = buffer being filled (next chunk). Reader kicked at _next(k),
  fread 3.1ms; chunk k takes ~4.7ms -> prime ready ~1.6ms before chunk end: SHOULD make it
  every boundary, yet half don't. The 16MB (2-chunk) periodicity + alternating reader waits
  (3.0ms/0.05ms) suggest a kick-timing or parity effect in the prefetcher ping-pong. NOT yet explained.

## UNRESOLVED ANOMALY (must check first on resume)
Added temporary probe to sandbox programs/fileio.c (ZSTD_GPU_BOUNDARYDBG=1; marks feed/prime/
cs2/out/tail per CLI iteration; #ifdef ZSTD_CUDA; NOT committed). Copied to /tmp/zt-copy,
rebuilt `make -j16 ZSTD_CUDA=1 -C programs zstd` (exit 0). Then:
- Run produced NO [bdbg] lines on stderr AND output 24619 bytes (24.0 KiB)
  vs baseline 22.1 KiB (~22630 B, md5 c51a6bff590dd33be9c87f2a80e1567e documented).
- Verification commands whose output I could not see (context truncation):
    strings /tmp/zt-copy/programs/zstd | grep -c bdbg        (expect >=1 if compiled in)
    md5sum /tmp/g42_chk1.zst /tmp/g42_chk2.zst /tmp/g42_rep.zst  (chk1/chk2 = post-rebuild runs)
  Hypotheses: (a) fileio.o not actually recompiled/relinked (stale binary would also explain
  missing lines, but NOT the size change); (b) GPU init failed on those runs -> CPU fallback
  (would explain 24.0 KiB; but no fallback warning appeared in /tmp/bdbg.txt - only 1 line);
  (c) NONDETERMINISM - would be a serious regression, contradicts G-series bit-identity culture.
  CHECK: re-run baseline binary path, compare md5 vs c51a6bff; if it differs, bisect.
- NOTE: /tmp/g42_rep.zst (22.1 KiB, md5 c51a6bff...) was produced by the PRE-probe binary.

## Resume plan (in order)
1. Resolve the anomaly: `cd /tmp/zt-copy && git stash list; git diff --stat` (should show only
   fileio.c probe); rebuild cleanly: `make -j16 ZSTD_CUDA=1` (full, both lib+programs);
   run rep 256MB; md5 must equal c51a6bff590dd33be9c87f2a80e1567e and size 22.1 KiB.
   If mismatch WITHOUT probe env var -> real regression, stop and investigate.
2. With clean binary: ZSTD_GPU_BOUNDARYDBG=1 run -> per-iteration feed/cs2/out/tail split.
   The ~2.6ms boundary work (38.46->41.09 in trace) decomposes into: feed(wait for reader),
   cs2(library: chunk tail encode + chunk begin + first-batch staging), out(fwrite), tail(CLI).
3. If cs2 dominates -> instrument library side next (zstd_compress.c frameChunk entry/exit,
   wrapper ZSTD_buildSeqStore_gpu, ZSTD_gpuChunk_processBlock/waitBlock) to find the 1.2-1.5ms.
4. Fix hypotheses to test once void is identified:
   - reader kick parity/timing in FIO_FeedPrefetcher (fileio.c ~line 100-180): why does the
     reader wait 3.0ms on alternating chunks? If main kicks late (e.g., only at 2nd _next),
     prime arrives late every 2nd chunk -> big gaps at 16MB period.
   - The 0.25-0.42ms main cond_wait at big gaps = reader not done -> kick/fread late.
5. Revert the probe (git checkout programs/fileio.c in sandbox) before any commit; probe is
   diagnostic-only.
6. Per repo culture: commit each improvement separately with measurement evidence; docs in
   docs/ or release goals; keep frames bit-identical (md5 c51a6bff...) unless a change is
   intended and documented.

## Key files
- sandbox = git repo: /home/fredt/Documents/Unsloth Studio/Projects/gpu-zstd-4b0b2a35/sandbox (HEAD d8232fa62, G41)
- build tree: /tmp/zt-copy (clone of sandbox; fileio.c there = sandbox + probe)
- test input: /tmp/g32_rep256m.bin (256MB rep). Baseline out: 22.1 KiB, md5 c51a6bff590dd33be9c87f2a80e1567e
- traces: /tmp/g42_trace.sqlite (baseline), /tmp/gapsum.py (gap summarizer)
- probe output: /tmp/bdbg.txt
