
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

=== G42 UPDATE (session 2) ===
BUILD: nvcc NOT in default PATH. Build MUST be:
sh -c 'export PATH=/usr/local/cuda/bin:$PATH; cd /tmp/zt-copy && make -j16 ZSTD_CUDA=1 ZSTD_CUDA_ARCHS=native'
from ROOT. programs/Makefile includes lib/libzstd.mk; its CUDA block fires when which nvcc
succeeds (CPPFLAGS += -DZSTD_CUDA -I$(CUDA_HOME)/include; .cu obj into staticlib+archive;
ZSTD_CUDA_LDFLAGS := -lcudart -lstdc++ -lgcc_s). Without it, fileio.o/zstdcli.o compile WITHOUT
ZSTD_CUDA -> prefetcher+prime compiled out -> output 24619 B (78bb4087) instead of baseline.
THAT was the 22.1->24.0 KiB scare: NOT a regression. Correct binary verified:
md5 c51a6bff590dd33be9c87f2a80e1567e, size 22603 B. Never pass CPPFLAGS via env (conf-hash
change -> full lib recompile). Background builds: setsid+redirect; poll <120s/call.

PROBES (uncommitted, env-gated, zero cost off):
1. fileio.c: ZSTD_GPU_BOUNDARYDBG=1 -> per-iter feed/cs2/out/tail/total
   (UTIL_clockSpanMicro here takes ONE arg = elapsed-since).
2. zstd_cuda_matchfinder_wrapper.c: ZSTD_GPU_BDBG2=<us> -> buildSeqStore_gpu setup|gpu|post split.
3. zstd_compress.c: ZSTD_GPU_BDBG3=<us> -> per-block slow + frameChunk totals in
   ZSTD_compress_frameChunk (helpers g42now/g42thr before the function).
MEASUREMENTS (256MB rep, -3, 32x8MB; machine noisy, 2 other GPU tenants):
- CLI: feed med 2us, out ~0, tail ~1us. ALL boundary cost inside compressStream2
  (cs2 med 3850us; it1 cs2=97ms warmup). CLI/prefetch handoff NOT the void.
- Wrapper (200us): 98 slow calls; max setup 4us, max post 14us; slow part = gpu-wait
  segment (sum 31.9ms, normal sync; 15 calls >1ms = 15 big trace gaps).
- frameChunk (400us): 32 calls (1/iter, 64 blocks). EARLY totals: 2004,5069,2010,5099,2008,
  5057,1953,5079 then mixed => strict ~2.0/~5.1ms ALTERNATION (16MB period).
  Slow blocks: "blk 1" ~2.0ms on >=4 chunks; blk49 ~0.92ms x3.

MECHANISM (strong): self-sustaining 2-chunk oscillation. Reader fread=3.1ms/8MB (2.7GB/s;
G34-alt era 2.0ms - machine busier now). Fast chunk host time 2.0ms < 3.1ms fread. 2-buffer
protocol frees buffer only at _next(k); reader kicked then. On a fast chunk the NEXT chunk's
prime buffer is NOT ready when lookahead hits chunk end -> next chunk's batch 0 staged COLD at
start -> blk1 stalls ~2ms (GPU starved: 1.4ms host-compute/no-API void + waits) -> chunk SLOW
(5.1ms) -> slow chunk lets reader finish early -> prime ready -> next chunk FAST -> oscillation,
period 2 chunks = 16MB. Matches: 16MB-period gaps, alternating FC totals, PRIME=0 (all big),
SYNC=1 (uniform 0.9ms), alternating 6.1/3.1ms kick intervals. Unresolved: the 1.4ms pure-host
compute inside the void - re-profile after fixing oscillation.

FIX (chosen): 3-buffer feed prefetch ring in fileio.c FIO_FeedPrefetcher: reader 2 chunks ahead;
3.1ms < 2-chunk window -> prime ALWAYS ready -> no cold batch 0. Expect steady GPU-bound
~3.7ms/chunk (~119ms busy vs ~149ms span). Notes: pf buf[3], ready[3], loaded[3]; _next() takes
filled i, kicks reader for (i+1)%3; prime = buffer for chunk k+1. Verify md5 unchanged + G5 suite
+ nsys A/B.

TREES: sandbox HEAD=d8232fa62 (G41); dirty: fileio.c, wrapper.c, zstd_compress.c (probes only).
/tmp/zt-copy: same + correct CUDA build. Input /tmp/g32_rep256m.bin; baseline 22603 B c51a6bff.
Probe outputs: /tmp/bdbg1.txt /tmp/bdbg2.txt /tmp/bdbg3.txt; trace /tmp/g42_trace.sqlite.
NEXT: (1) 3-buffer ring; (2) rebuild+verify md5+no alternation; (3) nsys A/B; (4) G5 suite;
(5) revert-or-keep probes (HOSTPROF was kept as feature); (6) commit each change + push.

=== G42 COMPLETE (2026-12-08, session 3) ===
DONE, all six steps:
1. Ring implemented in FIO_FeedPrefetcher (fileio.c): depth-D ring (ZSTD_GPU_PF_DEPTH,
   default 3, 2=G35 timing for in-binary A/B; FIO_PF_MAXBUF=4). Protocol: seq/fillNext/
   kickTo/doneSeq counters; _next(k) waits doneSeq>=k, hands buf[k%D], primes (k+1)%D
   (clears its ready[] if fillNext<=k+1 so a stale fill is never exposed as prime),
   authorizes reader to k+D-1; reader clears ready[i] at pick-up, publishes loaded+ready
   (release) after fread, sets doneSeq under lock. Overwrite safety: buffer for k+D-1
   last held chunk k-1 (consumed; last look-ahead read ended 2 chunks ago).
2. md5 c51a6bff590dd33be9c87f2a80e1567e / 22603 B UNCHANGED. BDBG3: frameChunk totals
   7271(warmup) then uniform 3027-3254 us (was 2.0/5.1 alternating, mean 3.54). Oscillation dead.
3. nsys A/B (alternating, 2 each; /tmp/g42_ab2.py; traces /tmp/g42_d{2,3}_r{1,2}.sqlite):
   depth2 control span 160.1/148.8 ms busy 77.2/80.0% big(>1ms) 15/14 (26.9/21.0 ms);
   ring span 132.8/131.0 ms busy 89.5/90.9% big 1/1 (~2 ms = chunk-0 warmup fread).
   GPU busy ~119 ms both arms (same kernels).
4. G5 suite 36/36 (ZSTD_BIN=programs/zstd, /tmp/g42_g5.log, exit 0).
5. Probes: BOUNDARYDBG removed from fileio.c before commit; BDBG2/BDBG3 reverted in sandbox
   AND in /tmp/zt-copy (both trees clean of probes; zt-copy fileio.c == committed ring).
   Probe recipe documented in doc/gpu_poc_notes.md G42 section.
6. Committed + pushed to origin/dev:
   06f82cf37 programs: G42 ring (code)
   e989410ec docs: G42 result (gpu_poc_notes.md G42 section + superseded-note on G35;
   perf_results.md G42 section closing the post-G41 boundary-gaps target)

REMAINING TARGETS (post-G42): context-init floor ~0.10 s (driver-side per process;
only a persistent-GPU-server design removes it), chunk-0 feed gap (structural),
scatter 2x127 us, host tail ~0.05 s, G6 speed clause on periodic data.
Machine note: measurements above were on the NOISY machine (2 other GPU tenants).
On a quiet machine the ring should land near/below the G39 0.29 s wall.
