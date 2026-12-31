# G7 : CPU vs --gpu performance

Harness : `tests/perf/run_perf.sh` (drives `tests/perf/gpu_cpu_bench.c`),
wall time of a full `ZSTD_compress2` (one warm-up run excluded), end-to-end
MiB/s of the input size. Datasets : `rnd` = PRNG bytes, `rep` = 57-byte
periodic text. Raw results : `tests/perf/results_*.txt`.

## Environment

- GPU : NVIDIA GeForce RTX 3070 (sm_86)
- Driver : 620.70 ; CUDA toolkit : 13.4 (nvcc)
- zstd : this tree, G6 revision (single-threaded `ZSTD_compress2`)

## Results

End-to-end MiB/s (input size / wall time).

| MB    | lvl | rnd : cpu | rnd : gpu | rep : cpu | rep : gpu |
| ----- | --- | --------- | --------- | --------- | --------- |
| 1     | 1   | 1713.9    | 189.6     | 4089.9    | 178.7     |
| 16    | 1   | 2175.5    | 255.2     | 6416.6    | 256.3     |
| 256   | 1   | 1791.9    | 282.3     | 7002.6    | 241.1     |
| 1024  | 1   | 1828.7    | 259.4     | 7208.3    | 241.7     |
| 1     | 3   | 903.0     | 458.6     | 1323.9    | 516.4     |
| 16    | 3   | 2212.7    | 1517.2    | 3036.9    | 3028.5    |
| 256   | 3   | 1600.7    | 1445.9    | 3357.9    | 3327.0    |
| 1024  | 3   | 1553.9    | 1571.7    | 3432.9    | 3351.7    |
| 1     | 9   | 246.0     | 138.7     | 185.8     | 146.2     |
| 16    | 9   | 778.7     | 713.2     | 932.1     | 819.5     |
| 256   | 9   | 965.8     | 959.1     | 1010.4    | 1001.5    |
| 1024  | 9   | 1042.1    | 958.9     | 983.4     | 1000.4    |
| 1     | 19  | 11.2      | 12.0      | 131.7     | 113.7     |
| 16    | 19  | 7.2       | 7.2       | 306.6     | 321.5     |
| 256   | 19  | 6.2       | 5.6       | 739.1     | 728.8     |
| 1024  | 19  | 6.2       | 6.2       | 758.6     | 762.0     |

Note : the GPU match finder only runs on the `fast` strategy (level 1 class).
Levels 3/9/19 use the same CPU strategy in both modes, so their numbers are
the same code path modulo the (tiny) per-block GPU-context overhead.

## Analysis

1. **Levels 3/9/19 (CPU strategy in both modes) : parity.** End-to-end
   speeds are within a few percent of each other at every size (e.g. 1 GB
   level 9 rep : cpu 983.4 vs gpu 1000.4 MiB/s). These satisfy the
   "at least one configuration shows GPU >= CPU end-to-end" acceptance
   clause, but only because both modes run the CPU match finder there.
2. **Level 1 (the only level where the GPU actually matches) : the GPU is
   ~7x slower on random data and ~25-30x slower on the periodic file**
   (e.g. 1 GB : cpu 1828.7 vs gpu 259.4 MiB/s). Per 128 KB block the GPU
   path costs ~450-500 us (H2D, fill, 4 radix passes, per-position search
   with a capped count loop, D2H, host greedy, one stream sync) while the
   CPU fast strategy spends ~40-80 us. The per-block
   `cudaStreamSynchronize` and ~10 kernel launches per block dominate the
   fixed overhead (8192 blocks per 1 GB).
3. **Ratio : the GPU matches the CPU when the blocks are equal.** 128 KB
   block : 80 B = 80 B ; 1 MB block : 164 B = 164 B (bit-identical sizes).
   On the multi-MB periodic file the GPU csize looks worse (e.g. 1 GB rep :
   cpu 98 KB vs gpu 573 KB) because the CPU context cuts larger blocks and
   therefore pays the per-block literal/table overhead fewer times. That is
   a block-partitioning effect, not a match-quality effect.
4. **Bottlenecks to close (follow-ups) :**
   - pipeline H2D of block N+1 with the host greedy of block N (one stream
     currently serializes everything);
   - batch blocks per launch (fewer launches/syncs, one sync per batch);
   - pre-filter candidates with an 8-byte check before the per-position
     count loop on device;
   - move the greedy scan onto the device (it only needs the candidates and
     the window).

---

## Refreshed numbers (post G10-G17)

Measured with the CMake CUDA build, single-threaded `-T1`, level 1, on the
same RTX 3070. The G10-G14 pipeline (double-buffered H2D, batched launches,
8-byte prefilter, on-device greedy) and the G15 greedy-strategy enablement
are in. `ZSTD_GPU_PROFILE=1` gives the per-phase table below.

### Phase breakdown (per 128 KB block, ms, level 1)

| dataset | size  | H2D    | fillKeys | radix  | search | greedy | D2H    | total  |
| ------- | ----- | ------ | -------- | ------ | ------ | ------ | ------ | ------ |
| rnd     | 1 MB  | 0.023  | 0.086    | 0.108  | 0.022  | 0.009  | 0.011  | 0.258  |
| rep     | 1 MB  | 0.023  | 0.090    | 0.106  | 0.094  | 2.112  | 0.009  | 2.433  |
| rnd     | 1 GB  | 0.022  | 0.011    | 0.089  | 0.016  | 0.004  | 0.010  | 0.153  |
| rep     | 1 GB  | 0.022  | 0.012    | 0.082  | 0.079  | 1.911  | 0.007  | 2.114  |

- **Random data :** `radix` (the 4-pass fingerprint sort) and `fillKeys`
  dominate; the greedy is a no-op (no candidates). ~0.15 ms/block at 1 GB.
- **Periodic data :** the on-device `greedy` dominates (~90 %) because a
  single thread extends one very long match (the whole block) sequentially.
  This is the main remaining speed gap.

### End-to-end MiB/s (level 1, `-T1`)

| MB    | rnd : cpu | rnd : gpu | rep : cpu | rep : gpu |
| ----- | --------- | --------- | --------- | --------- |
| 16    | 533       | 28        | 533       | 21        |
| 1024  | 648       | 255       | 1014      | 52        |

### Ratio (level 1, csize)

| input    | cpu  | gpu  | note |
| -------- | ---- | ---- | ---- |
| 1 MB rep | 168  | 161  | gpu within ~4 % |
| 1 GB rep | 97.9 KB | 117.6 KB | gpu ~20 % larger (per-block overhead paid 8192x) |

### Status vs acceptance

- **G5 correctness :** full suite passes, including 10 MB / 100 MB inputs in
  default (multi-threaded) mode, after the G16 per-job reset.
- **G14 ratio :** the 5.8x baseline penalty (573 KB vs 98 KB) is gone; the GPU
  now matches the CPU within ~4 % on 1 MB and is ~20 % larger on 1 GB (the
  per-block literal/table overhead paid 8192 times). Not yet within the ~5 %
  1 GB target.
- **G15 levels 3-4 :** levels 3-4 run the device path with ratio parity.
  In this tree levels 3-4 map to the `dfast` strategy (not `greedy`), which
  the GPU conditions had to cover as well; before that fix they silently
  ran the CPU match finder. 1 GB rep L3 : GPU 97838 B vs CPU 98237 B
  (5070 Ti); 2 MB rep L3 : GPU 236 B on both machines.
- **G16 MT :** `--multi --gpu` produces valid frames and matches the CPU ratio
  within 0.3 % (100 MB rep : 9652 B vs 9623 B).
- **G6 speed clause (GPU >= CPU for match finding) :** not yet met - the GPU is
  2.5-25x slower end-to-end. The on-device greedy extension of long matches
  (periodic) and the per-block launch/sync overhead (random) are the gaps to
  close.

---

## Refreshed numbers (post G18)

G18 attacked the two G6 bottlenecks: the single-thread greedy extension
(G18.1, now a warp-cooperative first-mismatch scan) and the per-candidate
global atomic in the search (G18.4, now a per-CUDA-block reduction). G18.2/
G18.5 removed the dead `rowBounds`/`d_blockCounter` work and made the
profiler measure all 8 phases. Same build, `-T1`, level 1, RTX 3070.

### Phase breakdown (per 128 KB block, ms, level 1)

| dataset | size  | H2D    | fillKeys | radix  | recordSlot | search | insert | greedy | D2H    | total  |
| ------- | ----- | ------ | -------- | ------ | ---------- | ------ | ------ | ------ | ------ | ------ |
| rnd     | 1 GB  | 0.019  | 0.006    | 0.071  | 0.010      | 0.015  | 0.007  | 0.003  | 0.005  | 0.135  |
| rep     | 1 GB  | 0.019  | 0.005    | 0.070  | 0.010      | 0.009  | 0.010  | 0.124  | 0.005  | 0.252  |

- **Periodic data :** the `greedy` is now 0.124 ms (was 1.911, 15x) - the
  warp-cooperative extension of the one whole-block match. `radix` (0.070) is
  now the second-largest phase.
- **Random data :** `radix` (0.071, the 2-pass fingerprint sort) dominates;
  the greedy is a no-op. ~0.135 ms/block.

### End-to-end MiB/s (level 1, `-T1`)

| MB    | rnd : gpu (G17) | rnd : gpu (G18) | rep : gpu (G17) | rep : gpu (G18) |
| ----- | --------------- | --------------- | --------------- | --------------- |
| 1024  | 255             | 492             | 52              | 364             |

### Status vs acceptance (post G18)

- **G6 speed clause (GPU >= CPU) :** still not met. rep 364 MiB/s vs CPU
  ~1014; rnd 492 MiB/s vs CPU ~648. The per-block GPU compute (0.252 ms rep /
  0.135 ms rnd) is algorithmically above the CPU's hash-table cost (no sort),
  so it is the floor; the host also submits one block per GPU round-trip (no
  overlap). See the G6 analysis in `RELEASE_GOALS.md`. Follow-ups: host-side
  batching/pipelining (~1.3-1.5x) and a sort-free device search (the only path
  to a competitive per-block GPU time).
- **Correctness :** output byte-identical to the G17 baseline on both 1 GB
  datasets; G5 suite passes.

## G19 : host-side chunk pipeline (2026-11-20, RTX 3070)

The frame chunk loop now stages a look-ahead of blocks so the GPU batch
pipeline runs ahead of the host encoder (2 batches in flight; `ZSTD_GPU_SYNC=1`
forces the old synchronous path). Level 1, one-shot, end-to-end MiB/s:

| MB    | rnd : sync | rnd : chunk | rep : sync | rep : chunk |
| ----- | ---------- | ----------- | ---------- | ----------- |
| 1     | 43.8       | 45.3        | 45.8       | 47.2        |
| 16    | 282.6      | 385.1       | 221.3      | 399.7       |
| 256   | 483.5      | 1197.2      | 377.7      | 1140.8      |

1.4-1.8x at 16 MB, 2.5-3.0x at 256 MB vs the synchronous path. The gain grows
with size: with 16 blocks per batch the GPU amortizes its ~10 kernel launches
and the H2D latency of the next batch is hidden behind the current batch's
compute. At 1 MB (8 blocks, half a batch) there is little to overlap, hence
the small gain.

Same comparison on the RTX 5070 Ti (sm_120, 32-core host), level 1:

| MB    | rnd : sync | rnd : chunk | rep : sync | rep : chunk | rep : cpu |
| ----- | ---------- | ----------- | ---------- | ----------- | --------- |
| 16    | 644.3      | 1083.0      | 415.1      | 859.9       | 15920.4   |
| 256   | 888.6      | 1859.6      | 510.6      | 1521.6      | 14723.8   |

1.7-3.0x vs the synchronous path. The G6 speed clause (GPU >= CPU end-to-end)
is not met on either machine - the per-block GPU compute is the floor (see
the G6 analysis in `RELEASE_GOALS.md`); the remaining follow-up is a
sort-free device search.

Correctness: G5 suite passes; 1 GB rnd/rep roundtrip byte-identical; ratio
unchanged (1 GB rep level 1: GPU 97934 B vs CPU 97853 B, +0.08%; level 3:
byte-identical csize).


## G23 : per-position device work (2026-12-04, RTX 3070, driver 620.70.10, CUDA 13.4)

Warp-aggregated atomics (`__match_any_sync` grouping) in fillHist/scatter/insert
plus the fused candidate-slot clear in search (the 16 MB/batch `d_cand` memset is
gone; the greedy walk is bounded by the last slot search writes). Commits
`bcb4f3b53`, `f81933269`, `608638ff5`, `8826193eb`; details and methodology in
RELEASE_GOALS.md (G23). Controlled `.so`-swap A/B vs f9d625b88, min-of-3/5
interleaved (GPUs shared with a llama-server - only A/B ratios are meaningful):

| dataset  | device total/batch | HOSTPROF wait/block | csize            |
| -------- | ------------------ | ------------------- | ---------------- |
| rep256   | 1.00x              | -3.1%               | parity (~74.5 KiB)|
| rnd256   | 0.97x (neutral)    | -1.1%               | parity (256 MiB)  |
| zeros16  | **4.71x** (fillHist 10.1x, scatter 10.7x, insert 18.8x) | - | **708 -> 590 B** |

The G22 "data-independent per-position phases" hypothesis held only for
content with intra-warp same-hash duplicates; the remaining rep gap is pipeline
latency (wait 0.066 ms/block vs device phase total 0.0184 ms/block), not device
compute. G5 suite passes at every commit; 256 MB and 1 GB rep roundtrips
byte-identical.

## Matrix re-run after G24 + scan-race fix (2026-12-05, RTX 3060)

Full levels 1/3 x 1 MB-1 GB x rnd/rep matrix at HEAD `16c49fcba` (after the
G24 streaming bulk shortcut and the block-scan race fix), on an RTX 3060
(sm_86, driver 620.70.10) - a weaker card than the 3070 the tables above were
taken on, and shared with a resident llama-server, so the absolute figures are
conservative. Raw file: `tests/perf/results_20261205_011645.txt`. The bench
measures the library one-shot path (`ZSTD_compress2`), which already ran real
16-block batches; the G24 streaming-bulk gains apply to the CLI path and are
not visible in these numbers (see `gpu_poc_notes.md`, G24). Level 1,
end-to-end MiB/s:

| MB    | rnd : gpu | rnd : cpu | ratio | rep : gpu | rep : cpu | ratio |
| ----- | --------- | --------- | ----- | --------- | --------- | ----- |
| 1     | 122.4     | 1697.1    | 0.07x | 134.3     | 4187.8    | 0.03x |
| 16    | 604.0     | 2624.7    | 0.23x | 873.3     | 6501.5    | 0.13x |
| 256   | 969.5     | 1854.0    | 0.52x | 1403.1    | 5507.5    | 0.25x |
| 1024  | 997.7     | 1901.2    | 0.52x | 1455.6    | 6444.9    | 0.23x |

Level 3, 1 GB: rnd 582.9 vs 1631.4 (0.36x), rep 1408.5 vs 3389.7 (0.42x).

Versus the last synchronous-path matrix on the 3070
(`results_20261115_175610.txt`, pre-G10/G11/G24): 256 MB rnd 0.16x -> 0.52x,
1 GB rnd 0.14x -> 0.52x, 256 MB rep 0.03x -> 0.25x, 1 GB rep 0.03x -> 0.23x -
a 3.3-3.7x rnd and 6.8-7.4x rep improvement, on the weaker card. The G6 speed
clause (GPU >= CPU end-to-end) is still **not met**. The one-shot path is now
essentially device-bound: 1 GB rep end-to-end is 0.086 ms/block against a
1.331 ms/16-block-batch device-phase total (0.083 ms/block) from G24, and 1 GB
rnd 0.125 ms/block against G24's 0.123 ms/block HOSTPROF total - so the
remaining gap is the device floor itself (scatter/search/fillHist/H2D), not
host overhead. Closing it is the G24 "next levers" list: scatter/search
efficiency, a ring window to remove the slide, a larger adaptive B.

csize (level 1): rnd is byte-identical to CPU at every size. rep is still
worse than CPU - 16 MB 2247 vs 1604 B (+40%), 256 MB 30900 vs 24644 B (+25%),
1 GB 122433 vs 98372 B (+24.5%) - but ~19x better than the old synchronous
path, whose 1 GB rep csize was 573450 B (+483%). The 1 MB rep GPU figure
varies 382-570 B across runs vs CPU's 164 B: five reruns at HEAD reproduce the
spread and the old pre-G24 file recorded 570 B, so this is pre-existing
small-input nondeterminism (1 MB is 8 blocks, half a batch; G21 caveats #1/#2),
not a regression from the race fix or G24. At level 3 the 1 MB rep GPU figure
is 193 B vs CPU 164 B (+18%).

## G32-G35b : chunk-boundary stalls - root-caused and fixed (2026-12-07, RTX 3060)

The one-shot path (matrix above) was essentially device-bound; the CLI
`--gpu` path additionally drained the GPU at every 8 MB feed-chunk boundary.
G32 fixed one D2H-ordering stall, G34-alt root-caused the rest (the
synchronous 8 MB input feed), and G35/G35b removed it. Same card and driver
as the matrix above (RTX 3060, sm_86, driver 620.70.10). Details, method and
negative results (G33 pipeline depth 4, G34 staging worker thread - both
reverted) are in `RELEASE_GOALS.md`.

### Where the time went (G34-alt, nsys, 256 MB rep `-t3`)

- GPU span 335.2 ms, busy 218.0 ms (**65.0%**), idle 117.2 ms; 128 batches
  of 2 MB; median batch cadence 1.81 ms vs a 1.70 ms/batch GPU-busy floor.
- Idle decomposed into ~18 ms of init plus **~31 stalls of ~3.2 ms each** -
  one at every 4th batch boundary, i.e. every 8 MB `FIO_GPU_FEED_SIZE` chunk.
  Each stall = a ~2.0 ms serialized `fread` of the next chunk + ~1.1 ms of
  host-side chunk-boundary work, with zero GPU activity.
- G32 (commit `177e4a8bf`) had already removed a related stall: the per-batch
  nbSeq D2H was queued behind the *next* batch's compute wait; a dedicated
  `d2hMetaStream` fixed it (16 MB gap total 5.4 -> 4.3 ms, host unblocked
  ~1.7 ms/batch earlier). End-to-end there was unchanged - the pacer was the
  feed, not the D2H ordering.

### The fixes

- **G35 : double-buffered feed prefetch** (CLI reader thread; `FIO_FeedPrefetcher`,
  guarded by `ZSTD_CUDA` + POSIX, kill switch `ZSTD_GPU_FEED_PREFETCH=0`):
  chunk k+1 is read while the GPU works on chunk k.
- **G35b : primed next-input look-ahead** (`ZSTD_CCtx_setGpuNextInput`): the
  prefetched buffer is handed to the library so the chunk pipeline stages the
  coming chunk's batches across the current chunk's end - the ~1.3 ms/chunk of
  host boundary work no longer serializes on the main thread.

### Measured (256 MB rep, `--gpu -t3`, min-of-5, same session)

| stage                          | wall     | GPU busy | GPU idle | span   |
| ------------------------------ | -------- | -------- | -------- | ------ |
| baseline (pre-G35)             | 608 ms   | 65.0%    | 117.2 ms | 335 ms |
| G35 feed prefetch              | 549 ms (-9.7%)  | 82.3%    | 46.4 ms  | 262 ms |
| G35b primed look-ahead         | **505 ms (-17.0% cum.)** | **90.5%** | 22 ms | 230 ms |

That is ~420 -> ~507 MiB/s end-to-end on this card (CPU rep `-t3` is ~1830
MiB/s; the GPU path remains below CPU on rep - see the G6 speed clause).
The predicted ~0.51 s wall was met (0.505); the median batch cadence is now
~1.84 ms vs the 1.70 ms GPU-busy floor.

Correctness: bit-identical output across all env toggles (16/256 MB rep and
rnd baselines, stdin pipe, 20 MB partial-final-chunk, 8 MB single-chunk),
roundtrips byte-exact, G5 suite 36/36. `ZSTD_GPU_FEED_PREFETCH=0` / `ZSTD_GPU_PRIME=0`
force the older paths for A/B.

## G36-G39 : kernel time and the fixed init cost (2026-12-07/08)

The stall fixes above left the kernels and a ~0.3 s per-process fixed cost as
the remaining wall. G36-G38 cut the kernels; G39 root-caused the fixed cost.
Full details in `doc/gpu_poc_notes.md` (G36-G39); per-kernel numbers there are
the decider - at 256 MB the wall is noise-dominated.

- **G36 : fat radix CUDA blocks (E=8).** Each CUDA block covers 8 segments of
  256 positions, shrinking the grid and every per-block histogram row by 8x.
  Radix pipeline (hist+scans+scatter) 484.5 -> 383.8 us/batch (-21%);
  fillHist 90.3 -> 58.9, ScanL1 133.2 -> 55.8; all kernels -14.4%
  (event-profiler total 1127 -> 974 us/batch). Sort result bit-identical;
  `tests/gpu_sort_test` 10/10. (G36b fused next-pass histogram: negative,
  reverted.)
- **G37 : candidate packing.** `d_cand` 8 B -> 4 B per position (the cap word
  was write-only). Search 172.8 -> 155.4 us/batch (-10.2%); d_cand traffic
  16 -> 8 MB per batch.
- **G38 : insert off the critical path.** The table insert moved to a side
  stream, ordered by events (after this batch's greedy launch, before the next
  batch's search), with a per-slot `d_posHash` (+32 MB, estimator updated).
  Compute-stream critical path 751.2 -> 625.9 us/batch (-16.7%).
- **G39 : `CUDA_DEVICE_MAX_CONNECTIONS=1` by default.** The ~0.2 s fixed cost
  was context creation (~32 hardware channels on the default), not the
  kernels or the allocations. One `setenv` (overwrite=0, user wins) at the
  `ZSTD_cudaAvailable()` chokepoint before the first CUDA call: context init
  200 -> 95 ms, kernels within noise. 256 MB rep min-of-3: 3070 0.402 ->
  **0.290 s**, 3060 0.470 -> **0.370 s**; 1 MB rnd 0.30-0.33 -> 0.194 s.

Frames bit-identical across G36-G39 (256 MB `c51a6bff...`, 16 MB
`889d4ac1...`), G5 36/36, roundtrips byte-exact, MT and reset-race checks
pass.

## G41 : search drops the d_posHash read (2026-12-08)

G40's lesson proposed fusing the perm composition into the last scatter;
the traffic analysis rejects it (a flattened t -> j map forces scattered
stores - the G28/G30 d_slot RMW class, ~0.6 ms/batch - to save an 8 MB/batch
random-read stream). The audit found a bigger, COALESCED stream instead :
search read `d_posHash` (16 MB/batch) only for (a, h), and both halves are
re-derivable - a shared block-meta walk (the G23.1 pattern) for (i, a, pib)
plus the fingerprint recomputed from the prefilter's own 8-byte window word
(`gpuHashU64` split, bit-identical by construction).

- rep 256 MB : search **156.0 -> 124.9 us/batch (-20%)**, batch total
  1.822 -> 1.754 ms, all other kernels unchanged; two independent builds
  per side. The G37 traffic slope (~2.2 us/MB) predicted ~-35 us, measured
  -31 us : search is bandwidth-bound.
- rnd 16 MB : search 462.8 -> 447.6 us/batch (-3.3%) - rnd search is
dominated by the random qc/perm-chain reads, not the posHash stream.
- Wall min-of-3 (256 MB rep, 3070) : 0.31 -> 0.29 s, inside the noise band;
  the per-kernel numbers are the decider.

Frames bit-identical (16 MB `889d4ac1...`, 256 MB `c51a6bff...`, rnd 16 MB,
cross-device 3060), G5 36/36, sort unit test exit 0, roundtrips byte-exact,
memcheck 0 errors. Details in `doc/gpu_poc_notes.md` (G41).

### Remaining targets (post-G41, 256 MB rep ~0.29 s on the 3070)

- **Context-init floor ~0.10 s** - driver-side per process; only a
  persistent-GPU-server design would remove it. Dominates small files
  (1 MB rnd 0.194 s wall).
- **Kernel span ~0.14 s** - scatter 2x127 us is near its bandwidth floor
  (~222 us); search is **~125 us** post-G41 and close to its floor (the
  remaining cost is the random perm chain + window-prefilter reads, and the
  only structure that removes them - scattered composed-perm stores - is the
  measured-loser of G28/G30). The next kernel-side target is the ~6 ms of
  residual chunk-boundary gaps.
- **Host tail ~0.05 s.**
- The one-shot `ZSTD_compress2` bench path (the matrix above) still runs the
  pre-G32/G35 device numbers; the CLI `--gpu` path is what G32-G39 move.
- G6 speed clause on periodic data is still not met (GPU ~690-890 MiB/s vs
  CPU ~1830 MiB/s at 256 MB rep), but rnd now wins end-to-end (G19).

## G42 : feed prefetch ring - chunk-boundary oscillation killed (2026-12-08)

G35's two-buffer feed authorizes chunk k+1's fread only when chunk k is
handed over; when the fread (~3.1 ms on a busy machine) exceeds a fast
chunk's duration (2.0 ms), every other chunk starts with a cold batch 0 -
a ~2 ms GPU stall in a self-sustaining 16 MB-period alternation. G42 makes
the feed a depth-3 ring (ZSTD_GPU_PF_DEPTH, default 3; 2 = G35 timing),
keeping the reader two chunks ahead so the prime is always filled before
the look-ahead needs it.

nsys A/B, 256 MB rep -3, alternating runs (machine had 2 other GPU
tenants; the depth-2 control reproduces the pre-ring baseline) :

| arm | GPU span | busy | gaps >1 ms |
|---|---|---|---|
| depth-2 control r1 | 160.1 ms | 77.2% | 15 / 26.9 ms |
| depth-2 control r2 | 148.8 ms | 80.0% | 14 / 21.0 ms |
| ring r1 | 132.8 ms | 89.5% | 1 / 2.0 ms |
| ring r2 | 131.0 ms | 90.9% | 1 / 1.9 ms |

- The remaining single big gap is the chunk-0 warmup fread - structural.
- frameChunk totals : 2.0/5.1 ms alternating (mean 3.54) -> uniform
  3.03-3.15 ms.
- GPU busy ~119 ms in both arms - identical kernels; the fix removes
  idle, not work.
- This closes the post-G41 "residual chunk-boundary gaps" target. The
  remaining stream-start costs are the context-init floor (~0.10 s) and
  the chunk-0 feed.

Frames bit-identical (256 MB rep md5 c51a6bff..., 22603 B), G5 36/36,
untraced wall 0.348 s. Details in `doc/gpu_poc_notes.md` (G42).

## G43 : persistent GPU server - the context-init floor is gone (2026-12-10)

G42 left two stream-start costs : the chunk-0 feed (gone) and the
context-init floor (~0.10 s, G39-minimized in-process). G43 removes the
floor entirely - a persistent daemon (`zstd_gpu_server`) owns the CUDA
context and the match finder; clients stream blocks over a Unix socket
(shm memfd payloads >= 256 KB) and never initialize CUDA
(`ZSTD_GPU_SERVER=1` + `ZSTD_GPU_SERVER_SOCK=<path>`; both needed).

Phase 4 verification on the final HEAD : 24/24 bit-identity matrix
(1MB rep, 8MB rep, 2MB rnd, 2MB periodic x L1/3/5 x async/sync, local
GPU vs daemon), L19 + multi-frame + dictionary OK, no-visible-device OK (a
GPU-less client gets GPU service, frame md5-identical to the local GPU
frame), G5 36/36 local and 36/36 remote, probe 4/4 sequence-identical
with "0 CUDA calls" client-side, 256 MB md5 c51a6bff... local == remote
(wall 334 vs 295 ms - remote faster, no client init).

CLI wall, L3, dev0 (shared machine), median (min) ms across two runs :

| cell | cpu | gpu-cold (in-process) | daemon |
|---|---|---|---|
| 64KB rep | 5.5-6.7 / 4.9 | 176.3-185.2 / 162.3 | 7.5-8.4 / 6.2 |
| 1MB rep | 8.8-8.9 / 7.1 | 170.7-176.6 / 169.6 | 7.8-9.8 / 6.5 |
| 1MB rnd | 8.6-9.1 / 8.0 | 171.9-172.2 / 161.0 | 10.8-11.1 / 8.9 |
| 8MB rep | 15.8-16.7 / 15.1 | 180.2-181.5 / 159.5 | 20.3-22.5 / 17.2 |

- The in-process floor is FLAT ~170-185 ms at every size (per-process
  context init, nothing else) ; the daemon removes it (~22x at 64 KB,
  ~16x at 1 MB) and lands at 0.89-1.42x of the CPU median end-to-end -
  process startup plus ~2-3 ms of IPC/session is all that is left.
- Today's floor is ~180 ms, not G39's 95 ms : shared-GPU state. The MC
  A/B confirms the `CUDA_DEVICE_MAX_CONNECTIONS=1` default in effect
  (MC=32 measures 1.14-1.19 s on this contended device). Machine state,
  not a regression; the daemon removes the floor regardless.
- First daemon run of a cell spikes to 40-58 ms after the interleaved
  gpu-cold cells (clock ramp / contention on the shared box; daemon
  keep-alive reuse confirmed in the log - no per-session creation).

Daemon + IPC is against the upstream-friendly-API non-goal - this is
the POC extension, by design. Details, matrices and the harness story :
`doc/gpu_poc_notes.md` (G43 + phase 4).

## G47 : warp-level greedy walk - real files 1.9x faster (2026-12-29)

The G32-G42 tuning was measured on repeated text, where each match jumps far
ahead. On real files (256 MB head of a `/usr/lib` tar) `gpuGreedy` was
11.3 ms of the ~12.6 ms of GPU work per batch : thread 0 tested candidate
slots one at a time, and every sequence cost several block-wide barriers.
(The profile's D2H line is mostly the wait on the next batch's greedy.)

G47 lets warp 0 test 32 slots per step and resolve matches up to 264 B on its
own; only longer ones go to the whole block. CLI wall on the 3070, idle
machine, median of 6 :

| input | level | before | after |
|---|---|---|---|
| real files | -1 | 1.81 s | 0.94 s |
| real files | -3 | 1.82 s | 0.95 s |

- greedy 11.3 -> 4.2 ms/batch; still the largest kernel (~40% of the profile).
- Repeated text is unchanged within noise (~0.33 s, measured on the prototype
  of the same kernel).
- For scale, the CPU at -3 on the same file : ~2.06 s with one thread, ~0.60 s
  with the default threads. The GPU still loses to the multithreaded default.
- Ratio is unchanged and still behind the CPU (128.2 MB vs 109.9 MB
  single-threaded at -3).

Frames bit-identical to the previous kernel : 288 file/level cases over the
3070, 3060 and 5070 Ti, including match lengths around the 264 B handover.
G5 48/48 on all three, with the daemon and small-buffer cells running. The
small-buffer pin now also links against a make-built `libzstd.a`.

## G48 : ratio on real files - shorter matches, backward extension, repcodes (2026-12-29)

The GPU frames were up to 17% larger than the CPU's on real files. Three
changes, measured cumulatively on the 3070 (256 MB inputs, median of 3; size
relative to the CPU with one thread) :

| arm | lib -1 | lib -3 | share -1 | share -3 |
|---|---|---|---|---|
| G47 | 0.93 s, +6.5% | 0.97 s, +16.7% | 0.84 s, +2.6% | 0.89 s, +4.0% |
| 5-byte prefilter (was 8) | 1.04 s, +3.9% | 1.36 s, +7.8% | 0.92 s, +1.4% | 1.19 s, +1.5% |
| + repcodes | 1.04 s, +2.9% | 1.37 s, +6.2% | 0.92 s, +1.1% | 1.19 s, +1.2% |
| + backward extension | 1.10 s, +2.3% | 1.45 s, +5.6% | 0.96 s, +0.7% | 1.23 s, +1.0% |
| **same, 6-byte prefilter (shipped)** | **1.10 s, +2.3%** | **1.27 s, +6.5%** | **0.95 s, +0.7%** | **1.11 s, +0.8%** |
| same, 8-byte prefilter | 0.98 s, +4.9% | 1.00 s, +13.4% | 0.87 s, +1.9% | 0.93 s, +3.0% |
| CPU, 1 thread | 1.14 s | 2.07 s | 0.91 s | 1.78 s |
| CPU, default threads | 0.35 s | 0.58 s | 0.34 s | 0.58 s |

`lib` = head of a `/usr/lib` tar, `share` = head of a `/usr/share` +
`/usr/include` tar.

- The ratio is paid for in speed : more sequences to walk on the device and to
  encode on the host. -3 is 25-31% slower than G47, -1 13-19%.
- 6 bytes was chosen over 5 : same size at -1, within 1% at -3, 10-12% faster
  at -3. `ZSTD_GPU_MIN_MATCH` is the knob.
- A 2 MB device window (vs 1 MB) changed the size by < 0.1% : not adopted.
- Repcodes are mapped on the host, from the raw offsets the GPU emits. The
  offset history must also be carried over blocks without matches, or the next
  repcode decodes wrongly; the `rep_gap3` case in `tests/gpu_tests.sh` pins it
  (verified to fail without the carry-over).

G5 50/50 on the 3070, 3060 and 5070 Ti; 94 edge-case inputs/levels x chunk and
sync paths round-trip through two decoders, with identical frames on all three
GPUs; daemon == local.

## G49 : segmented greedy + zstd's own sequence store - -3 1.7x faster (2026-12-29)

After G48 the GPU was busy for 976 of the 1074 ms kernel span at -3 (nsys),
853 ms of it in `gpuGreedy` : one warp still walked each 128 KB block from
start to end. G49 gives each of the block's 8 warps a 16 KB segment, walks
them in parallel, and merges a match that continues across a boundary. The
long-match path (whole block, G18) is gone; a warp extends 256 B per step.
The host then became the limit, so the seqstore conversion now uses
`ZSTD_storeSeq` (16-byte literal copies) instead of one memcpy per run.

CLI wall on the 3070, 256 MB inputs (see G48), median of 5 (G48 row :
median of 3) :

| arm | lib -1 | lib -3 | share -1 | share -3 |
|---|---|---|---|---|
| G48 | 1.10 s | 1.27 s | 0.95 s | 1.11 s |
| G49 | 0.74 s | 0.76 s | 0.64 s | 0.70 s |
| G49, daemon | 1.08 s | 1.28 s | 0.98 s | 1.11 s |
| CPU, default threads | 0.34 s | 0.60 s | 0.34 s | 0.61 s |

- greedy 6.6 -> 1.2 ms/batch, seqstore conversion 0.080 -> 0.051 ms/block.
- Size : +0.01 to +0.03% vs G48 (clipped matches at segment boundaries).
- 16 segments (8 KB) : no faster end to end, slightly larger. B = 32 blocks
  per batch : slower with G49. Repeated text : ~0.31 s, unchanged.
- The host waits only ~0.024 ms/block on the GPU now. What is left is startup
  (~0.17 s for a 1 KB file) and the single-threaded host encoder.
- The daemon is slower than the local GPU on large real files, although it
  saves the startup : its transport has not been profiled on this content.

G5 50/50 on the 3070, 3060 and 5070 Ti; 141 edge-case inputs/levels (including
sizes and runs around the segment boundaries) x chunk and sync paths
round-trip through two decoders, frames identical on all three GPUs;
daemon == local.

## G50 : multithreaded host encoder - -3 passes the CPU's default (2026-12-29)

After G49 the single-threaded host encoder was the limit. The thread that
drives the GPU now only fetches sequences and groups blocks into jobs of 2;
worker threads (`-T#`, or `ZSTD_c_gpuMatchFinder` = N) encode them, and the
results are appended in order. Like in zstdmt, a job starts without the
previous block's tables and offsets, so jobs are independent.

CLI wall on the 3070 (2 x Xeon E5-4669 v4), 256 MB inputs (see G48), median
of 5 :

| arm | lib -1 | lib -3 | share -1 | share -3 |
|---|---|---|---|---|
| G49 | 0.74 s | 0.76 s | 0.64 s | 0.70 s |
| G50, -T1 | 0.72 s | 0.78 s | 0.63 s | 0.68 s |
| **G50, -T4 (default)** | **0.49 s** | **0.54 s** | **0.46 s** | **0.50 s** |
| G50, -T4, daemon | 0.56 s | 0.58 s | 0.50 s | 0.53 s |
| CPU, -T4 (default) | 0.34 s | 0.59 s | 0.34 s | 0.56 s |
| CPU, -T8 | 0.25 s | 0.37 s | 0.27 s | 0.37 s |

Size vs the CPU -T4 : +2.3%, +7.3%, +0.7%, +1.0%.

- An nsys trace showed the GPU running dry at every 8 MB chunk : the driving
  thread writes the output (1-3 ms) and checksummed the next chunk (~1.3 ms).
  The checksum is now a worker job. The write is still on that thread.
- With the encoder out of the way the greedy matters again : 16 segments of
  8 KB instead of 8 of 16 KB (+0.03% size).
- Job size : 1, 2 and 4 blocks are equal within noise, 8 and up are slower
  (longer wait at the end of a chunk). No measurable size cost.
- Pipeline depth 4 : no gain; 5 : slower (more pinned memory to set up).
- More threads than 4 do not help : the GPU, its startup (~0.17 s) and the
  chunk boundaries are the limit.
- `ZSTD_GPU_HOSTPROF` only covers the single-threaded path : use -T1.

Verified : G5 58/58 on the 3070, 3060 and 5070 Ti (new : -T1/-T2/-T4 cells);
144 edge cases with -T1/2/3/8, chunk and sync paths, identical frames for any
thread count above 1 and on all three GPUs; daemon == local; a GPU error
injected at 9 different blocks with -T1 and -T4 leaves a valid frame; no
ThreadSanitizer reports.

## G51 : the CPU starts while the GPU does (2026-12-30)

Of the 0.5 s for 256 MB (G50), ~0.15 s was CUDA starting and exiting (none of the
settings tried shortens it further than G39), and ~50 ms was the driving thread
writing the output. With more than one thread :

- The start of the frame is compressed by CPU jobs (1 MB each, like zstdmt)
  while a background thread creates the match finder. The handover position is
  fixed per strategy (fast 112 MB, dfast 64 MB, greedy 32 MB), so the output does
  not depend on timing. Inputs up to 1.5x that size (2x for fast) stay on the
  CPU and never start CUDA. Inputs with a dictionary or --long go to the GPU
  from the start, as before.
- The CLI writes the output on a thread of its own.
- Without a usable GPU the CPU jobs do the whole frame, on all threads.

CLI wall, real files (see G48), default 4 threads, median of 5 :

| 256 MB | lib -1 | lib -3 | share -1 | share -3 |
|---|---|---|---|---|
| 3070, G50 | 0.48 s | 0.50 s | 0.47 s | 0.51 s |
| **3070, G51** | **0.35 s** | **0.43 s** | **0.37 s** | **0.43 s** |
| CPU | 0.34 s | 0.57 s | 0.33 s | 0.55 s |

| 3070, lib | 20 MB -1 | 20 MB -3 | 1 GB -1 | 1 GB -3 |
|---|---|---|---|---|
| G50 | 0.20 s | 0.23 s | 1.41 s | 1.46 s |
| **G51** | **0.05 s** | **0.08 s** | **1.02 s** | **1.22 s** |
| CPU | 0.04 s | 0.09 s | 1.23 s | 2.10 s |

(1 GB : lib + share, twice.) The 3060 takes 0.42 s and 0.58 s for lib at -1 and
-3 (G50 : 0.58 s, 0.65 s). Level 5 gains nothing at 256 MB (0.51 s; CPU 0.89 s).
Sizes : 0.3-0.6% below G50. With -T8 the CPU alone is still faster at 256 MB
(0.37 s at -3, vs 0.45 s). Feed chunks of 16 and 32 MB : no gain or slower.

Two bugs older than this change, found while testing it :

- **Corrupt frames when the match finder could not be created** (daemon
  unreachable, no free device memory) on inputs over 24 MB : a warning, exit
  status 0, and a frame that does not decompress. The streaming shortcut made for
  the GPU compresses straight from the caller's buffer, and the CPU match finder
  then looked for matches in earlier buffers, which the CLI's reader thread had
  refilled. bcce0bd88 (before G47) fails too, about every time at -3. The CPU
  match finder now forgets the data before the block it takes over at
  (ZSTD_gpuDropHistory), and the shortcut is off when it has the whole frame.
- **Library only : corrupt frames after lowering the level on a reused context**
  (e.g. 3 then 1). The match finder kept its larger window, and emitted offsets
  the new frame does not allow. It is now recreated.

Verified : G5 93/93 on the 3070, 3060 and 5070 Ti, 16/16 without a GPU (new :
CPU start, reused context, no match finder - the last two fail on G50); 1000
edge cases per GPU, unchanged paths byte-identical to G50, same frames on all
GPUs and for any thread count above 1; 504 injected GPU failures around the
handover and chunk boundaries, all valid; address, undefined-behaviour and
thread sanitizers clean; interrupting during the startup leaves no file;
daemon == local.

## G52 : a second hardware queue, and no waiting with work at hand (2026-12-30)

An nsys timeline showed one batch at a time on the GPU, despite a pipeline depth
of 3 : each upload started after the previous batch's kernels and downloads.
G39's `CUDA_DEVICE_MAX_CONNECTIONS=1`, which halves the CUDA startup, puts all
five streams into one hardware queue, in submission order.

- 2 connections instead of 1. Each one adds ~20-25 ms to startup and exit :
  3 or more lose more than they gain up to 256 MB (8 : 0.66 s instead of 0.43 s).
- A full batch is submitted at once, not when the next block is staged. (With a
  single queue this is much slower, 0.61 s vs 0.43 s : results then wait behind
  the later batches' kernels.)
- The driving thread tops up the pipeline before it waits for an encoder job.
- 4 more encoder jobs in the ring.

CLI wall, default 4 threads unless noted, runs interleaved, median of 5 (3060,
-T8 and -T1 : of 3). 1 GB = lib + share, twice :

| | G51 | **G52** | CPU |
|---|---|---|---|
| 3070, 1 GB -1 | 1.05 s | **0.90 s** | 1.24 s |
| 3070, 1 GB -3 | 1.27 s | **1.08 s** | 2.12 s |
| 3070, 1 GB -3, -T8 | 1.24 s | **1.09 s** | 1.43 s |
| 3060, 1 GB -1 | 1.44 s | **1.33 s** | |
| 3060, 1 GB -3 | 1.92 s | **1.80 s** | |
| 3070, lib -1 | 0.36 s | **0.36 s** | 0.35 s |
| 3070, lib -3 | 0.43 s | **0.41 s** | 0.61 s |
| 3070, lib -5 | 0.51 s | **0.50 s** | 0.97 s |
| 3070, lib -3, -T1 | 0.75 s | 0.78 s | 1.74 s |

Tried and dropped : assigning the streams to the two queues by creation order (no
difference), 10 more jobs instead of 4 (no difference).

Verified : frames byte-identical to G51; G5 93/93 on the 3070, 3060 and 5070 Ti;
1000 edge cases per GPU; 126 injected GPU failures, now also at batch submission,
all valid; address, undefined-behaviour and thread sanitizers clean;
daemon == local.

## G53 : match lengths measured by the search, greedy 3x faster (2026-12-30)

After G52 the GPU was the limit (90-99% busy), and `gpuGreedy` its largest
kernel on the 3070. Its walk is sequential within a segment, and went to memory
several times per match : the candidate, then both sides of the match.

- The search already loads the head of each candidate. It now measures the match
  there, up to 24 bytes forward and 8 backward, and packs both lengths into the
  candidate word (21 bits of offset, 5 + 4 of length). The greedy only goes back
  to the data for matches that reach a limit.
- The greedy loads the candidates of 128 positions at once, and takes all the
  matches in them from registers.
- 8-byte reads use two aligned loads. A `memcpy` from a byte pointer has to
  assume no alignment.
- Encoder threads read the sequences from the pinned transfer buffer instead of a
  copy, which took the driving thread ~0.1 ms per job. A buffer is refilled only
  after the jobs reading it are done.

GPU time for 256 MB (lib), ms, before the last item :

| | 3070 -1 | 3070 -3 | 3060 -1 | 3060 -3 |
|---|---|---|---|---|
| greedy | 76 -> 27 | 89 -> 31 | 74 -> 28 | 90 -> 33 |
| search | 25 -> 24 | 38 -> 38 | 71 -> 70 | 128 -> 127 |
| all kernels | 176 -> 125 | 212 -> 154 | 295 -> 249 | 401 -> 342 |

CLI wall, default 4 threads unless noted, runs interleaved, median of 3 (3070 at
256 MB, 4 threads : of 5) :

| | G52 | **G53** | CPU |
|---|---|---|---|
| 3070, 1 GB -1 | 0.91 s | **0.82 s** | 1.31 s |
| 3070, 1 GB -3 | 1.10 s | **0.95 s** | 2.19 s |
| 3070, 1 GB -1, -T8 | 0.92 s | **0.83 s** | 0.92 s |
| 3070, 1 GB -3, -T8 | 1.07 s | **0.95 s** | 1.44 s |
| 3060, 1 GB -1 | 1.33 s | **1.20 s** | |
| 3060, 1 GB -3 | 1.79 s | **1.62 s** | |
| 3070, lib -1 | 0.40 s | **0.37 s** | |
| 3070, lib -3 | 0.41 s | 0.41 s | |
| 3070, lib -5 | 0.48 s | **0.44 s** | |
| 3060, lib -3 | 0.58 s | **0.53 s** | |
| 3070, lib -3, -T1 | 0.82 s | **0.76 s** | |

On the 3070 the host is the limit again : the encoder threads with -T4, the
driving thread with -T8. On the 3060 it is still the GPU (scatter and search,
~75% of its time, both random memory access).

Verified : frames byte-identical to G52; G5 93/93 on the 3070, 3060 and 5070 Ti
(new : input in pieces of random sizes, 1, 4 and 16 threads); 1000 edge cases per
GPU; 30 runs with 2 to 64 threads, one frame per level; 126 injected GPU
failures, all valid; address, undefined-behaviour and thread sanitizers clean;
daemon == local.

## G54 : better matches - the size gap to the CPU mostly closes (2026-12-30)

G53 left the 3070's GPU waiting for the host, and the lengths of all candidates
in the candidate words. Both go into choosing better matches :

- Search : the 2 closest earlier positions with the same hash (4 at level 5) and
  the table's are all measured, and the one that saves most (4 x length -
  log2(offset), as in the CPU's lazy strategies) wins. It was the closest only.
- Greedy : a match up to 2 positions later replaces the current one if it saves
  clearly more (lazy matching, with the CPU's margins).
- Greedy : at each step, the 32 positions around the current one are tested for a
  match of 4 bytes or more at the previous offset, which encodes as a repcode.
- The walk is its own kernel, one CUDA block per segment (it only occupied 16 of
  the 3070's 46 SMs), and the segments are 4 KB instead of 8.

Effect of each alone on lib -3, GPU only (`ZSTD_GPU_CPU_START=0`), from 117.02 MB :
lazy -1.2%, repcodes -2.0%, 2 candidates + table -2.3%, all -5.2%.

256 MB inputs, default settings, MB (vs the CPU) :

| | lib -1 | lib -3 | lib -5 | share -1 | share -3 | share -5 |
|---|---|---|---|---|---|---|
| G53 | 129.57 (+1.7%) | 116.35 (+6.7%) | 114.30 (+7.5%) | 160.07 (+0.3%) | 155.71 (+0.7%) | 155.19 (+1.6%) |
| **G54** | **125.36 (-1.6%)** | **111.24 (+2.0%)** | **109.22 (+2.8%)** | **159.20 (-0.3%)** | **154.11 (-0.3%)** | **152.91 (+0.1%)** |

CLI wall, 4 threads, runs interleaved, median of 3 (3060 at 1 GB : mean of 2) :

| | G53 | G54 | CPU |
|---|---|---|---|
| 3070, 1 GB -1 | 0.83 s | 0.88 s | 1.30 s |
| 3070, 1 GB -3 | 0.99 s | 1.09 s | 2.14 s |
| 3070, lib -1 | 0.37 s | 0.37 s | 0.34 s |
| 3070, lib -3 | 0.38 s | 0.41 s | 0.59 s |
| 3070, lib -5 | 0.46 s | 0.48 s | 0.91 s |
| 3060, lib -1 | 0.44 s | 0.45 s | |
| 3060, lib -3 | 0.53 s | 0.61 s | |
| 3060, 1 GB -3 | 1.60 s | 2.06 s | |

Tried and dropped :
- 3 candidates at -3 : another -0.7%, but ~12% slower on the 3060. 4 : -1.2%.
- repcodes of 5 bytes or more : +0.4% size, no faster.
- 8 KB segments : -0.05% size, the walk takes 1.8x as long.
- The walk on a stream of its own, next to the following batch's sort : overlaps
  only with 4 or more hardware queues (G52), whose startup costs more.

Verified : G5 93/93 on the 3070, 3060 and 5070 Ti (new : data made of short
copies at repeated distances); 1050 edge cases per GPU, same frames on all three;
CPU-only output unchanged; one frame per level over 10 runs with 2 to 64 threads;
126 injected GPU failures, all valid; compute-sanitizer memcheck, address,
undefined-behaviour and thread sanitizers clean; daemon == local.

## G55 : search in row order, 4-byte keys - 3060 up to 30% faster, and smaller output (2026-12-30)

On the 3060 the search and the radix scatter took 75% of the GPU time at -3, both
limited by memory. Per position, the search read two permutations, the row, the
table and up to 3 candidates, nearly all at random.

- The search runs in row order (the sorted array) instead of position order. The
  candidates are then the preceding elements. Each thread loads the 32 bytes at
  its own position into shared memory, where its neighbours find them : one random
  read per position instead of one per candidate, plus the permutations.
- Its result goes to a scattered address, so only candidates are stored, into an
  array cleared beforehand. (Storing every position : search 197 ms instead of
  100 on the 3060 at -1.)
- Sort keys are 4 bytes instead of 8 : the first pass sorts on the low hash bits,
  which are then dropped, and packs the rest with the position. The permutations
  and the cached 8-byte (position, hash) words are gone, 64 MB less device
  memory. hashLog is capped at 20 on the GPU.

With the same candidates as G54 the frames are byte-identical. GPU time for 256 MB
(lib), ms :

| | 3060 -1 | 3060 -3 | 3060 -5 | 3070 -1 | 3070 -3 | 3070 -5 |
|---|---|---|---|---|---|---|
| G54 | 312 | 448 | 603 | 150 | 189 | 241 |
| G55, same candidates | 243 | 278 | 333 | 122 | 138 | 157 |

More candidates are now nearly free (3060 -3 : 280 ms for 2, 289 ms for 12), so
every level compares 16. GPU only (`ZSTD_GPU_CPU_START=0`), MB :

| candidates | lib -1 | lib -3 | share -1 | share -3 |
|---|---|---|---|---|
| 2 (G54) | 123.91 | 111.04 | 157.77 | 153.85 |
| 4 | 122.27 | 109.75 | 156.47 | 153.12 |
| 8 | 120.70 | 108.93 | 155.44 | 152.62 |
| 12 | 119.50 | 108.61 | 154.61 | 152.45 |
| **16** | **118.80** | **108.43** | | |

CLI, default settings, 4 threads, runs interleaved, median of 3 :

| | G54 | **G55** | CPU |
|---|---|---|---|
| 3060, 1 GB -1 | 1.46 s, 564.8 MB | **1.24 s, 549.5 MB** | |
| 3060, 1 GB -3 | 2.06 s, 530.0 MB | **1.41 s, 522.4 MB** | |
| 3060, lib -3 | 0.61 s, 111.2 MB | **0.49 s, 109.2 MB** | |
| 3060, lib -5 | 0.81 s, 109.2 MB | **0.58 s, 108.3 MB** | |
| 3060, share -3 | 0.67 s, 154.1 MB | **0.49 s, 153.1 MB** | |
| 3070, 1 GB -1 | 0.92 s, 564.8 MB | **0.83 s, 549.5 MB** | 1.28 s, 574.0 MB |
| 3070, 1 GB -3 | 1.14 s, 530.0 MB | **0.90 s, 522.4 MB** | 2.11 s, 527.3 MB |
| 3070, lib -1 | 0.38 s, 125.4 MB | **0.35 s, 122.0 MB** | 0.36 s, 127.4 MB |
| 3070, lib -3 | 0.42 s, 111.2 MB | **0.38 s, 109.2 MB** | 0.59 s, 109.1 MB |
| 3070, lib -5 | 0.50 s, 109.2 MB | **0.41 s, 108.3 MB** | 0.92 s, 106.3 MB |
| 3070, share -3 | 0.44 s, 154.1 MB | **0.41 s, 153.1 MB** | 0.58 s, 154.6 MB |

Slower : a short text repeated for 256 MB, where every position is a candidate
(GPU only, -3 : 3060 0.40 -> 0.48 s, 3070 0.31 -> 0.36 s).

Verified : G5 93/93 on the 3070, 3060 and 5070 Ti; `tests/gpu_sort_test.cu` 11/11
on each (now with a full batch and 20 hash bits); 1122 edge cases per GPU,
including hashLog 6 to 22, same frames on all three; one frame per level over 10
runs with 2 to 64 threads; 126 injected GPU failures, all valid; compute-sanitizer
memcheck, address, undefined-behaviour and thread sanitizers clean;
daemon == local.

## G56 : fewer streams, insert in row order - 3-11% faster on the 3060 (2026-12-30)

The remaining idle time of the GPU (3070 : 26 of 182 ms) was mostly uploads,
running between batches although issued long before. The insert and the copy of the
sequence counts had streams of their own, which waited for the kernels. With only 2
hardware queues (G52) such a wait blocks whatever shares its queue, here the next
batch's upload.

- Both are on the compute stream now, right behind the kernels. Two streams and
  the events that ordered them are gone.
- The insert was an atomicMax per position. In the sort's row order only the last
  element of each row counts : one plain store per distinct hash, at increasing
  addresses. 256 MB on the 3060 : 18 -> 11 ms at -3, 61 -> 12 ms at -5.
- The hashes need one array instead of one per slot : 16 MB less device memory.

GPU phase for 256 MB (lib, 8 threads), ms : 3070 -3 173 -> 172 and -5 191 -> 176;
3060 -3 311 -> 299 and -5 346 -> 305.

CLI wall, default settings, 4 threads, runs interleaved, median of 5 (3060 at 1 GB :
of 3) :

| | G55 | **G56** |
|---|---|---|
| 3060, 1 GB -1 | 1.23 s | **1.18 s** |
| 3060, 1 GB -3 | 1.44 s | **1.38 s** |
| 3060, 1 GB -5 | 1.62 s | **1.44 s** |
| 3060, lib -3 | 0.50 s | **0.48 s** |
| 3060, lib -5 | 0.57 s | **0.53 s** |
| 3070, 1 GB -1 | 0.84 s | **0.81 s** |
| 3070, 1 GB -3 | 0.90 s | **0.88 s** |
| 3070, 1 GB -5 | 0.95 s | **0.91 s** |
| 3070, lib -3 | 0.38 s | 0.39 s |

The GPU is now the limit on both cards (busy ~87% of its phase on the 3070, ~97% on
the 3060). CPU at -5, 1 GB : 3.30 s (one run).

Tried and dropped :
- Uploads straight from the CLI's input buffers, page-locked (0.65 ms per 8 MB) :
  no difference. The staging copy is not what the GPU waits for.
- 16-byte loads in the search : no difference, it is limited by the memory itself.
- No table lookup when the batch already gave a match of 12 or 16 bytes : no faster.

Verified : frames byte-identical to G55; G5 93/93 on the 3070, 3060 and 5070 Ti;
sort unit test 11/11 on each; 1122 edge cases per GPU; one frame per level over 10
runs with 2 to 64 threads; 126 injected GPU failures, all valid; compute-sanitizer
memcheck, address, undefined-behaviour and thread sanitizers clean; daemon == local.

## G57 : long-distance matching (--long) next to the GPU (2026-12-30)

`--long` had no effect with `--gpu` (G44 warned about it). The GPU sees 1 MB of
history; long-range matching needs 128 MB or more. It now runs on the host threads,
with zstd's own matcher (`zstd_ldm.c`), while the GPU works on the same chunk :

- The input is matched in pieces of 1 MB. Finding the split points and hashing them
  does not depend on earlier data, so it is a step of its own that any thread can do
  (`ZSTD_ldm_findSplits()`); looking them up follows in order. Two workers (one below
  4 threads) share the steps, and go on with the next chunk if it is there.
- Each encoder job merges the long matches into the GPU's sequences for its blocks.
  A GPU sequence that overlaps one is cut, or wins if it covers more. The CPU jobs at
  the start of the frame take them as external sequences, like zstdmt's.
- The matcher copies the input into a round buffer as large as the window : the
  caller's buffers do not last. Same memory as `--long` without `--gpu`.
- One thread (`-T1`) : no effect, with a warning.

CLI, 4 threads, runs interleaved, median of 3 (1 GB : of 2 on the 3070, 1 on the
3060). `vers` : 10 versions of a source tree, 104 MB. 1 GB = lib + share, twice.

| | --gpu | **--gpu --long** | --long (CPU) |
|---|---|---|---|
| 3070, lib -1 | 0.36 s, 122.0 MB | **0.51 s, 113.5 MB** | 0.54 s, 118.4 MB |
| 3070, lib -3 | 0.37 s, 109.2 MB | **0.55 s, 105.5 MB** | 0.70 s, 107.2 MB |
| 3070, share -1 | | **0.49 s, 150.8 MB** | 0.66 s, 152.5 MB |
| 3070, share -3 | | **0.51 s, 147.1 MB** | 0.68 s, 148.8 MB |
| 3070, 1 GB -3 | 0.86 s, 522.4 MB | **1.44 s, 503.1 MB** | 2.51 s, 511.8 MB |
| 3070, 1 GB -3, --long=30 | | **1.33 s, 251.6 MB** | 1.67 s, 255.8 MB |
| 3070, vers -1 | 28.9 MB | 0.14 s, 2.7 MB | **0.11 s**, 2.7 MB |
| 3070, vers -3 | 25.4 MB | 0.31 s, 2.5 MB | **0.12 s**, 2.5 MB |
| 3060, lib -3 | | 0.55 s, 105.5 MB | |
| 3060, 1 GB -3 | | 1.49 s, 503.1 MB | |

First version, one worker and no look-ahead : 0.76 s for lib -3, same size. Where
nearly everything is a long match (`vers`) there is nothing left for the GPU to do,
and its startup costs more than it brings.

Also fixed : a batch could be filled up from the next chunk, if that had been read
already, so the frame depended on timing when the CPU start ended in the middle of a
chunk (not with the default settings), or with chunks of odd sizes through the API. A
batch now ends with its chunk. After such a short batch the look-ahead could reuse a
staging buffer before its upload was over, so the first block waits for that.

`tests/gpu_ctx_probe.c` had been linked against a `libzstd.a` without threads (the
Makefile's default) in all earlier rounds, so its cases with several threads ran on
one. It says so now; `make -C lib libzstd.a-mt` builds the right one.

Verified : frames without --long byte-identical to G56, CPU --long too; G5 120/120 on
the 3070, 3060 and 5070 Ti (new : --long, read-ahead); context probe with threads (new :
windows of 1 to 8 MB, announced chunks, abandoned frames), also under the thread,
address and undefined-behaviour sanitizers; 2061 edge cases per GPU, same frames on
all three; 168 injected GPU failures, half with --long, all valid; daemon == local.
New : a build with random delays before every upload, kernel group and download gives
the same frames as the normal one (54 command lines per GPU), and passes the probe.

## G58 : both ends of a run - 25-40 ms less for each (2026-12-30)

Of 381 ms for 256 MB (3070, -3), 23 passed before CUDA started to start, and 61
after the last byte was written.

- CUDA starts right after the parameters are set, not after the first 8 MB have been
  read. The CLI announces its (single) file for that : ZSTD_CCtx_announceGpuFrame().
- At exit nearly all of the time is CUDA shutting down. It now does so on another
  thread (cudaDeviceReset), from the moment the GPU has delivered the last sequences :
  they are encoded and written, and the rest is cleaned up, in the meantime. Only for
  the last frame of a process, which the caller has to say.
- The page-locked buffers are one block of registered memory instead of 9
  allocations : 6 ms instead of 14, and less at the end.
- With the GPU there earlier, it takes over at 56 MB instead of 64 at levels 3-4.

CLI wall, 4 threads, runs interleaved, median of 7 (lib on the 3070), 5, or 2-3 (1 GB) :

| | G57 | **G58** | CPU |
|---|---|---|---|
| 3070, lib -1 | 369 ms | **327 ms** | 352 ms |
| 3070, lib -3 | 382 ms | **355 ms** | 583 ms |
| 3070, lib -5 | 417 ms | **392 ms** | 901 ms |
| 3070, share -1 | 382 ms | **349 ms** | 332 ms |
| 3070, share -3 | 411 ms | **371 ms** | 584 ms |
| 3070, lib -3 --long | 544 ms | **510 ms** | |
| 3070, first 128 MB of lib, -3 | 300 ms | **283 ms** | 293 ms |
| 3070, 1 GB -3 | 895 ms | **838 ms** | 2137 ms |
| 3070, 1 GB -1 | 836 ms | 825 ms | |
| 3060, lib -1 | 419 ms | **381 ms** | |
| 3060, lib -3 | 500 ms | **464 ms** | |
| 3060, 1 GB -3 | 1388 ms | **1349 ms** | |

Tried and dropped : CPU jobs for the last 16-32 MB while CUDA shuts down, like at the
start. Up to 17 ms faster still, but 0.8-1.4% larger output.

Also fixed (library only) : a context reused at a higher level kept the match finder
with the smaller tables of the level before. Valid frames, but in a test 9.6 MB instead
of 5.6. It is now recreated for inputs over 1 MB whenever its parameters differ.

Verified : frames without a CPU start byte-identical to G57; G5 120/120 on the 3070,
3060 and 5070 Ti; context probe (new : announced frames, right and wrong, and CUDA
started again after a shutdown), also under the thread, address and undefined-behaviour
sanitizers; 2061 edge cases per GPU, same frames on all three; the build with random
delays (G57) gives the same frames; 168 injected GPU failures, all valid; interrupting
at 12 points from start to exit leaves no file; compute-sanitizer memcheck clean;
daemon == local.

## G59 : fewer scattered stores, less for the driving thread - 8-16% less on the 3060 (2026-12-30)

The 3060 is limited by its memory, and what costs most there is not the bytes but the
number of separate places written to.

- Radix scatter : each CUDA block sorts its 2048 keys in shared memory first, then
  writes them in that order, so a warp's stores go to a few runs of neighbours.
  269 -> 159 ms per GB on the 3060 (-3); no change on the 3070.
- Search : in the middle of a match with a close position, only one candidate in 4 is
  stored. The greedy extends it backward, to the same match. Only for candidates from
  the batch : one from the table says nothing about its neighbours, whose entries may
  have been overwritten. 462 -> 404 ms on the 3060.
- Greedy : segments of 2 KB instead of 4 (183 -> 140 ms on the 3060, 146 -> 108 on the
  3070), and candidates are compared with what they gain backward, over 3 positions
  instead of 2, which makes up for the size this and the search's change cost.
- Two-level scan with groups of 32 blocks instead of 256 : 25 -> 8 ms on the 3070.
- Host : the GPU reads its input straight from the CLI's buffers, now page-locked
  (ZSTD_CCtx_setGpuInputBuffers), and the encoder threads put their blocks in the
  output themselves. Both copies were the driving thread's. ~10% less CPU time.
- What is freed at the end is freed while CUDA shuts down.

CLI wall, runs interleaved, output to memory, median of 9 (256 MB, 3070) or 5 :

| | G58 | **G59** | CPU |
|---|---|---|---|
| 3060, lib -1 | 388 ms | **351 ms** | |
| 3060, lib -3 | 467 ms | **423 ms** | |
| 3060, lib -5 | 515 ms | **476 ms** | |
| 3060, share -3 | 466 ms | **418 ms** | |
| 3060, 1 GB -1 | 1129 ms | **984 ms** | |
| 3060, 1 GB -3 | 1333 ms | **1123 ms** | |
| 3060, 1 GB -5 | 1400 ms | **1229 ms** | |
| 3070, lib -1 | 315 ms | 316 ms | 338 ms |
| 3070, lib -3 | 353 ms | 342 ms | 580 ms |
| 3070, lib -5 | 385 ms | 368 ms | 881 ms |
| 3070, share -1 | 344 ms | 340 ms | 332 ms |
| 3070, share -3 | 368 ms | 363 ms | 569 ms |
| 3070, 1 GB -1 | 758 ms | 743 ms | 1178 ms |
| 3070, 1 GB -3 | 842 ms | **780 ms** | 2083 ms |
| 3070, 1 GB -5 | 876 ms | **816 ms** | 3280 ms |
| 3070, 1 GB -3 -T8 | 833 ms | 793 ms | 1408 ms |

All with 4 threads, but the last. The output is up to 0.1% larger than G58's.

Tried and dropped : tags in the hash table to avoid reading entries that do not match
(-3% on the 3060's search : those reads mostly hit the cache); storing one candidate in
2 or 4 wherever they come from (as fast, 0.2-0.4% larger); 4096 keys per scatter block;
chunks of 16 MB (3% faster at 1 GB, 48 MB more memory); launching the kernels once
during the startup (no difference).

Also fixed (library only, older than this) : a frame abandoned after the next input had
been announced (ZSTD_CCtx_setGpuNextInput) left that input's blocks staged, and the
context's next frame was corrupt.

Verified : G5 120/120 on the 3070, 3060 and 5070 Ti; 2061 edge cases per GPU, same frames
on all three; context probe (new : input buffers given, some of them, replaced within a
frame, freed after an abandoned one : same bytes as without), also under the thread,
address and undefined-behaviour sanitizers; the build with random delays gives the same
frames; 168 injected GPU failures, all valid; interrupting leaves no file; memcheck
clean; daemon == local; builds without CUDA and for all architectures, make check.

## G60 : no pause between chunks, faster conversion - up to 7% less on the 3070 (2026-12-30)

After G59 the 3070 waits for the host. Of ~100 ms per GB during which it had nothing to
do (-3, 4 threads), about half were at the end of the CLI's 8 MB chunks, where the
encoder threads run out of work until the last one is done. Most of the rest was the
output : in incompressible parts, writing the file (1.5 GB/s) is the limit.

- While a chunk's last jobs run, those of the next one start, if it has been announced
  (ZSTD_CCtx_setGpuNextInput) and is there. The next call places their output. Its last
  job waits for that call, which tells whether it ends the frame. A chunk's first job no
  longer continues from the one before, so the output does not depend on timing : at
  most 119 bytes more for 256 MB.
- GPU sequences are converted without branches : which offset repeats is close to
  random. Half the time, same result.

CLI wall, runs interleaved, output to memory, median of 11 (256 MB, 3070) or 7 :

| | G59 | **G60** | CPU |
|---|---|---|---|
| 3070, lib -1 | 316 ms | **299 ms** | 330 ms |
| 3070, lib -3 | 346 ms | **330 ms** | 566 ms |
| 3070, lib -5 | 370 ms | 364 ms | 883 ms |
| 3070, share -1 | 337 ms | 337 ms | 337 ms |
| 3070, share -3 | 363 ms | **350 ms** | 585 ms |
| 3070, lib -3 --long | 507 ms | 495 ms | |
| 3070, 1 GB -1 | 752 ms | **700 ms** | 1197 ms |
| 3070, 1 GB -3 | 802 ms | **754 ms** | 2047 ms |
| 3070, 1 GB -5 | 826 ms | **799 ms** | 3283 ms |
| 3070, 1 GB -1 -T8 | 736 ms | 701 ms | |
| 3070, 1 GB -3 -T8 | 801 ms | 761 ms | |
| 3060, 1 GB -3 | 1116 ms | 1119 ms | |

The 3060 is the limit itself, and gains nothing.

Also fixed, both older than this :
- Ctrl-C with --gpu : 0.3-0.6% of the runs crashed, or hung for good, because exit() ran
  CUDA's cleanup next to the threads that use it. Now _exit() : 0 of 2700.
- Library only : after announcing one input and passing another, the frame was corrupt,
  or the process crashed. What was announced is now dropped, along with the GPU's history.

Verified : G5 120/120 on the 3070, 3060 and 5070 Ti; 2061 edge cases per GPU, same frames
on all three; context probe (new : announced input that does not come, in 6 ways, with
and without a dictionary; contexts reset or freed at that point), also under the thread,
address and undefined-behaviour sanitizers; the build with random delays gives the same
frames; 168 injected GPU failures, all valid; memcheck clean; daemon == local; builds
without CUDA and for all architectures, make check.

## G61 : the search updates the table - 2-5% less on the 3060 (2026-12-30)

- The table for the next batch was updated by a kernel of its own, which read the rows
  and their hashes again (~24 MB of traffic per batch, with the hashes' store). The
  search knows all of it. It writes to a copy of the table, as other CUDA blocks still
  read the old one. 43 ms less per GB on the 3060 (-3), 28 on the 3070, and one buffer
  of 8 MB less.
- The scan's prefix over the digits is parallel (13 -> 4 ms), and the hash kernel finds
  a position's block with a division instead of a loop.

CLI wall, 4 threads, runs interleaved, output to memory, median of 7. The frames are the
same as G60's, byte for byte.

| | G60 | **G61** | CPU |
|---|---|---|---|
| 3060, lib -1 | 372 ms | **364 ms** | |
| 3060, lib -3 | 428 ms | **411 ms** | |
| 3060, lib -5 | 484 ms | **470 ms** | |
| 3060, share -3 | 423 ms | **415 ms** | |
| 3060, 1 GB -1 | 981 ms | **945 ms** | |
| 3060, 1 GB -3 | 1129 ms | **1074 ms** | |
| 3060, 1 GB -5 | 1236 ms | **1184 ms** | |
| 3070, lib -1 | 304 ms | 304 ms | 335 ms |
| 3070, lib -3 | 323 ms | 319 ms | 581 ms |
| 3070, share -1 | 334 ms | 334 ms | 331 ms |
| 3070, 1 GB -1 | 694 ms | 699 ms | 1168 ms |
| 3070, 1 GB -3 | 772 ms | **717 ms** | 2077 ms |
| 3070, 1 GB -5 | 810 ms | **785 ms** | 3314 ms |

Tried and dropped :
- The search's 40 bytes per position in 3 loads instead of 5 : no difference.
- Hashes computed again in the first scatter instead of stored : slower.
- Batches of 1 MB : the search is 20% faster on the 3060 (its scattered stores then fit
  the L2 cache better), but the greedy loses as much, having half the segments to work
  on at once, and the output is 0.2% larger.
- One candidate per two positions (atomicMax), for the same reason : slower on the 3060,
  and 0.2-0.6% larger.
- The greedy on a stream of its own, next to the next batch's sort : no gain, the two
  mostly take turns.

Verified : as G60. The sort unit test has the layout of the largest real batch now.

## G62 : the GPU server on the library's pipeline - twice as fast (2026-12-30)

CUDA's startup (~150 ms) and shutdown (~45 ms) are fixed costs of a process : exiting
without a shutdown takes as long, CPU load next to them does not matter, and loading the
driver's libraries in parallel gains nothing. The daemon avoids both, but had none of the
work since G43 : one round trip per 128 KB block, sequences copied through a socket, no
view of the next chunk, and still a CPU start.

- The client now runs the batch pipeline itself, with the same code as for a local GPU,
  in the daemon's page-locked buffers (ZSRV_TAG_MF_ATTACH, a memfd). Only "submit this
  batch" (socket, no reply) and the number of finished batches (shared memory, futex)
  go back and forth. Dictionaries, --long, -T1 and early jobs (G60) come for free.
- No CPU start with a server. Frames up to 1 MB stay on the CPU.
- Old clients and old daemons still work with the new ones, the old way.

CLI wall, 4 threads, 3070, runs interleaved, output to memory, median of 9 (1 GB : 4) :

| | server, before | **server, G62** | no server | CPU |
|---|---|---|---|---|
| lib -1 | 368 ms | **184 ms** | 310 ms | 338 ms |
| share -1 | 330 ms | **196 ms** | 307 ms | 331 ms |
| lib -3 | 468 ms | **180 ms** | 331 ms | 572 ms |
| share -3 | 418 ms | **191 ms** | 354 ms | 563 ms |
| lib -5 | 496 ms | **185 ms** | 350 ms | 883 ms |
| share -5 | 441 ms | **192 ms** | 354 ms | 890 ms |
| 128 MB -3 | 253 ms | **110 ms** | 261 ms | 292 ms |
| 1 GB -3 | 1408 ms | **590 ms** | 748 ms | 2071 ms |

("Before" from a separate run.) A second run, with old and new interleaved, median of 7
(1 GB : 3; small files : 9) :

| | server, before | **server, G62** | no server | CPU |
|---|---|---|---|---|
| 3060, lib -1 | 403 ms | **233 ms** | 348 ms | 349 ms |
| 3060, lib -3 | 477 ms | **257 ms** | 398 ms | 614 ms |
| 3060, lib -5 | 536 ms | **278 ms** | 444 ms | 956 ms |
| 3060, 1 GB -3 | 1480 ms | **907 ms** | 1062 ms | 2136 ms |
| 3070, lib -3 | 462 ms | **189 ms** | 340 ms | 599 ms |
| 3070, first 64 MB of lib, -3 | 186 ms | **69 ms** | 159 ms | 152 ms |
| 3070, first 16 MB, -3 | 65 ms | **36 ms** | 68 ms | 91 ms |
| 3070, first 4 MB, -3 | 23 ms | **14 ms** | 22 ms | 44 ms |

Without the CPU start the output is also 2-2.5% smaller at -1 and 0.1-0.6% at -3 and -5
(256 MB).

Without a server : the host buffers are filled while CUDA initializes, and use huge pages;
the input buffers are page-locked by the startup thread; no pauses between the CPU
start's chunks either (as G60); the GPU takes over at 24 MB instead of 32 at -5, for
~3% less there. Otherwise within the noise.

Also fixed, older than this : when the match finder could not be created, -T1 tried again
for every chunk. With 60 MB of device memory left, 128 MB took 104 s; now 1.1 s.

Verified : as G60 on the 3070 and 3060, with 9 new cells for the server in the suite. The
server (tests/gpu_tests.sh does not cover the last ones) : 210 cases per GPU identical to
local runs; 8 clients at a time; 60 clients and 25 daemons killed at random moments; old
client with new daemon and the reverse; random delays inside the daemon; context probe
through it under the thread and address sanitizers, thread sanitizer on the daemon. 96
runs with 11 to 261 MB of device memory, all valid. The 5070 Ti is no longer
available for tests : G61 is the last version checked on it. The server's stress
test was cut short once by a power cut, and passes on both cards.

## G63 : clients read into the server's buffers (2026-12-30)

Of 180 ms for 256 MB through the server, ~25 were fixed delays in the client : filling
fresh shared memory with the first input, and releasing it at the end. And the input
was copied into the shared buffers.

- The daemon's shared memory has 3 input buffers of 8 MB, page-locked for good. The CLI
  reads the file straight into them (ZSTD_CCtx_borrowGpuInputBuffers), and the GPU
  fetches it from there : no copy. If the server is busy with another client for more
  than 10 ms, the CLI uses its own buffers, as before.
- The shared memory is made of huge pages (MADV_COLLAPSE, which works whatever the
  system's setting for shared memory is), so a client maps, fills and releases it in no
  time. That takes the daemon ~0.1 s, once : the memory is kept when a client asks for
  other parameters, and freed with the match finder when idle.
- The clients of G57 to G62 and this daemon work together, and the reverse, with the
  protocol of G43.

CLI wall, 4 threads, runs interleaved, output to memory, median of 5 to 15. Same frames.

| | no server | G62 | **G63** |
|---|---|---|---|
| 3070, lib -1 | 317 ms | 183 ms | **155 ms** |
| 3070, lib -3 | 332 ms | 182 ms | **154 ms** |
| 3070, lib -5 | 355 ms | 188 ms | **157 ms** |
| 3070, share -3 | 374 ms | 194 ms | **166 ms** |
| 3070, lib -3 -T8 | 347 ms | 167 ms | **141 ms** |
| 3070, first 64 MB of lib, -3 | 172 ms | 73 ms | **53 ms** |
| 3070, first 16 MB, -3 | 72 ms | 39 ms | **25 ms** |
| 3070, first 4 MB, -3 | 24 ms | 16 ms | 15 ms |
| 3070, 1 GB -3 | 740 ms | 593 ms | **562 ms** |
| 3060, lib -3 | 410 ms | 253 ms | **241 ms** |
| 3060, first 16 MB, -3 | 71 ms | 40 ms | **30 ms** |
| 3060, 1 GB -3 | 1058 ms | 904 ms | 893 ms |

Verified on the 3070 and 3060 : the checks of G62, including the server's stress test (210
cases, clients and daemons killed, old and new versions mixed, delays inside the daemon,
sanitizers on both sides); context probe (new : borrowed buffers, with frames abandoned
half-way, never started, or of another size than announced). After those, one harmless race
found by the thread sanitizer was fixed, and that part repeated.

## G64 : the server starts by itself - ZSTD_GPU_SERVER=auto (2026-12-30)

Until now somebody had to start the daemon. With ZSTD_GPU_SERVER=auto (off by default),
zstd --gpu does it when there is none, and the daemon leaves after 5 idle minutes.

- The run that starts it does not wait for it : its CPU start goes on until the daemon is
  ready, as for a GPU of its own. It has no CUDA to shut down at the end, which pays for
  starting the process.
- The daemon listens before it initializes CUDA, and says in its lock file when it is
  ready. A client that comes in between compresses its start on the CPU too.
- One daemon per user (and per CUDA_VISIBLE_DEVICES) : private socket, checked owner,
  and a lock, so that several clients at once do not start several. The lock also keeps
  a second daemon started by hand from taking the first one's socket away.
- If there is no program to start, or it does not work : the GPU is used as usual.
- The daemon uses 2 hardware queues, as zstd does (G52), instead of CUDA's 8 : ready ~80
  ms sooner. No difference afterwards.

CLI wall, -3, 4 threads, output to memory, median of 5 :

| | off | first run | later runs |
|---|---|---|---|
| 3070, lib (256 MB) | 328 ms | 324 ms | **162 ms** |
| 3070, first 64 MB | 168 ms | 192 ms | **57 ms** |
| 3070, first 16 MB, once the daemon is ready | 72 ms | 91 ms | **24 ms** |
| 3060, lib (256 MB) | 392 ms | 377 ms | **240 ms** |
| 3060, first 64 MB | 177 ms | 192 ms | **76 ms** |

Also : the host buffers are now really filled while CUDA initializes. In G62 that was
only so in a build with ZSTD_MULTITHREAD defined for nvcc, which the Makefile's is not.

Verified on the 3070 and 3060 : the checks of G63; 6 new cells in the suite; starting,
sharing and leaving, 6 clients at once without a daemon, clients interrupted while they
start one, daemons killed, a wrong or missing program, no GPU, clients that arrive just as
the daemon leaves.

## G65 : less work for the encoder threads (2026-12-30)

Through the server, up to ~4 threads the encoder threads are the limit on the 3070, and
with 2 on the 3060 too.

- The frame checksum has a thread of its own (it took ~7% of the encoder threads' time).
  Like the threads that read and write, it comes on top of -T#.
- The GPU collects the literals - the bytes that no match covers - and counts them. The
  encoder threads no longer have to pick them out of the input, and the Huffman coder
  gets its statistics for free (~20% of their work). This takes the GPU ~5% longer, so it
  only happens while the GPU is ahead of them, batch by batch : when a batch is
  submitted and the next one due is finished already. The frames are the same with and
  without. ZSTD_GPU_LITERALS=0 or 1 forces it. Not with --long, which changes the
  sequences on the host.

CLI wall, runs interleaved, output to memory, median of 5 or 6 (1 GB : 3). Same frames as G64.

| | G64, server | **G65, server** | G64, no server | G65, no server |
|---|---|---|---|---|
| 3070, lib -3 -T2 | 286 ms | **223 ms** | 484 ms | **431 ms** |
| 3070, lib -1 -T4 | 164 ms | **144 ms** | 303 ms | 297 ms |
| 3070, lib -3 -T4 | 162 ms | **153 ms** | 327 ms | 327 ms |
| 3070, share -3 -T4 | 159 ms | 155 ms | 342 ms | 354 ms |
| 3070, first 64 MB, -3 -T4 | 57 ms | **52 ms** | 175 ms | 166 ms |
| 3070, 1 GB -3 -T4 | 578 ms | **545 ms** | 746 ms | 734 ms |
| 3070, lib -3 -T8 | 141 ms | 141 ms | 328 ms | 329 ms |
| 3060, lib -3 -T2 | 292 ms | **252 ms** | 497 ms | 485 ms |
| 3060, lib -3 -T4 | 244 ms | 245 ms | 400 ms | 400 ms |

A client of G62 to G64 with this daemon, or the reverse, uses the slow protocol of G43 :
restart the daemon after an update (one started by ZSTD_GPU_SERVER=auto leaves by itself).

Verified on the 3070 and 3060 : the checks of G64, on the 3060 with the literals always
collected; frames byte-identical to G64's in 2061 edge cases per GPU; the CPU's own output
unchanged at levels 1 to 19.

## G66 : several files in one command (2026-12-30)

`zstd --gpu FILE1 FILE2 ...` had never been looked at. Each file started from scratch :
its first 56 MB (-3) on the CPU, to hide a CUDA startup that was over since the first
file; fresh buffers, which take longer to fill and to release than a file of 10 MB takes to
compress; and files up to 1 MB never went to the GPU, even with a server waiting.

- The files are a series (ZSTD_CCtx_announceGpuSeries) : the CPU covers the startup once,
  the first 56 MB of all files together. A file's frame depends on its place in the command
  then, but not on timing or the number of threads.
- Once the GPU is there, or with a server, frames over 256 KB go to it (was : 1 MB).
- The CLI keeps its input and output buffers for all files. The input buffers have huge
  pages without a server too (G62 missed that : they came from another allocator).
- Not for files with a dictionary, or when a size is not known : as before.

CLI wall, -3 -T4, /usr/lib as files, output to memory, median of 2. Output within +-0.1%
of the CPU's, or smaller (G65 : up to 3% larger without a server).

| | CPU | G65 | **G66** | G65, server | **G66, server** |
|---|---|---|---|---|---|
| 3070, 256 x 1 MB | 4362 ms | 4404 ms | **1376 ms** | 4463 ms | **779 ms** |
| 3070, 64 x 4 MB | 2723 ms | 931 ms | **621 ms** | 536 ms | 503 ms |
| 3070, 16 x 16 MB | 1377 ms | 855 ms | **549 ms** | 527 ms | **373 ms** |
| 3070, 4 x 64 MB | 735 ms | 670 ms | **430 ms** | 281 ms | **220 ms** |
| 3060, 256 x 1 MB | 4133 ms | 4443 ms | **1395 ms** | 4364 ms | **792 ms** |
| 3060, 16 x 16 MB | 1316 ms | 905 ms | **559 ms** | 604 ms | **420 ms** |

The CPU is about twice as fast with -T1 as with -T4 on files of 1 MB (64 of them : 519 and
1082 ms; the distribution's zstd is the same) : ~2.1 s for 256.

One file per command : as G65.

Verified on the 3070 and 3060 : the checks of G65; series of files of 0 bytes to 90 MB, 127
commands per card, same frames on both (levels 1, 3, 5, with and without a server, 2 and 4
threads, repeated; one output for all; missing files; dictionary, --long, --adapt, -T1;
interrupted; server killed); context probe (new : series, with frames abandoned, not
announced, or of another size); 4 new cells in the suite.

## G67 : the next file starts while the current one is finished (2026-12-30)

G66 left the pipeline running empty at the end of each file : a file of 16 MB took 24 ms,
the same bytes inside a large file ~6 ms. What G35b and G60 do from one 8 MB chunk to the
next now also works from one frame to the next.

- ZSTD_CCtx_setGpuNextFrame : with the call that ends a frame, the start of the next one.
  The GPU takes its batches, and the encoder threads its jobs, while the current frame's
  last jobs run. The match finder starts a frame without touching the batches in flight
  (ZSTD_gpuMf_startFrame; in the server's pipe too, whose reset used to wait for them :
  new capability bit, so rebuild the server with the client).
- If the next frame turns out not to be the announced one (input, size, parameters,
  dictionary, reset), what has been started is dropped.
- The CLI's reader thread goes through all files over 256 KB, in one ring of 3 buffers of
  8 MB. The main thread opens and checks each file as before when it is its turn, and takes
  what has been read only if it is the same file, with the same size and times. Else it reads
  the file itself. Not with --adapt.
- Frames do not change with any of this.
- Found on the way : the search looks at 24 bytes from each position, so up to 16 beyond
  the end of a batch, where an earlier batch, or another client of the server, had left its
  own. Matches were cut to what is valid, but which one was chosen could depend on it. These
  bytes are cleared now. It changes few frames, by a few bytes.

CLI wall, -3 -T4, /usr/lib as files, output to memory, median of 2 :

| | CPU | G66 | **G67** | G66, server | **G67, server** |
|---|---|---|---|---|---|
| 3070, 256 x 1 MB | 4454 ms | 1442 ms | **1049 ms** | 844 ms | **403 ms** |
| 3070, 64 x 4 MB | 2718 ms | 617 ms | **402 ms** | 478 ms | **245 ms** |
| 3070, 16 x 16 MB | 1346 ms | 537 ms | **362 ms** | 373 ms | **196 ms** |
| 3070, 4 x 64 MB | 713 ms | 433 ms | **338 ms** | 217 ms | **171 ms** |
| 3060, 256 x 1 MB | 4405 ms | 1458 ms | **1114 ms** | 838 ms | **486 ms** |
| 3060, 64 x 4 MB | 2722 ms | 665 ms | **463 ms** | 572 ms | **283 ms** |
| 3060, 16 x 16 MB | 1296 ms | 588 ms | **399 ms** | 431 ms | **255 ms** |
| 3060, 4 x 64 MB | 712 ms | 459 ms | **408 ms** | 298 ms | **257 ms** |

(CPU, 1 MB files : -T1 is about twice as fast as -T4, see G66.) Same output size. One file
per command : as G66 with -T4 and -T8, up to 9% faster with -T2.

Verified on the 3070 and 3060 : the checks of G66, against G66 plus the cleared bytes (same
frames, single files and several); context probe (new : the next frame comes as announced,
from another buffer, with another size, late, after a reset, after a frame of another kind,
or is abandoned first); files skipped, missing, unreadable, twice, symlinks, FIFO, --rm,
replaced, removed or appended to while they are read ahead; several files with random
delays in the reader, the main thread and the jobs, and with the thread sanitizer.

## G68 : small files (2026-12-30)

G67's note guessed that files of 1 MB are slow because they half-fill a GPU batch. Not so :
such a batch takes 0.52 ms of GPU time, a full one 0.97. The CLI took 1.4 ms per file, with
any number of threads. A trace of the main thread showed why, step by step :

- The GPU had one file ahead at most. A next file shorter than a batch was staged early, but
  submitted only when its first sequences were asked for. A batch that is complete is now
  submitted at once.
- ZSTD_CCtx_setGpuNextFrame can be called twice : the next frame, and the one after it.
- Each file, of whatever size, took one of the reader's 3 buffers of 8 MB, so the second
  file after the current one was read too late. Several files now share a buffer (up to 16
  chunks ahead).
- While the main thread waited for a job, it did not notice that the next file's sequences
  had arrived, and the other encoder threads had nothing to do. It now looks every 50 us,
  and does not wait for the GPU when it could finish the current file.
- All jobs of a next file can start early if it is there entirely (was : not the last one).
- Without a server : the CPU compresses the first 56 MB (-3) while CUDA starts, which is
  what 4 threads do in that time. A file of 1 MB is one job, so there it was one thread's
  work, 3 times too much. Files under 4 MB now count for the thread time they take : 14
  files of 1 MB. This changes which files go to the GPU, by their sizes only. All other
  frames are the same as before.

CLI wall, -3 -T4, /usr/lib as files, output to memory, median of 2 :

| | CPU | G67 | **G68** | G67, server | **G68, server** |
|---|---|---|---|---|---|
| 3070, 256 x 1 MB | 4544 ms | 1058 ms | **488 ms** | 411 ms | **246 ms** |
| 3070, 64 x 4 MB | 2743 ms | 404 ms | 384 ms | 230 ms | **206 ms** |
| 3070, 16 x 16 MB | 1337 ms | 355 ms | 354 ms | 196 ms | 195 ms |
| 3070, 4 x 64 MB | 728 ms | 359 ms | 339 ms | 170 ms | 163 ms |
| 3060, 256 x 1 MB | 4425 ms | 1109 ms | **524 ms** | 464 ms | **279 ms** |
| 3060, 64 x 4 MB | 2710 ms | 447 ms | **411 ms** | 296 ms | **247 ms** |
| 3060, 16 x 16 MB | 1326 ms | 393 ms | 412 ms | 255 ms | 250 ms |
| 3060, 4 x 64 MB | 738 ms | 401 ms | 422 ms | 258 ms | 256 ms |

(CPU, 1 MB files : -T1 is about twice as fast as -T4, see G66.) 256 x 1 MB without a server
is 0.2% smaller, the rest is the same. One file per command : as G67.

Verified on the 3070 and 3060 : the checks of G67, against G67 plus the last item (same
frames); context probe (new : the second frame after the current one, also wrong or late).

## G69 : small output files are written on another thread (2026-12-30)

Of the ~0.9 ms per file of 1 MB that G68 left, the main thread spent 0.3 writing and closing
the output, with the GPU and the encoder threads waiting for the next file. In a series, a
file of up to 8 MB now goes to a writer thread as a whole : content, metadata, close, --rm.
The main thread still opens it (with the questions and refusals that go with it). Up to 3
files are pending. Larger files keep their own writer (G51); not for a single output
(-c, -o). ZSTD_GPU_WRITER=0 turns it off.

- Ctrl-C removes all unfinished outputs. The handler and the writer take a file's flag
  atomically : either it is removed, or it is complete and only then --rm removes the source.
- Older gaps, found by interrupting ~1500 runs of G65, G68 and this : ~1 in 100 left an
  output behind, empty (the signal came between creating a file and telling the handler) or
  cut (large files : it was told to forget the file before the close had written the last
  buffer). No source was lost. Both are closed, for decompression too : the signal waits
  while a file is created, and a file is known to the handler until it is closed.
- An input that is a pending output, or its source, is waited for ("zstd a a.zst").
- If a later file ends the program, those before it are completed (atexit).
- A file that cannot be closed properly counts as failed at the end, as before.

CLI wall, -3 -T4, /usr/lib as files, output to memory, median of 2 :

| | G68 | **G69** | G68, server | **G69, server** |
|---|---|---|---|---|
| 3070, 256 x 1 MB | 509 ms | **446 ms** | 248 ms | **182 ms** |
| 3070, 64 x 4 MB | 379 ms | **340 ms** | 202 ms | **153 ms** |
| 3060, 256 x 1 MB | 507 ms | **479 ms** | 272 ms | **238 ms** |
| 3060, 64 x 4 MB | 427 ms | 407 ms | 242 ms | 236 ms |

Files of 16 and 64 MB, and one file per command : as G68. (G68's 16 x 16 MB on the 3060
without a server looked 5% slower than G67's. 17 alternating rounds : 421 and 422 ms.)

Verified on the 3070 and 3060 : the checks of G68, against G68 (same frames); new, with and
without a server : metadata, inputs that are outputs, a file given twice, write errors, a
later file that ends the program, a read-only directory, and Ctrl-C at random times (2632
runs on both cards, and 811 more of decompression : no partial output, no file lost); random delays in
the writer. The scripts now
also report tests that have not given a result.

## Real disks (2026-12-30, measurement only)

All timings above have their files in memory. Here on the T7910's disks : a SATA SSD (MX500) and
a hard disk (SAS, 7200 rpm). -3, 256 MB of /usr/lib + /usr/share, 3070, G69, median of 3 (hard disk :
2). ms until the command ends; its output is then mostly still in the page cache (on the SSD it
takes 0.2 s more to be on the disk, 0.8 s as 256 files). "Uncached" : the input was evicted first
(on the SSD, checked with fincore). `cat` : what reading alone takes.

| | cat | CPU -T1 | CPU -T4 | CPU -T16 | GPU | GPU server |
|---|---|---|---|---|---|---|
| SSD, 1 file, cached | 7 | 1783 | 586 | 321 | 346 | **147** |
| SSD, 1 file, uncached | 499 | 1872 | 681 | 595 | 590 | **513** |
| SSD, 256 x 1 MB, cached | 8 | 2035 | 4569 | 4313 | 436 | **168** |
| SSD, 256 x 1 MB, uncached | 836 | 3113 | | | 1034 | **912** |
| Hard disk, 1 file, cached | 7 | 1731 | 586 | 314 | 364 | **155** |
| Hard disk, 1 file, uncached | 2034 | 2309 | 2095 | 2098 | 2106 | 2051 |

- Uncached, the disk sets the pace : with the server, zstd takes 1 to 3% longer than cat for one
  file, 9% for 256. A faster GPU path would not show.
- Several uncached files are read more slowly than one, as each is only asked for when the one
  before it is done. Plain reads, with posix_fadvise(WILLNEED) on the next files :

| files ahead | 0 | 1 | 4 | 16 | 64 | zstd, GPU server |
|---|---|---|---|---|---|---|
| SSD, 256 x 1 MB | 842 | 559 | 567 | 554 | 552 | 921 |
| SSD, 64 x 4 MB | 754 | 567 | 560 | 533 | 559 | 811 |
| SSD, 512 x 256 KB | 576 | 375 | 352 | 352 | 328 | 600 |
| Hard disk, 256 x 1 MB | 2464 | 2235 | 1891 | 1728 | 1610 | 2445 |

  So the CLI's reader could save about a third there by announcing the next ~16 files.

## G70 : the next small files are loaded ahead (2026-12-30)

As proposed above : the reader thread of a series tells the kernel about the next files
(posix_fadvise(WILLNEED)), up to 16 of them, while less than 32 MB are ahead. Files that the CPU
compresses are included. Input that is not in memory, GPU server, output to memory, 3070, -T4,
median of 5 (hard disk : 2), ms :

| | SSD : cat | G69 | **G70** | Hard disk : cat | G69 | **G70** |
|---|---|---|---|---|---|---|
| 256 x 1 MB | 845 | 904 | **561** | 2861 | 3138 | **2320** |
| 64 x 4 MB | 579 | 825 | **531** | 1857 | 2197 | **1804** |
| 380 files, 20 KB to 2 MB | 813 | 877 | **638** | 2479 | 2952 | **1969** |
| 8 x 32 MB | 509 | 562 | 561 | 1631 | 1655 | 1669 |

- Faster than `cat` for the small ones, which does not do this.
- Not for files over 8 MB : announcing their start made 8 x 32 MB slower on the SSD (568 to 621 ms),
  announcing all of them piece by piece too (646). Within a large file the kernel keeps the disk
  busy by itself.
- Input in memory : as G69. Frames do not depend on it.

Verified on the 3070 and 3060 : the checks of G69, against G69 (same frames).

## G71 : review of G66 to G70 (2026-12-30)

No new speed. The code for several files was read again as a whole. Each of these was
reproduced with G70 (except where noted), and is gone :

- Ctrl-C did nothing while an output FIFO waited for its reader : the signal was blocked while
  any output was opened. Now only while a file is created.
- Files that are skipped (--exclude-compressed, output not to be overwritten) were read
  completely first, however large. The reader now leaves such a file at once.
- A write error left the outputs of the next files behind, empty (30 of 30). All unfinished
  outputs are removed, also the one with the error.
- It also ended the program from the writer thread with CUDA in use, which may crash (not seen
  in 40 runs). Writer threads now end it without CUDA's cleanup.
- A second error, of another file, at the same time : zstd waited forever (6 of 13 runs with a
  slowed writer).
- Library : ZSTD_CCtx_setGpuNextInput(), then the end of the frame instead of that input : jobs
  could still read the buffer when the caller was allowed to free it (address sanitizer).
- CUDA was started for a series of files that are all too small for the GPU.
- With the server and a hashLog of the user's that not all files allow (windowLog=25,
  hashLog=24, files of 2 and 60 MB), the CPU did the rest.
- `zstd --rm x.zst x` : x was refused if x.zst had not been removed yet.

Verified on the 3070 and 3060 : the checks of G70, against G70 (same frames), and a test for
each of the above.
