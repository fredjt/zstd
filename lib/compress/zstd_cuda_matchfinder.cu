/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under both the BSD-style license (found in the
 * LICENSE file in the root directory of this source tree) and the GPLv2 (found
 * in the COPYING file in the root directory of this source tree).
 * You may select, at your option, one of the above-listed licenses.
 */

/**
 * @file zstd_cuda_matchfinder.cu
 * @brief GPU-accelerated match finding for zstd (POC).
 *
 * Architecture (batched + windowed + pipelined):
 *
 *  - The device holds a sliding window (up to 1 MB) of input bytes and a
 *    persistent hash table (fingerprint -> latest position, stored as
 *    position+1 with 0 meaning empty). Table state carries across 128 KB
 *    frame blocks, mirroring the CPU match state's window semantics, so
 *    matches may cross block boundaries (G14).
 *
 *  - Blocks are processed in batches of B. Per batch:
 *      copy stream : [window memmove] + H2D append of the batch bytes
 *      compute     : wait -> fillHist (fingerprint per position, in position
 *                    order) -> stable LSD radix over the hash bits (rows
 *                    grouped, each row in position order - G27) -> search
 *                    (the best of the closest in-batch row predecessors and
 *                    the pre-batch table entry - G54; it also updates
 *                    the table for the next batch - G61) -> greedy.
 *                    The radix is stable and its input is position-ordered,
 *                    so the rows - and the compressed output - are
 *                    deterministic across runs (G27).
 *      copy stream : wait -> D2H of the per-position candidates
 *    Pinned staging has one slot per pipeline depth (ZSTD_GPU_DEPTH, G26) so
 *    the H2D of batch k+1 overlaps the compute of batch k (G10 intent, first
 *    actually realized by G26). One sync per batch, not per block (G11).
 *
 *  - The search uses the CPU's exact fingerprint hash (minMatch-dependent),
 *    a ZSTD_GPU_MIN_MATCH-byte prefilter and a window-age check before the
 *    per-position count
 *    (G12). Greedy sequence resolution (non-overlapping, in position order)
 *    runs on the device (G13) : each block is split into segments that are
 *    walked in parallel, one warp each, jumping past each emitted match;
 *    matches that continue across a segment boundary are merged (G49).
 *
 * See doc/gpu_matchfinding_design.md for the full design rationale and the
 * tradeoffs vs. the CPU match finder.
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>   /* madvise, mmap */
#include <unistd.h>
#ifdef __linux__
#  include <sys/syscall.h>   /* memfd_create */
#endif
#include <pthread.h>       /* the CUDA runtime needs it too, whatever ZSTD_MULTITHREAD says */

#include "zstd_cuda_matchfinder.h"
#include "zstd_gpu_mf_remote.h"   /* G43 phase 2b : remote (daemon-hosted) match finder dispatch */

/* ======================================================================== */
/* Constants                                                                 */
/* ======================================================================== */

#define ZSTD_GPU_BLOCKSIZE      131072u                  /* 128 KB frame block */
#define ZSTD_GPU_MAX_SEQS       (ZSTD_GPU_BLOCKSIZE / 4) /* 32768 seqs/block max */
#define ZSTD_GPU_MATCH_CAP      8u                       /* bytes the search needs in the block at a position */
/* G48 : bytes the search's prefilter requires to be equal, i.e. the shortest
 * match emitted (was all 8 loaded bytes). 5 gains little over 6 and is 10-12%
 * slower at level 3 on real files. Must stay in [4, 8] : sequences per
 * block are bounded by BLOCKSIZE / 4. */
#define ZSTD_GPU_MIN_MATCH      6u
/* G53 : the search measures each match, up to these lengths, in the same pass
 * that finds it, and packs the result with the offset (at most WINDOW_MAX, so
 * 21 bits) into the candidate word. The greedy then only goes back to the data
 * for the matches that reach a limit. */
#define ZSTD_GPU_CAND_FWD       24u                      /* bytes measured forward, from the match start */
#define ZSTD_GPU_CAND_BACK      8u                       /* bytes measured backward */
#define ZSTD_GPU_CAND_OFFBITS   21u
#define ZSTD_GPU_CAND_FWDBITS   5u
/* G54 : how the greedy chooses. */
#define ZSTD_GPU_LAZY           3u                       /* positions after a match that may beat it */
#define ZSTD_GPU_REP_MIN        4u                       /* shortest match at the previous offset */
#define ZSTD_GPU_WINDOW_PAD     64u                      /* readable bytes after the device window */
#define ZSTD_GPU_BATCH_BLOCKS   16u
#define ZSTD_GPU_THREADS        256u                     /* threads per CUDA block */
/* G36 : "fat" radix CUDA blocks. The radix pipeline's position kernels
 * (gpuFillHist, gpuRadixHist, gpuRadixScatter) each cover ZSTD_GPU_RADIX_E
 * consecutive segments of ZSTD_GPU_THREADS positions per CUDA block
 * (segment-major : every per-segment load/store stays coalesced), so the
 * radix grid is ZSTD_GPU_RADIX_E x smaller. The per-block histogram rows
 * (d_blockHist, d_blockStartLocal - written by the hist/fillHist and read
 * + written by ScanL1, ~24 MB/batch at the old 8192-block grid) shrink by
 * the same factor, which is most of the radix's ScanL1 cost; the key
 * scatter traffic is unchanged. The sort RESULT is bit-identical : the
 * fat block's rank simply counts its whole 1024-position span, and the
 * scans prefix over the coarser partition. the search keeps the 1:1
 * grid (they are not histogram-bound). */
#define ZSTD_GPU_RADIX_E        8u
#define ZSTD_GPU_RADIX_POS      (ZSTD_GPU_THREADS * ZSTD_GPU_RADIX_E)  /* 1024 */
/* G49 : the greedy splits each frame block into one segment per warp and
 * parses the segments in parallel, so the walk's dependent-load chain is
 * ZSTD_GPU_GREEDY_WARPS times shorter. 64 segments of 2 KB (G59; G54 : 32,
 * G50 : 16) cost ~0.05% of size. The stitch shares its threads out between them. */
#define ZSTD_GPU_GREEDY_THREADS 1024u
#define ZSTD_GPU_GREEDY_WARPS   64u
#define ZSTD_GPU_STITCH_LANES   (ZSTD_GPU_GREEDY_THREADS / ZSTD_GPU_GREEDY_WARPS)
#define ZSTD_GPU_GREEDY_SEG     (ZSTD_GPU_BLOCKSIZE / ZSTD_GPU_GREEDY_WARPS)   /* bytes per segment */
#define ZSTD_GPU_GREEDY_SEGSEQS (ZSTD_GPU_MAX_SEQS / ZSTD_GPU_GREEDY_WARPS)    /* sequences per segment, max */
/* G55 : sort keys of 4 bytes. The first pass sorts on the low bits of the hash,
 * which are not needed after it : its output holds the other hash bits above the
 * position's index in the batch. ZSTD_gpuRadixPlan() makes the first pass wide
 * enough for the rest to fit. */
#define ZSTD_GPU_POSBITS        21u                      /* a position's index in the batch (B = 16) */
#define ZSTD_GPU_MAX_HASHLOG    20u                      /* 32 - POSBITS + MAX_PASS_BITS */
/* G55 : earlier positions with the same hash that the search compares. They come
 * from shared memory, so the number hardly matters for the speed. */
#define ZSTD_GPU_TRIES          16u
#define ZSTD_GPU_MAX_POSBITS    23u                      /* bits for B*BLOCKSIZE (B=64) */
/* G30 : radix digit width cap. Passes are ceil(hashLog/9) wide at most, so
 * bins <= 512 and the static shared arrays below (s_wcnt, s_digit, s_hist)
 * are sized for 512 bins unconditionally. */
#define ZSTD_GPU_MAX_PASS_BITS  9u
#define ZSTD_GPU_MAX_BINS       (1u << ZSTD_GPU_MAX_PASS_BITS)
/* G59 : CUDA blocks per group of the two-level scan. The two levels are serial, so
 * the shortest total is near the square root of the number of blocks (1024). */
#define ZSTD_GPU_SCAN_GROUP     32u
/* G59 : in the middle of a match, only one candidate in THIN is stored. */
#define ZSTD_GPU_THIN           4u                       /* a power of 2 */

/* ======================================================================== */
/* Device helpers                                                            */
/* ======================================================================== */

__device__ __forceinline__ unsigned long long gpuRead64(const unsigned char* p)
{
    /* A memcpy from a byte pointer compiles to 8 single-byte loads. Two aligned
     * loads instead : reads up to 15 bytes past p, see ZSTD_GPU_WINDOW_PAD. */
    unsigned const shift = (unsigned)((size_t)p & 7u) * 8u;
    const unsigned long long* const q = (const unsigned long long*)((size_t)p & ~(size_t)7);
    unsigned long long const lo = q[0];
    unsigned long long const hi = q[1];
    return shift ? (lo >> shift) | (hi << (64u - shift)) : lo;
}

__device__ __forceinline__ unsigned gpuRead32(const unsigned char* p)
{
    unsigned v;
    memcpy(&v, p, 4);
    return v;
}

/* Equal bytes at a and q, up to ZSTD_GPU_CAND_FWD; u : the 8 bytes at a. */
__device__ __forceinline__ unsigned gpuMeasure(const unsigned char* a, unsigned long long u, const unsigned char* q)
{
    unsigned long long const d0 = u ^ gpuRead64(q);
    if (d0) return (unsigned)(__ffsll((long long)d0) - 1) >> 3;
    unsigned long long const d1 = gpuRead64(a + 8) ^ gpuRead64(q + 8);
    unsigned long long const d2 = gpuRead64(a + 16) ^ gpuRead64(q + 16);
    return d1 ? 8u + ((unsigned)(__ffsll((long long)d1) - 1) >> 3)
         : d2 ? 16u + ((unsigned)(__ffsll((long long)d2) - 1) >> 3)
         : ZSTD_GPU_CAND_FWD;
}
/* What a match saves, in units of 1/4 byte, like the lazy CPU strategies. */
__device__ __forceinline__ int gpuGain(unsigned len, unsigned off)
{
    return (int)(len * 4u) - (int)(31u - (unsigned)__clz(off));
}

/* The CPU's exact fingerprint hash (zstd_compress_internal.h ZSTD_hashPtr),
 * minMatch-dependent. Reproduced bit-for-bit so the GPU candidate set matches
 * the CPU fast match finder's. G41 : split into a word form and a pointer
 * wrapper - gpuSearch loads a position's 8 window bytes once and feeds them
 * to BOTH the hash and the prefilter, so the hash must be computable from an
 * already-loaded word. Bit-identical to the old pointer form : for mls == 4
 * the low 4 bytes of the 8-byte little-endian word ARE gpuRead32(p). */
__device__ __forceinline__ unsigned gpuHashU64(unsigned long long u, unsigned hBits, unsigned mls)
{
    if (mls == 4) {
        /* 32-bit WRAPPING multiply, exactly like the CPU's ZSTD_hash4
         * ((U32)(ZSTD_read32(p) * Prime5)) >> (32 - hBits). Promoting the
         * product to 64 bits first would keep 64-hBits significant bits and
         * the (unsigned) cast would then truncate: h would no longer be
         * bounded by hBits, and d_hist[h] would access far out of bounds. */
        return ((unsigned)u * 2654435761u) >> (32 - hBits);
    }
    switch (mls) {
        case 5:  return (unsigned)((((u << (64-40)) * 889523592379ULL)      >> (64 - hBits)));
        case 6:  return (unsigned)((((u << (64-48)) * 227718039650203ULL)   >> (64 - hBits)));
        case 7:  return (unsigned)((((u << (64-56)) * 58295818150454627ULL) >> (64 - hBits)));
        default: return (unsigned)((((u << (64-40)) * 889523592379ULL)      >> (64 - hBits)));
    }
}

__device__ __forceinline__ unsigned gpuHash(const unsigned char* p, unsigned hBits, unsigned mls)
{
    if (mls == 4)
        return gpuHashU64((unsigned long long)gpuRead32(p), hBits, mls);
    return gpuHashU64(gpuRead64(p), hBits, mls);
}

/* Map a batch position t (0..totalPos-1) to (block i, absolute position a,
 * position-within-block pib). A block of `size` bytes contributes (size-7)
 * valid positions (the last 7 cannot start an 8-byte fingerprint). */
__device__ void gpuBatchLocate(const unsigned* d_blockMeta, unsigned B, unsigned t,
                               unsigned& i, unsigned& a, unsigned& pib)
{
    for (i = 0; ; i++) {
        unsigned const size = d_blockMeta[i*2 + 1];
        unsigned const n = (size >= 8) ? (size - 7) : 0;
        if (t < n) {
            pib = t;
            a = d_blockMeta[i*2] + t;
            return;
        }
        t -= n;
    }
}

/* G61 : the same, for positions in increasing order (in the search, where they are not,
 * it is no faster). Normally all blocks before this one are full. */
__device__ __forceinline__ void gpuBatchLocateFast(const unsigned* d_blockMeta, unsigned B, unsigned t,
                                                   unsigned& i, unsigned& a, unsigned& pib)
{
    i = t / (ZSTD_GPU_BLOCKSIZE - 7u);
    if (i >= B) i = B - 1u;
    pib = t - i * (ZSTD_GPU_BLOCKSIZE - 7u);
    a = d_blockMeta[i*2] + pib;
    if (d_blockMeta[i*2] - d_blockMeta[0] == i * ZSTD_GPU_BLOCKSIZE && pib + 7u < d_blockMeta[i*2 + 1]) return;
    gpuBatchLocate(d_blockMeta, B, t, i, a, pib);
}

/* ======================================================================== */
/* Kernels                                                                   */
/* ======================================================================== */

/* Device search, first stage (G6; G27 : the per-hash histogram was dropped -
 * the radix needs no row starts). One thread per valid position : computes
 * the fingerprint once and writes it to d_hash, in position order (thread t
 * writes d_hash[t]) - the stable radix's position-ordered input, and the
 * insert's cache (until G61). */
__global__ void gpuFillHist(const unsigned char* __restrict__ d_window, unsigned winBase,
                            const unsigned* __restrict__ d_blockMeta, unsigned B,
                            unsigned hashLog, unsigned mls,
                            unsigned* __restrict__ d_hash,
                            unsigned totalPos,
                            unsigned* __restrict__ d_blockHist,
                            unsigned digit0Mask, unsigned bins0)
{
    /* G23.1 : the per-block metadata is cached in shared memory once per CUDA
     * block. The per-thread gpuBatchLocate walk over d_blockMeta was a chain
     * of dependent global loads (up to B iterations) executed by every thread;
     * the shared copy turns it into cheap shared-memory reads. */
    __shared__ unsigned s_meta[ZSTD_GPU_MAX_BATCH * 2];
    /* G29 : digit-0 histogram, fused (design rules in the note above the
     * radix kernels : zeroed by all threads, sync, guarded atomicAdd,
     * sync, full-coverage unconditional write-back). G30 : digit 0 is just
     * wider - digit0Mask/bins0 describe the first pass's digit. */
    __shared__ unsigned s_hist[ZSTD_GPU_MAX_BINS];
    {
        unsigned const nMeta = B * 2u;
        for (unsigned e = threadIdx.x; e < nMeta; e += blockDim.x)
            s_meta[e] = d_blockMeta[e];
    }
    for (unsigned e = threadIdx.x; e < bins0; e += blockDim.x) s_hist[e] = 0u;
    __syncthreads();

    /* G36 : fat block - ZSTD_GPU_RADIX_E segments of blockDim consecutive
     * positions, segment-major (each segment's d_hash stores and window
     * reads stay coalesced). The fused digit-0 histogram now describes the
     * fat block's whole span, which is exactly what the scans (launched on
     * the fat grid) prefix over. */
    unsigned const tFirst = (blockIdx.x * blockDim.x) * ZSTD_GPU_RADIX_E + threadIdx.x;
    #pragma unroll
    for (unsigned s = 0; s < ZSTD_GPU_RADIX_E; s++) {
        unsigned const t = tFirst + s * blockDim.x;
        if (t < totalPos) {
            unsigned i, a, pib;
            gpuBatchLocateFast(s_meta, B, t, i, a, pib);
            unsigned const h = gpuHash(d_window + (a - winBase), hashLog, mls);
            d_hash[t] = h;
            /* G29 : digit 0 of the hash is its low passBits[0] bits - counted
             * right here, where the hash is in registers, so pass 0 needs no
             * standalone gpuRadixHist re-read of the array this just wrote. */
            atomicAdd(&s_hist[h & digit0Mask], 1u);
        }
    }
    __syncthreads();
    for (unsigned e = threadIdx.x; e < bins0; e += blockDim.x)
        d_blockHist[blockIdx.x * bins0 + e] = s_hist[e];
}

/* ======================================================================== */
/* Deterministic row construction (G27)                                     */
/*                                                                          */
/* The rows must come out in a deterministic order, and each row in          */
/* position order, so the search's in-batch predecessor (d_sorted[j-1]) is   */
/* exactly the closest previous same-hash position and the compressed output */
/* is bit-identical across runs (G26 finding 2 : the counting sort's         */
/* cross-warp atomicAdd slot order was scheduling-dependent, so q1 - and the */
/* csize - flapped run to run on high-hit content).                         */
/*                                                                          */
/* The construction is the pre-G21 LSD radix over the hash bits, rebuilt on  */
/* the G23.2 warp-aggregation technique, with the G28/G29 fusions :          */
/*   1. gpuFillHist writes each position's hash into d_hash, in position     */
/*      order (thread t writes d_hash[t]) AND fuses the first                 */
/*      pass's histogram (digit 0) into the same kernel - the G28 profile    */
/*      showed the standalone gpuRadixHist re-reading the whole key array    */
/*      (16 MB at B=16) right after fillHist had just written it, while the  */
/*      hash it counts was already in fillHist's registers.                  */
/*   2. G30 : nPasses = ceil(hashLog/9) LSD passes over the low (hash) bits */
/*      of the packed word, with the widths spread by ZSTD_gpuRadixPlan so */
/*      no pass exceeds 9 bits (<= 512 bins). hashLog 17-18 - levels 1-5 - */
/*      thus fit TWO passes instead of three. A stable LSD sort covering */
/*      all hash bits in consecutive LSB-first groups yields the identical */
/*      final order for any width partition, so the frame is bit-identical */
/*      across schemes (G30 verified this by frame md5). The absPos half is */
/*      never touched : the input is already in position order and every */
/*      pass is stable, so within a hash row the elements keep their input */
/*      (position) order.                                                   */
/*   3. Each pass is {gpuRadixHist?, gpuRadixScanL1, gpuRadixScanL2,         */
/*      scatter}. G29 fuses ONLY the digit-0 histogram into gpuFillHist :    */
/*      fillHist writes d_hash in position order, so its per-CUDA-block   */
/*      digit counts already describe the layout pass 0's scans need. The    */
/*      scatter must NOT fuse the next digit's histogram (G29 first landed   */
/*      exactly that; tests/gpu_sort_test.cu caught it pre-commit) : the     */
/*      scatter permutes, so its input's per-block counts differ from its    */
/*      output's. The digit TOTALS are identical - which is why a fused-vs-  */
/*      standalone histogram check still passes - but blockStartLocal is a   */
/*      prefix ACROSS blocks and must describe the OUTPUT layout the next    */
/*      pass scatters from. Feeding it the input layout scatters pass >= 1   */
/*      into holes and wild d_slot indices (an Xid 31 fault on DEVBOX0's     */
/*      CLI run before the fix). Passes >= 1 keep the standalone             */
/*      gpuRadixHist. G28's earlier "fuse each pass's histogram into the     */
/*      previous scatter" attempt - the same input-vs-output layout bug -    */
/*      is very likely the run-to-run nondeterminism logged and reverted     */
/*      back then. The scatter's local rank - the number of earlier input    */
/*      elements of the same CUDA block carrying the same digit - is         */
/*      computed with __match_any_sync inside the warp and a per-warp count  */
/*      array across warps. The pre-G21 code spent an O(blockDim^2) shared   */
/*      loop here, which was most of the radix's 0.435 ms/batch. Both paths  */
/*      are deterministic and input-order, so the sort is stable end to end. */
/*   4. G55 : no permutations any more (G31 : each pass recorded its own, for  */
/*      the search to find a position's row). The search runs in row order.    */
/*                                                                          */
/* The passes go back and forth between d_hash and d_keyB (G61 : nothing      */
/* needs the hashes after the first one); which of them holds the sorted     */
/* rows depends on the number of passes (sortedRow = cur). Batches never     */
/* overlap on the compute stream, so both can be reused.                     */
/* ======================================================================== */

/* Per-CUDA-block histogram of the current digit (G30 : digitBits bits,
 * <= 9 -> bins <= 512). The counts are order-insensitive, so this pass is
 * deterministic by construction.
 * G29 : the driver skips this for pass 0 (gpuFillHist fuses digit 0) and
 * launches it before every later pass's scans. It also remains the
 * reference implementation : tests/gpu_sort_test.cu checks fillHist's
 * fused digit-0 histogram against it, digit for digit. */
template <typename K>
__global__ void gpuRadixHist(const K* __restrict__ d_keys,
                             unsigned bitOffset, unsigned digitMask, unsigned bins,
                             unsigned totalPos,
                             unsigned* __restrict__ d_blockHist)
{
    __shared__ unsigned s_hist[ZSTD_GPU_MAX_BINS];
    for (unsigned e = threadIdx.x; e < bins; e += blockDim.x) s_hist[e] = 0;
    __syncthreads();
    /* G36 : fat block (see gpuFillHist) - ZSTD_GPU_RADIX_E coalesced
     * segments per CUDA block. */
    unsigned const tFirst = (blockIdx.x * blockDim.x) * ZSTD_GPU_RADIX_E + threadIdx.x;
    #pragma unroll
    for (unsigned s = 0; s < ZSTD_GPU_RADIX_E; s++) {
        unsigned const t = tFirst + s * blockDim.x;
        if (t < totalPos) {
            unsigned const d = (unsigned)((d_keys[t] >> bitOffset) & digitMask);
            atomicAdd(&s_hist[d], 1);
        }
    }
    __syncthreads();
    for (unsigned e = threadIdx.x; e < bins; e += blockDim.x)
        d_blockHist[blockIdx.x * bins + e] = s_hist[e];
}

/* Level-1 scan : per group of ZSTD_GPU_SCAN_GROUP CUDA blocks, per digit, the exclusive
 * within-group prefix (d_blockStartLocal) and the group total (d_groupTotal).
 * Serial per digit, one thread per digit (G30 : launched with `bins`
 * threads) : deterministic. */
__global__ void gpuRadixScanL1(const unsigned* __restrict__ d_blockHist,
                               unsigned bins, unsigned nBlocks,
                               unsigned* __restrict__ d_blockStartLocal,
                               unsigned* __restrict__ d_groupTotal)
{
    unsigned const d = threadIdx.x;          /* digit */
    unsigned const g = blockIdx.x;           /* group */
    unsigned const cb0 = g * ZSTD_GPU_SCAN_GROUP;
    unsigned const cb1 = min(cb0 + ZSTD_GPU_SCAN_GROUP, nBlocks);
    unsigned running = 0;
    for (unsigned cb = cb0; cb < cb1; cb++) {
        d_blockStartLocal[cb * bins + d] = running;
        running += d_blockHist[cb * bins + d];
    }
    d_groupTotal[g * bins + d] = running;
}

/* Level-2 scan : digit totals, the digit prefix (d_digitStart), and the group
 * prefix (d_groupPrefix). One block, one thread per digit (G30 : `bins`
 * threads). */
__global__ void gpuRadixScanL2(const unsigned* __restrict__ d_groupTotal,
                               unsigned bins, unsigned nGroups,
                               unsigned* __restrict__ d_digitTotal,
                               unsigned* __restrict__ d_digitStart,
                               unsigned* __restrict__ d_groupPrefix)
{
    unsigned const d = threadIdx.x;
    unsigned total = 0;
    for (unsigned g = 0; g < nGroups; g++) total += d_groupTotal[g * bins + d];
    d_digitTotal[d] = total;
    {   /* G61 : exclusive prefix, by rows of 32 digits */
        __shared__ unsigned s_row[ZSTD_GPU_MAX_BINS / 32u];
        unsigned const lane = d & 31u, row = d >> 5;
        unsigned sum = total;
        for (unsigned o = 1u; o < 32u; o *= 2u) {
            unsigned const up = __shfl_up_sync(0xFFFFFFFFu, sum, o);
            if (lane >= o) sum += up;
        }
        if (lane == 31u || d == bins - 1u) s_row[row] = sum;
        __syncthreads();
        sum -= total;
        for (unsigned q = 0; q < row; q++) sum += s_row[q];
        d_digitStart[d] = sum;
    }
    {
        /* Prefix over the per-group totals for this digit : group g starts at
         * the sum of the digit's counts in all earlier groups. */
        unsigned running = 0;
        for (unsigned g = 0; g < nGroups; g++) {
            d_groupPrefix[g * bins + d] = running;
            running += d_groupTotal[g * bins + d];
        }
    }
}

/* Stable scatter : place each key at its sorted position.
 * dst = digitStart[d] + groupPrefix[g][d] + blockStartLocal[cb][d] + rank,
 * where rank is the number of earlier-input elements of this CUDA block
 * carrying digit d - the element's input-order rank within (block, digit).
 * That is what makes the LSD sort stable : equal digits keep their input
 * order, so after the hash-bit passes each row is in position order.
 *
 * G27 : rank via warp aggregation (the G23.2 technique) instead of the old
 * O(blockDim^2) shared loop. Within a warp, __match_any_sync groups the
 * same-digit lanes and the group's leader publishes its size in one shared
 * write; across warps, each thread sums the per-warp counts of the warps
 * below it. Deterministic (no atomic ordering involved) : rank =
 * sum_{w' < myWarp} s_wcnt[w'][d] + popc(lane-mask below me in my group).
 * blockDim is ZSTD_GPU_THREADS (256 = 8 warps).
 *
 * G59 : the block's keys are first sorted by digit in shared memory, then written
 * in that order : a warp's 32 stores go to a few runs of consecutive addresses
 * instead of 32 different places. */
template <typename K>
__global__ void gpuRadixScatter(const K* __restrict__ d_keys,
                                unsigned bitOffset, unsigned digitMask, unsigned bins,
                                unsigned totalPos,
                                const unsigned* __restrict__ d_digitStart,
                                const unsigned* __restrict__ d_groupPrefix,
                                const unsigned* __restrict__ d_blockStartLocal,
                                const unsigned* __restrict__ d_blockHist,
                                K* __restrict__ d_keysB,
                                unsigned packBits)   /* pass 0 : its digit's width; else 0 */
{
    unsigned const lane = threadIdx.x & 31u;
    unsigned const warp = threadIdx.x >> 5u;
    unsigned const g = blockIdx.x / ZSTD_GPU_SCAN_GROUP;
    /* G36 : fat block - this CUDA block scatters ZSTD_GPU_RADIX_E
     * consecutive segments of blockDim positions (segment-major, so every
     * key load stays coalesced). Stability across segments :
     * an element's rank must count ALL earlier same-digit elements of the
     * fat block's span -
     *   rank = (earlier segments, all warps)      s_prior[dd], accumulated
     *        + (this segment, lower warps)        s_wcnt[w][dd]
     *        + (this warp, lower lanes)           popc(mask & below)
     * s_wcnt is overwritten per segment (it describes the CURRENT segment),
     * s_prior accumulates the earlier ones. Integer adds are order-exact,
     * so the accumulation stays deterministic. */
    unsigned const tFirst = (blockIdx.x * blockDim.x) * ZSTD_GPU_RADIX_E + threadIdx.x;
#if __CUDA_ARCH__ >= 700
    /* G36 : s_wcnt is zeroed per segment (see below), so it is stored flat
     * and zeroed with 16-byte shared stores - 2 uint4 stores per thread per
     * segment (G59 : 16-bit counts) instead of 16 scalar ones (the scalar zeroing cost ~20 us/batch
     * on the 512-bin pass). Reader/writer indexing is unchanged :
     * s_wcntU[w * bins + dd] (rows are `bins` wide, bins % 4 == 0). One
     * array, cast to uint4 for the zeroing (16B-aligned). */
    __shared__ __align__(16) unsigned short s_wcntU[8u * ZSTD_GPU_MAX_BINS]; /* per-warp digit counts, CURRENT segment (8 KB) */
    __shared__ unsigned s_base[ZSTD_GPU_MAX_BINS];        /* digit -> output index - index in s_out */
    __shared__ unsigned s_row[ZSTD_GPU_MAX_BINS / 32u];
    __shared__ K s_out[ZSTD_GPU_RADIX_POS];               /* this block's output, sorted */
    __shared__ unsigned short s_dig[ZSTD_GPU_RADIX_POS];  /* ... and its digits */
    __shared__ unsigned s_prior[ZSTD_GPU_MAX_BINS];                    /* earlier-segment digit totals (2 KB) */
    {
        uint4* const v = (uint4*)s_wcntU;
        unsigned const nU = (8u * bins) / 8u;   /* uint4 cells to zero (this pass's bins) */
        for (unsigned e = threadIdx.x; e < nU; e += blockDim.x)
            v[e] = make_uint4(0u, 0u, 0u, 0u);
    }
    /* s_prior starts at the digit's first index in s_out : the exclusive prefix of
     * the block's histogram, by rows of 32 digits. */
    unsigned pre[2] = { 0u, 0u };
    for (unsigned k = 0; k < 2u; k++) {
        unsigned const row = warp + k * (blockDim.x >> 5u);
        unsigned const dg = row * 32u + lane;
        unsigned const n0 = (dg < bins) ? d_blockHist[blockIdx.x * bins + dg] : 0u;
        unsigned sum = n0;
        for (unsigned o = 1u; o < 32u; o *= 2u) {
            unsigned const up = __shfl_up_sync(0xFFFFFFFFu, sum, o);
            if (lane >= o) sum += up;
        }
        pre[k] = sum - n0;
        if (lane == 31u && row < ZSTD_GPU_MAX_BINS / 32u) s_row[row] = sum;
    }
    __syncthreads();
    for (unsigned k = 0; k < 2u; k++) {
        unsigned const row = warp + k * (blockDim.x >> 5u);
        unsigned const dg = row * 32u + lane;
        if (dg < bins) {
            for (unsigned q = 0; q < row; q++) pre[k] += s_row[q];
            s_prior[dg] = pre[k];
            s_base[dg] = d_digitStart[dg] + d_groupPrefix[g * bins + dg]
                       + d_blockStartLocal[blockIdx.x * bins + dg] - pre[k];
        }
    }
    __syncthreads();
    #pragma unroll
    for (unsigned s = 0; s < ZSTD_GPU_RADIX_E; s++) {
        /* s_wcnt describes the CURRENT segment only : a warp's leader writes
         * ONE entry per segment (its digit group), so stale entries from the
         * previous segment would leak into this segment's rank sums - re-zero
         * every segment (vectorized : 8*bins/8 uint4 cells, strided over the
         * block's threads). s_prior is NOT re-zeroed : it accumulates the
         * earlier segments by design. */
        if (s > 0) {
            uint4* const v = (uint4*)s_wcntU;
            unsigned const nU = (8u * bins) / 8u;
            for (unsigned e = threadIdx.x; e < nU; e += blockDim.x)
                v[e] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();   /* zeroing visible ; previous segment's reads done */
        unsigned const t = tFirst + s * blockDim.x;
        unsigned const active = (t < totalPos);
        K const key = active ? d_keys[t] : (K)0;
        unsigned const dd = active ? (unsigned)((key >> bitOffset) & digitMask) : 0u;
        unsigned localRank = 0;
        unsigned grpCnt = 0;   /* leader-only : this warp's count for dd */
        /* The ballot is OUTSIDE the active branch : a full-mask sync requires
         * every lane of the warp, and the last CUDA block is partially filled
         * (totalPos % ZSTD_GPU_RADIX_POS != 0 in general) - an inactive lane
         * that skipped the ballot would deadlock the warp. Only the match_any
         * call takes the (subset) active mask. */
        unsigned const activeMask = __ballot_sync(0xFFFFFFFFu, (int)active);
        if (active) {
            unsigned const mask = __match_any_sync(activeMask, dd);
            unsigned const leader = (unsigned)__ffs(mask) - 1u;
            if (lane == leader) {
                s_wcntU[warp * bins + dd] = __popc(mask);
                grpCnt = __popc(mask);
            }
            localRank = __popc(mask & ((1u << lane) - 1u));
        }
        __syncthreads();
        if (active) {
            localRank += s_prior[dd];
            for (unsigned w = 0; w < warp; w++)
                localRank += s_wcntU[w * bins + dd];
            s_out[localRank] = packBits ? (K)(((key >> packBits) << ZSTD_GPU_POSBITS) | t) : key;
            s_dig[localRank] = (unsigned short)dd;
        }
        __syncthreads();   /* every s_wcnt/s_prior read of this segment done */
        if (grpCnt)        /* one leader per (warp, digit) : feeds the next segment */
            atomicAdd(&s_prior[dd], grpCnt);
    }
    __syncthreads();
    /* G59 : in sorted order, so that each warp writes a few runs of neighbours. */
    #pragma unroll
    for (unsigned s = 0; s < ZSTD_GPU_RADIX_E; s++) {
        unsigned const o = s * blockDim.x + threadIdx.x;
        if (tFirst - threadIdx.x + o < totalPos) d_keysB[s_base[s_dig[o]] + o] = s_out[o];
    }
#else
    /* Pre-Volta fallback (G23.2-style gating) : the original deterministic
     * O(T^2) rank, extended to the fat span - each thread counts the
     * lower-indexed positions of the fat block carrying the same digit
     * (earlier segments in full, then this segment below it). Slower on
     * dense digits, but exact, and schedulable on sm_61 where
     * __match_any_sync does not exist. Earlier segments are fully active
     * whenever a later segment has any active thread (positions are
     * segment-major), so their slots all hold real digits; slots at/after
     * totalPos carry dd = 0 but are never counted by an active thread. */
    __shared__ unsigned s_digit[ZSTD_GPU_RADIX_POS];
    #pragma unroll
    for (unsigned s = 0; s < ZSTD_GPU_RADIX_E; s++) {
        unsigned const t = tFirst + s * blockDim.x;
        unsigned const active = (t < totalPos);
        K const key = active ? d_keys[t] : (K)0;
        unsigned const dd = active ? (unsigned)((key >> bitOffset) & digitMask) : 0u;
        s_digit[s * blockDim.x + threadIdx.x] = dd;
        __syncthreads();
        if (active) {
            unsigned localRank = 0;
            for (unsigned s2 = 0; s2 < s; s2++)
                for (unsigned j = 0; j < blockDim.x; j++)
                    if (s_digit[s2 * blockDim.x + j] == dd) localRank++;
            for (unsigned j = 0; j < threadIdx.x; j++)
                if (s_digit[s * blockDim.x + j] == dd) localRank++;
            unsigned const dst = d_digitStart[dd] + d_groupPrefix[g * bins + dd]
                               + d_blockStartLocal[blockIdx.x * bins + dd] + localRank;
            d_keysB[dst] = packBits ? (K)(((key >> packBits) << ZSTD_GPU_POSBITS) | t) : key;
        }
    }
#endif
}

/* The search (G6; G27 : exact, deterministic rows; G55 : in row order). The
 * thread index is an index in the sorted array, so the earlier positions with the
 * same hash are the elements just before, closest first. Every thread loads the
 * 32 bytes around its own position into shared memory, where its neighbours find
 * the data of their candidates : one random read per position, however many
 * candidates are compared. (Until G54 the thread index was the position, and each
 * one followed the sort's permutations to its row, then read every candidate.)
 *
 * Candidates (G54) : up to ZSTD_GPU_TRIES elements of the row, then the latest
 * position before the batch, from the table (read in row order too, so coalesced).
 * The one that saves most wins, a tie goes to the closest. The search stops at the
 * first one that reaches the measuring limit, or lies outside the window.
 *
 * Result : d_cand[block][position in block] = offset and measured lengths (see
 * ZSTD_GPU_CAND_FWD), 0 without a candidate; the number of candidates per block,
 * reduced per CUDA block (G18.4).
 *
 * G61 : it also updates the table for the next batch, with the last element of each row :
 * one plain store per distinct hash, at increasing addresses. That was a kernel of its
 * own (gpuInsert), which had to read the rows and their hashes again. */
__global__ void gpuSearch(const unsigned char* __restrict__ d_window, unsigned winBase,
                          const unsigned* __restrict__ d_blockMeta,
                          unsigned hashLog, unsigned mls,
                          const unsigned* __restrict__ d_sorted,
                          const unsigned* __restrict__ d_table,
                          unsigned* __restrict__ d_tableNew,
                          unsigned B, unsigned windowSize,
                          unsigned totalPos,
                          unsigned* __restrict__ d_cand,
                          unsigned* __restrict__ d_nbCand)
{
    __shared__ unsigned s_count[ZSTD_GPU_MAX_BATCH];
    __shared__ unsigned s_meta[ZSTD_GPU_MAX_BATCH * 2];
    __shared__ unsigned s_hash[ZSTD_GPU_THREADS + ZSTD_GPU_TRIES + 1u];
    __shared__ unsigned s_abs[ZSTD_GPU_THREADS + ZSTD_GPU_TRIES + 1u];
    __shared__ unsigned long long s_data[4][ZSTD_GPU_THREADS + ZSTD_GPU_TRIES + 1u];
    unsigned const e = threadIdx.x + ZSTD_GPU_TRIES;
    if (threadIdx.x < B) s_count[threadIdx.x] = 0;
    for (unsigned k = threadIdx.x; k < B * 2u; k += blockDim.x) s_meta[k] = d_blockMeta[k];
    __syncthreads();
    unsigned i = 0, pib = 0;
    int const first = (int)(blockIdx.x * blockDim.x);
    int const active = (unsigned)first + threadIdx.x < totalPos;
    for (int pass = 0; pass < 2; pass++) {
        /* pass 0 : this thread's row element; 1 : the few before the block's first, and the
         * one after its last */
        int const after = pass && threadIdx.x == ZSTD_GPU_TRIES;
        int const j = after ? first + (int)ZSTD_GPU_THREADS
                    : pass ? first - (int)ZSTD_GPU_TRIES + (int)threadIdx.x : first + (int)threadIdx.x;
        unsigned const slot = after ? ZSTD_GPU_THREADS + ZSTD_GPU_TRIES : pass ? threadIdx.x : e;
        if (pass && threadIdx.x > ZSTD_GPU_TRIES) break;
        if (j < 0 || j >= (int)totalPos) { s_hash[slot] = 0xFFFFFFFFu; continue; }
        unsigned bi, a, bp;
        gpuBatchLocate(s_meta, B, d_sorted[j] & ((1u << ZSTD_GPU_POSBITS) - 1u), bi, a, bp);
        if (!pass) { i = bi; pib = bp; }
        unsigned const o = a - winBase;
        const unsigned char* const ap = d_window + o;
        unsigned const shift = (o & 7u) * 8u;
        const unsigned long long* const q = (const unsigned long long*)(ap - (o & 7u));
        unsigned long long w[5];
        w[0] = (o >= 8) ? q[-1] : 0ull;
        w[1] = q[0]; w[2] = q[1]; w[3] = q[2]; w[4] = q[3];
        #define ZSTD_GPU_JOIN(lo_, hi_) (shift ? ((lo_) >> shift) | ((hi_) << (64u - shift)) : (lo_))
        unsigned long long const u = ZSTD_GPU_JOIN(w[1], w[2]);
        s_data[0][slot] = ZSTD_GPU_JOIN(w[0], w[1]);   /* the 8 bytes before, 0 where there are none */
        s_data[1][slot] = u;
        s_data[2][slot] = ZSTD_GPU_JOIN(w[2], w[3]);
        s_data[3][slot] = ZSTD_GPU_JOIN(w[3], w[4]);
        s_abs[slot] = a;
        s_hash[slot] = gpuHashU64(mls == 4 ? (unsigned long long)(unsigned)u : u, hashLog, mls);
    }
    __syncthreads();
    int isCand = 0;
    if (active) {
        unsigned const h = s_hash[e];
        unsigned const a = s_abs[e];
        /* The latest position of each row, for the next batch. Not in d_table, which other
         * CUDA blocks are still reading. */
        if (s_hash[e + 1] != h) d_tableNew[h] = a + 1u;   /* 0 : empty */
        unsigned long long const u = s_data[1][e];
        const unsigned char* const ap = d_window + (a - winBase);
        unsigned qc = 0, fwd = 0, back = 0, from = 0;
        int gain = -1000;
        for (unsigned k = 1; k <= ZSTD_GPU_TRIES && s_hash[e - k] == h; k++) {
            unsigned const q = s_abs[e - k];
            if (a - q > windowSize) break;
            unsigned long long const d0 = u ^ s_data[1][e - k];
            unsigned f;
            if (d0) {
                f = (unsigned)(__ffsll((long long)d0) - 1) >> 3;
            } else {
                unsigned long long const d1 = s_data[2][e] ^ s_data[2][e - k];
                unsigned long long const d2 = s_data[3][e] ^ s_data[3][e - k];
                f = d1 ? 8u + ((unsigned)(__ffsll((long long)d1) - 1) >> 3)
                  : d2 ? 16u + ((unsigned)(__ffsll((long long)d2) - 1) >> 3)
                  : ZSTD_GPU_CAND_FWD;
            }
            if (f >= ZSTD_GPU_MIN_MATCH && gpuGain(f, a - q) > gain) { gain = gpuGain(f, a - q); fwd = f; qc = q; from = k; }
            if (fwd >= ZSTD_GPU_CAND_FWD) break;
        }
        if (fwd < ZSTD_GPU_CAND_FWD) {
            unsigned const entry = d_table[h];   /* pos+1, 0 : empty */
            if (entry != 0 && a - (entry - 1) <= windowSize) {
                unsigned const q = entry - 1;
                unsigned const f = gpuMeasure(ap, u, d_window + (q - winBase));
                if (f >= ZSTD_GPU_MIN_MATCH && gpuGain(f, a - q) > gain) { fwd = f; qc = q; from = 0; }
            }
        }
        if (fwd) {
            unsigned const qOff = qc - winBase;
            unsigned long long const before = from ? s_data[0][e - from]
                                            : (qOff >= 8) ? gpuRead64(d_window + qOff - 8)
                                            : qOff ? gpuRead64(d_window) << (64u - 8u*qOff) : 0ull;
            unsigned long long const db = s_data[0][e] ^ before;
            back = db ? (unsigned)__clzll((long long)db) >> 3 : ZSTD_GPU_CAND_BACK;
            if (back > qOff) back = qOff;
            /* G59 : the scattered stores below are the search's main cost where memory is
             * slow. In the middle of a match with one of the closest positions, the
             * next multiple of THIN has the same candidate, and the greedy extends it
             * backward : no need to store this one. Not so for the table's entries :
             * the next position's may be another, after a collision. */
            {   unsigned const in = pib & (ZSTD_GPU_THIN - 1u);
                isCand = !(in && from && from < 8u && back >= ZSTD_GPU_THIN - 1u
                          && fwd >= ZSTD_GPU_MIN_MATCH + ZSTD_GPU_THIN - in);
            }
        }
        /* In row order these stores are scattered, hence only for candidates : the
         * driver has cleared d_cand (a coalesced memset, much cheaper). */
        if (isCand) d_cand[i * ZSTD_GPU_BLOCKSIZE + pib] = (a - qc) | (fwd << ZSTD_GPU_CAND_OFFBITS)
                   | (back << (ZSTD_GPU_CAND_OFFBITS + ZSTD_GPU_CAND_FWDBITS));
    }
    if (isCand) atomicAdd(&s_count[i], 1);
    __syncthreads();
    for (unsigned k = threadIdx.x; k < B; k += blockDim.x) {
        if (s_count[k]) atomicAdd(&d_nbCand[k], s_count[k]);
    }
}

/* ======================================================================== */
/* Device greedy (G18.1; G47 warp-level walk; G49 segmented) : one CUDA block
 * per frame block, one warp per ZSTD_GPU_GREEDY_SEG-byte segment of it.
 *
 * Walk (gpuGreedyWalk, one CUDA block per segment) : each warp parses its own
 * segment, in position order. The search has measured the candidates, so most
 * decisions only need the candidate words, 128 of which are loaded at once.
 * G54 : like the CPU's strategies, it prefers what is cheap to encode :
 * - a match at the previous offset (a repcode), tested in the data for the 32
 *   positions around the current one, if it comes first and saves as much ;
 * - a candidate up to ZSTD_GPU_LAZY positions later that saves clearly more.
 * Matches are clipped at the segment's end, so the segments never overlap; a
 * match's source may lie anywhere before it, as always.
 *
 * Stitch (gpuGreedyStitch, one CUDA block per frame block) : when a segment starts with a match that continues the previous
 * one (adjacent, same offset - a match clipped at the boundary), the two are
 * merged, across any number of segments. The per-segment lists (d_tmp) are
 * then copied into one contiguous list per frame block (d_seq), which is what
 * the host reads. A match that is clipped and not continued costs at most one
 * extra sequence per boundary.
 * ======================================================================== */
/* What the stitch needs to know about a segment. */
typedef struct {
    unsigned count;                /* sequences found */
    ZSTD_GpuSequence first, last;
} GpuGreedySeg;

__global__ void gpuGreedyWalk(const unsigned char* __restrict__ d_window, unsigned winBase,
                          const unsigned* __restrict__ d_blockMeta, unsigned B,
                          const unsigned* __restrict__ d_cand,
                          const unsigned* __restrict__ d_nbCand,
                          ZSTD_GpuSequence* __restrict__ d_tmp,
                          GpuGreedySeg* __restrict__ d_seg)
{
    unsigned const gw = blockIdx.x;                  /* segment, over the batch */
    unsigned const i = gw / ZSTD_GPU_GREEDY_WARPS;   /* frame block */
    if (i >= B) return;
    if (d_nbCand[i] == 0) { if (threadIdx.x == 0) d_seg[gw].count = 0; return; }

    unsigned const size = d_blockMeta[i*2+1];
    unsigned const absStart = d_blockMeta[i*2];
    unsigned const w = gw % ZSTD_GPU_GREEDY_WARPS;
    unsigned const lane = threadIdx.x;
    unsigned const segStart = w * ZSTD_GPU_GREEDY_SEG;
    unsigned const segEnd = (segStart + ZSTD_GPU_GREEDY_SEG < size) ? segStart + ZSTD_GPU_GREEDY_SEG : size;
    ZSTD_GpuSequence* const tmp = d_tmp + ((size_t)i * ZSTD_GPU_MAX_SEQS + w * ZSTD_GPU_GREEDY_SEGSEQS);
    const unsigned* const cands = d_cand + (size_t)i * ZSTD_GPU_BLOCKSIZE;
    unsigned nb = 0;

    /* Walk. Every branch depends on ballot / shuffle results or on values
     * equal across the warp, so the 32 lanes stay converged. */
    {
        unsigned pib = segStart;
        unsigned anchor = segStart;   /* end of the previous match */
        /* G23.3 : slots are only read while pib + MATCH_CAP <= size, the last
         * one the search is guaranteed to write. */
        unsigned const endA = (segEnd >= ZSTD_GPU_MIN_MATCH) ? segEnd - ZSTD_GPU_MIN_MATCH + 1 : 0;
        unsigned const endB = (size >= ZSTD_GPU_MATCH_CAP) ? size - ZSTD_GPU_MATCH_CAP + 1 : 0;
        unsigned const slotEnd = (endA < endB) ? endA : endB;   /* slots in [pib, slotEnd) are valid */
        unsigned lastOff = 0;         /* offset of the previous match, 0 : none yet */
        #define CAND_AT(pos_) __shfl_sync(0xFFFFFFFFu, c[((pos_) - win) >> 5], (pos_) & 31u)
        #define CAND_OFF(cand_) ((cand_) & ((1u << ZSTD_GPU_CAND_OFFBITS) - 1u))
        #define CAND_LEN(cand_) (((cand_) >> ZSTD_GPU_CAND_OFFBITS) & ((1u << ZSTD_GPU_CAND_FWDBITS) - 1u))
        #define CAND_BACK(cand_) ((cand_) >> (ZSTD_GPU_CAND_OFFBITS + ZSTD_GPU_CAND_FWDBITS))
        /* G59 : what a candidate saves, with what it gains backward (up to room_ bytes). */
        #define CAND_GAIN(cand_, room_) gpuGain(CAND_LEN(cand_) + min(CAND_BACK(cand_), (room_)), CAND_OFF(cand_))
        while (pib < slotEnd) {
            /* G53 : the candidates of 128 positions at once, 4 rows of 32. */
            unsigned const win = pib & ~127u;
            unsigned c[4], m[4];
            unsigned repLen = 0, repMask = 0, repOff = 0, repRow = 4;   /* what the last repcode test found, and where */
            for (unsigned r = 0; r < 4; r++) {
                unsigned const slot = win + r*32 + lane;
                c[r] = (slot < slotEnd) ? cands[slot] : 0u;
            }
            for (unsigned r = 0; r < 4; r++) m[r] = __ballot_sync(0xFFFFFFFFu, c[r] != 0);
            while (pib < win + 128) {
                unsigned const row = (pib - win) >> 5;
                unsigned const from = 0xFFFFFFFFu << (pib & 31u);
                unsigned mask = m[row] & from;
                unsigned rmask = 0;
                unsigned pos, off, len, back = 0, extend;
                int useRep = 0;
                if (lastOff) {
                    if (repOff != lastOff || repRow != row) {
                        unsigned const slot = win + row*32 + lane;
                        unsigned const o = absStart + slot - winBase;
                        repLen = 0;
                        if (slot < slotEnd && slot + 8 <= segEnd && o >= lastOff) {
                            unsigned long long const d = gpuRead64(d_window + o) ^ gpuRead64(d_window + o - lastOff);
                            repLen = d ? (unsigned)(__ffsll((long long)d) - 1) >> 3 : 8u;
                        }
                        repMask = __ballot_sync(0xFFFFFFFFu, repLen >= ZSTD_GPU_REP_MIN);
                        repOff = lastOff;
                        repRow = row;
                    }
                    rmask = repMask & from;
                }
                if (mask == 0 && rmask == 0) { pib = win + (row + 1) * 32; continue; }
                if (rmask) {
                    unsigned const rpos = (unsigned)__ffs(rmask) - 1u;
                    unsigned const cpos = mask ? (unsigned)__ffs(mask) - 1u : 32u;
                    if (rpos <= cpos) {
                        unsigned const rl = __shfl_sync(0xFFFFFFFFu, repLen, rpos);
                        useRep = (mask == 0) || (rpos + rl <= cpos);
                        if (!useRep) {
                            /* 8 : measured no further, probably longer */
                            unsigned const cand = CAND_AT(win + row*32 + cpos);
                            useRep = (int)(rl * 4u) + 2 + (rl == 8 ? 8 : 0) >= CAND_GAIN(cand, cpos - rpos);
                        }
                        if (useRep) {
                            pos = win + row*32 + rpos;
                            off = lastOff;
                            len = rl;
                            extend = (rl == 8);
                        }
                    }
                }
                if (!useRep) {
                    unsigned cand;
                    pos = win + row*32 + (unsigned)__ffs(mask) - 1u;
                    cand = CAND_AT(pos);
                    off = CAND_OFF(cand);
                    len = CAND_LEN(cand);
                    for (unsigned d = 1; d <= ZSTD_GPU_LAZY && len < ZSTD_GPU_CAND_FWD && pos + d < win + 128; ) {
                        unsigned const next = CAND_AT(pos + d);
                        if (next && CAND_GAIN(next, pos + d - anchor) > CAND_GAIN(cand, pos - anchor) + (d == 1 ? 2 : 4)) {
                            pos += d;
                            cand = next;
                            off = CAND_OFF(cand);
                            len = CAND_LEN(cand);
                            d = 1;
                        } else {
                            d++;
                        }
                    }
                    back = CAND_BACK(cand);
                    extend = (len == ZSTD_GPU_CAND_FWD);
                }
                pib = pos;
                lastOff = off;

                unsigned const maxLen = segEnd - pib;
                unsigned const maxBack = pib - anchor;
                const unsigned char* const base = d_window + (absStart + pib - winBase);
                const unsigned char* const srcp = base - off;
                if (back < ZSTD_GPU_CAND_BACK || maxBack <= ZSTD_GPU_CAND_BACK) {
                    if (back > maxBack) back = maxBack;
                } else {
                    /* G48 : backward, up to 32 bytes : lane l checks the byte l+1
                     * before the match. The source must stay in the device window. */
                    unsigned const canStep = (lane < maxBack) && (lane < (unsigned)(srcp - d_window));
                    unsigned const stop = !canStep || base[-1 - (int)lane] != srcp[-1 - (int)lane];
                    unsigned const stopMask = __ballot_sync(0xFFFFFFFFu, stop);
                    back = stopMask ? (unsigned)__ffs(stopMask) - 1u : 32u;
                }
                /* Forward : lane l checks the 8 bytes at len + 8*l. */
                if (extend) while (len < maxLen) {
                    unsigned end = len + lane*8;
                    unsigned mismatch = 0;
                    if (end + 8 <= maxLen) {
                        unsigned long long const diff = gpuRead64(base + end) ^ gpuRead64(srcp + end);
                        if (diff) {
                            mismatch = 1;
                            end += (unsigned)(__ffsll((long long)diff) - 1) >> 3;
                        }
                    } else if (end < maxLen) {
                        while (end < maxLen && base[end] == srcp[end]) end++;
                        mismatch = (end < maxLen);
                    }
                    unsigned const misMask = __ballot_sync(0xFFFFFFFFu, mismatch);
                    if (misMask) {
                        len = __shfl_sync(0xFFFFFFFFu, end, __ffs(misMask) - 1);
                        break;
                    }
                    len += 32u * 8u;
                }
                if (len > maxLen) len = maxLen;
                if (lane == 0) {
                    ZSTD_GpuSequence sq;
                    sq.position = pib - back;
                    sq.offset = off;
                    sq.matchLength = len + back;
                    tmp[nb] = sq;
                    if (nb == 0) d_seg[gw].first = sq;
                    d_seg[gw].last = sq;
                }
                nb++;
                pib += len;
                anchor = pib;
            }
        }
        if (lane == 0) d_seg[gw].count = nb;
    }
}

__global__ void gpuGreedyStitch(unsigned B,
                          const ZSTD_GpuSequence* __restrict__ d_tmp,
                          const GpuGreedySeg* __restrict__ d_seg,
                          ZSTD_GpuSequence* __restrict__ d_seq,
                          unsigned* __restrict__ d_nbSeq,
                          const unsigned* __restrict__ d_blockMeta,
                          unsigned* __restrict__ d_litSeg)   /* NULL : no literals wanted */
{
    unsigned const i = blockIdx.x;   /* frame block */
    if (i >= B) return;
    __shared__ unsigned s_count[ZSTD_GPU_GREEDY_WARPS];            /* sequences found per segment */
    __shared__ ZSTD_GpuSequence s_first[ZSTD_GPU_GREEDY_WARPS];
    __shared__ ZSTD_GpuSequence s_last[ZSTD_GPU_GREEDY_WARPS];
    __shared__ unsigned s_skip[ZSTD_GPU_GREEDY_WARPS];             /* 1 : first sequence merged away */
    __shared__ unsigned s_dst[ZSTD_GPU_GREEDY_WARPS];              /* output index of the first kept one */
    __shared__ unsigned s_fixIdx[ZSTD_GPU_GREEDY_WARPS];           /* merged sequence to patch ... */
    __shared__ unsigned s_fixLen[ZSTD_GPU_GREEDY_WARPS];           /* ... and its final length (0 : none) */
    unsigned const w = threadIdx.x / ZSTD_GPU_STITCH_LANES;
    unsigned const lane = threadIdx.x % ZSTD_GPU_STITCH_LANES;
    const ZSTD_GpuSequence* const tmp = d_tmp + ((size_t)i * ZSTD_GPU_MAX_SEQS + w * ZSTD_GPU_GREEDY_SEGSEQS);
    unsigned const nb = d_seg[i * ZSTD_GPU_GREEDY_WARPS + w].count;
    if (lane == 0) {
        s_count[w] = nb;
        if (nb) {
            s_first[w] = d_seg[i * ZSTD_GPU_GREEDY_WARPS + w].first;
            s_last[w] = d_seg[i * ZSTD_GPU_GREEDY_WARPS + w].last;
        }
    }
    __syncthreads();

    /* Stitch : thread 0 lays the segments out and merges across boundaries. */
    if (threadIdx.x == 0) {
        unsigned out = 0, lastEnd = 0, lastOff = 0, lastLen = 0;   /* lastOff == 0 : no sequence yet */
        for (unsigned k = 0; k < ZSTD_GPU_GREEDY_WARPS; k++) {
            unsigned const n = s_count[k];
            s_skip[k] = 0; s_fixLen[k] = 0; s_dst[k] = out;
            if (n == 0) continue;
            if (lastOff == s_first[k].offset && lastEnd == s_first[k].position) {
                lastLen += s_first[k].matchLength;
                s_skip[k] = 1; s_fixIdx[k] = out - 1; s_fixLen[k] = lastLen;
                lastEnd += s_first[k].matchLength;
            }
            out += n - s_skip[k];
            if (n > s_skip[k]) {
                lastOff = s_last[k].offset;
                lastLen = s_last[k].matchLength;
                lastEnd = s_last[k].position + lastLen;
            }
        }
        d_nbSeq[i] = out;
    }
    if (d_litSeg) {   /* G65 : where each segment's literals go, for gpuLiterals */
        __shared__ unsigned s_match[ZSTD_GPU_GREEDY_WARPS];   /* bytes covered */
        if (lane == 0) s_match[w] = 0;
        __syncthreads();
        unsigned sum = 0;
        for (unsigned k = lane; k < nb; k += ZSTD_GPU_STITCH_LANES) sum += tmp[k].matchLength;
        if (sum) atomicAdd(&s_match[w], sum);
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned const size = d_blockMeta[i*2 + 1];
            unsigned start = 0;
            for (unsigned k = 0; k < ZSTD_GPU_GREEDY_WARPS; k++) {
                unsigned const from = k * ZSTD_GPU_GREEDY_SEG;
                d_litSeg[i * ZSTD_GPU_GREEDY_WARPS + k] = start;
                if (from < size) start += ((size - from < ZSTD_GPU_GREEDY_SEG) ? size - from : ZSTD_GPU_GREEDY_SEG) - s_match[k];
            }
            d_nbSeq[ZSTD_GPU_MAX_BATCH + i] = start;
        }
    }
    __syncthreads();
    {
        ZSTD_GpuSequence* const seq = d_seq + (size_t)i * ZSTD_GPU_MAX_SEQS;
        unsigned const skip = s_skip[w];
        for (unsigned k = skip + lane; k < nb; k += ZSTD_GPU_STITCH_LANES) seq[s_dst[w] + k - skip] = tmp[k];
        __syncthreads();
        /* In order : a match merged over several segments is patched once per
         * boundary, the last (longest) length wins. */
        if (threadIdx.x == 0)
            for (unsigned k = 0; k < ZSTD_GPU_GREEDY_WARPS; k++)
                if (s_fixLen[k]) seq[s_fixIdx[k]].matchLength = s_fixLen[k];
    }
}

/* G65 : collect the literals - the bytes that no match covers - of a batch, block after
 * block, and count the values in each block. One CUDA block per segment of the greedy :
 * the matches lie within it. The host then has neither to pick them out of the input
 * nor to count them. */
__global__ void gpuLiterals(const unsigned char* __restrict__ d_window, unsigned winBase,
                            const unsigned* __restrict__ d_blockMeta, unsigned B,
                            const ZSTD_GpuSequence* __restrict__ d_tmp,
                            const GpuGreedySeg* __restrict__ d_seg,
                            const unsigned* __restrict__ d_litSeg,
                            const unsigned* __restrict__ d_nbLit,
                            unsigned char* __restrict__ d_lit,
                            unsigned* __restrict__ d_litCount)
{
    __shared__ unsigned s_mask[ZSTD_GPU_GREEDY_SEG / 32u];   /* 1 : literal */
    __shared__ unsigned s_pre[ZSTD_GPU_GREEDY_SEG / 32u];
    __shared__ unsigned s_count[256];
    unsigned const gw = blockIdx.x;
    unsigned const i = gw / ZSTD_GPU_GREEDY_WARPS;
    unsigned const segStart = (gw % ZSTD_GPU_GREEDY_WARPS) * ZSTD_GPU_GREEDY_SEG;
    if (i >= B) return;
    unsigned const size = d_blockMeta[i*2 + 1];
    if (segStart >= size) return;
    unsigned const len = (size - segStart < ZSTD_GPU_GREEDY_SEG) ? size - segStart : ZSTD_GPU_GREEDY_SEG;
    unsigned const nb = d_seg[gw].count;
    unsigned const nbWords = ZSTD_GPU_GREEDY_SEG / 32u;
    unsigned const tid = threadIdx.x;
    if (tid < nbWords) {
        unsigned const from = tid * 32u;
        s_mask[tid] = (from >= len) ? 0u : (len - from >= 32u) ? 0xFFFFFFFFu : (1u << (len - from)) - 1u;
    }
    s_count[tid] = 0;   /* 256 threads */
    __syncthreads();
    const ZSTD_GpuSequence* const tmp = d_tmp + ((size_t)i * ZSTD_GPU_MAX_SEQS + (gw % ZSTD_GPU_GREEDY_WARPS) * ZSTD_GPU_GREEDY_SEGSEQS);
    for (unsigned k = tid; k < nb; k += blockDim.x) {
        unsigned p = tmp[k].position - segStart;
        unsigned const end = p + tmp[k].matchLength;
        while (p < end) {
            unsigned const word = p >> 5, first = p & 31u;
            unsigned const n = (end - p < 32u - first) ? end - p : 32u - first;
            atomicAnd(&s_mask[word], ~((n == 32u ? 0xFFFFFFFFu : (1u << n) - 1u) << first));
            p += n;
        }
    }
    __syncthreads();
    if (tid < nbWords) {
        unsigned sum = 0;
        for (unsigned k = 0; k < tid; k++) sum += __popc(s_mask[k]);
        s_pre[tid] = sum;
    }
    unsigned dst = d_litSeg[gw];
    for (unsigned k = 0; k < i; k++) dst += d_nbLit[k];
    __syncthreads();
    const unsigned char* const src = d_window + (d_blockMeta[i*2] + segStart - winBase);
    #pragma unroll 1
    for (unsigned p = tid; p < len; p += blockDim.x) {
        unsigned const mask = s_mask[p >> 5], bit = 1u << (p & 31u);
        if (mask & bit) {
            unsigned const c = src[p];
            d_lit[dst + s_pre[p >> 5] + __popc(mask & (bit - 1u))] = (unsigned char)c;
            atomicAdd(&s_count[c], 1u);
        }
    }
    __syncthreads();
    if (s_count[tid]) atomicAdd(&d_litCount[i * 256u + tid], s_count[tid]);
}

/* ======================================================================== */
/* Host: context management                                                  */
/* ======================================================================== */

static int g_gpuRefCount = 0;   /* POC: at most one GPU match finder per process */

/* G51 : the one environment change ZSTD_cudaAvailable() needs (see there), on
 * its own : setenv() must not run while another thread calls getenv(), so the
 * caller does this before a background thread initializes CUDA. */
void ZSTD_gpuMf_prepareEnv(void)
{
    static int prepared = 0;
    if (prepared) return;
    prepared = 1;
    /* G52 : 2, not G39's 1. A single hardware queue runs everything in the order
     * submitted : a batch's upload waits for the kernels of the batch before it,
     * and results wait behind the kernels of later ones. Two queues cost ~20 ms
     * more to set up, which the CPU start (G51) mostly hides. */
    setenv("CUDA_DEVICE_MAX_CONNECTIONS", "2", 0);
}

int ZSTD_cudaAvailable(void)
{
    static int avail = -1;
    if (avail < 0) {
        /* G39 : cap the CUDA runtime<->GPU connection count at 1 BEFORE the
         * process's first CUDA runtime call. The runtime reads
         * CUDA_DEVICE_MAX_CONNECTIONS while initialising its per-process
         * driver state, which the FIRST CUDA call performs - even a bare
         * cudaGetDeviceCount locks it in (a setenv afterwards measures no
         * effect: context init 96 ms vs 186 ms in a probe). Default context
         * creation brings up one hardware channel per connection (~32 on
         * this driver) and costs ~200 ms; with 1 it costs ~95 ms. The MF's
         * five-stream pipeline loses nothing measurable (nsys, 256 MB rep:
         * every kernel within noise, busy 96.5 -> 95.4 ms; span +7% from
         * wider inter-kernel gaps, immaterial next to the init saving) and
         * the frame is bit-identical. Wall, min-of-3, 256 MB rep:
         * dev0 0.40 -> 0.29 s, dev1 0.47 -> 0.37 s. overwrite=0 : an
         * explicit user setting always wins. An embedding application that
         * already made CUDA calls before reaching here simply does not get
         * the saving (harmless no-op). */
        ZSTD_gpuMf_prepareEnv();
        int n = 0;
        avail = (cudaGetDeviceCount(&n) == cudaSuccess && n > 0) ? 1 : 0;
    }
    return avail;
}

/* G30 : split hashLog bits over ceil(hashLog/9) LSD radix passes, giving the
 * first (hashLog % nPasses) passes one extra bit (widest first). No pass
 * exceeds 9 bits, so bins <= 512 (ZSTD_GPU_MAX_BINS) for any hashLog the
 * table allocation supports. hashLog 17 -> {9,8} and 18 -> {9,9} : two
 * passes instead of three at levels 1-5. The final order is bit-identical
 * to any other stable partition of the same bits (G30). Writes passBits[0..np-1]
 * (caller array must hold >= 8 entries; np <= 8 for hashLog <= 72) and
 * *outMaxBins; returns np. */
static unsigned ZSTD_gpuRadixPlan(unsigned hashLog, unsigned* passBits, unsigned* outMaxBins)
{
    unsigned const np = (hashLog + 8) / 9;      /* ceil(hashLog/9) */
    unsigned const base = hashLog / np;
    unsigned const rem = hashLog % np;
    unsigned maxW = 0;
    for (unsigned p = 0; p < np; p++) {
        unsigned const w = base + (p < rem ? 1u : 0u);
        passBits[p] = w;
        if (w > maxW) maxW = w;
    }
    /* After pass 0 the rest of the hash must fit above the position. */
    if (hashLog > passBits[0] + 32u - ZSTD_GPU_POSBITS) {
        unsigned const more = hashLog - (passBits[0] + 32u - ZSTD_GPU_POSBITS);
        passBits[0] += more;
        passBits[np - 1] -= more;
        if (passBits[0] > maxW) maxW = passBits[0];
    }
    *outMaxBins = 1u << maxW;
    return np;
}

size_t ZSTD_estimateGpuMatchFinderMemory(
    ZSTD_GpuCompressionParameters const* cParams,
    size_t srcSize)
{
    (void)srcSize;
    if (!cParams) return 0;
    {
        unsigned const hashLog = cParams->hashLog;
        unsigned const B = 16;   /* default batch size (informational) */
        size_t bytes = 0;
        bytes += (size_t)ZSTD_GPU_DEPTH * (ZSTD_GPU_WINDOW_MAX + (size_t)2 * B * ZSTD_GPU_BLOCKSIZE); /* ring window, one buffer per pipeline slot (G26) */
        bytes += (size_t)(1u << hashLog) * 4 * 2;                          /* table (x2, G61) */
        bytes += (size_t)B * ZSTD_GPU_BLOCKSIZE * 4;                       /* hash */
        bytes += (size_t)B * ZSTD_GPU_BLOCKSIZE * 4;                       /* keyB (radix ping-pong, G27) */
        {
            /* blockHist + blockStartLocal : [nBlocksMax][maxBins] each (G30). */
            unsigned passBits[8]; unsigned maxBins = 0;
            ZSTD_gpuRadixPlan(hashLog, passBits, &maxBins);
            bytes += (size_t)B * ZSTD_GPU_BLOCKSIZE / ZSTD_GPU_THREADS * 2 * maxBins * 4;
        }
        bytes += (size_t)B * ZSTD_GPU_BLOCKSIZE / 16;                      /* group scan scratch (G27, approx) */
        bytes += (size_t)B * ZSTD_GPU_BLOCKSIZE * 4;                       /* cand (G37 : offset only) */
        bytes += (size_t)B * ZSTD_GPU_MAX_SEQS * 12;                       /* seq */
        bytes += (size_t)B * ZSTD_GPU_BLOCKSIZE * 8 * 2;                   /* pinned cand (x2) */
        bytes += (size_t)B * ZSTD_GPU_BLOCKSIZE * ZSTD_GPU_DEPTH;           /* pinned staging (x depth) */
        return bytes;
    }
}

static int g_shareHostBlock = 0;
void ZSTD_gpuMf_shareHostBlock(void) { g_shareHostBlock = 1; }

size_t ZSTD_gpuMf_hostBlockSize(unsigned batchBlocks, unsigned nbSeqBufs, unsigned nbInBufs)
{
    size_t const huge = (size_t)2 << 20;
    size_t const size = nbInBufs * ZSTD_GPU_SHARED_INBUFSIZE
                      + ZSTD_GPU_DEPTH * ((size_t)batchBlocks * ZSTD_GPU_BLOCKSIZE + ZSTD_GPU_HOST_PAGE)
                      + nbSeqBufs * ((size_t)batchBlocks * (ZSTD_GPU_MAX_SEQS * sizeof(ZSTD_GpuSequence) + ZSTD_GPU_BLOCKSIZE + 256 * 4))
                      + ZSTD_GPU_HOST_PAGE;   /* zsrv_shared_t */
    return (size + huge - 1) & ~(huge - 1);
}

void ZSTD_gpuMf_setHostBlock(ZSTD_GpuMatchFinder* gpuMF, void* block, unsigned nbSeqBufs, unsigned nbInBufs)
{
    unsigned char* p = (unsigned char*)block;
    gpuMF->h_block = block;
    gpuMF->h_blockSize = ZSTD_gpuMf_hostBlockSize(gpuMF->B, nbSeqBufs, nbInBufs);
    gpuMF->nbSeqBufs = nbSeqBufs;
    p += nbInBufs * ZSTD_GPU_SHARED_INBUFSIZE;
    for (unsigned b = 0; b < ZSTD_GPU_DEPTH; b++) { gpuMF->h_staging[b] = p; p += (size_t)gpuMF->B * ZSTD_GPU_BLOCKSIZE; }
    for (unsigned b = 0; b < ZSTD_GPU_DEPTH; b++) { gpuMF->h_nbSeq[b] = (unsigned*)p; p += ZSTD_GPU_HOST_PAGE; }
    for (unsigned b = 0; b < nbSeqBufs; b++) {
        gpuMF->h_seq[b] = (ZSTD_GpuSequence*)p;
        p += (size_t)gpuMF->B * ZSTD_GPU_MAX_SEQS * sizeof(ZSTD_GpuSequence);
        gpuMF->h_litCount[b] = (unsigned*)p;
        p += (size_t)gpuMF->B * 256 * 4;
        gpuMF->h_lit[b] = p;
        p += (size_t)gpuMF->B * ZSTD_GPU_BLOCKSIZE;
    }
}

/* G63 : map shared memory at a multiple of 2 MB, for huge pages. NULL : failure */
void* ZSTD_gpuMf_mapShared(int fd, size_t size)
{
    size_t const huge = (size_t)2 << 20;
    char* const room = (char*)mmap(NULL, size + huge, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    char* at;
    void* p;
    if (room == (char*)MAP_FAILED) return NULL;
    at = (char*)(((size_t)room + huge - 1) & ~(huge - 1));
    p = mmap(at, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0);
    if (p == MAP_FAILED) { munmap(room, size + huge); return NULL; }
    if (at > room) munmap(room, (size_t)(at - room));
    if (at < room + huge) munmap(at + size, (size_t)(room + huge - at));
    return p;
}

static void gpuHostBlock_release(void* block, size_t size, int fd)
{
    if (fd >= 0) {
        if (block) munmap(block, size);
        close(fd);
    } else free(block);
}

/* G63 : the shared block of a match finder that is gone, still page-locked. It does not
 * depend on the parameters, and takes much longer to make than the rest. The callers
 * (the daemon) hold a lock. */
static struct { void* block; size_t size; int fd; } g_keptBlock = { NULL, 0, -1 };

void ZSTD_gpuMf_freeKeptHostBlock(void)
{
    if (g_keptBlock.block == NULL) return;
    (void)cudaHostUnregister(g_keptBlock.block);
    gpuHostBlock_release(g_keptBlock.block, g_keptBlock.size, g_keptBlock.fd);
    g_keptBlock.block = NULL;
}

/* G62 : the host buffers' memory. Filling it takes ~8 ms, half of that with huge pages.
 * With threads, that happens while CUDA initializes. */
typedef struct {
    size_t size;
    void* block;
    int fd;          /* shared memory (G62), or -1 */
    int locked;      /* page-locked already (G63) */
    int running;
    pthread_t thread;
} GpuHostBlock;

static void* gpuHostBlock_fill(void* opaque)
{
    GpuHostBlock* const hb = (GpuHostBlock*)opaque;
    size_t const huge = (size_t)2 << 20;
    if (g_shareHostBlock) {
#if defined(__linux__) && defined(SYS_memfd_create)
        void* p = NULL;
        hb->fd = (int)syscall(SYS_memfd_create, "zstd-gpu-host", 1u /* MFD_CLOEXEC */);
        if (hb->fd >= 0 && ftruncate(hb->fd, (off_t)hb->size) == 0)
            p = ZSTD_gpuMf_mapShared(hb->fd, hb->size);
        if (p != NULL) {
            memset(p, 0, hb->size);
            /* G63 : make it huge pages, whatever the system's default for shared memory :
             * ~1 ms per MB, once, and each client saves ~10 ms. */
            (void)madvise(p, hb->size, 25 /* MADV_COLLAPSE, Linux 6.1 */);
            hb->block = p;
            return NULL;
        }
        if (hb->fd >= 0) close(hb->fd);
        hb->fd = -1;
#endif
        return NULL;
    }
    if (posix_memalign(&hb->block, huge, hb->size) != 0) { hb->block = NULL; return NULL; }
#ifdef MADV_HUGEPAGE
    (void)madvise(hb->block, hb->size, MADV_HUGEPAGE);
#endif
    memset(hb->block, 0, hb->size);
    return NULL;
}

static GpuHostBlock g_earlyBlock;
static void* gpuHostBlock_get(GpuHostBlock* hb);

static void gpuHostBlock_start(GpuHostBlock* hb, size_t size)
{
    hb->size = size;
    hb->block = NULL;
    hb->fd = -1;
    hb->locked = 0;
    hb->running = 0;
    if (g_keptBlock.block != NULL) {
        if (g_shareHostBlock && g_keptBlock.size == size) {
            hb->block = g_keptBlock.block;
            hb->fd = g_keptBlock.fd;
            hb->locked = 1;
            g_keptBlock.block = NULL;
            return;
        }
        ZSTD_gpuMf_freeKeptHostBlock();
    }
    if (g_earlyBlock.running) {
        *hb = g_earlyBlock;
        g_earlyBlock.running = 0;
        if (hb->size == size) return;
        {   void* const block = gpuHostBlock_get(hb);
            if (block) gpuHostBlock_release(block, hb->size, hb->fd);
        }
        hb->size = size;
        hb->fd = -1;
    }
    hb->running = !pthread_create(&hb->thread, NULL, gpuHostBlock_fill, hb);
    if (!hb->running) (void)gpuHostBlock_fill(hb);
}

/* @return : the block, now the caller's, or NULL */
static void* gpuHostBlock_get(GpuHostBlock* hb)
{
    void* block;
    if (hb->running) pthread_join(hb->thread, NULL);
    hb->running = 0;
    block = hb->block;
    hb->block = NULL;
    return block;
}

void ZSTD_gpuMf_prepareHostBlock(void)
{
    if (g_shareHostBlock && !g_earlyBlock.running && g_keptBlock.block == NULL)
        gpuHostBlock_start(&g_earlyBlock, ZSTD_gpuMf_hostBlockSize(ZSTD_GPU_BATCH_BLOCKS, ZSTD_GPU_MAX_SEQBUFS, ZSTD_GPU_SHARED_INBUFS));
}

size_t ZSTD_createGpuMatchFinder(
    ZSTD_GpuMatchFinder** gpuMF,
    ZSTD_GpuCompressionParameters const* cParams,
    size_t srcSize)
{
    if (!gpuMF || !cParams) return ERROR(GPU_invalidParameter);
    *gpuMF = NULL;
    /* G43 phase 2b : when the process asked for the daemon-hosted match
     * finder (ZSTD_GPU_SERVER), serve the context over IPC instead of a
     * local CUDA context - no device is touched, so no context-init floor
     * (G39) is paid and no G8 device claim is taken (the daemon enforces
     * its own one-session cap, refusing a second MF_CREATE with EBUSY). */
    if (ZSTD_gpuMfRemote_wanted()) {
        size_t const err = ZSTD_gpuMfRemote_create(gpuMF, cParams, srcSize);
        if (!ZSTD_isError(err) || !ZSTD_gpuMfRemote_giveUp()) return err;
    }
    if (!ZSTD_cudaAvailable()) return ERROR(GPU_cudaNotAvailable);
    /* POC: at most one GPU match finder per process. The claim must be atomic:
     * in multithreaded compression several worker contexts are initialized
     * concurrently, and a plain check-then-set lets more than one of them
     * through, creating several match finders whose independent windows and
     * streams produce corrupted frames. */
    {
        int expected = 0;
        if (!__atomic_compare_exchange_n(&g_gpuRefCount, &expected, 1, 0,
                                         __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
            return ERROR(GPU_allocationFailed);
    }

    ZSTD_GpuMatchFinder* mf = NULL;
    GpuHostBlock hostBlock = { 0 };
    unsigned nbSeqBufs = 0;
    hostBlock.fd = -1;
    {
        mf = (ZSTD_GpuMatchFinder*)calloc(1, sizeof(*mf));
        if (!mf) {
            __atomic_fetch_sub(&g_gpuRefCount, 1, __ATOMIC_SEQ_CST);  /* release the claim */
            return ERROR(GPU_allocationFailed);
        }

        mf->remoteFd = -1;   /* G43 : local context (remote ones are built by ZSTD_gpuMfRemote_create) */
        mf->params = *cParams;
        mf->hashLog = (cParams->hashLog < ZSTD_GPU_MAX_HASHLOG) ? cParams->hashLog : ZSTD_GPU_MAX_HASHLOG;
        mf->minMatch = cParams->minMatch ? cParams->minMatch : 5;
        mf->mls = mf->minMatch;
        if (mf->mls < 4) mf->mls = 4;
        if (mf->mls > 8) mf->mls = 8;
        /* Window: the CCtx compression window, capped at 1 MB (G14). */
        {
            size_t w = (cParams->windowLog > 0) ? ((size_t)1 << cParams->windowLog) : ZSTD_GPU_WINDOW_MAX;
            if (w > ZSTD_GPU_WINDOW_MAX) w = ZSTD_GPU_WINDOW_MAX;
            mf->windowSize = (unsigned)w;
        }
        mf->B = ZSTD_GPU_BATCH_BLOCKS;   /* default batch size (G11.2 makes this adaptive) */
        if (mf->B > ZSTD_GPU_MAX_BATCH) mf->B = ZSTD_GPU_MAX_BATCH;
        mf->h_blockFd = -1;
        nbSeqBufs = g_shareHostBlock ? ZSTD_GPU_MAX_SEQBUFS : ZSTD_GPU_DEPTH;
        gpuHostBlock_start(&hostBlock, ZSTD_gpuMf_hostBlockSize(mf->B, nbSeqBufs, g_shareHostBlock ? ZSTD_GPU_SHARED_INBUFS : 0));
        /* G27/G30 : stable LSD radix over the hash bits (the position half of
         * the packed word is never touched). G30 : ceil(hashLog/9) passes of
         * <= 9 bits (widest first) instead of 8-bit digits - hashLog 17-18 fit
         * two passes. nBlocksMax sizes the scan scratch for the largest batch :
         * B blocks of BLOCKSIZE bytes, one CUDA block per ZSTD_GPU_THREADS
         * positions. */
        mf->nPasses = ZSTD_gpuRadixPlan(mf->hashLog, mf->passBits, &mf->maxBins);
        /* G31 : the permutation chain holds at most 3 levels (one scatter
         * store per pass). hashLog <= 27 -> np <= 3 ; a larger hashLog
         * would need a d_table beyond any sane allocation anyway. */
        if (mf->nPasses > 3) goto fail;
        mf->nBlocksMax = mf->B * (ZSTD_GPU_BLOCKSIZE / ZSTD_GPU_THREADS);

        /* ---- Device buffers ---- */
        /* Ring window (G25 ring, G26 deepened): one buffer per pipeline slot.
         * Each must hold the window (windowSize) plus the headroom the shift
         * logic bounds usage at (windowSize + 2*B*BLOCKSIZE - unchanged by the
         * depth: the shift bounds winUsed at the cap at any depth). With
         * ZSTD_GPU_DEPTH=3 the host can submit batch k+1 while the GPU
         * computes batch k and batch k+2's staging is already under way. */
        {
            size_t const wbuf = (size_t)mf->windowSize + (size_t)2 * mf->B * ZSTD_GPU_BLOCKSIZE + ZSTD_GPU_WINDOW_PAD;
            for (unsigned b = 0; b < ZSTD_GPU_DEPTH; b++)
                if (cudaMalloc(&mf->d_window[b], wbuf) != cudaSuccess) goto fail;
        }
        if (cudaMalloc(&mf->d_table, (size_t)(1u << mf->hashLog) * 4) != cudaSuccess) goto fail;
        if (cudaMalloc(&mf->d_tableNew, (size_t)(1u << mf->hashLog) * 4) != cudaSuccess) goto fail;
        if (cudaMemset(mf->d_table, 0, (size_t)(1u << mf->hashLog) * 4) != cudaSuccess) goto fail;
        {
            /* G27/G30 radix buffers. d_hash/d_keyB are the ping-pong pair;
             * which holds the sorted rows depends on the pass-count parity
             * (tracked by the driver). The scan scratch is sized for the
             * largest batch (mf->nBlocksMax CUDA blocks, maxBins-wide rows). */
            size_t const npos = (size_t)mf->B * ZSTD_GPU_BLOCKSIZE;   /* max valid positions per batch */
            if (cudaMalloc(&mf->d_keyB, npos * 4) != cudaSuccess) goto fail;
            if (cudaMalloc(&mf->d_hash, npos * 4) != cudaSuccess) goto fail;
            {
                /* G30 : scratch rows are maxBins wide (was fixed 256). */
                size_t const hbytes = (size_t)mf->nBlocksMax * mf->maxBins * 4;
                size_t const gbytes = (size_t)((mf->nBlocksMax + ZSTD_GPU_SCAN_GROUP - 1) / ZSTD_GPU_SCAN_GROUP) * mf->maxBins * 4;
                if (cudaMalloc(&mf->d_blockHist, hbytes) != cudaSuccess) goto fail;
                if (cudaMalloc(&mf->d_blockStartLocal, hbytes) != cudaSuccess) goto fail;
                if (cudaMalloc(&mf->d_groupTotal, gbytes) != cudaSuccess) goto fail;
                if (cudaMalloc(&mf->d_groupPrefix, gbytes) != cudaSuccess) goto fail;
                if (cudaMalloc(&mf->d_digitTotal, (size_t)mf->maxBins * 4) != cudaSuccess) goto fail;
                if (cudaMalloc(&mf->d_digitStart, (size_t)mf->maxBins * 4) != cudaSuccess) goto fail;
            }
        }
        if (cudaMalloc(&mf->d_cand, (size_t)mf->B * ZSTD_GPU_BLOCKSIZE * 4) != cudaSuccess) goto fail;   /* G37 : one word (offset) per position */
        if (cudaMalloc(&mf->d_nbCand, (size_t)mf->B * 4) != cudaSuccess) goto fail;
        if (cudaMalloc(&mf->d_litSeg, (size_t)mf->B * ZSTD_GPU_GREEDY_WARPS * 4) != cudaSuccess) goto fail;
        if (cudaMalloc(&mf->d_seg, (size_t)mf->B * ZSTD_GPU_GREEDY_WARPS * sizeof(GpuGreedySeg)) != cudaSuccess) goto fail;
        for (unsigned b = 0; b < ZSTD_GPU_DEPTH; b++) {
            if (cudaMalloc(&mf->d_seq[b], (size_t)mf->B * ZSTD_GPU_MAX_SEQS * 12) != cudaSuccess) goto fail;
            if (cudaMalloc(&mf->d_nbSeq[b], (size_t)ZSTD_GPU_MAX_BATCH * 2 * 4) != cudaSuccess) goto fail;   /* and the number of literals */
            if (cudaMalloc(&mf->d_lit[b], (size_t)mf->B * ZSTD_GPU_BLOCKSIZE) != cudaSuccess) goto fail;
            if (cudaMalloc(&mf->d_litCount[b], (size_t)mf->B * 256 * 4) != cudaSuccess) goto fail;
        }
        for (unsigned b = 0; b < ZSTD_GPU_DEPTH; b++) {
            if (cudaMalloc(&mf->d_blockMeta[b], (size_t)mf->B * 8) != cudaSuccess) goto fail;
        }

        /* ---- Host pinned buffers (one slot per pipeline depth, G26) ---- */
        {
            /* G58 : one block, registered. Less than half the time of 9 calls of
             * cudaMallocHost(), here and when it is released. It has been touched
             * before (gpuHostBlock_fill) : that is what takes the time. */
            void* const block = gpuHostBlock_get(&hostBlock);
            if (block == NULL) goto fail;
            if (!hostBlock.locked && cudaHostRegister(block, hostBlock.size, cudaHostRegisterDefault) != cudaSuccess) {
                gpuHostBlock_release(block, hostBlock.size, hostBlock.fd);
                goto fail;
            }
            ZSTD_gpuMf_setHostBlock(mf, block, nbSeqBufs, g_shareHostBlock ? ZSTD_GPU_SHARED_INBUFS : 0);
            mf->h_blockFd = hostBlock.fd;
        }

        /* ---- Streams and events ---- */
        /* G25 : NonBlocking streams. Plain cudaStreamCreate streams carry the
         * legacy default-stream semantics : every op on them is implicitly
         * ordered after (and orders) any work on the NULL stream. The nsys
         * trace of the pipeline showed 0% of the H2D/D2D copy time overlapping
         * the compute kernels even though the host submits the next batch a
         * batch early - the copies never ran while kernels were resident. A
         * synthetic probe (kernel on one stream, copies on another) overlapped
         * perfectly, so the serializer is the implicit NULL-stream ordering,
         * not the platform. cudaStreamNonBlocking removes it : these three
         * streams are fully ordered among themselves by the explicit
         * event/wait chain and nothing else touches the NULL stream in the
         * hot path. */
        if (cudaStreamCreateWithFlags(&mf->stream, cudaStreamNonBlocking) != cudaSuccess) goto fail;
        if (cudaStreamCreateWithFlags(&mf->copyStream, cudaStreamNonBlocking) != cudaSuccess) goto fail;
        if (cudaStreamCreateWithFlags(&mf->d2hStream, cudaStreamNonBlocking) != cudaSuccess) goto fail;
        for (unsigned b = 0; b < ZSTD_GPU_DEPTH; b++) {
            if (cudaEventCreateWithFlags(&mf->evH2d[b], cudaEventDisableTiming) != cudaSuccess) goto fail;
            if (cudaEventCreateWithFlags(&mf->evCompute[b], cudaEventDisableTiming) != cudaSuccess) goto fail;
            if (cudaEventCreateWithFlags(&mf->evD2H[b], cudaEventDisableTiming) != cudaSuccess) goto fail;
            if (cudaEventCreateWithFlags(&mf->evNbSeq[b], cudaEventDisableTiming) != cudaSuccess) goto fail;
        }
        {
            const char* const pe = getenv("ZSTD_GPU_PROFILE");
            if (pe && pe[0] && pe[0] != '0') {
                mf->profile = 1;
                /* G20.0 per-parity, G26 per depth slot (ZSTD_GPU_DEPTH x 16 events). */
                for (unsigned b = 0; b < ZSTD_GPU_DEPTH; b++) mf->profMask[b] = 0;
                for (unsigned b = 0; b < ZSTD_GPU_DEPTH; b++) for (int p = 0; p < 8; p++) {
                    if (cudaEventCreate(&mf->profEv[b][2*p]) != cudaSuccess) goto fail;
                    if (cudaEventCreate(&mf->profEv[b][2*p+1]) != cudaSuccess) goto fail;
                }
            }
        }

        /* ---- Window / batch state ---- */
        mf->winBase = 0;
        mf->winUsed = 0;
        mf->framePos = 0;
        mf->batchCount = 0;
        mf->batchBuf = 0;
        mf->batchStagingOffset[0] = 0;
        mf->batchSeqsCopied[0] = mf->batchSeqsCopied[1] = 0;
        mf->batchIdx = 0;

        *gpuMF = mf;   /* g_gpuRefCount was claimed atomically above */
        return 0;
    }
fail:
    {   void* const block = gpuHostBlock_get(&hostBlock);   /* not used yet */
        if (block && hostBlock.locked) (void)cudaHostUnregister(block);
        if (block) gpuHostBlock_release(block, hostBlock.size, hostBlock.fd);
    }
    ZSTD_freeGpuMatchFinder(mf);
    return ERROR(GPU_allocationFailed);
}

/* G17: print the per-phase breakdown (averaged over all batches). */
static void gpuProfReport(const ZSTD_GpuMatchFinder* mf)
{
    if (!mf->profile || mf->phaseCount == 0) return;
    static const char* const names[8] = {
        "H2D", "fillHist", "radix", "slot(fused)",
        "search", "ins(fused)", "greedy", "D2H"};
    double total = 0;
    for (int p = 0; p < 8; p++) total += mf->phaseMs[p];
    fprintf(stderr, "[ZSTD_GPU_PROFILE] per batch of %u blocks (avg over %u batches)\n",
            mf->B, (unsigned)mf->phaseCount);
    for (int p = 0; p < 8; p++) {
        double avg = mf->phaseMs[p] / (double)mf->phaseCount;
        double pct = (total > 0) ? 100.0 * avg / (total / (double)mf->phaseCount) : 0.0;
        fprintf(stderr, "  %-11s %9.4f ms  %5.1f%%\n", names[p], avg, pct);
    }
    fprintf(stderr, "  %-11s %9.4f ms\n", "total", total / (double)mf->phaseCount);
    fprintf(stderr, "[ZSTD_GPU_PROFILE] per 128KB block: total %.4f ms\n",
            total / (double)mf->phaseCount / (double)mf->B);
}

size_t ZSTD_freeGpuMatchFinder(ZSTD_GpuMatchFinder* gpuMF)
{
    if (!gpuMF) return 0;
    /* G43 phase 2b : a remote context owns no local CUDA resource and took
     * no G8 claim ; release the daemon session and the struct. */
    if (gpuMF->remoteFd >= 0 || gpuMF->remotePipe) {
        ZSTD_gpuMfRemote_release(gpuMF);
        return 0;
    }
    gpuProfReport(gpuMF);
    ZSTD_gpuHostProfReport();   /* G20 : host-side phases, if enabled */
    /* Drain any in-flight work before freeing the buffers it touches
     * (the runtime fallback path can free the MF mid-frame). */
    if (gpuMF->stream) cudaStreamSynchronize(gpuMF->stream);
    if (gpuMF->copyStream) cudaStreamSynchronize(gpuMF->copyStream);
    if (gpuMF->d2hStream) cudaStreamSynchronize(gpuMF->d2hStream);
    ZSTD_gpuMf_setInputBuffers(gpuMF, NULL, 0, 0);
    for (unsigned b = 0; b < ZSTD_GPU_DEPTH; b++) {
        if (gpuMF->d_window[b]) cudaFree(gpuMF->d_window[b]);
    }
    if (gpuMF->d_table) cudaFree(gpuMF->d_table);
    if (gpuMF->d_tableNew) cudaFree(gpuMF->d_tableNew);
    if (gpuMF->d_keyB) cudaFree(gpuMF->d_keyB);
    if (gpuMF->d_hash) cudaFree(gpuMF->d_hash);
    if (gpuMF->d_blockHist) cudaFree(gpuMF->d_blockHist);
    if (gpuMF->d_blockStartLocal) cudaFree(gpuMF->d_blockStartLocal);
    if (gpuMF->d_groupTotal) cudaFree(gpuMF->d_groupTotal);
    if (gpuMF->d_groupPrefix) cudaFree(gpuMF->d_groupPrefix);
    if (gpuMF->d_digitTotal) cudaFree(gpuMF->d_digitTotal);
    if (gpuMF->d_digitStart) cudaFree(gpuMF->d_digitStart);
    if (gpuMF->d_cand) cudaFree(gpuMF->d_cand);
    if (gpuMF->d_nbCand) cudaFree(gpuMF->d_nbCand);
    if (gpuMF->d_seg) cudaFree(gpuMF->d_seg);
    if (gpuMF->d_litSeg) cudaFree(gpuMF->d_litSeg);
    for (unsigned b = 0; b < ZSTD_GPU_DEPTH; b++) {
        if (gpuMF->d_seq[b]) cudaFree(gpuMF->d_seq[b]);
        if (gpuMF->d_nbSeq[b]) cudaFree(gpuMF->d_nbSeq[b]);
        if (gpuMF->d_lit[b]) cudaFree(gpuMF->d_lit[b]);
        if (gpuMF->d_litCount[b]) cudaFree(gpuMF->d_litCount[b]);
    }
    for (unsigned b = 0; b < ZSTD_GPU_DEPTH; b++) {
        if (gpuMF->d_blockMeta[b]) cudaFree(gpuMF->d_blockMeta[b]);
    }

    if (gpuMF->h_block) {
        if (gpuMF->h_blockFd >= 0 && g_keptBlock.block == NULL) {
            g_keptBlock.block = gpuMF->h_block;
            g_keptBlock.size = gpuMF->h_blockSize;
            g_keptBlock.fd = gpuMF->h_blockFd;
        } else {
            cudaHostUnregister(gpuMF->h_block);
            gpuHostBlock_release(gpuMF->h_block, gpuMF->h_blockSize, gpuMF->h_blockFd);
        }
    }
    if (gpuMF->stream) cudaStreamDestroy(gpuMF->stream);
    if (gpuMF->copyStream) cudaStreamDestroy(gpuMF->copyStream);
    if (gpuMF->d2hStream) cudaStreamDestroy(gpuMF->d2hStream);
    for (unsigned b = 0; b < ZSTD_GPU_DEPTH; b++) {
        if (gpuMF->evH2d[b]) cudaEventDestroy(gpuMF->evH2d[b]);
        if (gpuMF->evCompute[b]) cudaEventDestroy(gpuMF->evCompute[b]);
        if (gpuMF->evD2H[b]) cudaEventDestroy(gpuMF->evD2H[b]);
        if (gpuMF->evNbSeq[b]) cudaEventDestroy(gpuMF->evNbSeq[b]);
    }
    if (gpuMF->profile) for (unsigned b = 0; b < ZSTD_GPU_DEPTH; b++) for (int p = 0; p < 8; p++) {
        if (gpuMF->profEv[b][2*p]) cudaEventDestroy(gpuMF->profEv[b][2*p]);
        if (gpuMF->profEv[b][2*p+1]) cudaEventDestroy(gpuMF->profEv[b][2*p+1]);
    }
    free(gpuMF);
    if (g_gpuRefCount > 0) __atomic_fetch_sub(&g_gpuRefCount, 1, __ATOMIC_SEQ_CST);
    return 0;
}

/* G58 : see the header. Destroying the context releases everything in it. */
void ZSTD_gpuMf_shutdownDevice(ZSTD_GpuMatchFinder* gpuMF)
{
    if (gpuMF == NULL) return;
    if (gpuMF->remoteFd >= 0 || gpuMF->remotePipe) return;
    gpuProfReport(gpuMF);
    ZSTD_gpuHostProfReport();
    (void)cudaDeviceSynchronize();
    ZSTD_gpuMf_setInputBuffers(gpuMF, NULL, 0, 0);
    if (gpuMF->h_block) (void)cudaHostUnregister(gpuMF->h_block);
    (void)cudaDeviceReset();
}

void ZSTD_gpuMf_freeAfterShutdown(ZSTD_GpuMatchFinder* gpuMF)
{
    if (gpuMF == NULL) return;
    if (gpuMF->remoteFd >= 0 || gpuMF->remotePipe) { (void)ZSTD_freeGpuMatchFinder(gpuMF); return; }
    gpuHostBlock_release(gpuMF->h_block, gpuMF->h_blockSize, gpuMF->h_blockFd);
    free(gpuMF);
    if (g_gpuRefCount > 0) __atomic_fetch_sub(&g_gpuRefCount, 1, __ATOMIC_SEQ_CST);
}

void ZSTD_gpuMf_setInputBuffers(ZSTD_GpuMatchFinder* gpuMF, const void* const* buffers, unsigned nbBuffers, size_t size)
{
    if (gpuMF == NULL || gpuMF->remoteFd >= 0 || gpuMF->remotePipe) return;
    if (nbBuffers > ZSTD_GPU_MAX_INBUFS) nbBuffers = ZSTD_GPU_MAX_INBUFS;
    if (nbBuffers == gpuMF->nbInBufs && (nbBuffers == 0 || (size == gpuMF->inBufSize
        && memcmp(gpuMF->inBuf, buffers, nbBuffers * sizeof(*buffers)) == 0))) return;
    if (gpuMF->nbInBufs) {
        if (gpuMF->batchCount && gpuMF->batchDirect) {   /* staged, not submitted yet */
            memcpy(gpuMF->h_staging[gpuMF->batchBuf], gpuMF->batchDirect, gpuMF->batchStagingOffset[gpuMF->batchCount]);
            gpuMF->batchDirect = NULL;
        }
        /* Uploads of an abandoned frame may still be reading them. */
        if (gpuMF->copyStream) (void)cudaStreamSynchronize(gpuMF->copyStream);
        for (unsigned i = 0; i < gpuMF->nbInBufs; i++)
            if (gpuMF->inBufLocked[i]) (void)cudaHostUnregister((void*)gpuMF->inBuf[i]);
    }
    gpuMF->nbInBufs = nbBuffers;
    gpuMF->inBufSize = size;
    for (unsigned i = 0; i < nbBuffers; i++) {
        gpuMF->inBuf[i] = buffers[i];
        gpuMF->inBufLocked[i] = buffers[i] != NULL
            && cudaHostRegister((void*)buffers[i], size, cudaHostRegisterDefault) == cudaSuccess;
        /* Not fatal, its blocks are copied then. The error must not stay for the next submit to find. */
        if (!gpuMF->inBufLocked[i]) (void)cudaGetLastError();
    }
}

/* Is [p, p + size) in a page-locked input buffer ? */
static int gpuInLockedBuffer(const ZSTD_GpuMatchFinder* gpuMF, const unsigned char* p, size_t size)
{
    for (unsigned i = 0; i < gpuMF->nbInBufs; i++) {
        const unsigned char* const b = (const unsigned char*)gpuMF->inBuf[i];
        if (gpuMF->inBufLocked[i] && p >= b && size <= gpuMF->inBufSize
         && (size_t)(p - b) <= gpuMF->inBufSize - size) return 1;
    }
    return 0;
}

/* Reset the match finder to its initial (empty) state, keeping the device
 * buffers. Called when the owning context is re-initialized - in particular
 * for every job in multithreaded compression, where the context's own window
 * is reset per job. Without this the GPU window would accumulate the previous
 * job's data (with a hole where the other workers' jobs were), the frame
 * position would be wrong, and stale hash-table entries would produce invalid
 * offsets - i.e. corrupted frames. */
size_t ZSTD_resetGpuMatchFinder(ZSTD_GpuMatchFinder* gpuMF)
{
    if (!gpuMF) return 0;
    /* G43 phase 2b : the daemon owns the state ; mirror the reset over IPC.
     * The daemon's MF_RESET handler calls this same function, so the two
     * sides' state evolves identically across frames. */
    if (gpuMF->remoteFd >= 0) return ZSTD_gpuMfRemote_reset(gpuMF);
    if (gpuMF->remotePipe) {   /* the daemon's part, and ours below */
        size_t const err = ZSTD_gpuMfRemote_pipeReset(gpuMF);
        if (ZSTD_isError(err)) return err;
    } else
    /* On the compute stream, hence after the previous frame's inserts. */
    if (cudaMemsetAsync(gpuMF->d_table, 0, (size_t)(1u << gpuMF->hashLog) * 4, gpuMF->stream) != cudaSuccess)
        return ERROR(GPU_cudaMemcpyFailed);
    gpuMF->winBase = 0;
    gpuMF->winUsed = 0;
    gpuMF->framePos = 0;
    gpuMF->batchCount = 0;
    gpuMF->batchBuf = 0;
    gpuMF->batchStagingOffset[0] = 0;
    gpuMF->batchIdx = 0;
    gpuMF->dictLoaded = 0;   /* G45 : a fresh frame may carry a new dict */
    for (unsigned i = 0; i < ZSTD_GPU_DEPTH; i++) {
        gpuMF->batchInfo[i].seqsCopied = 0;
        gpuMF->batchInfo[i].synced = 0;
    }
    /* G59 : forget what an abandoned frame had staged or submitted. The look-ahead may
     * have been in its next chunk already : ZSTD_gpuChunk_begin() would take those
     * blocks for the first ones of the new frame. After a complete frame, all of this
     * is so already. */
    gpuMF->chunkStartBlock = gpuMF->chunkEndBlock = gpuMF->nextWait;
    gpuMF->curBatchStart = gpuMF->nextWait;
    gpuMF->inFlight = 0;
    for (unsigned i = 0; i < ZSTD_GPU_DEPTH; i++) {
        gpuMF->histCount[i] = 0;
        gpuMF->seqEnd[i] = gpuMF->nextWait;   /* no job reads them any more */
    }
    /* G35b : drop any primed input : its buffers belong to the
     * previous stream/job and may be gone. */
    gpuMF->nbPrimes = gpuMF->nbStarted = 0;
    return 0;
}

/* G67 : see the header. The slots go round as within a frame : theirs are in use. */
size_t ZSTD_gpuMf_startFrame(ZSTD_GpuMatchFinder* gpuMF)
{
    if (gpuMF->remotePipe) {
        size_t const err = ZSTD_gpuMfRemote_pipeStartFrame(gpuMF);
        if (ZSTD_isError(err)) return err;
    } else
    /* On the compute stream, hence after the batches submitted so far. */
    if (cudaMemsetAsync(gpuMF->d_table, 0, (size_t)(1u << gpuMF->hashLog) * 4, gpuMF->stream) != cudaSuccess)
        return ERROR(GPU_cudaMemcpyFailed);
    gpuMF->winBase = 0;
    gpuMF->winUsed = 0;
    gpuMF->framePos = 0;
    gpuMF->dictLoaded = 1;   /* it has none */
    return 0;
}

/* ======================================================================== */
/* Host: batch pipeline                                                      */
/* ======================================================================== */

/* Reset the window/table state for a new frame. Must be called on a fresh
 * frame before any block is added. The table zeroing is issued on the compute
 * stream so it orders before the first batch's search. */
size_t ZSTD_gpuMatchFinder_reset(ZSTD_GpuMatchFinder* gpuMF)
{
    if (!gpuMF) return 0;
    /* On the compute stream, hence after the previous frame's inserts. */
    if (cudaMemsetAsync(gpuMF->d_table, 0, (size_t)(1u << gpuMF->hashLog) * 4, gpuMF->stream) != cudaSuccess)
        return ERROR(GPU_cudaMemcpyFailed);
    gpuMF->winBase = 0;
    gpuMF->winUsed = 0;
    gpuMF->framePos = 0;
    gpuMF->batchCount = 0;
    gpuMF->batchBuf = 0;
    gpuMF->batchStagingOffset[0] = 0;
    gpuMF->batchSeqsCopied[0] = gpuMF->batchSeqsCopied[1] = 0;
    gpuMF->batchIdx = 0;
    gpuMF->dictLoaded = 0;   /* G45 : a fresh frame may carry a new dict */
    /* G43 phase 3 : the per-submitted-batch bookkeeping back to its fresh
     * (calloc) state, exactly as creation leaves it. The light per-frame
     * reset (ZSTD_resetGpuMatchFinder) clears seqsCopied/synced too ; a
     * match finder reused after a session (the daemon's keep-alive) must
     * not carry a synced=1 slot into the next one - waitBlock would skip
     * the D2H sync for it and hand back stale sequences. Submit rewrites
     * these fields before waitBlock reads them today, but the fresh-state
     * contract of this reset should not depend on that ordering. */
    for (unsigned i = 0; i < ZSTD_GPU_DEPTH; i++) {
        gpuMF->batchInfo[i].buf = 0;
        gpuMF->batchInfo[i].count = 0;
        gpuMF->batchInfo[i].seqsCopied = 0;
        gpuMF->batchInfo[i].synced = 0;
    }
    /* G19 chunk pipeline state (the global block index restarts at 0). */
    gpuMF->chunkSrc = NULL;
    gpuMF->chunkSize = 0;
    gpuMF->chunkStartBlock = 0;
    gpuMF->chunkEndBlock = 0;
    gpuMF->nextWait = 0;
    for (unsigned i = 0; i < ZSTD_GPU_DEPTH; i++) gpuMF->seqEnd[i] = 0;
    gpuMF->curBatchStart = 0;
    gpuMF->histIdx = 0;
    for (unsigned i = 0; i < ZSTD_GPU_DEPTH; i++) {
        gpuMF->histBatchIdx[i] = 0;
        gpuMF->histStart[i] = 0;
        gpuMF->histCount[i] = 0;
    }
    gpuMF->inFlight = 0;
    gpuMF->chunkMode = 0;
    /* G35b : drop any primed input : its buffers belong to the
     * previous stream/job and may be gone. */
    gpuMF->nbPrimes = gpuMF->nbStarted = 0;
    return 0;
}

/* Stage a block into the current batch. Returns the in-batch index (0-based),
 * or a negative value on error. The caller submits the batch (via
 * ZSTD_gpuBatch_submit) when it is full or at the end of the input. */
int ZSTD_gpuBatch_addBlock(ZSTD_GpuMatchFinder* gpuMF, void const* src, size_t srcSize)
{
    if (!gpuMF || !src) return -1;
    if (srcSize > ZSTD_GPU_BLOCKSIZE) return -1;
    if (gpuMF->batchCount >= gpuMF->B) return -1;
    {
        unsigned const inBatch = gpuMF->batchCount;
        size_t const off = gpuMF->batchStagingOffset[inBatch];
        /* G57 : the slot's previous upload must be over before its staging buffer is
         * filled again. With full batches the look-ahead never gets that far, but
         * after a short one (end of a chunk, dictionary) it can be a batch ahead of
         * what the host has waited for. */
        if (inBatch == 0 && gpuMF->remotePipe) {
            if (ZSTD_isError(ZSTD_gpuMfRemote_pipeWait(gpuMF, gpuMF->batchBuf))) return -1;
        } else
        if (inBatch == 0 && cudaEventSynchronize(gpuMF->evH2d[gpuMF->batchBuf]) != cudaSuccess) return -1;
        /* G59 : no copy if the batch is in one piece in a page-locked buffer. The bytes
         * stay there at least until its results have been waited for. */
        {   const unsigned char* const s = (const unsigned char*)src;
            int const locked = gpuInLockedBuffer(gpuMF, s, srcSize);
            if (inBatch == 0) {
                gpuMF->batchDirect = locked ? s : NULL;
            } else if (gpuMF->batchDirect && !(locked && s == gpuMF->batchDirect + off)) {
                memcpy(gpuMF->h_staging[gpuMF->batchBuf], gpuMF->batchDirect, off);
                gpuMF->batchDirect = NULL;
            }
            if (gpuMF->batchDirect == NULL) memcpy(gpuMF->h_staging[gpuMF->batchBuf] + off, s, srcSize);
        }
        gpuMF->batchSize[inBatch] = (unsigned)srcSize;
        gpuMF->batchStagingOffset[inBatch + 1] = off + srcSize;
        gpuMF->batchCount++;
        if (getenv("ZSTD_GPU_DEBUG_SEQS")) fprintf(stderr, "  add: inBatch=%u count=%u size=%zu buf=%u\n", inBatch, gpuMF->batchCount, srcSize, gpuMF->batchBuf);
        return (int)inBatch;
    }
}

/* Submit the current batch to the GPU (asynchronous). Issues:
 *   copy stream  : [window memmove] + H2D append
 *   compute      : fillHist -> radix -> search -> greedy -> nbSeq D2H
 *   d2h stream   : the sequences (in waitBlock)
 * The batch state is reset so the next batch can be staged. */
/* G17 per-phase profiling helpers (no-ops unless ZSTD_GPU_PROFILE).
 * G20.0 per parity, G26 per slot (profEv[buf]) : with the chunk pipeline the
 * next batch is submitted (and records new events) before the previous
 * batch's last block is waited on, so a single event set would be overwritten
 * before gpuProfAccum reads it. At most ZSTD_GPU_DEPTH batches are in
 * flight, so one set per slot is safe : batch k's events are read at the wait
 * of batch k's last block, and batch k+DEPTH is only submitted after the
 * host has passed that block. */
static void gpuProfRec(ZSTD_GpuMatchFinder* mf, int buf, int idx, cudaStream_t st)
{
    if (mf->profile) {
        mf->profMask[buf] |= (1u << idx);
        (void)cudaEventRecord(mf->profEv[buf][idx], st);
    }
}

static void gpuProfAccum(ZSTD_GpuMatchFinder* mf, int buf)
{
    if (!mf->profile) return;
    for (int p = 0; p < 8; p++) {
        float ms = 0.f;
        /* Skip phases whose events were never recorded (G28 removed the
         * standalone recordSlot kernel : pair 3 is dead). ElapsedTime on an
         * unrecorded event returns cudaErrorInvalidResourceHandle and
         * LATCHES it into the runtime last-error state, which the next
         * batch's post-launch cudaGetLastError() check then reports as a
         * kernel-launch failure - ZSTD_GPU_PROFILE=1 fell back to the CPU
         * match finder on every run since G28 because of exactly this. */
        unsigned const need = 3u << (2*p);
        if ((mf->profMask[buf] & need) == need) {
            (void)cudaEventElapsedTime(&ms, mf->profEv[buf][2*p], mf->profEv[buf][2*p+1]);
        }
        mf->phaseMs[p] += ms;
    }
    mf->phaseCount++;
}

size_t ZSTD_gpuBatch_submit(ZSTD_GpuMatchFinder* gpuMF)
{
    if (!gpuMF) return ERROR(GPU_invalidParameter);
    {
        unsigned const buf = gpuMF->batchBuf;
        unsigned const count = gpuMF->batchCount;
        if (getenv("ZSTD_GPU_DEBUG_SEQS")) fprintf(stderr, "  submit: count=%u buf=%u batchIdx=%u\n", count, buf, gpuMF->batchIdx);
        if (count == 0) return 0;
        /* G65 : it takes the GPU ~5% longer, but relieves the encoder threads of ~20% of
         * their work. The slot of this batch has just become free : its last sequences
         * have gone to the encoders. If the batch after it is finished already, they are
         * behind the GPU. The output is the same either way. */
        gpuMF->wantLits = gpuMF->litMode;
        if (gpuMF->litMode == 2) {
            unsigned const next = (buf + 1) % ZSTD_GPU_DEPTH;
            gpuMF->wantLits = gpuMF->remotePipe ? ZSTD_gpuMfRemote_pipeIsDone(gpuMF, next)
                                                : cudaEventQuery(gpuMF->evNbSeq[next]) == cudaSuccess;
        }
        size_t const totalBytes = gpuMF->batchStagingOffset[count];
        unsigned seqBuf = buf;

        if (gpuMF->remotePipe) {   /* G62 : the rest is the daemon's */
            size_t const err = ZSTD_gpuMfRemote_pipeSubmit(gpuMF, &seqBuf);
            if (ZSTD_isError(err)) return err;
        } else {

        /* Build the per-block metadata (absolute start, size) on the host and
         * copy it to the device. */
        /* One host buffer per pipeline slot (G26) : the H2D is asynchronous,
         * so the host must not overwrite a buffer whose copy is still in
         * flight (the chunk pipeline submits ahead). With at most
         * ZSTD_GPU_DEPTH batches in flight, one buffer per slot is safe. */
        static unsigned blockMetaHost[ZSTD_GPU_DEPTH][ZSTD_GPU_MAX_BATCH * 2];
        {
            unsigned abs = gpuMF->framePos;
            for (unsigned i = 0; i < count; i++) {
                blockMetaHost[buf][i*2] = abs;
                blockMetaHost[buf][i*2+1] = gpuMF->batchSize[i];
                abs += gpuMF->batchSize[i];
            }
        }
        /* Order this batch's device writes (block meta, window slide, H2D)
         * after the compute of the batch that last used THIS slot (G26 depth
         * 3: the predecessor of batch k on slot k%3 is batch k-3). The
         * compute kernels read d_blockMeta[buf] and d_window[buf], and
         * nothing ordered the compute stream against copyStream: the
         * slide/H2D of a later batch could rewrite bytes an earlier batch's
         * kernels are still reading (the host used to wait per block, which
         * hid this; the chunk pipeline submits ahead). G25's ring window
         * narrows the required wait to the slot predecessor (not the batch
         * being computed now), so a batch's slide/H2D can run WHILE newer
         * batches compute : the H2D/compute overlap G10/G19 wanted, which
         * the single-window correctness wait had serialized away. G26's
         * depth-3 ring is what lets that overlap actually happen - with
         * depth 2 the staging look-ahead only filled batch k+1 when the
         * host reached block k.0, after it had already blocked on batch k's
         * result (nsys: every H2D classified late_issue, 0% overlap). The
         * wait binds to the latest record of evCompute[buf] at call time -
         * the slot predecessor's, recorded at its dispatch. The first
         * ZSTD_GPU_DEPTH batches have no predecessor on their slot: no wait. */
        {   /* also after a reset, when batches of an abandoned frame may still run */
            if (cudaStreamWaitEvent(gpuMF->copyStream, gpuMF->evCompute[buf], 0) != cudaSuccess)
                return ERROR(GPU_cudaMemcpyFailed);
        }
        if (cudaMemcpyAsync(gpuMF->d_blockMeta[buf], blockMetaHost[buf], count * 8,
                            cudaMemcpyHostToDevice, gpuMF->copyStream) != cudaSuccess)
            return ERROR(GPU_cudaMemcpyFailed);

        /* Window management (G25 ring, G26 slots): the current contents live
         * in the PREVIOUS slot's buffer (where the previous batch appended
         * them); this batch appends to d_window[buf]. Copy the retained tail
         * across first. If appending this batch would overflow the buffer
         * (windowSize + 2*B*BLOCKSIZE of headroom - the cap is unchanged by
         * the depth; the shift bounds winUsed at it), the copy starts `shift`
         * bytes in - the slide discards only history older than the window
         * (the in-flight bytes are always the newest ones). Src and dst are
         * DISTINCT allocations, so unlike the old single-buffer slide (which
         * bounced through d_windowTmp because cudaMemcpyAsync is undefined
         * for overlapping src/dst in one allocation) this copy is well
         * defined and the retained tail moves in ONE D2D instead of two. The
         * source buffer is only read here : a live batch's kernels may still
         * be reading it concurrently, which is harmless. */
        {
            size_t const needed = gpuMF->winUsed + totalBytes;
            size_t const cap = (size_t)gpuMF->windowSize + (size_t)2 * gpuMF->B * ZSTD_GPU_BLOCKSIZE;
            size_t const shift = (needed > cap) ? (needed - cap) : 0;
            if (gpuMF->winUsed > shift) {
                if (cudaMemcpyAsync(gpuMF->d_window[buf],
                                    gpuMF->d_window[(buf + ZSTD_GPU_DEPTH - 1) % ZSTD_GPU_DEPTH] + shift,
                                    gpuMF->winUsed - shift, cudaMemcpyDeviceToDevice,
                                    gpuMF->copyStream) != cudaSuccess)
                    return ERROR(GPU_cudaMemcpyFailed);
            }
            if (shift) {
                gpuMF->winBase += (unsigned)shift;
                gpuMF->winUsed -= (unsigned)shift;
            }
        }

        /* H2D: append the batch bytes to the device window. */
        gpuProfRec(gpuMF, buf, 0, gpuMF->copyStream);   /* H2D phase start */
        if (cudaMemcpyAsync(gpuMF->d_window[buf] + gpuMF->winUsed,
                            gpuMF->batchDirect ? gpuMF->batchDirect : gpuMF->h_staging[buf], totalBytes,
                            cudaMemcpyHostToDevice, gpuMF->copyStream) != cudaSuccess)
            return ERROR(GPU_cudaMemcpyFailed);
        gpuMF->winUsed += totalBytes;
        /* G67 : the search looks at 24 bytes from each position, also from the last ones. It
         * must not find what an earlier batch, frame or client has left there : the match
         * would be cut, but another one might have been the choice. */
        if (cudaMemsetAsync(gpuMF->d_window[buf] + gpuMF->winUsed, 0, ZSTD_GPU_WINDOW_PAD, gpuMF->copyStream) != cudaSuccess)
            return ERROR(GPU_cudaMemcpyFailed);
        if (cudaEventRecord(gpuMF->evH2d[buf], gpuMF->copyStream) != cudaSuccess)
            return ERROR(GPU_cudaMemcpyFailed);
        gpuProfRec(gpuMF, buf, 1, gpuMF->copyStream);   /* H2D phase end */

        /* Compute: wait for the H2D, then run the pipeline. */
        if (cudaStreamWaitEvent(gpuMF->stream, gpuMF->evH2d[buf], 0) != cudaSuccess)
            return ERROR(GPU_cudaMemcpyFailed);
        {
            unsigned totalPos = 0;
            for (unsigned i = 0; i < count; i++) {
                unsigned const sz = gpuMF->batchSize[i];
                totalPos += (sz >= 8) ? (sz - 7) : 0;
            }
            /* totalPos can be 0 for tiny batches (any input shorter than
             * MINMATCH + 4 yields no candidate positions). Launching a
             * zero-block grid is an invalid configuration : the launch
             * fails, the match finder degrades to the CPU for the rest of
             * the frame and a spurious warning is printed. Every position
             * kernel guards its work with (t < totalPos), so a single
             * fully inactive block is safe and semantically a no-op. */
            unsigned grid = (totalPos + ZSTD_GPU_THREADS - 1) / ZSTD_GPU_THREADS;
            if (grid == 0) grid = 1;
            /* G36 : the radix pipeline runs on the FAT grid (ZSTD_GPU_RADIX_E
             * positions per CUDA block); the search keeps the 1:1 grid. */
            unsigned gridR = (totalPos + ZSTD_GPU_RADIX_POS - 1) / ZSTD_GPU_RADIX_POS;
            if (gridR == 0) gridR = 1;
            /* G27 : deterministic row construction. fillHist writes
             * the hash of each position in position order; the stable LSD
             * radix over the hash bits groups the rows and - a stable sort
             * over position-ordered input - leaves each row in position
             * order, so the search's in-batch predecessor is exactly the
             * closest previous same-hash position and the compressed output
             * is bit-identical across runs (G26 finding 2 root-caused the
             * counting sort's cross-warp atomicAdd order as the culprit).
             * G29 :
             * the digit-0 histogram
             * rides in fillHist (its output is position-ordered, so its
             * per-block counts are exactly what pass 0's scans describe) -
             * one kernel fewer per batch. Later passes keep the standalone
             * gpuRadixHist : the scatter's output layout differs from its
             * input's, so only a post-scatter histogram describes it. */
            gpuProfRec(gpuMF, buf, 2, gpuMF->stream);
            gpuFillHist<<<gridR, ZSTD_GPU_THREADS, 0, gpuMF->stream>>>(
                (unsigned char*)gpuMF->d_window[buf], gpuMF->winBase,
                (unsigned*)gpuMF->d_blockMeta[buf], count,
                gpuMF->hashLog, gpuMF->mls,
                (unsigned*)gpuMF->d_hash, totalPos,
                (unsigned*)gpuMF->d_blockHist,   /* G29 : fused digit-0 hist */
                (1u << gpuMF->passBits[0]) - 1u, 1u << gpuMF->passBits[0]);
            gpuProfRec(gpuMF, buf, 3, gpuMF->stream);

            gpuProfRec(gpuMF, buf, 4, gpuMF->stream);
            unsigned* sortedRow = (unsigned*)gpuMF->d_hash;
            {
                unsigned const nRG = (gridR + ZSTD_GPU_SCAN_GROUP - 1u) / ZSTD_GPU_SCAN_GROUP;
                unsigned* cur = (unsigned*)gpuMF->d_hash;
                unsigned* nxt = (unsigned*)gpuMF->d_keyB;
                unsigned bitOffset = 0;   /* G30 : cumulative pass widths */
                for (unsigned pass = 0; pass < gpuMF->nPasses; pass++) {
                    unsigned const bins = 1u << gpuMF->passBits[pass];
                    unsigned const digitMask = bins - 1u;
                    /* G29 : pass 0's digit-0 histogram is fused into
                     * fillHist ; passes >= 1 re-histogram the previous
                     * scatter's OUTPUT here. (Fusing the next digit into
                     * the scatter itself counts the INPUT layout - the
                     * totals match but the per-block split does not, and
                     * blockStartLocal must describe the OUTPUT layout the
                     * next pass scatters from. The unit test caught this
                     * pre-commit : pass >= 1 scattered into holes.) */
                    if (pass > 0)
                        gpuRadixHist<<<gridR, ZSTD_GPU_THREADS, 0, gpuMF->stream>>>(
                            cur, bitOffset, digitMask, bins, totalPos,
                            (unsigned*)gpuMF->d_blockHist);
                    gpuRadixScanL1<<<nRG, bins, 0, gpuMF->stream>>>(
                        (unsigned*)gpuMF->d_blockHist, bins, gridR,
                        (unsigned*)gpuMF->d_blockStartLocal, (unsigned*)gpuMF->d_groupTotal);
                    gpuRadixScanL2<<<1, bins, 0, gpuMF->stream>>>(
                        (unsigned*)gpuMF->d_groupTotal, bins, nRG,
                        (unsigned*)gpuMF->d_digitTotal, (unsigned*)gpuMF->d_digitStart,
                        (unsigned*)gpuMF->d_groupPrefix);
                    gpuRadixScatter<<<gridR, ZSTD_GPU_THREADS, 0, gpuMF->stream>>>(
                        cur, bitOffset, digitMask, bins, totalPos,
                        (unsigned*)gpuMF->d_digitStart, (unsigned*)gpuMF->d_groupPrefix,
                        (unsigned*)gpuMF->d_blockStartLocal, (unsigned*)gpuMF->d_blockHist, nxt, pass ? 0u : gpuMF->passBits[0]);
                    bitOffset = pass ? bitOffset + gpuMF->passBits[pass] : ZSTD_GPU_POSBITS;
                    unsigned* const prev = cur;
                    cur = nxt;
                    nxt = prev;
                }
                sortedRow = cur;
            }
            gpuProfRec(gpuMF, buf, 5, gpuMF->stream);
            /* G55 : d_cand and the per-block candidate counts are cleared further
             * down, before the search. */
            if (cudaMemsetAsync(gpuMF->d_cand, 0, (size_t)count * ZSTD_GPU_BLOCKSIZE * 4, gpuMF->stream) != cudaSuccess)
                return ERROR(GPU_cudaMemcpyFailed);
            if (cudaMemsetAsync(gpuMF->d_nbCand, 0, (size_t)count * 4, gpuMF->stream) != cudaSuccess)
                return ERROR(GPU_cudaMemcpyFailed);

            /* G61 : the search updates a copy of the table. */
            if (cudaMemcpyAsync(gpuMF->d_tableNew, gpuMF->d_table, (size_t)(1u << gpuMF->hashLog) * 4,
                                cudaMemcpyDeviceToDevice, gpuMF->stream) != cudaSuccess)
                return ERROR(GPU_cudaMemcpyFailed);
            gpuProfRec(gpuMF, buf, 8, gpuMF->stream);
            gpuSearch<<<grid, ZSTD_GPU_THREADS, 0, gpuMF->stream>>>(
                (unsigned char*)gpuMF->d_window[buf], gpuMF->winBase,
                (unsigned*)gpuMF->d_blockMeta[buf],
                gpuMF->hashLog, gpuMF->mls,
                sortedRow,
                (unsigned*)gpuMF->d_table, (unsigned*)gpuMF->d_tableNew,
                count, gpuMF->windowSize, totalPos,
                (unsigned*)gpuMF->d_cand, (unsigned*)gpuMF->d_nbCand);
            gpuProfRec(gpuMF, buf, 9, gpuMF->stream);   /* search end */
            {   unsigned* const t = gpuMF->d_table; gpuMF->d_table = gpuMF->d_tableNew; gpuMF->d_tableNew = t; }

            gpuProfRec(gpuMF, buf, 12, gpuMF->stream);
            gpuGreedyWalk<<<count * ZSTD_GPU_GREEDY_WARPS, 32, 0, gpuMF->stream>>>(
                (unsigned char*)gpuMF->d_window[buf], gpuMF->winBase,
                (unsigned*)gpuMF->d_blockMeta[buf], count,
                (unsigned*)gpuMF->d_cand,
                (unsigned*)gpuMF->d_nbCand,
                (ZSTD_GpuSequence*)gpuMF->d_hash,
                (GpuGreedySeg*)gpuMF->d_seg);
            gpuGreedyStitch<<<count, ZSTD_GPU_GREEDY_THREADS, 0, gpuMF->stream>>>(count,
                (ZSTD_GpuSequence*)gpuMF->d_hash,
                (GpuGreedySeg*)gpuMF->d_seg,
                (ZSTD_GpuSequence*)gpuMF->d_seq[buf],
                (unsigned*)gpuMF->d_nbSeq[buf],
                (unsigned*)gpuMF->d_blockMeta[buf], gpuMF->wantLits ? gpuMF->d_litSeg : NULL);
            if (gpuMF->wantLits) {
                if (cudaMemsetAsync(gpuMF->d_litCount[buf], 0, (size_t)count * 256 * 4, gpuMF->stream) != cudaSuccess)
                    return ERROR(GPU_cudaMemcpyFailed);
                gpuLiterals<<<count * ZSTD_GPU_GREEDY_WARPS, 256, 0, gpuMF->stream>>>(
                    (unsigned char*)gpuMF->d_window[buf], gpuMF->winBase,
                    (unsigned*)gpuMF->d_blockMeta[buf], count,
                    (ZSTD_GpuSequence*)gpuMF->d_hash, (GpuGreedySeg*)gpuMF->d_seg,
                    gpuMF->d_litSeg, (unsigned*)gpuMF->d_nbSeq[buf] + ZSTD_GPU_MAX_BATCH,
                    gpuMF->d_lit[buf], gpuMF->d_litCount[buf]);
            }
            gpuProfRec(gpuMF, buf, 13, gpuMF->stream);


        }
        /* Catch kernel-launch failures (e.g. "no kernel image is available" when
         * the binary was built without this GPU's architecture). Without this
         * check the launches fail silently, every block comes back with zero
         * sequences, and the output degrades to all-literals with no warning.
         * The caller (ZSTD_buildSeqStore_gpu) turns the error into a one-time
         * warning plus the CPU match finder. */
        {
            cudaError_t const e = cudaGetLastError();
            if (e != cudaSuccess) return ERROR(GPU_kernelLaunchFailed);
        }
        if (cudaEventRecord(gpuMF->evCompute[buf], gpuMF->stream) != cudaSuccess)
            return ERROR(GPU_cudaMemcpyFailed);

        /* D2H: the per-block sequence counts (small). The sequence data itself
         * is copied in waitBlock, once the host knows the counts. G56 : on the
         * compute stream, right behind the kernels. A stream of its own had to
         * wait for them, which blocked the hardware queue it shared with the next
         * batch's upload. */
        gpuProfRec(gpuMF, buf, 14, gpuMF->d2hStream);
        if (cudaMemcpyAsync(gpuMF->h_nbSeq[buf], gpuMF->d_nbSeq[buf],
                            (size_t)(ZSTD_GPU_MAX_BATCH + count) * 4,
                            cudaMemcpyDeviceToHost, gpuMF->stream) != cudaSuccess)
            return ERROR(GPU_cudaMemcpyFailed);
        if (cudaEventRecord(gpuMF->evNbSeq[buf], gpuMF->stream) != cudaSuccess)
            return ERROR(GPU_cudaMemcpyFailed);
        gpuProfRec(gpuMF, buf, 15, gpuMF->d2hStream);

        }

        /* Record the batch info for waitBlock. */
        gpuMF->batchInfo[buf].buf = buf;
        gpuMF->batchInfo[buf].count = count;
        gpuMF->batchInfo[buf].seqBuf = seqBuf;
        gpuMF->batchInfo[buf].hasLits = gpuMF->wantLits != 0;
        gpuMF->batchInfo[buf].seqsCopied = 0;
        gpuMF->batchInfo[buf].synced = 0;

        /* Advance the frame position and reset the batch state. */
        gpuMF->framePos += (unsigned)totalBytes;
        gpuMF->batchCount = 0;
        gpuMF->batchStagingOffset[0] = 0;
        gpuMF->batchBuf = (gpuMF->batchBuf + 1) % ZSTD_GPU_DEPTH;
        gpuMF->batchIdx++;
        return 0;
    }
}

/* G62 : see the header. For a local match finder, h_seq[slot] is only written when the
 * host asks for the batch : the encoder threads may read the slot's previous sequences
 * until then (ZSTD_gpuChunk_mustBeDone). The daemon does not know when that is, so it
 * uses the buffer of 2 * DEPTH batches ago, which is always done with. */
size_t ZSTD_gpuBatch_finish(ZSTD_GpuMatchFinder* gpuMF, unsigned slot, unsigned seqBuf)
{
    unsigned const count = gpuMF->batchInfo[slot].count;
    if (cudaEventSynchronize(gpuMF->evNbSeq[slot]) != cudaSuccess)
        return ERROR(GPU_cudaMemcpyFailed);
    if (gpuMF->batchInfo[slot].hasLits) {
        size_t total = 0;
        for (unsigned i = 0; i < count; i++) {
            unsigned const nb = gpuMF->h_nbSeq[slot][ZSTD_GPU_MAX_BATCH + i];
            if (nb > ZSTD_GPU_BLOCKSIZE) return ERROR(GPU_allocationFailed);
            total += nb;
        }
        if (total && cudaMemcpyAsync(gpuMF->h_lit[seqBuf], gpuMF->d_lit[slot], total,
                                     cudaMemcpyDeviceToHost, gpuMF->d2hStream) != cudaSuccess)
            return ERROR(GPU_cudaMemcpyFailed);
        if (cudaMemcpyAsync(gpuMF->h_litCount[seqBuf], gpuMF->d_litCount[slot], (size_t)count * 256 * 4,
                            cudaMemcpyDeviceToHost, gpuMF->d2hStream) != cudaSuccess)
            return ERROR(GPU_cudaMemcpyFailed);
    }
    for (unsigned i = 0; i < count; i++) {
        unsigned const nb = gpuMF->h_nbSeq[slot][i];
        if (nb > ZSTD_GPU_MAX_SEQS) return ERROR(GPU_allocationFailed);
        if (nb == 0) continue;
        if (cudaMemcpyAsync(gpuMF->h_seq[seqBuf] + (size_t)i * ZSTD_GPU_MAX_SEQS,
                            (ZSTD_GpuSequence*)gpuMF->d_seq[slot] + (size_t)i * ZSTD_GPU_MAX_SEQS,
                            (size_t)nb * sizeof(ZSTD_GpuSequence),
                            cudaMemcpyDeviceToHost, gpuMF->d2hStream) != cudaSuccess)
            return ERROR(GPU_cudaMemcpyFailed);
    }
    if (cudaEventRecord(gpuMF->evD2H[slot], gpuMF->d2hStream) != cudaSuccess)
        return ERROR(GPU_cudaMemcpyFailed);
    if (cudaEventSynchronize(gpuMF->evD2H[slot]) != cudaSuccess)
        return ERROR(GPU_cudaMemcpyFailed);
    return 0;
}

/* Wait for the result of block `blockInBatch` (within batch `batchIdx`) and
 * copy its final sequences (position, offset, matchLength) into dst. The
 * host runs the greedy resolution (non-overlapping, in position order) over
 * the D2H'd candidates, extending each capped match to its true length.
 * Returns the number of sequences, or an error. */
size_t ZSTD_gpuBatch_waitBlock(ZSTD_GpuMatchFinder* gpuMF, unsigned batchIdx,
                               unsigned blockInBatch,
                               ZSTD_GpuSequence* dst, size_t dstCapacity,
                               void const* src, size_t srcSize)
{
    (void)src; (void)srcSize;   /* the device greedy uses the window, not src */
    if (!gpuMF) return ERROR(GPU_invalidParameter);
    {
        unsigned const slot = batchIdx % ZSTD_GPU_DEPTH;
        ZSTD_GpuBatchInfo* info = &gpuMF->batchInfo[slot];
        if (blockInBatch >= info->count) return ERROR(GPU_invalidParameter);

        /* Wait for the nbSeq D2H (small) so the host knows the counts, then
         * for the sequence D2H. Both happen once per batch, on the first block
         * that reads it: the events are recorded per submit, and the slot
         * cannot be re-recorded until the whole batch is consumed (the
         * inFlight < ZSTD_GPU_DEPTH staging limit), so later blocks of the
         * same batch skip the EventSynchronize calls instead of spinning on
         * events that are already complete. */
        if (!info->synced) {
            size_t const err = gpuMF->remotePipe ? ZSTD_gpuMfRemote_pipeWait(gpuMF, slot)
                                                 : ZSTD_gpuBatch_finish(gpuMF, slot, info->seqBuf);
            if (ZSTD_isError(err)) return err;
            if (!info->seqsCopied) {
                info->seqsCopied = 1;
                gpuMF->seqEnd[slot] = gpuMF->nextWait + info->count - blockInBatch;
            }
            info->synced = 1;
        }

        /* G17: accumulate the per-phase times now that all of this batch's
         * GPU work is complete (the events were recorded during submit). Done
         * once per batch, on its last block. The events live in this batch's
         * slot (G20.0/G26), and the submit that re-records them (batch
         * k+DEPTH) happens only after the host has passed this block, so it
         * cannot overwrite them before this read. */
        if (blockInBatch + 1 >= info->count) gpuProfAccum(gpuMF, (int)slot);

        {
            unsigned const nb = gpuMF->h_nbSeq[slot][blockInBatch];
            if (nb > ZSTD_GPU_MAX_SEQS) return ERROR(GPU_allocationFailed);
            ZSTD_GpuSequence const* const s = gpuMF->h_seq[info->seqBuf] + (size_t)blockInBatch * ZSTD_GPU_MAX_SEQS;
            gpuMF->blockSeqs = s;
            gpuMF->blockLits = NULL;
            if (info->hasLits) {
                const unsigned* const nbLits = gpuMF->h_nbSeq[slot] + ZSTD_GPU_MAX_BATCH;
                size_t start = 0;
                for (unsigned i = 0; i < blockInBatch; i++) start += nbLits[i];
                gpuMF->blockNbLits = nbLits[blockInBatch];
                gpuMF->blockLitCounts = gpuMF->h_litCount[info->seqBuf] + (size_t)blockInBatch * 256;
                if (start + gpuMF->blockNbLits <= (size_t)gpuMF->B * ZSTD_GPU_BLOCKSIZE)
                    gpuMF->blockLits = gpuMF->h_lit[info->seqBuf] + start;
            }
            if (dst != NULL) {
                if (nb > dstCapacity) return ERROR(GPU_allocationFailed);
                for (unsigned i = 0; i < nb; i++) dst[i] = s[i];
            }
            if (getenv("ZSTD_GPU_DEBUG_SEQS")) {
                static unsigned dbgBlk = 0;
                fprintf(stderr, "blk %u (batch %u inb %u) nb=%u\n", dbgBlk++, batchIdx, blockInBatch, nb);
                for (unsigned i = 0; i < nb; i++) fprintf(stderr, "  pos=%u off=%u len=%u\n", s[i].position, s[i].offset, s[i].matchLength);
            }
            return nb;
        }
    }
}

/* ======================================================================== */
/* Host-side chunk pipeline (G19)                                           */
/* ======================================================================== */

/* Submit the current (unsubmitted) batch and record it in the 2-slot
 * submitted-batch history (used by ZSTD_gpuChunk_processBlock to map a global
 * block index to its (batchIdx, in-batch index)). The ZSTD_GPU_DEPTH-deep
 * pipeline allows at most ZSTD_GPU_DEPTH batches in flight, so a ZSTD_GPU_DEPTH-
 * slot history is sufficient (the batch being waited on is always one of the
 * last ZSTD_GPU_DEPTH submitted). */
static size_t gpuChunk_submitBatch(ZSTD_GpuMatchFinder* gpuMF)
{
    unsigned const start = gpuMF->curBatchStart;
    unsigned const count = gpuMF->batchCount;
    if (count == 0) return 0;
    size_t const err = ZSTD_gpuBatch_submit(gpuMF);
    if (ZSTD_isError(err)) return err;
    gpuMF->histBatchIdx[gpuMF->histIdx] = gpuMF->batchIdx - 1;  /* submit() incremented batchIdx */
    gpuMF->histStart[gpuMF->histIdx] = start;
    gpuMF->histCount[gpuMF->histIdx] = count;
    gpuMF->histIdx = (gpuMF->histIdx + 1) % ZSTD_GPU_DEPTH;
    gpuMF->curBatchStart = start + count;
    gpuMF->inFlight++;
    return 0;
}

/* Begin a frame chunk for the chunk pipeline (G19). The chunk's first global
 * block index is the previous chunk's end (chunks are contiguous in the block
 * index space). Without priming that equals the next block to stage
 * (curBatchStart + batchCount) ; with G35b priming, blocks of the coming
 * chunk may already have been staged during the previous chunk's calls, so
 * the staging position can be past the chunk's first block - the offsets into
 * the new src must stay aligned with its block 0, hence the min() against the
 * previous chunkEndBlock (the two are equal without priming, so behaviour and
 * output are unchanged when nothing was primed). */
/*! ZSTD_gpuMatchFinder_loadDict() :
 * G45 : dictionary-aware matching. Stage the dictionary's injectable tail
 * through the normal batch pipeline (addBlock + submit) BEFORE the frame's
 * first block, so the device hash table holds dict positions when the
 * frame's first search runs and frame matches can reference the dict.
 *
 * Position space : the dict occupies absolute [0, inject) and the frame's
 * bytes start at inject, so `offset = a - qc` is exactly the decoder's
 * offset in the (dict || frame) reference space, and every offset stays
 * <= windowSize - which the decoder accepts for dict frames (and
 * ZSTD_validateSequence's offsetBound confirms).
 *
 * Only the last min(dictSize, windowSize) bytes are injectable : the
 * search's window-age check caps every offset at windowSize, so older dict
 * bytes could never be matched - the CPU match finder's reach is capped
 * the same way.
 *
 * The dict batch's own sequences are computed by submit and discarded (the
 * host never calls waitBlock for that batchIdx); only its table update
 * matters. dictLoaded makes this idempotent per frame : the chunk pipeline
 * calls the hook once per frame chunk, and both resets clear the flag.
 *
 * Remote match finders (remoteFd >= 0) are untouched until G45.2 : the
 * daemon never sees a dict today, so remote frames stay bit-identical to
 * pre-G45 output. */
size_t ZSTD_gpuMatchFinder_loadDict(ZSTD_GpuMatchFinder* gpuMF, const void* dictSrc, size_t dictSize)
{
    if (gpuMF == NULL || dictSrc == NULL || dictSize == 0) return 0;
    if (gpuMF->remoteFd >= 0) return ZSTD_gpuMfRemote_loadDict(gpuMF, dictSrc, dictSize);
    if (gpuMF->dictLoaded) return 0;      /* already injected for this frame */
    {
        size_t const inject = MIN(dictSize, (size_t)gpuMF->windowSize);
        const BYTE* const base = (const BYTE*)dictSrc + (dictSize - inject);
        size_t remaining = inject;
        size_t off = 0;
        while (remaining > 0) {
            size_t const chunk = MIN(remaining, (size_t)ZSTD_GPU_BLOCKSIZE);
            int const ib = ZSTD_gpuBatch_addBlock(gpuMF, base + off, chunk);
            if (ib < 0) return ERROR(GPU_invalidParameter);
            remaining -= chunk;
            off += chunk;
        }
        {   size_t const subErr = ZSTD_gpuBatch_submit(gpuMF);
            if (ZSTD_isError(subErr)) return subErr;
        }
    }
    gpuMF->dictLoaded = 1;
    return 0;
}

int ZSTD_gpuChunk_isExpected(const ZSTD_GpuMatchFinder* gpuMF, const void* src, size_t srcSize)
{
    return gpuMF->curBatchStart + gpuMF->batchCount <= gpuMF->chunkEndBlock   /* it has not */
        || (src == gpuMF->aheadSrc && srcSize == gpuMF->aheadSize);
}

size_t ZSTD_gpuChunk_begin(ZSTD_GpuMatchFinder* gpuMF, void const* src, size_t srcSize)
{
    if (!gpuMF || !src) return ERROR(GPU_invalidParameter);
    /* G43 phase 2b : hand the chunk to the daemon's chunk pipeline. */
    if (gpuMF->remoteFd >= 0) return ZSTD_gpuMfRemote_chunkBegin(gpuMF, src, srcSize);
    /* G60 : blocks of this chunk are staged already, but not from what it turned out to
     * be. Start afresh : without history, nor the dictionary, which is not just before. */
    if (!ZSTD_gpuChunk_isExpected(gpuMF, src, srcSize)) {
        size_t const err = ZSTD_resetGpuMatchFinder(gpuMF);
        if (ZSTD_isError(err)) return err;
        gpuMF->dictLoaded = 1;
    }
    {
        unsigned const stagedUpTo = gpuMF->curBatchStart + gpuMF->batchCount;
        unsigned const firstBlock = (stagedUpTo > gpuMF->chunkEndBlock)
                                  ? gpuMF->chunkEndBlock : stagedUpTo;
        gpuMF->chunkSrc = src;
        gpuMF->chunkSize = srcSize;
        gpuMF->chunkStartBlock = firstBlock;
        gpuMF->chunkEndBlock = firstBlock
                             + (unsigned)((srcSize + ZSTD_GPU_BLOCKSIZE - 1) / ZSTD_GPU_BLOCKSIZE);
    }
    return 0;
}

/* Stage the look-ahead: blocks from (curBatchStart + batchCount) up to
 * min(globalBlockIdx + 3*B, chunkEndBlock), submitting each batch as it fills
 * (G26: the look-ahead went 2*B -> 3*B together with the ring depth; one
 * staging buffer per slot, and a full batch is submitted only while
 * inFlight < ZSTD_GPU_DEPTH). G35b extends the look-ahead across the chunk
 * end into the primed next input - when the producer has filled it (ready
 * observed 1) - so the coming chunk's first batches are staged and submitted
 * while the GPU still works on this chunk : the pipeline stays warm across
 * ZSTD_compressStream2 calls instead of draining at every boundary. Without
 * a prime (or while the fill is in progress) the behaviour is exactly the
 * chunk-limited look-ahead above. */
static size_t gpuChunk_stageLookahead(ZSTD_GpuMatchFinder* gpuMF, unsigned globalBlockIdx)
{
    /* What there is to stage : the current chunk, and the primed inputs that are there. */
    struct { const char* src; size_t size; unsigned start, end; } region[1 + ZSTD_GPU_MAX_PRIMES];
    unsigned nbRegions = 1, r = 0;
    unsigned const windowEnd = globalBlockIdx + ZSTD_GPU_DEPTH * gpuMF->B;
    int const frames = gpuMF->nbPrimes && gpuMF->prime[0].frameSize != 0;
    region[0].src = (const char*)gpuMF->chunkSrc;
    region[0].size = gpuMF->chunkSize;
    region[0].start = gpuMF->chunkStartBlock;
    region[0].end = gpuMF->chunkEndBlock;
    for (unsigned p = 0; p < gpuMF->nbPrimes && region[p].end < windowEnd; p++) {
        /* G35b : ready==1 means the producer's fread is done and *loaded is
         * final ; the bytes below it stay stable until the producer's next
         * kick, which the single-threaded caller issues only after this
         * call returned. A partial tail block is the stream's last one. */
        ZSTD_GpuPrime const* const prime = &gpuMF->prime[p];
        size_t loaded;
        if (prime->src == NULL || prime->ready == NULL || prime->loaded == NULL) break;
        if (__atomic_load_n(prime->ready, __ATOMIC_ACQUIRE) == 0) break;
        loaded = __atomic_load_n(prime->loaded, __ATOMIC_ACQUIRE);
        if (loaded > prime->cap) loaded = prime->cap;
        if (loaded == 0) break;
        region[p + 1].src = (const char*)prime->src;
        region[p + 1].size = loaded;
        region[p + 1].start = region[p].end;
        region[p + 1].end = region[p].end + (unsigned)((loaded + ZSTD_GPU_BLOCKSIZE - 1) / ZSTD_GPU_BLOCKSIZE);
        nbRegions++;
        if (prime->frameSize == 0) {
            gpuMF->aheadSrc = prime->src;
            gpuMF->aheadSize = loaded;
        }
        if (loaded != prime->frameSize) break;   /* what follows it is not known yet */
    }
    for (;;) {
        unsigned const b = gpuMF->curBatchStart + gpuMF->batchCount;
        while (r + 1 < nbRegions && b >= region[r].end) r++;
        /* G57 : a batch ends with its chunk. Filling it up from the next one if that
         * happens to be there already would make the output depend on timing.
         * G68 : it is complete then, so don't keep it until something else is staged. */
        if (gpuMF->batchCount >= gpuMF->B
         || (gpuMF->batchCount && (b == region[r].start || b == region[r].end))) {
            if (gpuMF->inFlight >= ZSTD_GPU_DEPTH) break;   /* pipeline full; resume on the next block */
            FORWARD_IF_ERROR(gpuChunk_submitBatch(gpuMF), "GPU chunk batch submit failed");
        }
        if (b >= region[r].end || b >= windowEnd) break;
        /* G68 : small frames make short batches, of which more than the pipeline holds fit
         * the window. The next one would have to wait for its slot here. */
        if (frames && gpuMF->batchCount == 0 && gpuMF->inFlight >= ZSTD_GPU_DEPTH) break;
        if (frames && r > gpuMF->nbStarted) {
            /* G67 : the first block of a new frame. The last batch of the one before it has
             * been submitted just above, or earlier. */
            FORWARD_IF_ERROR(ZSTD_gpuMf_startFrame(gpuMF), "GPU frame start failed");
            gpuMF->started[gpuMF->nbStarted] = gpuMF->prime[r - 1];
            gpuMF->started[gpuMF->nbStarted].cap = region[r].size;
            gpuMF->nbStarted++;
        }
        {   size_t const off = (size_t)(b - region[r].start) * ZSTD_GPU_BLOCKSIZE;
            size_t const left = region[r].size - off;
            int const inBatch = ZSTD_gpuBatch_addBlock(gpuMF, region[r].src + off,
                                                       left < ZSTD_GPU_BLOCKSIZE ? left : (size_t)ZSTD_GPU_BLOCKSIZE);
            if (inBatch < 0) return ERROR(GPU_allocationFailed);
        }
    }
    return 0;
}

int ZSTD_gpuChunk_isReady(const ZSTD_GpuMatchFinder* gpuMF)
{
    unsigned const g = gpuMF->nextWait;
    if (gpuMF->remoteFd >= 0) return 1;
    if (g >= gpuMF->curBatchStart) return 0;
    for (unsigned i = 0; i < ZSTD_GPU_DEPTH; i++) {
        if (g >= gpuMF->histStart[i] && g < gpuMF->histStart[i] + gpuMF->histCount[i]) {
            unsigned const slot = gpuMF->histBatchIdx[i] % ZSTD_GPU_DEPTH;
            if (gpuMF->batchInfo[slot].synced || gpuMF->batchInfo[slot].seqsCopied) return 1;
            return gpuMF->remotePipe ? ZSTD_gpuMfRemote_pipeIsDone(gpuMF, slot)
                                     : cudaEventQuery(gpuMF->evNbSeq[slot]) == cudaSuccess;
    }   }
    return 0;
}

/* G52 : top up the pipeline without waiting for a block. For a caller about to
 * wait for something else. */
size_t ZSTD_gpuChunk_feed(ZSTD_GpuMatchFinder* gpuMF)
{
    if (gpuMF == NULL || gpuMF->remoteFd >= 0) return 0;   /* the daemon feeds itself */
    return gpuChunk_stageLookahead(gpuMF, gpuMF->nextWait);
}

/* Stage the look-ahead and wait for the next block's sequences (in order).
 * The current block is gpuMF->nextWait (advanced per call). */
size_t ZSTD_gpuChunk_processBlock(ZSTD_GpuMatchFinder* gpuMF, ZSTD_GpuSequence* dst,
                                  size_t dstCapacity)
{
    if (!gpuMF) return ERROR(GPU_invalidParameter);
    /* G43 phase 2b : the daemon's chunk pipeline produces this block's
     * sequences (the look-ahead and the pipeline live daemon-side). */
    if (gpuMF->remoteFd >= 0) return ZSTD_gpuMfRemote_nextBlock(gpuMF, dst, dstCapacity);
    {
        unsigned const g = gpuMF->nextWait;
        double const p0 = ZSTD_gpuHostNow();
        FORWARD_IF_ERROR(gpuChunk_stageLookahead(gpuMF, g), "GPU chunk stage failed");
        double const p1 = ZSTD_gpuHostNow();
        /* If the current block is still in the unsubmitted batch (the look-ahead
         * was limited by the chunk end), submit it (partial) so the GPU has it. */
        if (g >= gpuMF->curBatchStart) {
            FORWARD_IF_ERROR(gpuChunk_submitBatch(gpuMF), "GPU chunk batch submit failed");
        }
        double const p2 = ZSTD_gpuHostNow();
        ZSTD_gpuHostProfPhase(3, p0, p1);   /* G20.2 : staging */
        ZSTD_gpuHostProfPhase(4, p1, p2);   /* G20.2 : submit */
        /* Map the global block index to (batchIdx, in-batch index) via the
         * per-depth-slot submitted-batch history (G26: ZSTD_GPU_DEPTH slots;
         * histIdx stays in sync with batchIdx % ZSTD_GPU_DEPTH, so the hit
         * index i is also the batch's buffer slot). */
        {
            unsigned batchIdx = 0, blockInBatch = 0, slot = 0;
            int found = 0;
            for (unsigned i = 0; i < ZSTD_GPU_DEPTH; i++) {
                if (g >= gpuMF->histStart[i] && g < gpuMF->histStart[i] + gpuMF->histCount[i]) {
                    batchIdx = gpuMF->histBatchIdx[i];
                    blockInBatch = g - gpuMF->histStart[i];
                    slot = (unsigned)i;
                    found = 1;
                    break;
                }
            }
            if (!found) return ERROR(GPU_invalidParameter);
            /* Waiting on the batch's last block frees a pipeline slot. */
            if (blockInBatch + 1 == gpuMF->histCount[slot]) gpuMF->inFlight--;
            double const w0 = ZSTD_gpuHostNow();
            size_t const r = ZSTD_gpuBatch_waitBlock(gpuMF, batchIdx, blockInBatch, dst, dstCapacity, NULL, 0);
            gpuMF->nextWait++;
            ZSTD_gpuHostProfPhase(5, w0, ZSTD_gpuHostNow());   /* G20.2 : wait */
            return r;
        }
    }
}

/* G53 : see the header. */
unsigned ZSTD_gpuChunk_mustBeDone(const ZSTD_GpuMatchFinder* gpuMF)
{
    unsigned const g = gpuMF->nextWait;
    unsigned slot = gpuMF->batchBuf;   /* the unsubmitted batch's, if g is still in it */
    if (gpuMF->remoteFd >= 0) return 0;
    if (g < gpuMF->curBatchStart) {
        for (unsigned i = 0; i < ZSTD_GPU_DEPTH; i++)
            if (g >= gpuMF->histStart[i] && g < gpuMF->histStart[i] + gpuMF->histCount[i])
                slot = gpuMF->histBatchIdx[i] % ZSTD_GPU_DEPTH;
        if (gpuMF->batchInfo[slot].seqsCopied) return 0;   /* already refilled, with g's batch */
    }
    return gpuMF->seqEnd[slot];
}

/* Synchronous single-block path (used by the non-frame block mode and as a
 * fallback): stage one block, submit, wait, return its sequences. */
size_t ZSTD_compressBlock_gpu(
    ZSTD_GpuMatchFinder* gpuMF,
    ZSTD_Sequence* dst,
    size_t dstCapacity,
    void const* src,
    size_t srcSize,
    unsigned rep[ZSTD_REP_NUM],
    unsigned repOut[ZSTD_REP_NUM])
{
    (void)rep; (void)repOut;   /* the GPU path never emits repcodes */
    if (!gpuMF || !src) return ERROR(GPU_invalidParameter);
    if (srcSize < 4) return 0;
    /* G43 phase 2b : the daemon compresses this block synchronously. */
    if (gpuMF->remoteFd >= 0)
        /* the dst cast mirrors this function's own (ZSTD_GpuSequence*)dst
         * use of the sequence buffer : records are 12 bytes either way. */
        return ZSTD_gpuMfRemote_block(gpuMF, (ZSTD_GpuSequence*)dst, dstCapacity, src, srcSize);
    {
        int const inBatch = ZSTD_gpuBatch_addBlock(gpuMF, src, srcSize);
        if (inBatch < 0) return ERROR(GPU_allocationFailed);
        size_t const err = ZSTD_gpuBatch_submit(gpuMF);
        if (ZSTD_isError(err)) return err;
        /* The block is inBatch of the just-submitted batch (batchIdx-1). */
        unsigned const batchIdx = gpuMF->batchIdx - 1;
        return ZSTD_gpuBatch_waitBlock(gpuMF, batchIdx, (unsigned)inBatch,
                                       (ZSTD_GpuSequence*)dst, dstCapacity, src, srcSize);
    }
}
