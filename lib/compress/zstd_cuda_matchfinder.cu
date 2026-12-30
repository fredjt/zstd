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
 *      compute     : wait -> fillHist (fingerprint, packed (absPos,hash)
 *                    per position, in position order) -> stable LSD radix
 *                    over the hash bits (rows grouped, each row in position
 *                    order - G27; the last pass fuses the slot inversion -
 *                    G28) -> search (candidate = max(in-batch row
 *                    predecessor, pre-batch table entry)) -> insert
 *                    (atomicMax table update for the next batch).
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
#define ZSTD_GPU_LAZY           2u                       /* positions after a match that may beat it */
#define ZSTD_GPU_REP_MIN        4u                       /* shortest match at the previous offset */
#define ZSTD_GPU_WINDOW_PAD     64u                      /* readable bytes after the device window */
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
 * scans prefix over the coarser partition. search/insert keep the 1:1
 * grid (they are not histogram-bound). */
#define ZSTD_GPU_RADIX_E        8u
#define ZSTD_GPU_RADIX_POS      (ZSTD_GPU_THREADS * ZSTD_GPU_RADIX_E)  /* 1024 */
/* G49 : the greedy splits each frame block into one segment per warp and
 * parses the segments in parallel, so the walk's dependent-load chain is
 * ZSTD_GPU_GREEDY_WARPS times shorter. 32 segments of 4 KB (G54; G50 : 16)
 * cost ~0.05% of size. At most 32 : the stitch has one warp per segment. */
#define ZSTD_GPU_GREEDY_THREADS 1024u
#define ZSTD_GPU_GREEDY_WARPS   (ZSTD_GPU_GREEDY_THREADS / 32u)
#define ZSTD_GPU_GREEDY_SEG     (ZSTD_GPU_BLOCKSIZE / ZSTD_GPU_GREEDY_WARPS)   /* bytes per segment */
#define ZSTD_GPU_GREEDY_SEGSEQS (ZSTD_GPU_MAX_SEQS / ZSTD_GPU_GREEDY_WARPS)    /* sequences per segment, max */
#define ZSTD_GPU_MAX_POSBITS    23u                      /* bits for B*BLOCKSIZE (B=64) */
/* G30 : radix digit width cap. Passes are ceil(hashLog/9) wide at most, so
 * bins <= 512 and the static shared arrays below (s_wcnt, s_digit, s_hist)
 * are sized for 512 bins unconditionally. */
#define ZSTD_GPU_MAX_PASS_BITS  9u
#define ZSTD_GPU_MAX_BINS       (1u << ZSTD_GPU_MAX_PASS_BITS)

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

/* ======================================================================== */
/* Kernels                                                                   */
/* ======================================================================== */

/* Device search, first stage (G6; G27 : the per-hash histogram was dropped -
 * the radix needs no row starts). One thread per valid position : computes
 * the fingerprint once and packs (absolute position, hash) into d_posHash,
 * in position order (thread t writes d_posHash[t]) - the stable radix's
 * position-ordered input, and the search/insert's cache (they neither
 * re-hash the window nor re-run the block-locate loop). */
__global__ void gpuFillHist(const unsigned char* __restrict__ d_window, unsigned winBase,
                            const unsigned* __restrict__ d_blockMeta, unsigned B,
                            unsigned hashLog, unsigned mls,
                            unsigned long long* __restrict__ d_posHash,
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
     * positions, segment-major (each segment's d_posHash stores and window
     * reads stay coalesced). The fused digit-0 histogram now describes the
     * fat block's whole span, which is exactly what the scans (launched on
     * the fat grid) prefix over. */
    unsigned const tFirst = (blockIdx.x * blockDim.x) * ZSTD_GPU_RADIX_E + threadIdx.x;
    #pragma unroll
    for (unsigned s = 0; s < ZSTD_GPU_RADIX_E; s++) {
        unsigned const t = tFirst + s * blockDim.x;
        if (t < totalPos) {
            unsigned i, a, pib;
            gpuBatchLocate(s_meta, B, t, i, a, pib);
            unsigned const h = gpuHash(d_window + (a - winBase), hashLog, mls);
            d_posHash[t] = ((unsigned long long)a << 32) | (unsigned long long)h;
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
/*   1. gpuFillHist packs (absPos,hash) per position into d_posHash, in      */
/*      position order (thread t writes d_posHash[t]) AND fuses the first    */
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
/*      fillHist writes d_posHash in position order, so its per-CUDA-block   */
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
/*   4. G31 : every pass records its own permutation in INPUT order, so   */
/*      every store is coalesced : pass p writes d_perm{A,B,C}[inputIdx] = */
/*      dst. The search composes the chain, j = permC[permB[permA[t]]]     */
/*      (one random 4-byte read per pass beyond the first). This replaces  */
/*      G28's gpuRadixScatterSlot d_slot[pos] = dst : position-indexed, so */
/*      its store scattered ~0.6 ms/batch of DRAM read-modify-write even   */
/*      fused into the scatter (G30 profile). The chain holds <= 3 levels  */
/*      (init refuses np > 3 ; hashLog <= 27).                             */
/*                                                                          */
/* The ping-pong is seeded so d_posHash is never a scatter target (the      */
/* search reads it) ; which of d_keyA/d_keyB holds the sorted rows depends   */
/* on the pass-count parity and is tracked dynamically (sortedRow = cur).    */
/* Batches never overlap on the compute stream, so reusing d_keyA/d_keyB     */
/* across batches is safe.                                                   */
/* ======================================================================== */

/* Per-CUDA-block histogram of the current digit (G30 : digitBits bits,
 * <= 9 -> bins <= 512). The counts are order-insensitive, so this pass is
 * deterministic by construction.
 * G29 : the driver skips this for pass 0 (gpuFillHist fuses digit 0) and
 * launches it before every later pass's scans. It also remains the
 * reference implementation : tests/gpu_sort_test.cu checks fillHist's
 * fused digit-0 histogram against it, digit for digit. */
__global__ void gpuRadixHist(const unsigned long long* __restrict__ d_keys,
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

/* Level-1 scan : per group of 256 CUDA blocks, per digit, the exclusive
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
    unsigned const cb0 = g * 256;
    unsigned const cb1 = min(cb0 + 256, nBlocks);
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
    __syncthreads();
    if (threadIdx.x == 0) {
        d_digitStart[0] = 0;
        for (unsigned i = 1; i < bins; i++) d_digitStart[i] = d_digitStart[i-1] + d_digitTotal[i-1];
    }
    __syncthreads();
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
 * blockDim is ZSTD_GPU_THREADS (256 = 8 warps). */
__global__ void gpuRadixScatter(const unsigned long long* __restrict__ d_keys,
                                unsigned bitOffset, unsigned digitMask, unsigned bins,
                                unsigned totalPos,
                                const unsigned* __restrict__ d_digitStart,
                                const unsigned* __restrict__ d_groupPrefix,
                                const unsigned* __restrict__ d_blockStartLocal,
                                unsigned long long* __restrict__ d_keysB,
                                unsigned* __restrict__ d_perm)
{
    unsigned const lane = threadIdx.x & 31u;
    unsigned const warp = threadIdx.x >> 5u;
    unsigned const g = blockIdx.x / 256;
    /* G36 : fat block - this CUDA block scatters ZSTD_GPU_RADIX_E
     * consecutive segments of blockDim positions (segment-major, so every
     * key load and perm store stays coalesced). Stability across segments :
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
     * and zeroed with 16-byte shared stores - 4 uint4 stores per thread per
     * segment instead of 16 scalar ones (the scalar zeroing cost ~20 us/batch
     * on the 512-bin pass). Reader/writer indexing is unchanged :
     * s_wcntU[w * bins + dd] (rows are `bins` wide, bins % 4 == 0). One
     * array, cast to uint4 for the zeroing (16B-aligned). */
    __shared__ __align__(16) unsigned s_wcntU[8u * ZSTD_GPU_MAX_BINS]; /* per-warp digit counts, CURRENT segment (16 KB) */
    __shared__ unsigned s_prior[ZSTD_GPU_MAX_BINS];                    /* earlier-segment digit totals (2 KB) */
    {
        uint4* const v = (uint4*)s_wcntU;
        unsigned const nU = (8u * bins) / 4u;   /* uint4 cells to zero (this pass's bins) */
        for (unsigned e = threadIdx.x; e < nU; e += blockDim.x)
            v[e] = make_uint4(0u, 0u, 0u, 0u);
    }
    for (unsigned e = threadIdx.x; e < bins; e += blockDim.x)
        s_prior[e] = 0u;
    __syncthreads();
    #pragma unroll
    for (unsigned s = 0; s < ZSTD_GPU_RADIX_E; s++) {
        /* s_wcnt describes the CURRENT segment only : a warp's leader writes
         * ONE entry per segment (its digit group), so stale entries from the
         * previous segment would leak into this segment's rank sums - re-zero
         * every segment (vectorized : 8*bins/4 uint4 cells, strided over the
         * block's threads). s_prior is NOT re-zeroed : it accumulates the
         * earlier segments by design. */
        if (s > 0) {
            uint4* const v = (uint4*)s_wcntU;
            unsigned const nU = (8u * bins) / 4u;
            for (unsigned e = threadIdx.x; e < nU; e += blockDim.x)
                v[e] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();   /* zeroing visible ; previous segment's reads done */
        unsigned const t = tFirst + s * blockDim.x;
        unsigned const active = (t < totalPos);
        unsigned long long const key = active ? d_keys[t] : 0ull;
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
            unsigned const dst = d_digitStart[dd] + d_groupPrefix[g * bins + dd]
                               + d_blockStartLocal[blockIdx.x * bins + dd] + localRank;
            d_keysB[dst] = key;
            /* G31 : record this INPUT slot's sorted destination in input order
             * (t is the thread's own input index, so this store is coalesced).
             * The driver passes it only on pass 0 (d_permA) and the last pass
             * (d_permB) : the search recovers j = d_permB[d_permA[t]] with one
             * random 4-byte read, replacing the old d_slot[pos] = dst inverse
             * permutation - position-indexed, so its store scattered ~0.6
             * ms/batch of DRAM read-modify-write even fused into the scatter
             * (G28/G30). nullptr on the middle passes. */
            if (d_perm) d_perm[t] = dst;
        }
        __syncthreads();   /* every s_wcnt/s_prior read of this segment done */
        if (grpCnt)        /* one leader per (warp, digit) : feeds the next segment */
            atomicAdd(&s_prior[dd], grpCnt);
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
        unsigned long long const key = active ? d_keys[t] : 0ull;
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
            d_keysB[dst] = key;
            if (d_perm) d_perm[t] = dst;
        }
    }
#endif
}

/* The search (G6; G27 : exact, deterministic rows): for each valid position,
 * the in-batch predecessor is the previous element of its hash row
 * (d_sorted[j-1]). G31 : j is the composition of the per-pass input-order
 * permutations (d_permC[d_permB[d_permA[t]]]) - every permutation store
 * happens inside its own scatter, in input order, so it is coalesced.
 * The stable radix leaves each row in
 * position order (G27), so that element is exactly the closest previous
 * same-hash position in the batch - the candidate the CPU's hash table
 * yields - and the output is bit-identical across runs. Each row element
 * packs (absPos, hash), so the search verifies the same-hash and
 * earlier-position conditions from a single 8-byte load. The inversion
 * fallback (previous element a different hash or a later position) cannot
 * trigger on sorted rows; it remains as a belt-and-braces guard that falls
 * back to the pre-batch table entry, still a valid same-hash candidate. The
 * candidate is the max of the two, and must pass the window-age check and the
 * 8-byte prefilter before the (capped) count. The frame-block index and
 * position-within-block are derived from the absolute position (the batch
 * starts at batchStart and the blocks are BLOCKSIZE apart). The result is
 * written directly to d_cand[block][posInBlock] = offset (one 4-byte word,
 * G37); offset == 0 means no candidate. G41 : the search no longer reads the
 * gpuFillHist cache (d_posHash) - its largest read stream, 16 MB/batch
 * coalesced. Instead it re-derives (block, absolute position,
 * position-within-block) with a walk over the block metadata cached in shared
 * memory (the G23.1 fillHist pattern ; warp-consecutive t makes the walk
 * near warp-uniform broadcast) and recomputes the fingerprint from the same
 * 8-byte window word the prefilter loads. The hash is bit-identical to
 * fillHist's (same gpuHashU64 over the same bytes), so the rows, the guards
 * and the output are unchanged. */
__global__ void gpuSearch(const unsigned char* __restrict__ d_window, unsigned winBase,
                          const unsigned* __restrict__ d_blockMeta,
                          unsigned hashLog, unsigned mls,
                          const unsigned long long* __restrict__ d_sorted,
                          const unsigned* __restrict__ d_permA,
                          const unsigned* __restrict__ d_permB,
                          const unsigned* __restrict__ d_permC,
                          unsigned nPasses,
                          const unsigned* __restrict__ d_table,
                          unsigned B, unsigned windowSize,
                          unsigned totalPos,
                          unsigned nbTries,
                          unsigned* __restrict__ d_cand,
                          unsigned* __restrict__ d_nbCand)
{
    /* G18.4 : the candidate count is reduced per CUDA block (a shared counter
     * plus one global atomic per block) instead of one global atomic per
     * candidate position. On periodic data every position is a candidate, so
     * the per-position version serialized ~131K global atomics on one address
     * per 128 KB block. No early returns : every thread reaches the final
     * __syncthreads. */
    __shared__ unsigned s_count[ZSTD_GPU_MAX_BATCH];
    __shared__ unsigned s_meta[ZSTD_GPU_MAX_BATCH * 2];   /* G41 : block metadata (fillHist's G23.1 pattern) */
    if (threadIdx.x < B) s_count[threadIdx.x] = 0;
    {
        unsigned const nMeta = B * 2u;
        for (unsigned e = threadIdx.x; e < nMeta; e += blockDim.x)
            s_meta[e] = d_blockMeta[e];
    }
    __syncthreads();
    /* The thread index is the in-batch position t, so the window reads and
     * the d_cand writes are sequential (coalesced). G41 : (i, a, pib) come
     * from the shared-metadata walk and the hash is recomputed from the
     * prefilter's window word - no d_posHash read at all. The row predecessor
     * is still a random d_sorted read at j = permC[permB[permA[t]]] (G31 :
     * the permutation stores happen in input order inside the scatters, so
     * they are coalesced too); the random perm/sorted reads are the rnd-data
     * cost, but the coalesced d_cand writes matter more on periodic data,
     * where every position is a candidate. */
    unsigned const t = blockIdx.x * blockDim.x + threadIdx.x;
    int isCand = 0;
    unsigned i = 0;
    if (t < totalPos) {
        unsigned a, pib;
        gpuBatchLocate(s_meta, B, t, i, a, pib);
        unsigned long long const u = gpuRead64(d_window + (a - winBase));
        unsigned const h = gpuHashU64(u, hashLog, mls);

        /* G54 : the candidates are the @nbTries previous elements of the row
         * (j-1, j-2, ...; with the G27 stable radix the row is in position
         * order, so these are the closest previous same-hash positions of the
         * batch), then the latest one before the batch, from the table. The one
         * that saves most wins, a tie goes to the closest. The search stops at
         * the first one that reaches the measuring limit. */
        unsigned const aOff = a - winBase;
        const unsigned char* const ap = d_window + aOff;
        unsigned qc = 0, fwd = 0, back = 0;
        int gain = -1000;
        {
            /* G31 : the sorted index = the composition of every pass's
             * input-order permutation. */
            unsigned j = d_permA[t];
            if (nPasses > 1) j = d_permB[j];
            if (nPasses > 2) j = d_permC[j];
            for (unsigned k = 1; k <= nbTries && j >= k; k++) {
                unsigned long long const prev = d_sorted[j - k];
                unsigned const q = (unsigned)(prev >> 32);
                if ((unsigned)prev != h || q >= a) break;
                if (a - q > windowSize) break;
                unsigned const f = gpuMeasure(ap, u, d_window + (q - winBase));
                if (f >= ZSTD_GPU_MIN_MATCH && gpuGain(f, a - q) > gain) { gain = gpuGain(f, a - q); fwd = f; qc = q; }
                if (fwd >= ZSTD_GPU_CAND_FWD) break;
            }
        }
        if (fwd < ZSTD_GPU_CAND_FWD && d_table[h] != 0) {   /* pos+1, 0 : empty */
            unsigned const q = d_table[h] - 1;
            if (a - q <= windowSize) {
                unsigned const f = gpuMeasure(ap, u, d_window + (q - winBase));
                if (f >= ZSTD_GPU_MIN_MATCH && gpuGain(f, a - q) > gain) { fwd = f; qc = q; }
            }
        }
        int const pass = (fwd != 0);
        if (pass) {   /* backward, within the device window */
            unsigned const qOff = qc - winBase;
            const unsigned char* const qp = d_window + qOff;
            if (qOff >= 8) {
                unsigned long long const db = gpuRead64(ap - 8) ^ gpuRead64(qp - 8);
                back = db ? (unsigned)__clzll((long long)db) >> 3 : ZSTD_GPU_CAND_BACK;
            } else {
                while (back < qOff && ap[-1 - (int)back] == qp[-1 - (int)back]) back++;
            }
        }
        /* G37 : one word (the offset) per position, not the old (offset, cap)
         * pair. The cap word was write-only : the greedy's match length
         * starts at the compile-time ZSTD_GPU_MIN_MATCH and never reads it
         * back, so storing it only doubled the slot (8 B -> 4 B halves the
         * per-batch d_cand write traffic, 16 MB -> 8 MB, and the read side
         * with it). A valid candidate always has offset >= 1 (qc < a), so
         * offset == 0 keeps working as the no-candidate sentinel.
         * G23.3 : the candidate-slot clear is fused into the search : every
         * valid position writes its own slot unconditionally (the candidate
         * writes its offset, a non-candidate writes 0). This removes the
         * per-batch full d_cand memset that used to run before the search
         * (B * 128 KB * 4 B = up to 8 MB per batch, in a pass of its own).
         * Slots past a block's valid positions (the last 7
         * bytes of a partial block) are never read : the prefilter only
         * produces candidates where 8 bytes fit, and the greedy walk stops
         * at pib + ZSTD_GPU_MATCH_CAP <= size. Frame-block index and
         * position-within-block from the absolute position (the batch starts
         * at batchStart, blocks are BLOCKSIZE apart, a power of two). */
        {
            /* G41 : i/pib are gpuBatchLocate's outputs - the same values the
             * old (a - batchStart) >> 17 / & mask derivation produced (the
             * batch's blocks sit BLOCKSIZE apart), taken straight from the
             * block metadata instead. */
            unsigned* const c = d_cand + (i * ZSTD_GPU_BLOCKSIZE + pib);
            if (pass) {
                *c = (a - qc) | (fwd << ZSTD_GPU_CAND_OFFBITS)      /* offset (>= 1) */
                   | (back << (ZSTD_GPU_CAND_OFFBITS + ZSTD_GPU_CAND_FWDBITS));
                isCand = 1;
            } else {
                *c = 0;                           /* no candidate */
            }
        }
    }
    if (isCand) atomicAdd(&s_count[i], 1);   /* per-CUDA-block reduction */
    __syncthreads();
    for (unsigned k = threadIdx.x; k < B; k += blockDim.x) {
        if (s_count[k]) atomicAdd(&d_nbCand[k], s_count[k]);   /* one global atomic per block */
    }
}

/* Insert: update the persistent table with the batch's positions (the latest
 * position per fingerprint). Uses the gpuFillHist cache (d_posHash) - no
 * re-hashing, no block-locate. Runs after the search so the search saw the
 * pre-batch table (G38 : on insStream, ordered after the search by evInsTrig
 * and before the next search by evIns - the snapshot semantics are the old
 * on-stream ones, the kernel just left the critical path). */
__global__ void gpuInsert(unsigned totalPos,
                          const unsigned long long* __restrict__ d_posHash,
                          unsigned* __restrict__ d_table)
{
    /* G23.4 : warp-aggregated table update. Same-hash lanes of a warp are
     * grouped with __match_any_sync; positions rise with lane index, so the
     * group's maximum is the last lane's value, read with one __shfl_sync.
     * The group leader then issues ONE atomicMax instead of one per position
     * (up to 32x fewer table atomics on same-hash-heavy content; on random
     * data the groups are singletons and the cost is unchanged). The stored
     * value semantics are identical : the latest position per fingerprint
     * (pos+1, 0 = empty). */
    unsigned const t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned const active = (t < totalPos);
    unsigned a = 0;
    unsigned h = 0;
    if (active) {
        unsigned long long const packed = d_posHash[t];
        a = (unsigned)(packed >> 32);
        h = (unsigned)packed;
    }
#if __CUDA_ARCH__ >= 700
    if (active) {
        unsigned const activeMask = __ballot_sync(0xFFFFFFFFu, (int)active);
        unsigned const mask = __match_any_sync(activeMask, h);
        unsigned const lane = threadIdx.x & 31u;
        if (mask == (1u << lane)) {
            /* Singleton group (random data) : issue the atomic directly on
             * the lane's own value. Routing singletons through the shuffle
             * adds a dependent step before the atomic and measurably lowers
             * the atomic issue rate (rnd insert 0.020 -> 0.033 ms/batch). */
            atomicMax(d_table + h, a + 1u);   /* store pos+1 */
        } else {
            unsigned const lastLane = 31u - (unsigned)__clz(mask);
            unsigned const val = __shfl_sync(mask, a + 1u, (int)lastLane);
            if (lane == ((unsigned)__ffs(mask) - 1u))
                atomicMax(d_table + h, val);   /* the latest so far */
        }
    }
#else
    /* Pre-Volta fallback (G23.4): one atomicMax per position - the pre-G23
     * behaviour. Same stored semantics (latest position per fingerprint). */
    if (active)
        atomicMax(d_table + h, a + 1u);   /* store pos+1 */
#endif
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
                            useRep = (int)(rl * 4u) + 2 + (rl == 8 ? 8 : 0) >= gpuGain(CAND_LEN(cand), CAND_OFF(cand));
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
                    /* The margins are those of the CPU's lazy strategies. */
                    for (unsigned d = 1; d <= ZSTD_GPU_LAZY && len < ZSTD_GPU_CAND_FWD && pos + d < win + 128; ) {
                        unsigned const next = CAND_AT(pos + d);
                        if (next && gpuGain(CAND_LEN(next), CAND_OFF(next)) > gpuGain(len, off) + (d == 1 ? 4 : 7)) {
                            pos += d;
                            cand = next;
                            off = CAND_OFF(cand);
                            len = CAND_LEN(cand);
                            d = 1;
                        } else {
                            d++;
                        }
                    }
                    back = cand >> (ZSTD_GPU_CAND_OFFBITS + ZSTD_GPU_CAND_FWDBITS);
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
                          unsigned* __restrict__ d_nbSeq)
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
    unsigned const w = threadIdx.x >> 5;
    unsigned const lane = threadIdx.x & 31u;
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
    __syncthreads();
    {
        ZSTD_GpuSequence* const seq = d_seq + (size_t)i * ZSTD_GPU_MAX_SEQS;
        unsigned const skip = s_skip[w];
        for (unsigned k = skip + lane; k < nb; k += 32) seq[s_dst[w] + k - skip] = tmp[k];
        __syncthreads();
        /* In order : a match merged over several segments is patched once per
         * boundary, the last (longest) length wins. */
        if (threadIdx.x == 0)
            for (unsigned k = 0; k < ZSTD_GPU_GREEDY_WARPS; k++)
                if (s_fixLen[k]) seq[s_fixIdx[k]].matchLength = s_fixLen[k];
    }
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
        bytes += (size_t)(1u << hashLog) * 4;                              /* table */
        bytes += (size_t)B * ZSTD_GPU_BLOCKSIZE * 8;                       /* keyA (row array) */
        bytes += (size_t)3 * B * ZSTD_GPU_BLOCKSIZE * 4;                   /* permA/B/C (G31) */
        bytes += (size_t)B * ZSTD_GPU_BLOCKSIZE * 8 * ZSTD_GPU_DEPTH;      /* posHash (G38 : per slot) */
        bytes += (size_t)B * ZSTD_GPU_BLOCKSIZE * 8;                       /* keyB (radix ping-pong, G27) */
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
    if (ZSTD_gpuMfRemote_wanted())
        return ZSTD_gpuMfRemote_create(gpuMF, cParams, srcSize);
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
    {
        mf = (ZSTD_GpuMatchFinder*)calloc(1, sizeof(*mf));
        if (!mf) {
            __atomic_fetch_sub(&g_gpuRefCount, 1, __ATOMIC_SEQ_CST);  /* release the claim */
            return ERROR(GPU_allocationFailed);
        }

        mf->remoteFd = -1;   /* G43 : local context (remote ones are built by ZSTD_gpuMfRemote_create) */
        mf->params = *cParams;
        mf->hashLog = cParams->hashLog;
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
        mf->B = 16;   /* default batch size (G11.2 makes this adaptive) */
        if (mf->B > ZSTD_GPU_MAX_BATCH) mf->B = ZSTD_GPU_MAX_BATCH;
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
        if (cudaMemset(mf->d_table, 0, (size_t)(1u << mf->hashLog) * 4) != cudaSuccess) goto fail;
        {
            /* G27/G30 radix buffers. d_keyA/d_keyB are the ping-pong pair;
             * which holds the sorted rows depends on the pass-count parity
             * (tracked by the driver). The scan scratch is sized for the
             * largest batch (mf->nBlocksMax CUDA blocks, maxBins-wide rows). */
            size_t const npos = (size_t)mf->B * ZSTD_GPU_BLOCKSIZE;   /* max valid positions per batch */
            if (cudaMalloc(&mf->d_keyA, npos * 8) != cudaSuccess) goto fail;
            if (cudaMalloc(&mf->d_keyB, npos * 8) != cudaSuccess) goto fail;
            if (cudaMalloc(&mf->d_permA, npos * 4) != cudaSuccess) goto fail;
            if (cudaMalloc(&mf->d_permB, npos * 4) != cudaSuccess) goto fail;
            if (cudaMalloc(&mf->d_permC, npos * 4) != cudaSuccess) goto fail;
            /* G38 : ONE posHash array per pipeline slot. The side-stream insert
             * of batch k reads posHash[k's slot] while fillHist rewrites the
             * slot of a later batch - a single shared array would race. */
            for (unsigned b = 0; b < ZSTD_GPU_DEPTH; b++)
                if (cudaMalloc(&mf->d_posHash[b], npos * 8) != cudaSuccess) goto fail;
            {
                /* G30 : scratch rows are maxBins wide (was fixed 256). */
                size_t const hbytes = (size_t)mf->nBlocksMax * mf->maxBins * 4;
                size_t const gbytes = (size_t)((mf->nBlocksMax + 255) / 256) * mf->maxBins * 4;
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
        if (cudaMalloc(&mf->d_seg, (size_t)mf->B * ZSTD_GPU_GREEDY_WARPS * sizeof(GpuGreedySeg)) != cudaSuccess) goto fail;
        for (unsigned b = 0; b < ZSTD_GPU_DEPTH; b++) {
            if (cudaMalloc(&mf->d_seq[b], (size_t)mf->B * ZSTD_GPU_MAX_SEQS * 12) != cudaSuccess) goto fail;
            if (cudaMalloc(&mf->d_nbSeq[b], (size_t)mf->B * 4) != cudaSuccess) goto fail;
        }
        for (unsigned b = 0; b < ZSTD_GPU_DEPTH; b++) {
            if (cudaMalloc(&mf->d_blockMeta[b], (size_t)mf->B * 8) != cudaSuccess) goto fail;
        }

        /* ---- Host pinned buffers (one slot per pipeline depth, G26) ---- */
        {
            size_t const sbytes = (size_t)mf->B * ZSTD_GPU_BLOCKSIZE;
            size_t const qbytes = (size_t)mf->B * ZSTD_GPU_MAX_SEQS * sizeof(ZSTD_GpuSequence);
            for (unsigned b = 0; b < ZSTD_GPU_DEPTH; b++) {
                if (cudaMallocHost(&mf->h_staging[b], sbytes) != cudaSuccess) goto fail;
                if (cudaMallocHost(&mf->h_nbSeq[b], (size_t)mf->B * 4) != cudaSuccess) goto fail;
                if (cudaMallocHost(&mf->h_seq[b], qbytes) != cudaSuccess) goto fail;
            }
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
        if (cudaStreamCreateWithFlags(&mf->d2hMetaStream, cudaStreamNonBlocking) != cudaSuccess) goto fail;
        /* G38 : insert runs on its own stream at the LOWEST priority. A plain
         * NonBlocking stream let the concurrent insert steal issue slots from
         * the compute stream's greedy : greedy inflated 43.7 -> 100.7 us/batch
         * (nsys, rep 256 MB) and ate the overlap gain. Lowest priority yields
         * to every compute kernel : insert stretches instead (it has ~540 us
         * of slack before the next batch's search needs the table). Devices
         * without a priority range get 0 (harmless); fallback create keeps
         * the MF usable if the priority API fails. */
        {
            int loPrio = 0, hiPrio = 0;
            (void)cudaDeviceGetStreamPriorityRange(&loPrio, &hiPrio);
            if (cudaStreamCreateWithPriority(&mf->insStream, cudaStreamNonBlocking, loPrio) != cudaSuccess)
                if (cudaStreamCreateWithFlags(&mf->insStream, cudaStreamNonBlocking) != cudaSuccess) goto fail;
        }
        for (unsigned b = 0; b < ZSTD_GPU_DEPTH; b++) {
            if (cudaEventCreateWithFlags(&mf->evH2d[b], cudaEventDisableTiming) != cudaSuccess) goto fail;
            if (cudaEventCreateWithFlags(&mf->evCompute[b], cudaEventDisableTiming) != cudaSuccess) goto fail;
            if (cudaEventCreateWithFlags(&mf->evD2H[b], cudaEventDisableTiming) != cudaSuccess) goto fail;
            if (cudaEventCreateWithFlags(&mf->evNbSeq[b], cudaEventDisableTiming) != cudaSuccess) goto fail;
            if (cudaEventCreateWithFlags(&mf->evIns[b], cudaEventDisableTiming) != cudaSuccess) goto fail;
        }
        if (cudaEventCreateWithFlags(&mf->evInsTrig, cudaEventDisableTiming) != cudaSuccess) goto fail;
        if (cudaEventCreateWithFlags(&mf->evTableReset, cudaEventDisableTiming) != cudaSuccess) goto fail;
        /* G38 : empty-record every evIns slot on insStream so the first batch's
         * pre-search wait (slot (0-1)%DEPTH) is satisfied immediately instead of
         * waiting on a never-recorded event. */
        for (unsigned b = 0; b < ZSTD_GPU_DEPTH; b++)
            if (cudaEventRecord(mf->evIns[b], mf->insStream) != cudaSuccess) goto fail;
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
    ZSTD_freeGpuMatchFinder(mf);
    return ERROR(GPU_allocationFailed);
}

/* G17: print the per-phase breakdown (averaged over all batches). */
static void gpuProfReport(const ZSTD_GpuMatchFinder* mf)
{
    if (!mf->profile || mf->phaseCount == 0) return;
    static const char* const names[8] = {
        "H2D", "fillHist", "radix", "slot(fused)",
        "search", "insert", "greedy", "D2H"};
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
    if (gpuMF->remoteFd >= 0) {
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
    if (gpuMF->d2hMetaStream) cudaStreamSynchronize(gpuMF->d2hMetaStream);
    if (gpuMF->insStream) cudaStreamSynchronize(gpuMF->insStream);   /* G38 : drain the side-stream inserts */
    for (unsigned b = 0; b < ZSTD_GPU_DEPTH; b++) {
        if (gpuMF->d_window[b]) cudaFree(gpuMF->d_window[b]);
    }
    if (gpuMF->d_table) cudaFree(gpuMF->d_table);
    if (gpuMF->d_keyA) cudaFree(gpuMF->d_keyA);
    if (gpuMF->d_keyB) cudaFree(gpuMF->d_keyB);
    if (gpuMF->d_permA) cudaFree(gpuMF->d_permA);
    if (gpuMF->d_permB) cudaFree(gpuMF->d_permB);
    if (gpuMF->d_permC) cudaFree(gpuMF->d_permC);
    for (unsigned b = 0; b < ZSTD_GPU_DEPTH; b++)
        if (gpuMF->d_posHash[b]) cudaFree(gpuMF->d_posHash[b]);   /* G38 : per slot */
    if (gpuMF->d_blockHist) cudaFree(gpuMF->d_blockHist);
    if (gpuMF->d_blockStartLocal) cudaFree(gpuMF->d_blockStartLocal);
    if (gpuMF->d_groupTotal) cudaFree(gpuMF->d_groupTotal);
    if (gpuMF->d_groupPrefix) cudaFree(gpuMF->d_groupPrefix);
    if (gpuMF->d_digitTotal) cudaFree(gpuMF->d_digitTotal);
    if (gpuMF->d_digitStart) cudaFree(gpuMF->d_digitStart);
    if (gpuMF->d_cand) cudaFree(gpuMF->d_cand);
    if (gpuMF->d_nbCand) cudaFree(gpuMF->d_nbCand);
    if (gpuMF->d_seg) cudaFree(gpuMF->d_seg);
    for (unsigned b = 0; b < ZSTD_GPU_DEPTH; b++) {
        if (gpuMF->d_seq[b]) cudaFree(gpuMF->d_seq[b]);
        if (gpuMF->d_nbSeq[b]) cudaFree(gpuMF->d_nbSeq[b]);
    }
    for (unsigned b = 0; b < ZSTD_GPU_DEPTH; b++) {
        if (gpuMF->d_blockMeta[b]) cudaFree(gpuMF->d_blockMeta[b]);
    }

    for (unsigned b = 0; b < ZSTD_GPU_DEPTH; b++) {
        if (gpuMF->h_staging[b]) cudaFreeHost(gpuMF->h_staging[b]);
        if (gpuMF->h_nbSeq[b]) cudaFreeHost(gpuMF->h_nbSeq[b]);
        if (gpuMF->h_seq[b]) cudaFreeHost(gpuMF->h_seq[b]);
    }
    if (gpuMF->stream) cudaStreamDestroy(gpuMF->stream);
    if (gpuMF->copyStream) cudaStreamDestroy(gpuMF->copyStream);
    if (gpuMF->d2hStream) cudaStreamDestroy(gpuMF->d2hStream);
    if (gpuMF->d2hMetaStream) cudaStreamDestroy(gpuMF->d2hMetaStream);
    if (gpuMF->insStream) cudaStreamDestroy(gpuMF->insStream);   /* G38 */
    for (unsigned b = 0; b < ZSTD_GPU_DEPTH; b++) {
        if (gpuMF->evH2d[b]) cudaEventDestroy(gpuMF->evH2d[b]);
        if (gpuMF->evCompute[b]) cudaEventDestroy(gpuMF->evCompute[b]);
        if (gpuMF->evD2H[b]) cudaEventDestroy(gpuMF->evD2H[b]);
        if (gpuMF->evNbSeq[b]) cudaEventDestroy(gpuMF->evNbSeq[b]);
        if (gpuMF->evIns[b]) cudaEventDestroy(gpuMF->evIns[b]);   /* G38 */
    }
    if (gpuMF->evInsTrig) cudaEventDestroy(gpuMF->evInsTrig);     /* G38 */
    if (gpuMF->evTableReset) cudaEventDestroy(gpuMF->evTableReset); /* G38 */
    if (gpuMF->profile) for (unsigned b = 0; b < ZSTD_GPU_DEPTH; b++) for (int p = 0; p < 8; p++) {
        if (gpuMF->profEv[b][2*p]) cudaEventDestroy(gpuMF->profEv[b][2*p]);
        if (gpuMF->profEv[b][2*p+1]) cudaEventDestroy(gpuMF->profEv[b][2*p+1]);
    }
    free(gpuMF);
    if (g_gpuRefCount > 0) __atomic_fetch_sub(&g_gpuRefCount, 1, __ATOMIC_SEQ_CST);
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
    /* G38 : order the table clear after every insert enqueued so far. The
     * side-stream inserts of the previous job may still be in flight; an
     * unordered memset would race them (a stale atomicMax landing on the
     * zeroed table = invalid offsets = corrupted frames). */
    if (cudaEventRecord(gpuMF->evTableReset, gpuMF->insStream) != cudaSuccess)
        return ERROR(GPU_cudaMemcpyFailed);
    if (cudaStreamWaitEvent(gpuMF->stream, gpuMF->evTableReset, 0) != cudaSuccess)
        return ERROR(GPU_cudaMemcpyFailed);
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
    /* G35b : drop any primed input : its buffers belong to the
     * previous stream/job and may be gone. */
    gpuMF->primeSrc = NULL;
    gpuMF->primeCap = 0;
    gpuMF->primeReady = NULL;
    gpuMF->primeLoaded = NULL;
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
    /* G38 : same ordering as ZSTD_resetGpuMatchFinder - the table memset must
     * land after the previous frame's in-flight side-stream inserts. */
    if (cudaEventRecord(gpuMF->evTableReset, gpuMF->insStream) != cudaSuccess)
        return ERROR(GPU_cudaMemcpyFailed);
    if (cudaStreamWaitEvent(gpuMF->stream, gpuMF->evTableReset, 0) != cudaSuccess)
        return ERROR(GPU_cudaMemcpyFailed);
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
    gpuMF->primeSrc = NULL;
    gpuMF->primeCap = 0;
    gpuMF->primeReady = NULL;
    gpuMF->primeLoaded = NULL;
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
        memcpy(gpuMF->h_staging[gpuMF->batchBuf] + off, src, srcSize);
        gpuMF->batchSize[inBatch] = (unsigned)srcSize;
        gpuMF->batchStagingOffset[inBatch + 1] = off + srcSize;
        gpuMF->batchCount++;
        if (getenv("ZSTD_GPU_DEBUG_SEQS")) fprintf(stderr, "  add: inBatch=%u count=%u size=%zu buf=%u\n", inBatch, gpuMF->batchCount, srcSize, gpuMF->batchBuf);
        return (int)inBatch;
    }
}

/* Submit the current batch to the GPU (asynchronous). Issues:
 *   copy stream  : [window memmove] + H2D append
 *   compute      : wait(evIns of the previous batch's insert) -> fillHist ->
 *                  radix -> search -> greedy
 *   insert stream: wait(search done) -> insert -> record evIns   (G38 : off the
 *                  compute stream, overlapped with the NEXT batch's fillHist/
 *                  radix; the table-snapshot ordering is event-based now)
 *   d2h streams  : nbSeq (+ seq data in waitBlock)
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
            /* G38 : phase 5 (insert) runs on insStream - the evCompute wait
             * that precedes this read does NOT cover it. ElapsedTime on a
             * recorded-but-INCOMPLETE event returns cudaErrorNotReady and
             * LATCHES it into the runtime last-error state (the G28 failure
             * mode : the next submit's launch check would misfire), so make
             * the end event complete first, then clear what the query latched.
             * Profile-only path; the default build never gets here. */
            if (p == 5) {
                cudaEvent_t const eEnd = mf->profEv[buf][2*p+1];
                if (cudaEventQuery(eEnd) != cudaSuccess) {
                    (void)cudaEventSynchronize(eEnd);
                    (void)cudaGetLastError();
                }
            }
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
        size_t const totalBytes = gpuMF->batchStagingOffset[count];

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
        if (gpuMF->batchIdx >= ZSTD_GPU_DEPTH) {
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
                            gpuMF->h_staging[buf], totalBytes,
                            cudaMemcpyHostToDevice, gpuMF->copyStream) != cudaSuccess)
            return ERROR(GPU_cudaMemcpyFailed);
        gpuMF->winUsed += totalBytes;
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
             * positions per CUDA block); search/insert keep the 1:1 grid. */
            unsigned gridR = (totalPos + ZSTD_GPU_RADIX_POS - 1) / ZSTD_GPU_RADIX_POS;
            if (gridR == 0) gridR = 1;
            /* G27 : deterministic row construction. fillHist packs
             * (absPos,hash) per position in position order; the stable LSD
             * radix over the hash bits groups the rows and - a stable sort
             * over position-ordered input - leaves each row in position
             * order, so the search's in-batch predecessor is exactly the
             * closest previous same-hash position and the compressed output
             * is bit-identical across runs (G26 finding 2 root-caused the
             * counting sort's cross-warp atomicAdd order as the culprit).
             * G31 : every pass records its own input-order permutation
             * (d_permA/B/C) - the scattered d_slot store is gone. G29 :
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
                (unsigned long long*)gpuMF->d_posHash[buf], totalPos,
                (unsigned*)gpuMF->d_blockHist,   /* G29 : fused digit-0 hist */
                (1u << gpuMF->passBits[0]) - 1u, 1u << gpuMF->passBits[0]);
            gpuProfRec(gpuMF, buf, 3, gpuMF->stream);

            gpuProfRec(gpuMF, buf, 4, gpuMF->stream);
            unsigned long long* sortedRow = (unsigned long long*)gpuMF->d_posHash[buf];
            {
                unsigned const nRG = (gridR + 255u) / 256u;
                unsigned long long* cur = (unsigned long long*)gpuMF->d_posHash[buf];
                unsigned long long* nxt = (unsigned long long*)gpuMF->d_keyB;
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
                    /* G31 : every pass is the plain stable scatter and
                     * records its own permutation in INPUT order (coalesced
                     * stores) : pass p writes d_perm{A,B,C}[inputIdx] = dst.
                     * The search composes them : j = permC[permB[permA[t]]].
                     * nPasses <= 3 (init refuses more). */
                    unsigned* const permOut = (pass == 0) ? (unsigned*)gpuMF->d_permA
                                            : (pass == 1) ? (unsigned*)gpuMF->d_permB
                                            : (unsigned*)gpuMF->d_permC;
                    gpuRadixScatter<<<gridR, ZSTD_GPU_THREADS, 0, gpuMF->stream>>>(
                        cur, bitOffset, digitMask, bins, totalPos,
                        (unsigned*)gpuMF->d_digitStart, (unsigned*)gpuMF->d_groupPrefix,
                        (unsigned*)gpuMF->d_blockStartLocal, nxt, permOut);
                    bitOffset += gpuMF->passBits[pass];
                    /* Swap - but never recycle d_posHash as a scatter target
                     * (the search reads it) : after the first pass the
                     * ping-pong alternates d_keyB <-> d_keyA; which one holds
                     * the sorted rows depends on the pass-count parity and is
                     * tracked by sortedRow = cur below. */
                    unsigned long long* const prev = cur;
                    cur = nxt;
                    nxt = (prev == (unsigned long long*)gpuMF->d_posHash[buf])
                        ? (unsigned long long*)gpuMF->d_keyA : prev;
                }
                sortedRow = cur;
            }
            gpuProfRec(gpuMF, buf, 5, gpuMF->stream);
            /* G31 : the recordSlot phase and the fused d_slot inversion are
             * gone - the permutation rides along the plain scatters in input
             * order (d_permA/B/C, coalesced stores). Profile slot 6/7
             * stays unrecorded (the report shows 0.0000 for it). */

            /* G23.3 : the d_cand clear is fused into gpuSearch (every valid
             * position writes its own slot), so the 16 MB-per-batch memset is
             * gone. Only the tiny per-block candidate counts still need
             * clearing (the search accumulates into them with atomics). */
            /* G38 : the previous batch's insert runs on insStream, overlapped
             * with this batch's fillHist/radix. Its table writes must be
             * complete before this batch's search reads d_table - one wait per
             * batch, placed as late as possible (the first kernel that touches
             * the table), and BEFORE the search's start event so a stall (there
             * should be none : insert has >= 445 us of slack against the next
             * search) is not charged to the search phase. Slot (buf-1)%DEPTH is
             * the previous submit's slot; every evIns was empty-recorded at
             * creation, so the very first wait is a no-op, and after a frame/
             * job reset the stale (already-complete) record is likewise a
             * no-op - the reset's evTableReset ordering covers it. */
            if (cudaStreamWaitEvent(gpuMF->stream,
                                    gpuMF->evIns[(buf + ZSTD_GPU_DEPTH - 1u) % ZSTD_GPU_DEPTH],
                                    0) != cudaSuccess)
                return ERROR(GPU_cudaMemcpyFailed);
            if (cudaMemsetAsync(gpuMF->d_nbCand, 0, (size_t)count * 4, gpuMF->stream) != cudaSuccess)
                return ERROR(GPU_cudaMemcpyFailed);

            gpuProfRec(gpuMF, buf, 8, gpuMF->stream);
            gpuSearch<<<grid, ZSTD_GPU_THREADS, 0, gpuMF->stream>>>(
                (unsigned char*)gpuMF->d_window[buf], gpuMF->winBase,
                (unsigned*)gpuMF->d_blockMeta[buf],
                gpuMF->hashLog, gpuMF->mls,
                sortedRow,
                (unsigned*)gpuMF->d_permA,
                (unsigned*)gpuMF->d_permB,
                (unsigned*)gpuMF->d_permC,
                gpuMF->nPasses,
                (unsigned*)gpuMF->d_table,
                count, gpuMF->windowSize, totalPos,
                (gpuMF->params.strategy >= 3) ? 4u : 2u,   /* greedy (level 5) tries harder */
                (unsigned*)gpuMF->d_cand, (unsigned*)gpuMF->d_nbCand);
            gpuProfRec(gpuMF, buf, 9, gpuMF->stream);   /* search end */

            gpuProfRec(gpuMF, buf, 12, gpuMF->stream);
            gpuGreedyWalk<<<count * ZSTD_GPU_GREEDY_WARPS, 32, 0, gpuMF->stream>>>(
                (unsigned char*)gpuMF->d_window[buf], gpuMF->winBase,
                (unsigned*)gpuMF->d_blockMeta[buf], count,
                (unsigned*)gpuMF->d_cand,
                (unsigned*)gpuMF->d_nbCand,
                (ZSTD_GpuSequence*)gpuMF->d_keyA,
                (GpuGreedySeg*)gpuMF->d_seg);
            gpuGreedyStitch<<<count, ZSTD_GPU_GREEDY_THREADS, 0, gpuMF->stream>>>(count,
                (ZSTD_GpuSequence*)gpuMF->d_keyA,
                (GpuGreedySeg*)gpuMF->d_seg,
                (ZSTD_GpuSequence*)gpuMF->d_seq[buf],
                (unsigned*)gpuMF->d_nbSeq[buf]);
            gpuProfRec(gpuMF, buf, 13, gpuMF->stream);

            /* G38 : launch point - AFTER greedy on the host. evInsTrig is
             * recorded here, i.e. after search AND greedy on the compute
             * stream, so the insert still sees (and updates) the table in the
             * old order; but greedy now runs ALONE first: with the insert
             * overlapping greedy instead, greedy's 16 tiny blocks waited on
             * the insert's 8192 blocks for SM slots and inflated
             * 43.7 -> 92-101 us/batch even at lowest stream priority (nsys,
             * rep 256 MB). Starting the insert at greedy's end parks it under
             * the next batch's fillHist+radix (~440 us of slack before that
             * batch's search needs the table via evIns). */
            /* G38 : insert leaves the compute stream (launched after greedy). It is ordered after this
             * batch's search via evInsTrig (the search must read the PRE-batch
             * table) and the NEXT batch's search waits for it via evIns[buf],
             * so the table-snapshot semantics are exactly the old on-stream
             * ones - but insert's ~109 us/batch now overlap the next batch's
             * fillHist/radix (>= 445 us of slack) instead of extending the
             * critical path. It shares no buffer with the greedy that follows
             * on the compute stream (greedy : window/cand/seq ; insert :
             * posHash/table), and posHash is per-slot (G38). */
            if (cudaEventRecord(gpuMF->evInsTrig, gpuMF->stream) != cudaSuccess)
                return ERROR(GPU_cudaMemcpyFailed);
            if (cudaStreamWaitEvent(gpuMF->insStream, gpuMF->evInsTrig, 0) != cudaSuccess)
                return ERROR(GPU_cudaMemcpyFailed);
            gpuProfRec(gpuMF, buf, 10, gpuMF->insStream);   /* insert start (on insStream) */
            gpuInsert<<<grid, ZSTD_GPU_THREADS, 0, gpuMF->insStream>>>(
                totalPos,
                (unsigned long long*)gpuMF->d_posHash[buf],
                (unsigned*)gpuMF->d_table);
            gpuProfRec(gpuMF, buf, 11, gpuMF->insStream);   /* insert end */
            if (cudaEventRecord(gpuMF->evIns[buf], gpuMF->insStream) != cudaSuccess)
                return ERROR(GPU_cudaMemcpyFailed);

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
         * is copied in waitBlock, once the host knows the counts. These run on
         * a dedicated stream, NOT on copyStream: copyStream carries the next
         * batch's window slide and H2D, and a stream is FIFO - parking the
         * evCompute wait here would order those behind the current batch's
         * compute and serialise the pipeline (G10's H2D/compute overlap would
         * be dead). The wait/event chain below only orders the D2H after the
         * compute that produced it. */
        if (cudaStreamWaitEvent(gpuMF->d2hMetaStream, gpuMF->evCompute[buf], 0) != cudaSuccess)
            return ERROR(GPU_cudaMemcpyFailed);
        gpuProfRec(gpuMF, buf, 14, gpuMF->d2hStream);
        if (cudaMemcpyAsync(gpuMF->h_nbSeq[buf], gpuMF->d_nbSeq[buf],
                            (size_t)count * 4,
                            cudaMemcpyDeviceToHost, gpuMF->d2hMetaStream) != cudaSuccess)
            return ERROR(GPU_cudaMemcpyFailed);
        if (cudaEventRecord(gpuMF->evNbSeq[buf], gpuMF->d2hMetaStream) != cudaSuccess)
            return ERROR(GPU_cudaMemcpyFailed);
        gpuProfRec(gpuMF, buf, 15, gpuMF->d2hStream);

        /* Record the batch info for waitBlock. */
        gpuMF->batchInfo[buf].buf = buf;
        gpuMF->batchInfo[buf].count = count;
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
            if (cudaEventSynchronize(gpuMF->evNbSeq[slot]) != cudaSuccess)
                return ERROR(GPU_cudaMemcpyFailed);

            /* Issue the sequence D2H for every block in the batch (the host
             * then reads them from the pinned mirror). */
            if (!info->seqsCopied) {
                for (unsigned i = 0; i < info->count; i++) {
                    unsigned const nb = gpuMF->h_nbSeq[slot][i];
                    if (nb > ZSTD_GPU_MAX_SEQS) return ERROR(GPU_allocationFailed);
                    if (nb == 0) continue;
                    if (cudaMemcpyAsync(gpuMF->h_seq[slot] + (size_t)i * ZSTD_GPU_MAX_SEQS,
                                        (ZSTD_GpuSequence*)gpuMF->d_seq[slot] + (size_t)i * ZSTD_GPU_MAX_SEQS,
                                        (size_t)nb * sizeof(ZSTD_GpuSequence),
                                        cudaMemcpyDeviceToHost, gpuMF->d2hStream) != cudaSuccess)
                        return ERROR(GPU_cudaMemcpyFailed);
                }
                if (cudaEventRecord(gpuMF->evD2H[slot], gpuMF->d2hStream) != cudaSuccess)
                    return ERROR(GPU_cudaMemcpyFailed);
                info->seqsCopied = 1;
                gpuMF->seqEnd[slot] = gpuMF->nextWait + info->count - blockInBatch;
            }
            if (cudaEventSynchronize(gpuMF->evD2H[slot]) != cudaSuccess)
                return ERROR(GPU_cudaMemcpyFailed);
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
            ZSTD_GpuSequence const* const s = gpuMF->h_seq[slot] + (size_t)blockInBatch * ZSTD_GPU_MAX_SEQS;
            gpuMF->blockSeqs = s;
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
 * host never calls waitBlock for that batchIdx); only its table insert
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

size_t ZSTD_gpuChunk_begin(ZSTD_GpuMatchFinder* gpuMF, void const* src, size_t srcSize)
{
    if (!gpuMF || !src) return ERROR(GPU_invalidParameter);
    /* G43 phase 2b : hand the chunk to the daemon's chunk pipeline. */
    if (gpuMF->remoteFd >= 0) return ZSTD_gpuMfRemote_chunkBegin(gpuMF, src, srcSize);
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
    unsigned const windowEnd = globalBlockIdx + ZSTD_GPU_DEPTH * gpuMF->B;
    unsigned upTo = (windowEnd < gpuMF->chunkEndBlock)
                  ? windowEnd : gpuMF->chunkEndBlock;
    if (upTo == gpuMF->chunkEndBlock) {
        /* G35b : how far the primed next input can carry the look-ahead.
         * ready==1 means the producer's fread is done and *primeLoaded is
         * final ; the bytes below it stay stable until the producer's next
         * kick, which the single-threaded caller issues only after this
         * call returned. A partial tail block is the stream's last one. */
        unsigned primeBlocks = 0;
        if ((gpuMF->primeSrc != NULL) && (gpuMF->primeReady != NULL) && (gpuMF->primeLoaded != NULL)) {
            if (__atomic_load_n(gpuMF->primeReady, __ATOMIC_ACQUIRE) != 0) {
                size_t loaded = __atomic_load_n(gpuMF->primeLoaded, __ATOMIC_ACQUIRE);
                if (loaded > gpuMF->primeCap) loaded = gpuMF->primeCap;
                primeBlocks = (unsigned)((loaded + ZSTD_GPU_BLOCKSIZE - 1) / ZSTD_GPU_BLOCKSIZE);
            }
        }
        if (primeBlocks != 0) {
            unsigned const primeEnd = gpuMF->chunkEndBlock + primeBlocks;
            upTo = (windowEnd < primeEnd) ? windowEnd : primeEnd;
        }
    }
    while (gpuMF->curBatchStart + gpuMF->batchCount < upTo) {
        if (gpuMF->batchCount >= gpuMF->B) {
            if (gpuMF->inFlight >= ZSTD_GPU_DEPTH) break;   /* pipeline full; resume on the next block */
            FORWARD_IF_ERROR(gpuChunk_submitBatch(gpuMF), "GPU chunk batch submit failed");
        }
        {
            unsigned const b = gpuMF->curBatchStart + gpuMF->batchCount;
            const char* blockSrc;
            size_t blockSz;
            if (b < gpuMF->chunkEndBlock) {
                size_t const off = (size_t)(b - gpuMF->chunkStartBlock) * ZSTD_GPU_BLOCKSIZE;
                blockSz = (gpuMF->chunkSize - off < ZSTD_GPU_BLOCKSIZE)
                        ? (gpuMF->chunkSize - off) : (size_t)ZSTD_GPU_BLOCKSIZE;
                blockSrc = (const char*)gpuMF->chunkSrc + off;
            } else {
                /* G35b : a block of the primed next input. b >= chunkEndBlock
                 * only when the extension above applied, so primeSrc/Ready/
                 * Loaded are non-NULL and ready was observed 1. off < loaded
                 * always : primeBlocks = ceil(loaded / ZSTD_GPU_BLOCKSIZE). */
                size_t const off = (size_t)(b - gpuMF->chunkEndBlock) * ZSTD_GPU_BLOCKSIZE;
                size_t loaded = __atomic_load_n(gpuMF->primeLoaded, __ATOMIC_ACQUIRE);
                if (loaded > gpuMF->primeCap) loaded = gpuMF->primeCap;
                blockSz = (loaded - off < ZSTD_GPU_BLOCKSIZE)
                        ? (loaded - off) : (size_t)ZSTD_GPU_BLOCKSIZE;
                blockSrc = (const char*)gpuMF->primeSrc + off;
            }
            int const inBatch = ZSTD_gpuBatch_addBlock(gpuMF, blockSrc, blockSz);
            if (inBatch < 0) return ERROR(GPU_allocationFailed);
        }
    }
    /* G52 : don't keep a full batch until the next block is staged. */
    if (gpuMF->batchCount >= gpuMF->B && gpuMF->inFlight < ZSTD_GPU_DEPTH)
        FORWARD_IF_ERROR(gpuChunk_submitBatch(gpuMF), "GPU chunk batch submit failed");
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
