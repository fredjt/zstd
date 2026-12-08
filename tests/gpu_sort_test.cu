/*
 * GPU stable-radix row-construction unit test (G27).
 *
 * Compiles the CUDA match-finder translation unit directly and exercises the
 * G29/G30 pipeline - gpuFillHist (fusing the digit-0 histogram) +
 * gpuRadixScanL1 / gpuRadixScanL2 / gpuRadixScatter (stable LSD over the
 * hash bits in G30's <= 9-bit passes; G31 : the plain gpuRadixScatter also
 * records the permutation in INPUT order - d_permA on pass 0, d_permB on the
 * last pass) - against a host reference, for several sizes,
 * frame-block layouts (single and multi-block, offset absolute positions)
 * and hashLog values (4/14/17/18/22 - 1, 2 and 3 passes under G30).
 * Verifies :
 *   1. the sorted row array equals the host reference - rows grouped by
 *      hash ascending, each row in absolute-position order (the stability
 *      property q1 = d_sorted[j-1] relies on),
 *   2. the G31 input-order permutation chain is the exact inverse
 *      permutation : sorted[permC[permB[permA[t]]]] == key[t] (the chain
 *      drops its tail for fewer passes),
 *   3. every fused histogram (fillHist's digit-0 and each scatter's
 *      next-digit) equals the standalone gpuRadixHist of the same digit,
 *      and the fused gpuFillHist reproduces d_posHash bit-exactly (G29),
 *   4. partially filled last CUDA blocks (totalPos % 256 != 0) behave -
 *     the deadlock class G27 hit when the full-mask __ballot_sync was
 *     placed inside if (active) instead of outside it.
 *
 * Build (from the repository root, requires nvcc ; sm_86 on the studio box,
 * sm_61 on DEVBOX0 - the two exercise different gpuRadixScatter paths) :
 *   nvcc -O2 -arch=sm_86 -Ilib -Ilib/common -Ilib/compress -DZSTD_CUDA \
 *        -o gpu_sort_test tests/gpu_sort_test.cu
 *   ./gpu_sort_test   # one line per case; exit 0 = all pass
 */
#include "zstd_cuda_matchfinder.cu"
#include <cstdio>
#include <cstdlib>
#include <cstring>

/* The .cu host section references the G20 host-profiling hooks defined in
 * zstd_cuda_matchfinder_wrapper.c, which drags in libzstd. The unit test
 * never profiles, so no-op stubs keep the test standalone. */
void ZSTD_gpuHostProfReport(void) {}
double ZSTD_gpuHostNow(void) { return 0.0; }
void ZSTD_gpuHostProfPhase(unsigned phase, double t0, double t1)
{ (void)phase; (void)t0; (void)t1; }

#define FAKE_BASE (1u << 20)   /* nonzero frame base : exercises recordSlot's
                                  prefix/base arithmetic (t != a) */

static unsigned test_hash(const unsigned char* p, unsigned hashLog)
{
    unsigned h;
    memcpy(&h, p, 4);
    return (h * 2654435761U) >> (32 - hashLog);
}

static int run_case(unsigned n, unsigned hashLog, unsigned B)
{
    unsigned const n2 = (n + 255) & ~255u;          /* buffer sizing */
    /* G30 : the same pass plan the driver computes (ceil(hashLog/9) passes,
     * <= 9 bits each, widest first). */
    unsigned passBits[8];
    unsigned maxBins = 0;
    unsigned const nPasses = ZSTD_gpuRadixPlan(hashLog, passBits, &maxBins);
    /* G36 : the radix kernels run fat blocks (ZSTD_GPU_RADIX_E segments of
     * 256 positions per CUDA block) - the grid and every per-block hist
     * array follow the fat partition. */
    unsigned const nRB = (n + ZSTD_GPU_RADIX_POS - 1) / ZSTD_GPU_RADIX_POS;
    unsigned const nRG = (nRB + 255) / 256;         /* groups of 256 blocks */
    unsigned char* win = (unsigned char*) calloc(n + 8, 1);   /* +8 : hash reads 4 */
    /* G29 : fill with a pattern - all-zero content hashes every position
     * to the same value (one degenerate row, blind to digit bugs); a
     * varying pattern gives multi-digit histograms to the checks below. */
    for (unsigned i = 0; i < n + 8; i++) win[i] = (unsigned char)(i * 31u + (i >> 5));
    unsigned* h_meta = (unsigned*) malloc(B * 2 * 4);
    unsigned long long* h_key = (unsigned long long*) malloc((size_t) n * 8);
    unsigned long long* h_sorted = (unsigned long long*) malloc((size_t) n2 * 8);
    unsigned* h_permA = (unsigned*) malloc((size_t) n2 * 4);
    unsigned* h_permB = (unsigned*) malloc((size_t) n2 * 4);
    unsigned* h_permC = (unsigned*) malloc((size_t) n2 * 4);
    unsigned* h_bhF = (unsigned*) malloc((size_t) nRB * maxBins * 4);   /* G29 : fused hist copy */
    unsigned* h_bhR = (unsigned*) malloc((size_t) nRB * maxBins * 4);   /* G29 : standalone reference */
    unsigned long long* h_ph = (unsigned long long*) malloc((size_t) n2 * 8);
    unsigned long long *d_posHash, *d_keyA, *d_keyB;
    unsigned *d_bh, *d_bh_ref, *d_bsl, *d_gt, *d_gp, *d_dt, *d_ds,
             *d_permA, *d_permB, *d_permC, *d_meta;
    unsigned char* d_win;
    cudaMalloc(&d_posHash, (size_t) n2 * 8);
    cudaMalloc(&d_keyA, (size_t) n2 * 8);
    cudaMalloc(&d_keyB, (size_t) n2 * 8);
    cudaMalloc(&d_bh, (size_t) nRB * maxBins * 4);
    cudaMalloc(&d_bsl, (size_t) nRB * maxBins * 4);
    cudaMalloc(&d_gt, (size_t) nRG * maxBins * 4);
    cudaMalloc(&d_gp, (size_t) nRG * maxBins * 4);
    cudaMalloc(&d_dt, (size_t) maxBins * 4);
    cudaMalloc(&d_ds, (size_t) maxBins * 4);
    cudaMalloc(&d_permA, (size_t) n2 * 4);
    cudaMalloc(&d_permB, (size_t) n2 * 4);
    cudaMalloc(&d_permC, (size_t) n2 * 4);
    cudaMalloc(&d_meta, B * 2 * 4);
    cudaMalloc(&d_bh_ref, (size_t) nRB * maxBins * 4);
    cudaMalloc(&d_win, (size_t) n + 8);

    /* Frame-block layout : B blocks, block i contributes n_i = size_i - 7
     * positions at absolute bases meta[i] = FAKE_BASE + cum. */
    {
        unsigned cum = 0, per = n / B, rem = n % B;
        for (unsigned i = 0; i < B; i++) {
            unsigned const ni = per + (i < rem ? 1u : 0u);
            h_meta[i * 2] = FAKE_BASE + cum;
            h_meta[i * 2 + 1] = ni + 7;
            cum += ni;
        }
    }
    cudaMemcpy(d_meta, h_meta, B * 2 * 4, cudaMemcpyHostToDevice);
    /* Input : (absPos,hash) in position order - exactly what gpuFillHist
     * writes (d_posHash[t] = (a << 32) | h). */
    for (unsigned i = 0; i < n; i++)
        h_key[i] = ((unsigned long long)(FAKE_BASE + i) << 32)
                 | (unsigned long long) test_hash(win + i, hashLog);
    cudaMemcpy(d_win, win, (size_t) n + 8, cudaMemcpyHostToDevice);

    /* G29 pipeline, mirroring ZSTD_gpuMatchFinder_nextBatch : the fused
     * gpuFillHist (writes d_posHash AND the digit-0 histogram), then per
     * pass ScanL1/ScanL2 + a scatter that fuses the NEXT digit's histogram
     * into d_bh, and the fused last pass gpuRadixScatterSlot. The
     * ping-pong is seeded exactly like the driver (d_posHash is never a
     * scatter target). */
    int fails = 0;

    /* 0a. the fused gpuFillHist must reproduce d_posHash bit-exactly
     * (winBase = FAKE_BASE maps absolute positions onto win[]; mls = 4
     * makes the library's gpuHash the same 32-bit multiply-shift as
     * test_hash) and its fused digit-0 histogram must equal the
     * standalone gpuRadixHist of digit 0. */
    unsigned const bins0 = 1u << passBits[0];
    gpuFillHist<<<nRB, 256>>>(d_win, FAKE_BASE, d_meta, B, hashLog, 4,
                              d_posHash, n, d_bh, bins0 - 1u, bins0);
    cudaMemcpy(h_ph, d_posHash, (size_t) n * 8, cudaMemcpyDeviceToHost);
    for (unsigned i = 0; i < n; i++)
        if (h_ph[i] != h_key[i]) {
            if (fails < 3) printf("FAIL fillHist n=%u B=%u hashLog=%u: posHash[%u]=%llu ref=%llu\n",
                                  n, B, hashLog, i, h_ph[i], h_key[i]);
            fails++;
        }
    gpuRadixHist<<<nRB, 256>>>(d_posHash, 0, bins0 - 1u, bins0, n, d_bh_ref);
    cudaMemcpy(h_bhF, d_bh, (size_t) nRB * maxBins * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_bhR, d_bh_ref, (size_t) nRB * maxBins * 4, cudaMemcpyDeviceToHost);
    /* G30 : hist rows are maxBins wide but only bins0 entries per row are
     * written - compare digit for digit within each row. */
    for (unsigned r = 0; r < nRB; r++)
        for (unsigned e = 0; e < bins0; e++) {
            unsigned const i = r * maxBins + e;
            if (h_bhF[i] != h_bhR[i]) {
                if (fails < 6) printf("FAIL fillHist-hist n=%u B=%u hashLog=%u: digit0 hist[%u]=%u ref=%u\n",
                                      n, B, hashLog, i, h_bhF[i], h_bhR[i]);
                fails++;
            }
        }

    unsigned long long* cur = d_posHash;
    unsigned long long* nxt = d_keyB;
    unsigned bitOffset = 0;
    for (unsigned pass = 0; pass < nPasses; pass++) {
        unsigned const bins = 1u << passBits[pass];
        unsigned const digitMask = bins - 1u;
        /* G29 : digit 0's histogram is fused into fillHist (checked above).
         * Passes >= 1 histogram the PREVIOUS scatter's OUTPUT here - the
         * layout this pass's scans describe. Fusing the next digit into the
         * scatter itself would count the INPUT layout : same digit totals,
         * wrong per-block split, and pass >= 1 scatters into holes (the
         * bug this test caught - see the note above the radix kernels). */
        if (pass > 0)
            gpuRadixHist<<<nRB, 256>>>(cur, bitOffset, digitMask, bins, n, d_bh);
        gpuRadixScanL1<<<nRG, bins>>>(d_bh, bins, nRB, d_bsl, d_gt);
        gpuRadixScanL2<<<1, bins>>>(d_gt, bins, nRG, d_dt, d_ds, d_gp);
        /* G31 : every pass is the plain scatter and records its own
         * input-order permutation (pass p -> perm{A,B,C}). */
        unsigned* const permOut = (pass == 0) ? d_permA
                                : (pass == 1) ? d_permB : d_permC;
        gpuRadixScatter<<<nRB, 256>>>(cur, bitOffset, digitMask, bins, n, d_ds, d_gp, d_bsl,
                                      nxt, permOut);
        bitOffset += passBits[pass];
        unsigned long long* const prev = cur;
        cur = nxt;
        nxt = (prev == d_posHash) ? d_keyA : prev;
    }
    unsigned long long* const sorted = cur;
    cudaDeviceSynchronize();

    cudaMemcpy(h_sorted, sorted, (size_t) n * 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_permA, d_permA, (size_t) n * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_permB, d_permB, (size_t) n * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_permC, d_permC, (size_t) n * 4, cudaMemcpyDeviceToHost);
    /* 1. host reference : rows by hash ascending, within a row absolute
     * position ascending (input order == position order, sort is stable). */
    {
        unsigned const nh = 1u << hashLog;
        unsigned* bucket = (unsigned*) calloc(nh, 4);
        unsigned* start = (unsigned*) calloc(nh, 4);
        unsigned* fill = (unsigned*) malloc(nh * 4);
        unsigned long long* ref = (unsigned long long*) malloc((size_t) n * 8);
        for (unsigned i = 0; i < n; i++) bucket[test_hash(win + i, hashLog)]++;
        unsigned acc = 0;
        for (unsigned h = 0; h < nh; h++) { start[h] = acc; acc += bucket[h]; }
        memcpy(fill, start, nh * 4);
        for (unsigned i = 0; i < n; i++) {
            unsigned const h = test_hash(win + i, hashLog);
            ref[fill[h]++] = h_key[i];
        }
        for (unsigned i = 0; i < n; i++)
            if (h_sorted[i] != ref[i]) {
                if (fails < 3) printf("FAIL n=%u B=%u hashLog=%u: sorted[%u]=%llu ref=%llu\n",
                                      n, B, hashLog, i, h_sorted[i], ref[i]);
                fails++;
            }
        free(bucket); free(start); free(fill); free(ref);
    }
    /* 2. G31 permutation chain : sorted[j[t]] == key[t] for every position,
     * where j[t] = permB[permA[t]] (single pass : j[t] = permA[t]). */
    for (unsigned i = 0; i < n; i++) {
        unsigned j = h_permA[i];
        if (nPasses > 1) j = h_permB[j];
        if (nPasses > 2) j = h_permC[j];
        if (h_sorted[j] != h_key[i]) {
            if (fails < 6) printf("FAIL n=%u B=%u: j[%u]=%u but sorted[j]=%llu key=%llu\n",
                                  n, B, i, j, h_sorted[j], h_key[i]);
            fails++;
        }
    }
    free(win); free(h_meta); free(h_key); free(h_sorted);
    free(h_permA); free(h_permB); free(h_permC);
    free(h_bhF); free(h_bhR); free(h_ph);
    cudaFree(d_posHash); cudaFree(d_keyA); cudaFree(d_keyB);
    cudaFree(d_bh); cudaFree(d_bh_ref); cudaFree(d_bsl); cudaFree(d_gt); cudaFree(d_gp);
    cudaFree(d_dt); cudaFree(d_ds); cudaFree(d_permA); cudaFree(d_permB);
    cudaFree(d_permC); cudaFree(d_meta);
    cudaFree(d_win);
    if (fails) { printf("FAIL n=%u B=%u hashLog=%u: %d failures\n", n, B, hashLog, fails); }
    else printf("PASS n=%u B=%u hashLog=%u\n", n, B, hashLog);
    return fails;
}

int main(void)
{
    srand(12345);
    int fails = 0;
    fails += run_case(1, 14, 1);
    fails += run_case(512, 4, 1);
    fails += run_case(4095, 14, 1);
    fails += run_case(131069, 14, 1);
    fails += run_case(131069, 17, 1);
    fails += run_case(131069, 18, 1);   /* G30 : two 9-bit passes {9,9} */
    fails += run_case(131069, 22, 1);
    fails += run_case(131069, 14, 3);      /* multi frame-block layout */
    fails += run_case(4095, 22, 2);
    fails += run_case(1000000, 14, 5);     /* >1024 CUDA blocks : multi-group scans */
    return fails ? 1 : 0;
}
