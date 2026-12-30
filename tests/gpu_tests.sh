#!/bin/sh
# ============================================================================
# G5 : GPU match-finding correctness suite (see RELEASE_GOALS.md)
#
# For every case : compress with --gpu, then
#   1. `zstd -t` the frame
#   2. decompress it
#   3. `cmp` against the original
#
# On a machine where the GPU probe succeeded, a runtime fallback to the CPU
# match finder is a FAILURE : the frame stays valid, but the GPU path was
# supposed to run, and silent degradation would hide regressions.
#
# The probe itself distinguishes three outcomes :
#   - no CUDA device at all       -> the CPU-fallback contract cases run,
#                                    then the GPU matrix is SKIPPED with a
#                                    notice (never a failure : non-GPU CI)
#   - device present, init fails  -> FAILURE with diagnostics
#   - device present, probe OK    -> full matrix, no case may fall back
# When several GPUs are visible and the default one cannot be used (e.g. its
# VRAM is exhausted by another process), each GPU is probed in turn and the
# first usable one is selected via CUDA_VISIBLE_DEVICES.
#
# Coverage (G5) : sizes 1/3/4 B (MINMATCH edges), 128 KB and +-1, 1 MB,
# 10 MB, 100 MB (multi-block); contents all-same-byte (nbSeq==0), random
# (incompressible), repeated sentence, periodic (long matches), dict-like;
# levels 1/3/9/19 (strategies outside the GPU gate stay on the CPU by design
# - only validity is checked there); stdin streaming vs file; window boundary
# (G4.3); the CPU-fallback warning contract (G8); baseline runs without --gpu
# (the spec's "--no-gpu" : the CLI has no such flag) plus an informational
# ratio comparison; and a frame-compatibility cross-check with an independent
# (upstream) zstd when one is found on PATH.
#
# Env knobs :
#   ZSTD_BIN                zstd binary to test (absolute or cwd-relative;
#                           default : first CUDA-capable candidate among
#                           build-gpu/build/cmake/programs/zstd,
#                           build-gpu/programs/zstd, programs/zstd)
#   ZSTD_SYS_BIN            independent zstd for the frame cross-check
#                           (default : auto-detected from PATH)
#   ZSTD_GPU_TESTS_QUICK=1  sizes <= 1 MB and levels 1,3 only (fast iteration)
#   ZSTD_GPU_TESTS_KEEP=1   keep the work directory (debugging)
#
# Invoked by tests/playTests.sh, which relies on this script to decide
# whether to run or skip. Exit status : 0 = all passed, or suite skipped
# with a notice; 1 = at least one failure.
# ============================================================================
set -u

DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT="$DIR/.."

# --- work directory ----------------------------------------------------------
WORKDIR=$(mktemp -d "${TMPDIR:-/tmp}/zstd_gpu_tests.XXXXXX")
cleanup() {
    if [ "${ZSTD_GPU_TESTS_KEEP:-0}" = "1" ]; then
        echo "  [gpu] work directory kept : $WORKDIR"
    else
        rm -rf "$WORKDIR"
    fi
}
trap cleanup EXIT INT TERM

# G51 : with several threads, the start of a frame (and all of a small one) is
# compressed on the CPU. These cases are about the GPU, so turn that off; the
# cases that test it set their own value.
ZSTD_GPU_CPU_START=0; export ZSTD_GPU_CPU_START

pass=0; fail=0; t_start=$(date +%s)
note()     { echo "  [gpu] $*"; }
failcase() { echo "  [gpu] FAIL: $*"; fail=$((fail + 1)); }
showerr()  { head -3 "$1" 2>/dev/null | sed 's/^/      | /'; }

# --- binary discovery ---------------------------------------------------------
if [ -n "${ZSTD_BIN:-}" ]; then
    case "$ZSTD_BIN" in
        /*) : ;;
        *)  ZSTD_BIN="$PWD/$ZSTD_BIN" ;;
    esac
    if [ ! -x "$ZSTD_BIN" ] || ! "$ZSTD_BIN" --help 2>/dev/null | grep -q -- "--gpu"; then
        echo "  [gpu] ZSTD_BIN=$ZSTD_BIN is not a CUDA-capable zstd - skipping GPU tests"
        exit 0
    fi
else
    ZSTD_BIN=""
    for c in "$ROOT/build-gpu/build/cmake/programs/zstd" \
             "$ROOT/build-gpu/programs/zstd" \
             "$ROOT/programs/zstd"; do
        if [ -x "$c" ] && "$c" --help 2>/dev/null | grep -q -- "--gpu"; then
            ZSTD_BIN="$c"; break
        fi
    done
    if [ -z "$ZSTD_BIN" ]; then
        echo "  [gpu] no CUDA-capable zstd binary found - skipping GPU tests"
        exit 0
    fi
fi

# --- content generators -------------------------------------------------------
gen() {
    name=$1; bytes=$2; type=$3
    f="$WORKDIR/$name"
    case $type in
        same)
            head -c "$bytes" /dev/zero > "$f" ;;
        random)
            head -c "$bytes" /dev/urandom > "$f" ;;
        repeated)
            yes "the quick brown fox jumps over the lazy dog." | head -c "$bytes" > "$f" ;;
        periodic)
            # 4 KB pseudo-random pattern, doubled until it covers $bytes
            head -c 4096 /dev/urandom > "$WORKDIR/.pat"
            cp "$WORKDIR/.pat" "$f"
            n=4096
            while [ "$n" -lt "$bytes" ]; do
                cat "$f" "$f" > "$f.d" && mv "$f.d" "$f"
                n=$((n * 2))
            done
            head -c "$bytes" "$f" > "$f.t" && mv "$f.t" "$f"
            rm -f "$WORKDIR/.pat" ;;
        dictlike)
            # CSV-like records from a small vocabulary (deterministic Lehmer
            # LCG; the integer products stay below 2^53, exact in awk doubles)
            awk -v max="$bytes" 'BEGIN {
                s = 12345; n = 0
                split("alpha bravo charlie delta echo foxtrot golf hotel", V, " ")
                while (n < max) {
                    s = (s * 48271) % 2147483647; a = V[1 + s % 8]
                    s = (s * 48271) % 2147483647; b = V[1 + s % 8]
                    s = (s * 48271) % 2147483647; c = s % 100000
                    line = a "," b "," c "\n"
                    printf "%s", line; n += length(line)
                }
            }' > "$f"
            if [ ! -s "$f" ]; then   # no usable awk : fall back to source text
                cat "$ROOT"/lib/compress/*.c 2>/dev/null | head -c "$bytes" > "$f"
            fi ;;
        *)
            failcase "gen : unknown content type $type"; return 1 ;;
    esac
}

# --- roundtrip helpers ---------------------------------------------------------
# rt <label> <level> <srcfile> [extra zstd flags...]
rt() {
    label=$1; lvl=$2; src=$3; shift 3
    z="$WORKDIR/$label.zst"; out="$WORKDIR/$label.out"; err="$WORKDIR/$label.err"
    t0=$(date +%s)
    if ! "$ZSTD_BIN" -q -"$lvl" --gpu ${1+"$@"} -f "$src" -o "$z" 2> "$err"; then
        failcase "$label compress (level $lvl)"; showerr "$err"; return
    fi
    if grep -q "falling back\|initialization failed" "$err"; then
        failcase "$label (level $lvl) : GPU fell back to the CPU match finder"; showerr "$err"; return
    fi
    if ! "$ZSTD_BIN" -q -t "$z" 2> "$err"; then
        failcase "$label zstd -t"; showerr "$err"; return
    fi
    if ! "$ZSTD_BIN" -q -d -f "$z" -o "$out" 2>> "$err"; then
        failcase "$label decompress"; showerr "$err"; return
    fi
    if ! cmp -s "$src" "$out"; then
        failcase "$label roundtrip mismatch"; return
    fi
    pass=$((pass + 1))
    note "$label (lvl $lvl) OK  [$(( $(date +%s) - t0 ))s]"
}

# rt_stdin <label> <level> <srcfile> : compress from stdin, decompress via pipe
rt_stdin() {
    label=$1; lvl=$2; src=$3
    z="$WORKDIR/$label.zst"; err="$WORKDIR/$label.err"
    t0=$(date +%s)
    if ! "$ZSTD_BIN" -q -"$lvl" --gpu -f < "$src" -o "$z" 2> "$err"; then
        failcase "$label stdin compress"; showerr "$err"; return
    fi
    if grep -q "falling back\|initialization failed" "$err"; then
        failcase "$label stdin : GPU fell back to the CPU match finder"; showerr "$err"; return
    fi
    if ! "$ZSTD_BIN" -q -t "$z" 2> "$err"; then
        failcase "$label stdin zstd -t"; showerr "$err"; return
    fi
    if ! cat "$z" | "$ZSTD_BIN" -q -d -c 2>> "$err" | cmp -s - "$src"; then
        failcase "$label stdin roundtrip mismatch"; return
    fi
    pass=$((pass + 1))
    note "$label stdin (lvl $lvl) OK  [$(( $(date +%s) - t0 ))s]"
}

# --- GPU probe / device selection ----------------------------------------------
# probe <dev|DEFAULT> : 0 = GPU works end-to-end, 1 = no CUDA device,
# 2 = device present but the match finder could not be used
probe() {
    _d=$1
    if [ "$_d" = "DEFAULT" ]; then
        unset CUDA_VISIBLE_DEVICES
    else
        CUDA_VISIBLE_DEVICES="$_d"; export CUDA_VISIBLE_DEVICES
    fi
    # -T1 : with several threads, so small an input never asks for the GPU
    PROBE_OUT=$("$ZSTD_BIN" -v3 -3 -T1 --gpu -f "$WORKDIR/probe" -o "$WORKDIR/probe.zst" 2>&1)
    _rc=$?
    case "$PROBE_OUT" in
        *"no CUDA device"*|*"CUDA not available"*)
            return 1 ;;
        *"Using GPU-accelerated match finder"*)
            case "$PROBE_OUT" in
                *"falling back"*|*"initialization failed"*) return 2 ;;
            esac
            [ "$_rc" -eq 0 ] || return 2
            return 0 ;;
        *)
            return 2 ;;
    esac
}

gen probe 65536 repeated

NDEV=0
if command -v nvidia-smi >/dev/null 2>&1; then
    NDEV=$(nvidia-smi -L 2>/dev/null | grep -c "^GPU ")
    [ -n "$NDEV" ] || NDEV=0
fi

SEL=DEFAULT; RC=2
probe DEFAULT; RC=$?
if [ "$RC" -eq 2 ] && [ "$NDEV" -gt 0 ]; then
    # Default device unusable (e.g. VRAM exhausted by another process) :
    # try each visible GPU before giving up.
    i=0
    while [ "$i" -lt "$NDEV" ]; do
        probe "$i"; RC=$?
        if [ "$RC" -eq 0 ]; then SEL=$i; break; fi
        i=$((i + 1))
    done
fi

GPU=0
case $RC in
    0)
        if [ "$SEL" != "DEFAULT" ]; then
            export CUDA_VISIBLE_DEVICES="$SEL"
        else
            unset CUDA_VISIBLE_DEVICES
        fi
        note "GPU probe OK (CUDA_VISIBLE_DEVICES=$SEL) - running the full correctness suite"
        GPU=1 ;;
    1)
        note "no usable CUDA device - running the CPU-fallback contract cases only"
        note "GPU matrix SKIPPED with this notice (never a failure : non-GPU CI)" ;;
    2)
        failcase "a CUDA device is present but the GPU match finder cannot be used"
        printf '%s\n' "$PROBE_OUT" | head -4 | sed 's/^/      | /'
        note "hint : check VRAM headroom (nvidia-smi), driver/UVM consistency,"
        note "       or whether the binary carries a kernel image for this GPU." ;;
esac

# --- the matrix -----------------------------------------------------------------
if [ "${ZSTD_GPU_TESTS_QUICK:-0}" = "1" ]; then
    SIZES="1 3 4 131071 131072 131073 1048576"
    LEVELS="1 3"
    BIG=0
else
    SIZES="1 3 4 131071 131072 131073 1048576 10485760 104857600"
    LEVELS="1 3 9 19"
    BIG=1
fi

if [ "$GPU" = "1" ]; then
    # sizes : MINMATCH edges and the 128 KB block boundary
    for s in $SIZES; do
        gen sz_$s "$s" repeated
        rt "sz_$s" 3 "$WORKDIR/sz_$s"
        # with several threads, inputs below 128 KB stay on the CPU
        [ "$s" -ge 131072 ] || rt "sz_${s}_T1" 3 "$WORKDIR/sz_$s" -T1
    done

    # content types at 1 MB
    for t in same random repeated periodic dictlike; do
        gen ct_$t 1048576 "$t"
        rt "ct_$t" 3 "$WORKDIR/ct_$t"
    done

    # cLevels : 1, 3, 9, 19 on a single block and on 1 MB
    for l in $LEVELS; do
        rt "lvl_${l}_blk" "$l" "$WORKDIR/sz_131072"
        rt "lvl_${l}_1mb" "$l" "$WORKDIR/ct_periodic"
    done

    # large multi-block inputs (nbSeq==0, incompressible, long matches)
    if [ "$BIG" = "1" ]; then
        gen big_same 10485760 same
        rt "big_same" 3 "$WORKDIR/big_same"
        gen big_random 10485760 random
        rt "big_random" 3 "$WORKDIR/big_random"
        gen big_periodic 10485760 periodic
        rt "big_periodic" 1 "$WORKDIR/big_periodic"
        gen big_dict 10485760 dictlike
        rt "big_dict" 3 "$WORKDIR/big_dict"
    fi

    # multithreaded host encoder (G50) : more than one 8 MB feed chunk, plus a
    # partial last block; the frame must not depend on the number of threads
    gen mt_a 9437184 dictlike
    gen mt_b 1000003 random
    cat "$WORKDIR/mt_a" "$WORKDIR/mt_b" "$WORKDIR/mt_a" > "$WORKDIR/mt_in"
    for l in 1 3; do
        rt "mt_T1_$l" $l "$WORKDIR/mt_in" -T1
        rt "mt_T2_$l" $l "$WORKDIR/mt_in" -T2
        rt "mt_T4_$l" $l "$WORKDIR/mt_in" -T4
        if cmp -s "$WORKDIR/mt_T2_$l.zst" "$WORKDIR/mt_T4_$l.zst"; then
            pass=$((pass + 1)); note "G50 lvl $l : same frame with 2 and 4 encoder threads"
        else
            failcase "G50 lvl $l : the frame depends on the number of encoder threads"
        fi
    done

    # CPU start (G51) : 1 MB, then 9 MB (inside the second feed chunk), on the CPU
    for c in 1 9; do
        ZSTD_GPU_CPU_START=$c
        for l in 1 3 5; do
            rt "start${c}_T2_$l" $l "$WORKDIR/mt_in" -T2
            rt "start${c}_T4_$l" $l "$WORKDIR/mt_in" -T4
            if cmp -s "$WORKDIR/start${c}_T2_$l.zst" "$WORKDIR/start${c}_T4_$l.zst"; then
                pass=$((pass + 1)); note "G51 start $c MB lvl $l : same frame with 2 and 4 threads"
            else
                failcase "G51 start $c MB lvl $l : the frame depends on the number of threads"
            fi
        done
    done
    rt_stdin "start_stdin" 3 "$WORKDIR/mt_in"
    # the output must not depend on how far ahead the input has been read (G57) :
    # 9 MB is in the middle of a chunk
    ZSTD_GPU_CPU_START=9
    : > "$WORKDIR/ahead_in"
    while [ "$(wc -c < "$WORKDIR/ahead_in")" -lt 30000000 ]; do
        cat "$ROOT"/lib/common/*.[ch] "$ROOT"/lib/compress/*.[ch] "$ROOT"/lib/decompress/*.[ch] >> "$WORKDIR/ahead_in"
    done
    "$ZSTD_BIN" -q -3 -T4 --gpu -f "$WORKDIR/ahead_in" -o "$WORKDIR/ahead1.zst" 2>/dev/null
    ZSTD_GPU_FEED_PREFETCH=0 "$ZSTD_BIN" -q -3 -T4 --gpu -f "$WORKDIR/ahead_in" -o "$WORKDIR/ahead0.zst" 2>/dev/null
    if cmp -s "$WORKDIR/ahead0.zst" "$WORKDIR/ahead1.zst"; then
        pass=$((pass + 1)); note "G57 same frame with and without read-ahead"
    else
        failcase "G57 the frame depends on the read-ahead"
    fi
    # a file too small for the GPU must not touch it : no device, no warning
    ZSTD_GPU_CPU_START=64
    if env -u ZSTD_GPU_SERVER CUDA_VISIBLE_DEVICES= "$ZSTD_BIN" -q -3 --gpu -T4 -f "$WORKDIR/mt_in" -o "$WORKDIR/small.zst" 2>"$WORKDIR/small.err" \
       && [ ! -s "$WORKDIR/small.err" ] && "$ZSTD_BIN" -q -d -c "$WORKDIR/small.zst" | cmp -s - "$WORKDIR/mt_in"; then
        pass=$((pass + 1)); note "G51 small file : CPU only, GPU untouched"
    else
        failcase "G51 small file : warning or bad frame"; showerr "$WORKDIR/small.err"
    fi
    ZSTD_GPU_CPU_START=0

    # stdin streaming vs file
    rt_stdin "stdin_blk" 3 "$WORKDIR/sz_131072"
    rt_stdin "stdin_rep" 1 "$WORKDIR/ct_repeated"
    rt_stdin "stdin_rnd" 3 "$WORKDIR/ct_random"

    # window enforcement (G4.3) : matches at exactly 128 KB distance
    gen win 131072 random
    cat "$WORKDIR/win" "$WORKDIR/win" > "$WORKDIR/win_dup"
    rt "win_default" 3 "$WORKDIR/win_dup"

    # repcode history across a block without matches (G48) : 128 KB with
    # matches, 128 KB of 7-bit noise (no match, but still a compressed block),
    # then a run at offset 1. If the no-match block does not carry the repeat
    # offsets over, the encoder takes offset 1 for a repcode the decoder no
    # longer has, and the frame decodes to garbage.
    gen rep_a 131072 dictlike
    gen rep_n 131072 random
    LC_ALL=C tr '\200-\377' '\000-\177' < "$WORKDIR/rep_n" > "$WORKDIR/rep_b"
    gen rep_c 131072 same
    cat "$WORKDIR/rep_a" "$WORKDIR/rep_b" "$WORKDIR/rep_c" "$WORKDIR/rep_a" > "$WORKDIR/rep_gap"
    rt "rep_gap" 1 "$WORKDIR/rep_gap"
    rt "rep_gap3" 3 "$WORKDIR/rep_gap"
fi

# --- G44 : honest --gpu semantics ----------------------------------------------
#     LZDM warns once with a GPU-eligible strategy and stays silent at CPU
#     strategies (where LZDM runs on the CPU); the silent-CPU combos carry a
#     verbose (-v) note; and small-buffer streaming is pinned : with a device
#     the per-block GPU must stay real (frame != CPU frame, round-trips),
#     without one --gpu stays inert through the streaming API (frame == CPU).
#     Engine : tests/gpu_sb_probe.c linked against the libzstd ZSTD_BIN was
#     built with; the pin skips with a note when that link is not possible.
#     A make build has no libzstd_gpu_shared.so : its CUDA objects sit in
#     libzstd.a itself, so that link needs cudart and libstdc++ directly.
#     (`make zstd` alone builds no libzstd.a : run `make -C lib libzstd.a`
#     with the same ZSTD_CUDA flags to enable the pin.)
if [ ! -f "$WORKDIR/g44_in.bin" ]; then
    gen g44_full 1048576 repeated
    head -c 65536 "$WORKDIR/g44_full" > "$WORKDIR/g44_dict.bin"
    tail -c +65537 "$WORKDIR/g44_full" > "$WORKDIR/g44_in.bin"
fi
# build_probe <name> : tests/<name>.c -> $WORKDIR/<name>
build_probe() {
    bindir=$(CDPATH= cd -- "$(dirname -- "$ZSTD_BIN")" && pwd)
    for libdir in "$bindir/../lib" "$ROOT/build-gpu/build/cmake/lib" "$ROOT/lib"; do
        [ -f "$libdir/libzstd.a" ] || continue
        libdir=$(CDPATH= cd -- "$libdir" && pwd)
        cudart=$(ldd "$ZSTD_BIN" 2>/dev/null | awk '/libcudart/ && $3 ~ /^\// {print $3; exit}')
        if [ -f "$libdir/libzstd_gpu_shared.so" ] && [ -n "$cudart" ]; then
            "${CC:-cc}" -O1 -I"$ROOT/lib" -I"$ROOT/lib/common" "$ROOT/tests/$1.c" \
                -Wl,-rpath,"$libdir" -Wl,-rpath,"$(dirname -- "$cudart")" -Wl,--start-group \
                "$libdir/libzstd.a" "$libdir/libzstd_gpu_shared.so" "$cudart" -Wl,--end-group \
                -lm -lpthread -o "$WORKDIR/$1" 2>"$WORKDIR/sb_build.log" && break
        fi
        "${CC:-cc}" -O1 -I"$ROOT/lib" -I"$ROOT/lib/common" "$ROOT/tests/$1.c" \
            -Wl,-rpath,"$libdir" -Wl,--start-group "$libdir/libzstd.a" -Wl,--end-group \
            ${cudart:+"$cudart" "-Wl,-rpath,$(dirname -- "$cudart")" -lstdc++ -ldl} \
            -lm -lpthread -o "$WORKDIR/$1" 2>>"$WORKDIR/sb_build.log" && break
    done
}
SB="$WORKDIR/gpu_sb_probe"
build_probe gpu_sb_probe
CTXP="$WORKDIR/gpu_ctx_probe"
build_probe gpu_ctx_probe

# one context over frames with different levels, windows and dictionaries (G51)
if [ -x "$CTXP" ]; then
    for c in 0 4; do
        if ZSTD_GPU_CPU_START=$c "$CTXP" >"$WORKDIR/ctx.out" 2>"$WORKDIR/ctx.err"; then
            pass=$((pass + 1)); note "G51 reused context (CPU start $c MB) OK"
            # its cases with several threads need : make -C lib libzstd.a-mt
            grep -q "without threads" "$WORKDIR/ctx.out" && note "  (on one thread only : libzstd.a is built without ZSTD_MULTITHREAD)"
        else
            failcase "G51 reused context (CPU start $c MB)"; showerr "$WORKDIR/ctx.err"
        fi
    done
else
    note "G51 reused context SKIPPED (gpu_ctx_probe link failed - see sb_build.log)"
fi

if [ -x "$SB" ]; then
    "$SB" "$WORKDIR/g44_in.bin" "$WORKDIR/sb_g.zst" 1 3 4096 - 0 2>"$WORKDIR/sb_g.err"
    "$SB" "$WORKDIR/g44_in.bin" "$WORKDIR/sb_c.zst" 0 3 4096 - 0 2>/dev/null
    if [ "$GPU" -eq 1 ]; then
        if cmp -s "$WORKDIR/sb_g.zst" "$WORKDIR/sb_c.zst"; then
            failcase "G44 small-buffer streaming : per-block GPU did not engage (frames identical)"
        else
            pass=$((pass + 1)); note "G44 small-buffer streaming runs the GPU per block (4 KB out buffer, frame != CPU)"
        fi
        if grep -q "falling back\|initialization failed\|no CUDA device" "$WORKDIR/sb_g.err"; then
            failcase "G44 small-buffer streaming : unexpected fallback warning"; showerr "$WORKDIR/sb_g.err"
        elif "$ZSTD_BIN" -q -t "$WORKDIR/sb_g.zst" &&
             "$ZSTD_BIN" -q -d -f "$WORKDIR/sb_g.zst" -o "$WORKDIR/sb_g.out" &&
             cmp -s "$WORKDIR/g44_in.bin" "$WORKDIR/sb_g.out"; then
            pass=$((pass + 1)); note "G44 small-buffer GPU frame round-trips"
        else
            failcase "G44 small-buffer GPU frame round-trip"
        fi
        "$SB" "$WORKDIR/g44_in.bin" "$WORKDIR/sbd_g.zst" 1 3 4096 "$WORKDIR/g44_dict.bin" 0 2>"$WORKDIR/sbd_g.err"
        "$SB" "$WORKDIR/g44_in.bin" "$WORKDIR/sbd_c.zst" 0 3 4096 "$WORKDIR/g44_dict.bin" 0 2>/dev/null
        if cmp -s "$WORKDIR/sbd_g.zst" "$WORKDIR/sbd_c.zst"; then
            failcase "G44 small-buffer streaming + dict : per-block GPU did not engage"
        elif "$ZSTD_BIN" -q -d -D "$WORKDIR/g44_dict.bin" -f "$WORKDIR/sbd_g.zst" -o "$WORKDIR/sbd_g.out" &&
             cmp -s "$WORKDIR/g44_in.bin" "$WORKDIR/sbd_g.out"; then
            pass=$((pass + 1)); note "G44 small-buffer streaming + dict : GPU per block, round-trips with -D"
        else
            failcase "G44 small-buffer + dict round-trip"
        fi
    else
        # no usable device : --gpu must stay inert through the streaming API too
        if cmp -s "$WORKDIR/sb_g.zst" "$WORKDIR/sb_c.zst"; then
            pass=$((pass + 1)); note "G44 small-buffer streaming inert without a device (frame == CPU)"
        else
            failcase "G44 small-buffer streaming without a device : frame differs from CPU"
        fi
        if "$ZSTD_BIN" -q -t "$WORKDIR/sb_g.zst" &&
           "$ZSTD_BIN" -q -d -f "$WORKDIR/sb_g.zst" -o "$WORKDIR/sb_g.out" &&
           cmp -s "$WORKDIR/g44_in.bin" "$WORKDIR/sb_g.out"; then
            pass=$((pass + 1)); note "G44 small-buffer frame round-trips without a device"
        else
            failcase "G44 small-buffer frame round-trip (no device)"
        fi
    fi
else
    note "G44 small-buffer streaming pin SKIPPED (gpu_sb_probe link failed - see sb_build.log)"
fi

if [ "$GPU" -eq 1 ]; then
    # --long : one warning on a single thread with a GPU-eligible strategy, none at
    # CPU strategies, none with more threads (G57)
    "$ZSTD_BIN" -q --long -3 -T1 --gpu -f "$WORKDIR/g44_in.bin" -o "$WORKDIR/lz3.zst" 2>"$WORKDIR/lz3.err"
    if [ "$(grep -c 'no effect with --gpu' "$WORKDIR/lz3.err")" -eq 1 ]; then
        pass=$((pass + 1)); note "G44 --long -3 -T1 --gpu : exactly one LDM warning"
    else
        failcase "G44 --long LDM warning (want exactly 1)"; showerr "$WORKDIR/lz3.err"
    fi
    # 5 MB of noise, 4 times, 5 MB apart : nothing for the GPU's 1 MB window
    gen far_u 5000000 random
    gen far_t 300000 dictlike
    cat "$WORKDIR/far_u" "$WORKDIR/far_t" "$WORKDIR/far_u" "$WORKDIR/far_u" "$WORKDIR/far_t" "$WORKDIR/far_u" > "$WORKDIR/far_in"
    for c in 0 3 64; do
        ZSTD_GPU_CPU_START=$c
        for l in 1 3 5; do
            rt "long${c}_T2_$l" $l "$WORKDIR/far_in" -T2 --long
            rt "long${c}_T4_$l" $l "$WORKDIR/far_in" -T4 --long
            if cmp -s "$WORKDIR/long${c}_T2_$l.zst" "$WORKDIR/long${c}_T4_$l.zst" \
               && [ "$(wc -c < "$WORKDIR/long${c}_T4_$l.zst")" -lt 6000000 ]; then
                pass=$((pass + 1)); note "G57 --long start $c MB lvl $l : same frame with 2 and 4 threads, far matches found"
            else
                failcase "G57 --long start $c MB lvl $l : thread-dependent, or $(wc -c < "$WORKDIR/long${c}_T4_$l.zst") bytes"
            fi
        done
    done
    ZSTD_GPU_CPU_START=0
    "$ZSTD_BIN" -q --long -19 --gpu -f "$WORKDIR/g44_in.bin" -o "$WORKDIR/lz19.zst" 2>"$WORKDIR/lz19.err"
    if grep -q 'no effect with --gpu' "$WORKDIR/lz19.err"; then
        failcase "G44 spurious LZDM warning at level 19 (LZDM runs on the CPU there)"; showerr "$WORKDIR/lz19.err"
    else
        pass=$((pass + 1)); note "G44 --long -19 --gpu : no LZDM warning (CPU strategy, LZDM active)"
    fi
    rt "lz19rt" 19 "$WORKDIR/g44_in.bin" --long
    # verbose notes for the silent-CPU combos
    "$ZSTD_BIN" -v -19 --gpu -f "$WORKDIR/g44_in.bin" -o "$WORKDIR/n19.zst" >"$WORKDIR/n19.log" 2>&1
    if grep -q -- "--gpu has no effect at level 19" "$WORKDIR/n19.log"; then
        pass=$((pass + 1)); note "G44 -v note names the CPU strategy at level 19"
    else
        failcase "G44 strategy note missing at level 19"
    fi
    "$ZSTD_BIN" -v -3 --gpu --target-compressed-block-size=131072 -f "$WORKDIR/g44_in.bin" -o "$WORKDIR/ntcb.zst" >"$WORKDIR/ntcb.log" 2>&1
    if grep -q -- "--gpu has no effect with --target-compressed-block-size" "$WORKDIR/ntcb.log"; then
        pass=$((pass + 1)); note "G44 -v note for --target-compressed-block-size"
    else
        failcase "G44 targetCBlockSize note missing"
    fi

    # ---- G45 : dictionary-aware matching (CLI level) --------------------------
    # Content : 1 MB of dict-like records; the input is assembled from 32 KB
    # blocks OF THAT DICT, so the dict is provably useful (premise guard : the
    # CPU dict frame must beat the CPU no-dict frame). The G45.0 finding was
    # that --gpu ignored dict content entirely (dict frames bit-identical to
    # no-dict frames) ; G45.1 injects the dict's injectable tail into the
    # device window + table at frame start, so the GPU dict frame must now
    # differ from AND beat the no-dict frame, round-trip with -D, and be
    # deterministic. The sync path (ZSTD_GPU_SYNC=1 -> the buildSeqStore
    # hook) gets the same checks. The remote cell is opt-in : it runs only
    # when a daemon socket is listening, and then the daemon frame must be
    # bit-identical to the local one (the G44 parity contract, dicts
    # included). A listening socket that does not serve is a failure, not a
    # skip : the daemon and the library ship together.
    gen g45_dictsrc 1048576 dictlike
    : > "$WORKDIR/g45_in.bin"
    i=0
    while [ "$i" -lt 32 ]; do
        blk=$(( (i * 97) % 224 ))
        dd if="$WORKDIR/g45_dictsrc" bs=4096 skip="$blk" count=8 >> "$WORKDIR/g45_in.bin" 2>/dev/null
        i=$((i + 1))
    done
    head -c 1048576 "$WORKDIR/g45_dictsrc" > "$WORKDIR/g45_dict.bin"
    "$ZSTD_BIN" -q -3 -f -c "$WORKDIR/g45_in.bin" > "$WORKDIR/g45_cpu_n.zst" 2>/dev/null
    "$ZSTD_BIN" -q -3 -f -D "$WORKDIR/g45_dict.bin" -c "$WORKDIR/g45_in.bin" > "$WORKDIR/g45_cpu_d.zst" 2>/dev/null
    s_cpu_n=$(wc -c < "$WORKDIR/g45_cpu_n.zst"); s_cpu_d=$(wc -c < "$WORKDIR/g45_cpu_d.zst")
    if [ "$s_cpu_d" -ge "$s_cpu_n" ]; then
        failcase "G45 premise : dict does not help the CPU frames ($s_cpu_d >= $s_cpu_n) - content generation broken"
    else
        "$ZSTD_BIN" --gpu -q -3 -f -c "$WORKDIR/g45_in.bin" > "$WORKDIR/g45_gpu_n.zst" 2>/dev/null
        "$ZSTD_BIN" --gpu -q -3 -f -D "$WORKDIR/g45_dict.bin" -c "$WORKDIR/g45_in.bin" > "$WORKDIR/g45_gpu_d.zst" 2>/dev/null
        "$ZSTD_BIN" --gpu -q -3 -f -D "$WORKDIR/g45_dict.bin" -c "$WORKDIR/g45_in.bin" > "$WORKDIR/g45_gpu_d2.zst" 2>/dev/null
        s_gpu_n=$(wc -c < "$WORKDIR/g45_gpu_n.zst"); s_gpu_d=$(wc -c < "$WORKDIR/g45_gpu_d.zst")
        if cmp -s "$WORKDIR/g45_gpu_d.zst" "$WORKDIR/g45_gpu_n.zst"; then
            failcase "G45 local dict : --gpu -D frame identical to no-dict (dict not injected)"
        elif [ "$s_gpu_d" -ge "$s_gpu_n" ]; then
            failcase "G45 local dict : dict frame not smaller ($s_gpu_d >= $s_gpu_n)"
        elif ! cmp -s "$WORKDIR/g45_gpu_d.zst" "$WORKDIR/g45_gpu_d2.zst"; then
            failcase "G45 local dict : frame not deterministic"
        elif ! "$ZSTD_BIN" -q -d -D "$WORKDIR/g45_dict.bin" -f -c "$WORKDIR/g45_gpu_d.zst" 2>/dev/null | cmp -s - "$WORKDIR/g45_in.bin"; then
            failcase "G45 local dict : round-trip with -D"
        else
            pass=$((pass + 1)); note "G45 local dict : GPU dict frame $s_gpu_d < no-dict $s_gpu_n (CPU : $s_cpu_d < $s_cpu_n), round-trips, deterministic"
        fi
        # sync path : the buildSeqStore hook (per-block), same assertions
        ZSTD_GPU_SYNC=1 "$ZSTD_BIN" --gpu -q -3 -f -D "$WORKDIR/g45_dict.bin" -c "$WORKDIR/g45_in.bin" > "$WORKDIR/g45_gpu_ds.zst" 2>/dev/null
        if cmp -s "$WORKDIR/g45_gpu_ds.zst" "$WORKDIR/g45_gpu_n.zst"; then
            failcase "G45 sync dict : frame identical to no-dict (hook not firing)"
        elif ! "$ZSTD_BIN" -q -d -D "$WORKDIR/g45_dict.bin" -f -c "$WORKDIR/g45_gpu_ds.zst" 2>/dev/null | cmp -s - "$WORKDIR/g45_in.bin"; then
            failcase "G45 sync dict : round-trip with -D"
        else
            pass=$((pass + 1)); note "G45 sync dict : ZSTD_GPU_SYNC=1 frame differs from no-dict and round-trips"
        fi
        # remote cell (opt-in : only when a daemon socket is listening)
        G45_SOCK="${ZSTD_GPU_SERVER_SOCK:-/tmp/zstd_gpu_server.sock}"
        if [ -S "$G45_SOCK" ]; then
            if ZSTD_GPU_SERVER=1 ZSTD_GPU_SERVER_SOCK="$G45_SOCK" \
               "$ZSTD_BIN" --gpu -q -3 -f -D "$WORKDIR/g45_dict.bin" -c "$WORKDIR/g45_in.bin" > "$WORKDIR/g45_gpu_dr.zst" 2>/dev/null \
               && cmp -s "$WORKDIR/g45_gpu_dr.zst" "$WORKDIR/g45_gpu_d.zst" \
               && "$ZSTD_BIN" -q -d -D "$WORKDIR/g45_dict.bin" -f -c "$WORKDIR/g45_gpu_dr.zst" 2>/dev/null | cmp -s - "$WORKDIR/g45_in.bin"; then
                pass=$((pass + 1)); note "G45 remote dict : daemon frame bit-identical to local, round-trips"
            else
                failcase "G45 remote dict : daemon frame != local frame, or round-trip failed"
            fi
        else
            note "G45 remote dict cell SKIPPED (no daemon listening on $G45_SOCK)"
        fi
    fi
fi

# --- CPU-fallback contract (G8) : --gpu without a CUDA device must warn and
#     still produce a valid frame (runs in every mode) --------------------------
# G43 phase 2b : the case tests the no-GPU-service contract, so a live GPU
# daemon must not answer it - the remote env is stripped for this run.
gen fb_src 1048576 repeated
if env -u ZSTD_GPU_SERVER CUDA_VISIBLE_DEVICES= "$ZSTD_BIN" -v3 -3 --gpu -f "$WORKDIR/fb_src" -o "$WORKDIR/fb.zst" > "$WORKDIR/fb.log" 2>&1 \
   && grep -q "CUDA not available\|no CUDA device" "$WORKDIR/fb.log" \
   && "$ZSTD_BIN" -q -t "$WORKDIR/fb.zst" \
   && "$ZSTD_BIN" -q -d -f "$WORKDIR/fb.zst" -o "$WORKDIR/fb.out" \
   && cmp -s "$WORKDIR/fb_src" "$WORKDIR/fb.out"; then
    pass=$((pass + 1))
    note "CPU-fallback contract (warned + valid frame) OK"
else
    failcase "CPU-fallback contract (warning and/or valid frame)"
    showerr "$WORKDIR/fb.log"
fi

# --- the match finder cannot be created (G51) : the CLI feeds large inputs from a
#     ring of buffers that are refilled while the library compresses. The CPU
#     fallback must not look for matches in a buffer it was given earlier.
#     An unreachable daemon does it without a GPU. The input is 1 MB of noise
#     over and over, with other bytes changed in each of 5 turns : what a buffer
#     is refilled with (24 MB further) then matches where its previous content
#     did not, and the frame decodes to something else.
gen nomf_r 1048576 random
LC_ALL=C tr '\200-\377' '\000-\177' < "$WORKDIR/nomf_r" > "$WORKDIR/nomf_u"
i=0; : > "$WORKDIR/nomf_in"
while [ $i -lt 12 ]; do
    for set in a-h i-p A-H I-P 0-7; do
        LC_ALL=C tr "$set" '[X*8]' < "$WORKDIR/nomf_u" >> "$WORKDIR/nomf_in"
    done
    i=$((i + 1))
done
for l in 1 3 5; do
    for o in "-T1 0" "-T4 0" "-T4 9"; do
        set -- $o
        if ZSTD_GPU_CPU_START=$2 ZSTD_GPU_SERVER=1 ZSTD_GPU_SERVER_SOCK="$WORKDIR/none.sock" \
               "$ZSTD_BIN" -q -$l $1 --gpu -f "$WORKDIR/nomf_in" -o "$WORKDIR/nomf.zst" 2>"$WORKDIR/nomf.err" \
           && [ "$(grep -c 'initialization failed' "$WORKDIR/nomf.err")" -eq 1 ] \
           && "$ZSTD_BIN" -q -d -c "$WORKDIR/nomf.zst" 2>/dev/null | cmp -s - "$WORKDIR/nomf_in"; then
            pass=$((pass + 1)); note "G51 no match finder : -$l $1, CPU start $2 MB OK"
        else
            failcase "G51 no match finder : -$l $1, CPU start $2 MB"; showerr "$WORKDIR/nomf.err"
        fi
    done
done

# --- G62 : the GPU server's shared pipeline (opt-in, like the G45 remote cell). It has
# no CPU start, so its frames are those of a local run without one.
G62_SOCK="${ZSTD_GPU_SERVER_SOCK:-/tmp/zstd_gpu_server.sock}"
if [ -S "$G62_SOCK" ]; then
    for l in 1 3 5; do
        for o in "-T1" "-T4" "-T4 --long"; do
            if ZSTD_GPU_SERVER=1 ZSTD_GPU_SERVER_SOCK="$G62_SOCK" \
                   "$ZSTD_BIN" -q -$l $o --gpu -f "$WORKDIR/nomf_in" -o "$WORKDIR/srv.zst" 2>"$WORKDIR/srv.err" \
               && [ ! -s "$WORKDIR/srv.err" ] \
               && env -u ZSTD_GPU_SERVER ZSTD_GPU_CPU_START=0 "$ZSTD_BIN" -q -$l $o --gpu -f "$WORKDIR/nomf_in" -o "$WORKDIR/loc.zst" 2>/dev/null \
               && cmp -s "$WORKDIR/srv.zst" "$WORKDIR/loc.zst" \
               && "$ZSTD_BIN" -q -d -c "$WORKDIR/srv.zst" 2>/dev/null | cmp -s - "$WORKDIR/nomf_in"; then
                pass=$((pass + 1)); note "G62 server : -$l $o identical to local OK"
            else
                failcase "G62 server : -$l $o"; showerr "$WORKDIR/srv.err"
            fi
        done
    done
else
    note "G62 server cells SKIPPED (no daemon listening on $G62_SOCK)"
fi

# --- G64 : ZSTD_GPU_SERVER=auto starts a server, shares it, and lets it go. Needs the
# server's program : $ZSTD_GPU_SERVER_BIN, or the one built in the source tree.
G64_BIN="${ZSTD_GPU_SERVER_BIN:-$(dirname "$ZSTD_BIN")/../gpu_server/zstd_gpu_server}"
if [ -x "$G64_BIN" ]; then
    G64_SOCK="$WORKDIR/auto.sock"
    g64() {   # name, output, input, options ...
        g64_name=$1; g64_out=$2; g64_in=$3; shift 3
        if env "$@" ZSTD_GPU_SERVER=auto ZSTD_GPU_SERVER_SOCK="$G64_SOCK" ZSRV_IDLE_SEC=2 \
               "$ZSTD_BIN" -q -3 -T4 --gpu -f "$g64_in" -o "$WORKDIR/$g64_out" 2>"$WORKDIR/auto.err" \
           && [ ! -s "$WORKDIR/auto.err" ] \
           && "$ZSTD_BIN" -q -d -c "$WORKDIR/$g64_out" 2>/dev/null | cmp -s - "$g64_in"; then
            pass=$((pass + 1)); note "G64 auto : $g64_name OK"
        else
            failcase "G64 auto : $g64_name"; showerr "$WORKDIR/auto.err"
        fi
    }
    env -u ZSTD_GPU_SERVER ZSTD_GPU_CPU_START=0 "$ZSTD_BIN" -q -3 -T4 --gpu -f "$WORKDIR/nomf_in" -o "$WORKDIR/auto_ref.zst"
    g64 "first run, starts the server" auto1.zst "$WORKDIR/nomf_in" ZSTD_GPU_SERVER_BIN="$G64_BIN"
    if [ -S "$G64_SOCK" ]; then
        pass=$((pass + 1)); note "G64 auto : the server is up OK"
    else
        failcase "G64 auto : no server"
    fi
    g64 "second run, uses it" auto2.zst "$WORKDIR/nomf_in" ZSTD_GPU_SERVER_BIN=/nonexistent
    if cmp -s "$WORKDIR/auto2.zst" "$WORKDIR/auto_ref.zst"; then
        pass=$((pass + 1)); note "G64 auto : the server's frame OK"
    else
        failcase "G64 auto : not the server's frame"
    fi
    g64_i=0; while [ -S "$G64_SOCK" ] && [ $g64_i -lt 80 ]; do sleep 0.1; g64_i=$((g64_i + 1)); done
    if [ ! -e "$G64_SOCK" ]; then
        pass=$((pass + 1)); note "G64 auto : the server has left OK"
    else
        failcase "G64 auto : the server is still there"
    fi
    g64 "no server to start" auto3.zst "$WORKDIR/nomf_in" ZSTD_GPU_SERVER_BIN=/nonexistent PATH=/usr/bin:/bin
else
    note "G64 auto cells SKIPPED (no server at $G64_BIN)"
fi

# --- G66 : several files are one series for the GPU
mkdir -p "$WORKDIR/series"
i=0
for n in 1000 300000 2000000 9000000 0 700000 12000000; do
    i=$((i + 1)); head -c $n "$WORKDIR/nomf_in" > "$WORKDIR/series/f$i"
done
for o in "0 -T4" "4 -T4" "4 -T1" "- -T3"; do
    set -- $o
    [ "$1" = - ] && unset ZSTD_GPU_CPU_START || export ZSTD_GPU_CPU_START=$1
    g66_ok=1
    "$ZSTD_BIN" -q -3 $2 --gpu -f "$WORKDIR"/series/f? 2>"$WORKDIR/series.err" || g66_ok=0
    [ -s "$WORKDIR/series.err" ] && g66_ok=0
    for f in "$WORKDIR"/series/f?; do
        "$ZSTD_BIN" -q -d -c "$f.zst" 2>/dev/null | cmp -s - "$f" || g66_ok=0
    done
    if [ $g66_ok = 1 ]; then pass=$((pass + 1)); note "G66 series : CPU start $1 MB, $2 OK"
    else failcase "G66 series : CPU start $1 MB, $2"; showerr "$WORKDIR/series.err"; fi
done
unset ZSTD_GPU_CPU_START

# --- baseline : the same binary without --gpu stays valid -----------------------
gen base_rep 1048576 repeated
gen base_rnd 1048576 random
for t in rep rnd; do
    case $t in
        rep) src="$WORKDIR/base_rep" ;;
        rnd) src="$WORKDIR/base_rnd" ;;
    esac
    if "$ZSTD_BIN" -q -3 -f "$src" -o "$WORKDIR/base_$t.zst" 2> /dev/null \
       && "$ZSTD_BIN" -q -t "$WORKDIR/base_$t.zst" \
       && "$ZSTD_BIN" -q -d -f "$WORKDIR/base_$t.zst" -o "$WORKDIR/base_$t.out" \
       && cmp -s "$src" "$WORKDIR/base_$t.out"; then
        pass=$((pass + 1)); note "baseline (no --gpu) $t OK"
    else
        failcase "baseline (no --gpu) $t"
    fi
done

# informational : --gpu vs CPU ratio on 1 MB (may differ by design, G6.4)
if [ "$GPU" = "1" ]; then
    for t in repeated periodic; do
        "$ZSTD_BIN" -q -3 -f "$WORKDIR/ct_$t" -o "$WORKDIR/ratio_$t.zst" 2> /dev/null
        note "ratio 1MB $t : gpu=$(wc -c < "$WORKDIR/ct_$t.zst")  cpu=$(wc -c < "$WORKDIR/ratio_$t.zst")  bytes"
    done
fi

# --- frame compatibility : an independent (upstream) zstd must read the frames --
SYSZ=${ZSTD_SYS_BIN:-}
if [ -z "$SYSZ" ] && [ "$GPU" = "1" ]; then
    p=$(command -v zstd 2>/dev/null) || p=""
    if [ -n "$p" ]; then
        pa=$(CDPATH= cd -- "$(dirname -- "$p")" && pwd)/$(basename -- "$p")
        za=$(CDPATH= cd -- "$(dirname -- "$ZSTD_BIN")" && pwd)/$(basename -- "$ZSTD_BIN")
        [ "$pa" != "$za" ] && SYSZ="$p"
    fi
fi
if [ -n "$SYSZ" ]; then
    for t in random repeated periodic; do
        if "$SYSZ" -q -t "$WORKDIR/ct_$t.zst" \
           && "$SYSZ" -q -d -f "$WORKDIR/ct_$t.zst" -o "$WORKDIR/ct_$t.sys" \
           && cmp -s "$WORKDIR/ct_$t" "$WORKDIR/ct_$t.sys"; then
            pass=$((pass + 1)); note "independent decode ($SYSZ) $t OK"
        else
            failcase "independent decode ($SYSZ) $t"
        fi
    done
elif [ "$GPU" = "1" ]; then
    note "no independent zstd binary found - frame cross-check skipped"
fi

# --- summary ---------------------------------------------------------------------
note "summary : $pass passed, $fail failed, $(( $(date +%s) - t_start ))s total"
if [ "$fail" -ne 0 ]; then
    echo "  [gpu] GPU test suite FAILED"
    exit 1
fi
if [ "$GPU" = "1" ]; then
    echo "  [gpu] GPU test suite passed"
else
    echo "  [gpu] CPU-fallback contract passed; GPU matrix skipped (no CUDA device)"
fi
exit 0
