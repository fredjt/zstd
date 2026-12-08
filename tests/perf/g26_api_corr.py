#!/usr/bin/env python3
# ################################################################
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under both the BSD-style license (found in the
# LICENSE file in the root directory of this source tree) and the GPLv2 (found
# in the COPYING file in the root directory of this source tree).
# You may select, at your option, one of the above-listed licenses.
# ################################################################
"""G26.1 : correlate the CUDA API trace with the GPU timeline.

Answers, per memcpy, WHO delays it :
  - was the host's cudaMemcpyAsync call issued while the compute kernels
    were busy (early issue) but the copy still started only after they
    finished (GPU-side ordering), or
  - was the call itself issued late (host cadence : the API call happens
    after the kernels are already done, so the copy trivially runs with
    the GPU idle)?

Usage :
    nsys profile -o /tmp/x --force-overwrite true --trace=cuda ./bench ...
    nsys export --type sqlite -o /tmp/x.sqlite /tmp/x.nsys-rep
    python3 tests/perf/g26_api_corr.py /tmp/x.sqlite [--stream N] [--tail N]
"""
import sqlite3, sys, argparse


def rows(db, q):
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(q)]
    finally:
        con.close()


def merge(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def busy_within(merged, a, b):
    """Kernel-busy ns inside [a, b)."""
    tot = 0
    for s, e in merged:
        if e <= a:
            continue
        if s >= b:
            break
        tot += min(e, b) - max(s, a)
    return tot


def overlap(merged, a, b):
    return busy_within(merged, a, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--stream", type=int, default=None,
                    help="only count kernels on this stream as 'compute'")
    ap.add_argument("--tail", type=int, default=12,
                    help="print the last N big memcpys in detail")
    args = ap.parse_args()

    kern = rows(args.db,
        "SELECT k.start, k.end, k.streamId, s.value AS name "
        "FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName = s.id")
    memcpy = rows(args.db,
        "SELECT m.start, m.end, m.streamId, m.correlationId, m.bytes, m.copyKind "
        "FROM CUPTI_ACTIVITY_KIND_MEMCPY m")
    api = {r["correlationId"]: r for r in rows(args.db,
        "SELECT r.correlationId, r.start, r.end, s.value AS name "
        "FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId = s.id")}
    sync = rows(args.db,
        "SELECT r.start, r.end, s.value AS name "
        "FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId = s.id "
        "WHERE s.value LIKE '%Synchronize%' ORDER BY r.start")

    if not kern:
        print("no kernels in trace"); return
    comp_streams = {args.stream} if args.stream is not None else {k["streamId"] for k in kern}
    merged = merge([[k["start"], k["end"]] for k in kern if k["streamId"] in comp_streams])
    t0 = min(k["start"] for k in kern)

    big = [m for m in memcpy if m["bytes"] >= 65536]   # window H2D / slide D2D
    small = [m for m in memcpy if m["bytes"] < 65536]
    print(f"kernels={len(kern)} streams={sorted(comp_streams)} "
          f"memcpy big={len(big)} small={len(small)}")

    # classify every big memcpy
    cls = {"early_issue_gpu_ordered": 0, "late_issue": 0, "overlapped": 0}
    detail = []
    for m in sorted(big, key=lambda m: m["start"]):
        a = api.get(m["correlationId"])
        if not a:
            continue
        kind = {1: "H2D", 2: "D2H", 8: "D2D"}.get(m["copyKind"], str(m["copyKind"]))
        api_dur = a["end"] - a["start"]          # host time inside the API call
        lag = m["start"] - a["end"]              # issue -> GPU execution start
        gap_busy = busy_within(merged, a["start"], m["start"])
        ov = overlap(merged, m["start"], m["end"])
        if ov > 0:
            cls["overlapped"] += 1
        elif lag > 0 and gap_busy > 0.5 * lag:
            cls["early_issue_gpu_ordered"] += 1   # GPU was busy while host waited
        else:
            cls["late_issue"] += 1                # GPU idle at issue time
        detail.append((m["start"] - t0, kind, m["bytes"], m["streamId"],
                       api_dur, lag, gap_busy, ov))

    print(f"classification of {len(detail)} big memcpys : {cls}")
    print(f"\nlast {args.tail} big memcpys (t=ms from first kernel):")
    print(f"{'t(ms)':>9} {'dir':>4} {'bytes':>9} {'strm':>4} "
          f"{'apiUs':>8} {'lagUs':>9} {'gapBusyUs':>9} {'ovlUs':>8}")
    for d in detail[-args.tail:]:
        print(f"{d[0]/1e6:9.3f} {d[1]:>4} {d[2]:9d} {d[3]:4d} "
              f"{d[4]/1e3:8.1f} {d[5]/1e3:9.1f} {d[6]/1e3:9.1f} {d[7]/1e3:8.1f}")

    # host blocking syncs : when and for how long
    if sync:
        tot = sum(s["end"] - s["start"] for s in sync)
        print(f"\nhost synchronize calls={len(sync)} total={tot/1e6:.2f}ms "
              f"first t={(sync[0]['start']-t0)/1e6:.2f}ms")
        names = {}
        for s in sync:
            names[s["name"]] = names.get(s["name"], 0) + 1
        print("  by name:", names)


if __name__ == "__main__":
    main()
