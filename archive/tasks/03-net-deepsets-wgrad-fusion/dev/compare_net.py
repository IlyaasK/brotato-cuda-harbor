#!/usr/bin/env python3
"""Compact dev-only tensor dump comparator for Tasks 03 and 04."""
import argparse
import math
import struct
import sys


def load(path):
    data = open(path, "rb").read()
    if len(data) < 20 or data[:8] != b"BTFNETD1":
        raise ValueError(f"bad dump magic/header in {path}")
    B, H, nt = struct.unpack_from("<iii", data, 8)
    off = 20
    tensors = {}
    for _ in range(nt):
        tag = struct.unpack_from("<i", data, off)[0]
        off += 4
        n = struct.unpack_from("<q", data, off)[0]
        off += 8
        vals = struct.unpack_from(f"<{n}f", data, off)
        off += 4 * n
        tensors[tag] = vals
    if off != len(data):
        raise ValueError(f"trailing bytes in {path}: parsed {off}/{len(data)}")
    return B, H, tensors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("cand")
    ap.add_argument("abs_tol", type=float)
    ap.add_argument("rel_tol", type=float)
    args = ap.parse_args()
    rb, rh, rt = load(args.ref)
    cb, ch, ct = load(args.cand)
    if (rb, rh) != (cb, ch):
        print(f"NET_PARITY FAIL shape ref=({rb},{rh}) cand=({cb},{ch})")
        return 1
    if set(rt) != set(ct):
        print("NET_PARITY FAIL tensor tag set mismatch")
        return 1
    worst_ratio = 0.0
    worst_tag = -1
    max_abs = 0.0
    nonfinite = 0
    failures = []
    for tag in sorted(rt):
        ra, ca = rt[tag], ct[tag]
        if len(ra) != len(ca):
            print(f"NET_PARITY FAIL tag {tag} length mismatch")
            return 1
        for rv, cv in zip(ra, ca):
            if not (math.isfinite(rv) and math.isfinite(cv)):
                nonfinite += 1
                continue
            d = abs(rv - cv)
            max_abs = max(max_abs, d)
            m = max(abs(rv), abs(cv))
            ratio = d / (args.abs_tol + args.rel_tol * m)
            if ratio > worst_ratio:
                worst_ratio = ratio
                worst_tag = tag
            if ratio > 1.0 and len(failures) < 8:
                failures.append(f"tag {tag} ref={rv:.7g} cand={cv:.7g} diff={d:.7g} ratio={ratio:.3f}")
    if nonfinite:
        print(f"NET_PARITY FAIL nonfinite={nonfinite}")
        return 1
    if worst_ratio > 1.0:
        print(f"NET_PARITY FAIL worst_ratio={worst_ratio:.3f} tag={worst_tag}: " + "; ".join(failures))
        return 1
    print(
        f"NET_PARITY PASS tensors={len(rt)} max_abs={max_abs:.6g} "
        f"worst_ratio={worst_ratio:.3f} worst_tag={worst_tag} "
        f"tol=({args.abs_tol:g}+{args.rel_tol:g}*|max|)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
