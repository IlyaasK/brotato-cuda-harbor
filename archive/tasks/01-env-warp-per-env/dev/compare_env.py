#!/usr/bin/env python3
"""Compact dev-only parity comparator for Tasks 01 and 02 state dumps."""
import argparse
import array
import math
import pathlib
import struct
import sys

BF16_F = [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in range(65536)]

LIMITS = {
    ("01", "reset"): {
        "obs_max": 0.01, "obs_mean": 1e-4, "obs_frac": 0.002,
        "rew_max": 1e-5, "ret_max": 1e-5, "term_diff": 0, "mask_diff": 0,
        "cold_frac": 0.002, "state_float_max": 1e-3, "state_int_diff": 0,
    },
    ("01", "wave1"): {
        "obs_max": 0.5, "obs_mean": 0.005, "obs_frac": 0.02,
        "rew_max": 1e-3, "ret_max": 1e-3, "term_diff": 0, "mask_diff": 0,
        "cold_frac": 0.002, "state_float_max": 1e-3, "state_int_diff": 0,
    },
    ("01", "late"): {
        "obs_max": 2.5, "obs_mean": 0.01, "obs_frac": 0.02,
        "rew_max": 1e-3, "ret_max": 1e-3, "term_diff": 0, "mask_diff": 0,
        "cold_frac": 0.002, "state_float_max": 1e-3, "state_int_diff": 0,
    },
    ("02", "dense"): {
        "obs_max": 20.0, "obs_mean": 0.1, "obs_frac": 0.2, "obs_mean_abs": 0.03,
        "obs_fieldmean_max": 0.8, "rew_max": 0.8, "ret_max": 0.8,
        "rew_mean_abs": 0.05, "ret_mean_abs": 0.05, "term_frac": 0.08,
        "term_diff": 32, "mask_diff": 0, "cold_frac": 0.06,
        "state_float_max": 0.01, "state_int_diff": 0,
    },
}


def f32_array(path):
    a = array.array("f")
    a.frombytes(path.read_bytes())
    if sys.byteorder != "little":
        a.byteswap()
    return a


def u16_array(path):
    a = array.array("H")
    a.frombytes(path.read_bytes())
    if sys.byteorder != "little":
        a.byteswap()
    return a


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["01", "02"])
    ap.add_argument("kind")
    ap.add_argument("ref_dir")
    ap.add_argument("cand_dir")
    args = ap.parse_args()
    limits = LIMITS[(args.task, args.kind)]
    ref = pathlib.Path(args.ref_dir)
    cand = pathlib.Path(args.cand_dir)
    failures = []
    obs_n = 192 if args.task == "01" else 512

    ra = u16_array(ref / "obs.bin")
    ca = u16_array(cand / "obs.bin")
    if len(ra) != len(ca):
        print(f"ENV_PARITY FAIL obs length {len(ra)} != {len(ca)}")
        return 1
    maxd = sumd = 0.0
    neq = nonfinite = 0
    for rv, cv in zip(ra, ca):
        if rv == cv:
            continue
        rf, cf = BF16_F[rv], BF16_F[cv]
        if not (math.isfinite(rf) and math.isfinite(cf)):
            nonfinite += 1
            continue
        d = abs(rf - cf)
        maxd = max(maxd, d)
        sumd += d
        neq += 1
    if any(not math.isfinite(BF16_F[v]) for v in ca):
        nonfinite += 1
    mean_d = sumd / max(1, len(ra))
    frac_d = neq / max(1, len(ra))
    rmean = sum(BF16_F[v] for v in ra) / max(1, len(ra))
    cmean = sum(BF16_F[v] for v in ca) / max(1, len(ca))
    mean_abs = abs(rmean - cmean)
    field_max = 0.0
    if args.task == "02" and len(ra) % obs_n == 0 and len(ra) == len(ca):
        nen = len(ra) // obs_n
        for j in range(obs_n):
            rf = sum(BF16_F[ra[i * obs_n + j]] for i in range(nen)) / max(1, nen)
            cf = sum(BF16_F[ca[i * obs_n + j]] for i in range(nen)) / max(1, nen)
            field_max = max(field_max, abs(rf - cf))
    if nonfinite:
        failures.append(f"obs non-finite ({nonfinite})")
    if maxd > limits["obs_max"]:
        failures.append(f"obs max {maxd:.6g}>{limits['obs_max']}")
    if mean_d > limits["obs_mean"]:
        failures.append(f"obs mean {mean_d:.6g}>{limits['obs_mean']}")
    if frac_d > limits["obs_frac"]:
        failures.append(f"obs frac {frac_d:.6g}>{limits['obs_frac']}")
    if args.task == "02":
        if mean_abs > limits["obs_mean_abs"]:
            failures.append(f"obs mean_abs {mean_abs:.6g}>{limits['obs_mean_abs']}")
        if field_max > limits["obs_fieldmean_max"]:
            failures.append(f"obs fieldmean_max {field_max:.6g}>{limits['obs_fieldmean_max']}")

    scalar = {}
    for fname, max_key in (("rewards.bin", "rew_max"), ("returns.bin", "ret_max")):
        r = f32_array(ref / fname)
        c = f32_array(cand / fname)
        if len(r) != len(c):
            print(f"ENV_PARITY FAIL {fname} length mismatch")
            return 1
        mx = 0.0
        nf = 0
        for rv, cv in zip(r, c):
            if not (math.isfinite(rv) and math.isfinite(cv)):
                nf += 1
                continue
            mx = max(mx, abs(rv - cv))
        ma = abs(sum(r) / max(1, len(r)) - sum(c) / max(1, len(c)))
        scalar[fname] = (mx, ma)
        if nf:
            failures.append(f"{fname} non-finite({nf})")
        if mx > limits[max_key]:
            failures.append(f"{fname} max {mx:.6g}>{limits[max_key]}")
        if args.task == "02":
            key = "rew_mean_abs" if fname == "rewards.bin" else "ret_mean_abs"
            if ma > limits[key]:
                failures.append(f"{fname} mean_abs {ma:.6g}>{limits[key]}")

    rt = f32_array(ref / "terminals.bin")
    ct = f32_array(cand / "terminals.bin")
    if len(rt) != len(ct):
        print("ENV_PARITY FAIL terminals length mismatch")
        return 1
    term_diff = sum(1 for a, b in zip(rt, ct) if a != b)
    if args.task == "02":
        tma = abs(sum(rt) / max(1, len(rt)) - sum(ct) / max(1, len(ct)))
        if tma > limits["term_frac"]:
            failures.append(f"terminals mean_diff {tma:.6g}>{limits['term_frac']}")
    if term_diff > limits["term_diff"]:
        failures.append(f"terminals diff {term_diff}>{limits['term_diff']}")

    rm = (ref / "mask.bin").read_bytes()
    cm = (cand / "mask.bin").read_bytes()
    if len(rm) != len(cm):
        print("ENV_PARITY FAIL mask length mismatch")
        return 1
    mask_diff = sum(1 for a, b in zip(rm, cm) if a != b)
    if mask_diff > limits["mask_diff"]:
        failures.append(f"mask diff {mask_diff}>{limits['mask_diff']}")

    rc = (ref / "cold.bin").read_bytes()
    cc = (cand / "cold.bin").read_bytes()
    if len(rc) != len(cc):
        print("ENV_PARITY FAIL cold length mismatch")
        return 1
    cold_frac = sum(1 for a, b in zip(rc, cc) if a != b) / max(1, len(rc))
    if cold_frac > limits["cold_frac"]:
        failures.append(f"cold frac {cold_frac:.6g}>{limits['cold_frac']}")

    rs = [line.split() for line in (ref / "state.txt").read_text().splitlines() if line.strip()]
    cs = [line.split() for line in (cand / "state.txt").read_text().splitlines() if line.strip()]
    if len(rs) != len(cs):
        print("ENV_PARITY FAIL state.txt length mismatch")
        return 1
    int_cols = {0, 1, 2, 3, 8, 9, 12, 13, 14, 15, 16, 17}
    float_cols = {4, 5, 6, 7, 10, 11}
    int_diff = 0
    float_max = 0.0
    for rl, cl in zip(rs, cs):
        if len(rl) != 18 or len(cl) != 18:
            failures.append("state.txt bad column count")
            break
        for idx in int_cols:
            if int(rl[idx]) != int(cl[idx]):
                int_diff += 1
        for idx in float_cols:
            rv, cv = float(rl[idx]), float(cl[idx])
            if not (math.isfinite(rv) and math.isfinite(cv)):
                failures.append(f"state non-finite col {idx}")
                continue
            float_max = max(float_max, abs(rv - cv))
    if int_diff > limits["state_int_diff"]:
        failures.append(f"state int diff {int_diff}")
    if float_max > limits["state_float_max"]:
        failures.append(f"state float max {float_max:.6g}")

    if failures:
        print(f"ENV_PARITY FAIL {args.kind}: " + "; ".join(failures[:8]))
        return 1
    print(
        f"ENV_PARITY PASS {args.kind}: obs_max={maxd:.4g} obs_mean={mean_d:.4g} "
        f"mask_diff={mask_diff} term_diff={term_diff} cold_frac={cold_frac:.4g} "
        f"state_int_diff={int_diff} state_float_max={float_max:.4g}"
        + (f" obs_fieldmean_max={field_max:.4g}" if args.task == "02" else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
