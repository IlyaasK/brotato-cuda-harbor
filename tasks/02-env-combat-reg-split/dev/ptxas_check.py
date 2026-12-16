#!/usr/bin/env python3
"""Parse nvcc/ptxas -v output, print kernel resource telemetry, and optionally gate on it."""
import argparse
import re
import sys


def parse_events(text: str) -> dict:
    events: dict = {}
    cur = None
    for line in text.splitlines():
        m = re.search(r"Compiling entry function '([^']+)'", line)
        if m:
            cur = m.group(1)
            events.setdefault(cur, {})
            continue
        if cur is None:
            continue
        m = re.search(
            r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",
            line,
        )
        if m:
            events[cur].update(
                stack=int(m.group(1)),
                spill_stores=int(m.group(2)),
                spill_loads=int(m.group(3)),
            )
        m = re.search(r"Used (\d+) registers", line)
        if m:
            events[cur]["regs"] = int(m.group(1))
    return events


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--filter", default="")
    ap.add_argument("--require-present", action="store_true")
    ap.add_argument("--min-count", type=int, default=0)
    ap.add_argument("--require-max-regs", type=int, default=None)
    ap.add_argument("--require-zero-stack-spill", action="store_true")
    args = ap.parse_args()

    text = open(args.log, "r", errors="replace").read()
    events = parse_events(text)
    selected = {
        name: ev for name, ev in events.items()
        if (not args.filter or args.filter in name)
    }
    if not selected:
        print(f"PTXAS_ERROR: no kernel telemetry matching filter {args.filter!r} (parsed {len(events)} kernels)")
        return 3
    for name in sorted(selected):
        ev = selected[name]
        print(
            f"PTXAS {name} regs={ev.get('regs', '?')} stack={ev.get('stack', '?')} "
            f"spill_stores={ev.get('spill_stores', '?')} spill_loads={ev.get('spill_loads', '?')}"
        )

    failed = False
    if args.min_count and len(selected) < args.min_count:
        print(f"PTXAS_ERROR: expected >= {args.min_count} matching kernels, got {len(selected)}")
        failed = True
    for name, ev in selected.items():
        if "regs" not in ev or "stack" not in ev:
            print(f"PTXAS_ERROR: incomplete telemetry for {name}: {ev}")
            failed = True
            continue
        if args.require_max_regs is not None and ev["regs"] > args.require_max_regs:
            print(f"PTXAS_ERROR: {name} uses {ev['regs']} regs > {args.require_max_regs}")
            failed = True
        if args.require_zero_stack_spill and (
            ev["stack"] != 0 or ev["spill_stores"] != 0 or ev["spill_loads"] != 0
        ):
            print(f"PTXAS_ERROR: {name} has non-zero stack/spill: {ev}")
            failed = True
    return 4 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
