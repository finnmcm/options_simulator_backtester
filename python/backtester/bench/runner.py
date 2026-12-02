"""Assemble all benchmarks into one provenance-stamped JSON result + a summary.

Run as a module:  python -m backtester.bench [--out PATH] [--repeats N] [--quick]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import benchmarks as B
from .provenance import capture_environment


def run_all(*, repeats: int = 7, scaling_sizes=(1_000, 10_000, 100_000, 1_000_000)) -> dict:
    return {
        "environment": capture_environment(),
        "components": B.bench_components(repeats=repeats),
        "kernel_vs_numpy": B.bench_kernel_vs_numpy(repeats=repeats),
        "binding_overhead": B.bench_binding_overhead(),
        "scaling": B.bench_scaling(scaling_sizes, repeats=max(3, repeats - 2)),
    }


def format_summary(result: dict) -> str:
    env = result["environment"]
    c = result["components"]
    kn = result["kernel_vs_numpy"]
    bo = result["binding_overhead"]
    lines = [
        f"env: {env['processor']} | py {env['python']} np {env['numpy']} "
        f"| {env['git_sha']} | {env['timestamp']}",
        f"workload: {c['workload']['n_paths']} paths x {c['workload']['days']} days "
        f"({c['workload']['cells']:,} pricings)",
        "",
        "component breakdown (median seconds):",
        f"  path gen      {c['path_gen']['median_s']*1e3:8.2f} ms",
        f"  pricing (C++) {c['pricing_cpp']['median_s']*1e3:8.2f} ms   "
        f"({c['pricings_per_s']/1e6:.1f}M pricings/s)",
        f"  accounting    {c['accounting_derived_s']*1e3:8.2f} ms   (derived)",
        f"  experiment    {c['experiment_total']['median_s']*1e3:8.2f} ms   total",
        f"  grid footprint {c['grid_footprint_mb']:.1f} MB",
        "",
        f"C++ vs NumPy (grid {kn['cells']:,}): "
        f"C++ {kn['cpp']['median_s']*1e3:.2f} ms, NumPy {kn['numpy']['median_s']*1e3:.2f} ms "
        f"-> {kn['speedup_numpy_over_cpp']:.2f}x",
        f"binding: scalar {bo['scalar_call_s']*1e6:.2f} us/call, "
        f"1-elem batch {bo['batch1_call_s']*1e6:.2f} us, "
        f"per-element@{bo['big_n']//1000}k {bo['per_element_at_bigN_s']*1e9:.1f} ns",
        "",
        "scaling (end-to-end):",
    ]
    for row in result["scaling"]["rows"]:
        lines.append(
            f"  {row['n_paths']:>9,} paths  {row['median_s']*1e3:8.2f} ms  "
            f"{row['paths_per_s']/1e3:8.1f}k paths/s  "
            f"{row['pricings_per_s']/1e6:6.1f}M pricings/s"
        )
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description="backtester performance benchmarks")
    p.add_argument("--out", type=Path, default=None, help="write JSON result here")
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--quick", action="store_true",
                   help="smaller scaling sweep for a fast run")
    args = p.parse_args(argv)

    sizes = (1_000, 10_000) if args.quick else (1_000, 10_000, 100_000, 1_000_000)
    result = run_all(repeats=args.repeats, scaling_sizes=sizes)
    print(format_summary(result))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))
        print(f"\nwrote {args.out}")
    return result


if __name__ == "__main__":
    main()
