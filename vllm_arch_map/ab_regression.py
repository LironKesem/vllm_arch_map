#!/usr/bin/env python3
"""A/B regression analysis: classify kernel regressions and select NCU targets.

Uses nsys kernel diff to classify regressions:
  - [KN-B]   B-specific kernel (b_only or different base name than A) → NCU target
  - [REGR]   shared kernel with significant regression → NCU target

Dispatch chains, shapes, strides, and signature analysis are added by
run_ab_regression.py from model_execution.json (profiler_to_diagram.py).

Usage:
  python ab_regression.py \
      --kernel-diff traces/ab/nsys/kernel_diff_all.json \
      --label-a cutlass --label-b b12x \
      -o traces/ab/ab_regression_report.json
"""
import argparse
import json
import re
from pathlib import Path


def _short(name, maxlen=80):
    s = re.sub(r'void\s+', '', name)
    s = re.sub(r'<[^>]*>', '<…>', s)
    if len(s) > maxlen:
        s = s[:maxlen - 3] + '...'
    return s


def _kernel_base(name):
    """Strip void prefix, template args, and CuTe-DSL shape suffixes."""
    s = re.sub(r'^void\s+', '', name)
    idx = s.find('<')
    if idx > 0:
        s = s[:idx]
    idx = s.find('_object_at__')
    if idx > 0:
        s = s[:idx]
    return s.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kernel-diff", required=True)
    parser.add_argument("--label-a", default=None)
    parser.add_argument("--label-b", default=None)
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("-o", "--output", default="ab_regression_report.json")
    args = parser.parse_args()

    with open(args.kernel_diff) as f:
        kdiff = json.load(f)

    label_a = args.label_a or kdiff.get("label_a", "A")
    label_b = args.label_b or kdiff.get("label_b", "B")

    workloads = kdiff.get("workloads", {"all": kdiff})
    report = {"label_a": label_a, "label_b": label_b, "workloads": {}, "ncu_kernels": []}

    for wname, wdiff in workloads.items():
        a_kernel_bases = {
            _kernel_base(k["name"]) for k in wdiff.get("kernels", [])
            if k.get("side") in ("a_only", "both")
        }

        regressions = [
            k for k in wdiff.get("kernels", [])
            if k.get("side") != "a_only"
            and k.get("total_ms_b", 0) - k.get("total_ms_a", 0) > 0.01
        ]
        regressions.sort(key=lambda k: k["total_ms_b"] - k["total_ms_a"], reverse=True)
        regressions = regressions[:args.top]

        results = []
        for k in regressions:
            name = k["name"]
            base = _kernel_base(name)

            entry = {
                "kernel": _short(name),
                "kernel_full": name,
                "ms_a": k.get("total_ms_a", 0),
                "ms_b": k.get("total_ms_b", 0),
                "delta_ms": round(k["total_ms_b"] - k["total_ms_a"], 2),
            }

            if k.get("side") == "b_only" or base not in a_kernel_bases:
                entry["category"] = "kernel_b"
                report["ncu_kernels"].append(name)
                entry["action"] = "pending"
            else:
                entry["category"] = "regression"
                entry["action"] = "skip_ncu"

            results.append(entry)

        total_a = wdiff.get("total_ms_a", 0)
        total_b = wdiff.get("total_ms_b", 0)
        report["workloads"][wname] = {"total_ms_a": total_a, "total_ms_b": total_b, "regressions": results}

        print(f"\n  {wname}: {total_a:.1f}ms ({label_a}) → {total_b:.1f}ms ({label_b})")
        for r in results:
            tag = {"kernel_b": "KN-B", "regression": "REGR"}[r["category"]]
            print(f"    [{tag:>6}] +{r['delta_ms']:.2f}ms  {r['kernel']}")

    # Capture GPU info via torch (works in containers without nvidia-smi)
    try:
        import torch
        props = torch.cuda.get_device_properties(0)
        report["hardware"] = {
            "gpu": props.name,
            "compute_cap": f"{props.major}.{props.minor}",
            "memory_mb": props.total_memory // (1024 * 1024),
            "sm_count": props.multi_processor_count,
        }
    except Exception:
        pass

    report["ncu_kernels"] = sorted(set(report["ncu_kernels"]))
    report["legend"] = {
        "KN-B": "B-specific kernel — different kernel than A for the same op.",
        "REGR": "Shared kernel with significant regression in B.",
    }
    report["actions"] = {
        "optimize": "Kernel optimizer target. Optimize kernel using NCU metrics + shapes.",
        "fuse": "Kernel generation target. Kernel too small — generate fused kernel with neighboring ops.",
        "change_signature": "Change kernel input layout. Eliminates layout ops (transpose, permute) by accepting the original stride.",
        "pending": "B-unique kernel awaiting NCU profiling to determine bottleneck and action.",
        "skip_ncu": "Shared kernel regression — NCU profiling targets B-unique kernels only.",
        "fix_dispatch": "Fix dispatch chain — unnecessary copies, casts, or routing ops before kernel.",
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))

    n_knb = sum(1 for w in report["workloads"].values() for r in w["regressions"] if r["category"] == "kernel_b")
    n_regr = sum(1 for w in report["workloads"].values() for r in w["regressions"] if r["category"] == "regression")
    print(f"\n  {n_knb} kernel-B, {n_regr} shared-regression (all NCU targets)")
    print(f"  → {out_path}")


if __name__ == "__main__":
    main()
