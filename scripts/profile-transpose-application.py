#!/usr/bin/env python3
"""Order-controlled official-wrapper profiles with strict 30-call accounting."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import time


def summarize(root):
    files = list(root.rglob("op_summary*.csv"))
    if len(files) != 1:
        raise RuntimeError(f"expected one op_summary, found {files}")
    with files[0].open() as stream:
        rows = list(csv.DictReader(stream))
    target = [r for r in rows if "transpose" in (r.get("Op Name", "") + r.get("OP Type", "") + r.get("Op Type", "")).lower()]
    mul = [r for r in rows if "mul" in (r.get("Op Name", "") + r.get("OP Type", "") + r.get("Op Type", "")).lower()]
    if len(target) != 30 or len(mul) != 30:
        raise RuntimeError(f"official protocol requires 30 Transpose and 30 Mul: got {len(target)}, {len(mul)}")
    durations = [float(r["Task Duration(us)"]) for r in target]
    selected = durations[10:30]
    median = statistics.median(selected)
    return {"median_us": median, "mad_us": statistics.median(abs(x-median) for x in selected),
            "min_us": min(selected), "max_us": max(selected), "all_30_us": durations,
            "kernel_names": sorted(set(r["Op Name"] for r in target)),
            "summary_csv": str(files[0])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--opp-root", required=True)
    p.add_argument("--extension-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--cases", required=True, help="JSON list of label/shape/dims/dtype")
    p.add_argument("--variant", required=True)
    p.add_argument("--repeat", type=int, default=1)
    args = p.parse_args()
    root = Path(args.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    vendor = Path(args.opp_root).resolve() / "vendors/customize"
    opapi = vendor / "op_api/lib/libcust_opapi.so"
    if not opapi.is_file():
        raise RuntimeError(f"missing {opapi}")
    env = dict(os.environ, ASCEND_CUSTOM_OPP_PATH=str(vendor))
    libraries = [x for x in env.get("LD_LIBRARY_PATH", "").split(":") if x and "/vendors/" not in x]
    env["LD_LIBRARY_PATH"] = ":".join([str(opapi.parent)] + libraries)
    runner = Path(__file__).with_name("run-transpose-verified-proxy.py").resolve()
    cases = json.loads(Path(args.cases).read_text())
    for repeat in range(args.repeat):
        for case in cases:
            run = root / f"{args.variant}-{case['label']}-r{repeat}-{time.time_ns()}"
            run.mkdir()
            command = [sys.executable, str(runner), "--extension-dir", args.extension_dir,
                       "--opapi", str(opapi), "--shape", case["shape"], "--dims", case["dims"],
                       "--dtype", case["dtype"]]
            identity = {"variant": args.variant, "case": case, "command": command,
                        "opapi_sha256": hashlib.sha256(opapi.read_bytes()).hexdigest(),
                        "custom_opp": str(vendor)}
            (run / "identity.json").write_text(json.dumps(identity, indent=2))
            with (run / "npu-before.txt").open("w") as out:
                subprocess.run(["npu-smi", "info"], stdout=out, stderr=subprocess.STDOUT, check=True)
            with (run / "application.log").open("w") as log:
                subprocess.run(["msprof", "--application=" + shlex.join(command),
                                "--output=" + str(run / "profile")],
                               env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=240)
            if '"accuracy": "bit-exact"' not in (run / "application.log").read_text():
                raise RuntimeError(f"missing byte-exact pass in {run}")
            result = dict(identity, repeat=repeat, **summarize(run / "profile"))
            (run / "result.json").write_text(json.dumps(result, indent=2))
            with (root / "results.jsonl").open("a") as out:
                out.write(json.dumps(result) + "\n")
            print(f"{args.variant} {case['label']} median={result['median_us']:.3f}us MAD={result['mad_us']:.3f}us accuracy=bit-exact", flush=True)


if __name__ == "__main__":
    main()
