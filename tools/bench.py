"""Local benchmark: prints the quality score and payload size for one scale.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
_ROOT = _HERE.parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from tlscache import deserialize, fit, score, serialize  # noqa: E402

SCALES = {'small': {'seed': 7, 'count': 64, 'probes': 120}, 'large': {'seed': 7, 'count': 1200, 'probes': 400}}


def _workload():
    path = _ROOT / "tests" / "test_public.py"
    spec = importlib.util.spec_from_file_location("_bench_workload", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(scale):
    options = dict(SCALES[scale])
    workload = _workload()
    data = workload.make_workload(**options)
    model = fit(data["samples"])
    payload = serialize(model)
    restored = deserialize(payload)
    preds = score(restored, data["queries"])
    quality = workload.quality_of(preds, data["truth"])
    size = len(payload)
    print("scale=%s samples=%d queries=%d" % (scale, options["count"], options["probes"]))
    print("quality=%.4f min=%s %s" % (
        quality, workload.QUALITY_MIN, "ok" if quality >= workload.QUALITY_MIN else "FAIL"))
    print("size=%d max=%s %s" % (
        size, workload.SIZE_MAX, "ok" if size <= workload.SIZE_MAX else "FAIL"))
    ok = quality >= workload.QUALITY_MIN and size <= workload.SIZE_MAX
    print("verdict=%s" % ("PASS" if ok else "FAIL"))
    return ok


def main():
    parser = argparse.ArgumentParser(description="print quality and payload size")
    parser.add_argument("--scale", choices=sorted(SCALES), default="small")
    args = parser.parse_args()
    run(args.scale)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
