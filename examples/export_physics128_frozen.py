"""Export physics128 test predictions from frozen ConvNeXt1D and Conditional-NSF checkpoints."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from xrdbench.io import read_json
from xrdbench.submission import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--convnext-root", required=True, type=Path)
    parser.add_argument("--nsf-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    os.environ["XRD_BENCH_DEVICE"] = args.device
    for task in ("rutile", "zno"):
        for track in ("blind", "calibrated"):
            pub = args.data_root / task / track / "v0.1+v0.2" / "public"
            for tag, root, adapter, kind in (
                ("convnext", args.convnext_root, "xrdbench.convnext:Adapter", "point"),
                ("nsf", args.nsf_root, "xrdbench.nsf:Adapter", "posterior"),
            ):
                src = root / task / track / "seed0"
                meta = read_json(src / "method.json")
                dest = args.output_root / tag / task / track / "seed0" / "prediction_test_physics128"
                if not (dest / "manifest.json").exists():
                    run(pub, dest, adapter, kind, split="test", seed=0, batch_size=args.batch_size,
                        checkpoint=src / "best.pt", metadata=meta, view="physics128")
                    print(f"Exported physics128 for {tag} {task}/{track}", flush=True)


if __name__ == "__main__":
    main()
