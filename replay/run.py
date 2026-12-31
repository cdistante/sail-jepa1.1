"""Run numerical checks on the archived SAIL-JEPA v1.1 simulation data."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
import zipfile


CHECKS = Path(__file__).resolve().parent / "checks"

# Keep input records separate from the programs that verify them. Each script
# receives the data root as its working directory and uses read-only inputs.
JOBS = {
    "offline": [
        ("v1.1 two-stage projection and cost intervals", "primary"),
        ("Three-panel decisions by model and seed", "compare"),
        ("20 s predictions and paired differences", "probe"),
        ("45 conditional fits on the final parents", "factorial"),
        ("Released v1 and three v1 refits", "v1"),
        ("Identity metric, validation selection", "identity", "--identity", "final/identity"),
        ("Identity metric, matched steps", "identity", "--identity", "final/identity_fixed"),
        ("Capacity-matched single head", "single", "final/single", "commands.npz", "v11.npz"),
        ("Stored coefficient witnesses and exclusions", "certificates"),
        ("Authority, support and changes of command", "support"),
        ("J-PAR validation and matched-step controls", "jpar"),
        ("Earlier PH PSD arm with J-PAR", "verify"),
        ("Historical paired motion and decision contrasts", "contrasts"),
    ],
    "navigation": [
        ("Six selectors on common observation windows", "voyages"),
        ("Paired J-PAR trajectories, waypoints and roll", "paired_voyages"),
        ("Depth-only comparison", "geography"),
        ("Vector screen and recorded clearance", "vector"),
        ("Historical basin and ferry transfer", "harbor"),
        ("Matched harbor and traffic sensitivities", "traffic"),
    ],
}


def unpack(source: Path, folder: Path) -> Path:
    """Extract released data only. Never run programs from a supplied ZIP."""
    extensions = {".csv", ".npz", ".zip", ".json", ".jsonl", ".gz"}
    with zipfile.ZipFile(source) as bundle:
        for entry in bundle.infolist():
            name = PurePosixPath(entry.filename)
            if name.suffix.lower() not in extensions or entry.is_dir():
                continue
            if name.is_absolute() or ".." in name.parts or "\\" in entry.filename:
                raise ValueError(f"Unsafe archive member {name}")
            dest = folder.joinpath(*name.parts)
            if not dest.resolve().is_relative_to(folder.resolve()):
                raise ValueError(f"Unsafe archive member {name}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(entry) as src, dest.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    return folder


def data_root(folder: Path) -> Path:
    for root in (folder, folder / "reproducibility"):
        if (root / "commands.npz").is_file() and (root / "v11.npz").is_file():
            return root
    matches = [p.parent for p in folder.glob("*/reproducibility/commands.npz")]
    if len(matches) == 1 and (matches[0] / "v11.npz").is_file():
        return matches[0]
    raise SystemExit("Expected the SAIL-JEPA v1.1 numerical ZIP or its extracted data directory.")


def report(root: Path, selection: str) -> None:
    if selection in ("all", "offline"):
        print("\nDecember command choices (1,080 decisions for three fits)")
        with (root / "final/matched_grids.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["panel"] == "supplement" and row["seed"] == "all":
                    print(f"{row['method']:30s} {row['hits']:>4s}/{row['decisions']:<4s}  "
                          f"mean regret {float(row['regret']):.6f}")
    if selection in ("all", "navigation"):
        print("\nSix-way comparison (time on common finishes, roll on common windows)")
        with (root / "aligned_summary.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["period"] == "All":
                    name = {"off": "v1.1", "psd": "PH PSD + J-PAR", "v1": "v1 refits"}.get(
                        row["arm"], row["arm"]
                    )
                    print(f"{name:16s} {row['arrived']}/{row['n']}  "
                          f"waypoints {row['hits']}/{row['targets']}  "
                          f"{float(row['hours']):.3f} h  RMS {float(row['rms']):.3f} deg  "
                          f"above 10 deg {float(row['exposure_pct']):.3f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Numerical ZIP or extracted folder")
    parser.add_argument("--suite", choices=["all", *JOBS], default="all")
    parser.add_argument("--verbose", action="store_true", help="Print all intermediate results")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Checks require assertions. Disable Python optimization.")
    if sys.version_info < (3, 10):
        parser.error("Use Python 3.10 or later.")
    source = args.data.expanduser().resolve(strict=True)
    env = os.environ.copy()
    for setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[setting] = "1"
    with tempfile.TemporaryDirectory(prefix="sail-jepa-") as tmp:
        root = data_root(source if source.is_dir() else unpack(source, Path(tmp)))
        jobs = [job for suite, items in JOBS.items() if args.suite in ("all", suite) for job in items]
        for i, (title, module, *params) in enumerate(jobs, 1):
            print(f"[{i:02d}/{len(jobs)}] {title}", flush=True)
            result = subprocess.run(
                [sys.executable, "-E", "-B", str(CHECKS / f"{module}.py"), *params],
                cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            )
            if args.verbose or result.returncode:
                print(result.stdout, end="")
            if result.returncode:
                raise SystemExit(f"Verification failed in {module}.")
        report(root, args.suite)
        print(f"\n{len(jobs)} checks passed.")


if __name__ == "__main__":
    main()
