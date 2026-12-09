"""One entry point for report reconstruction and fresh experiments."""
import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from reproduction.report import build_report
from reproduction.questions import summarize

ROOT = Path(__file__).resolve().parent


def reproduce(mode="archive", verify=False):
    """Return the generated HTML report path. Only smoke/full fit models."""
    if mode not in {"archive", "smoke", "full"}:
        raise ValueError(mode)
    archived = mode == "archive"
    out = ROOT / "build" / mode
    inputs = ROOT / "result"
    if not archived:
        for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
            os.environ[name] = "1"
        from reproduction.raw import fit
        out = out / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        inputs = out / "raw"
        fit(inputs, mode == "smoke")
    build_report(inputs, out, archived, 1 if mode == "smoke" else 100)
    summarize(inputs, out, mode)
    if verify:
        subprocess.run([sys.executable, str(ROOT / "reproduction/check.py")], check=True, cwd=ROOT)
    print("Open", out / "index.html")
    return out / "index.html"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["archive", "smoke", "full"], default="archive",
                        help="archive reads saved scores, smoke fits a tiny sample, full is expensive")
    parser.add_argument("--verify", action="store_true", help="also replay two seeds on two releases")
    args = parser.parse_args()
    reproduce(args.mode, args.verify)
