"""Probe the upstream ALLEX right hand and write the dissection report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from allex_pen_spin import paths
from allex_pen_spin.analysis.probe_allex import run, write_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--markdown", type=Path, default=paths.DOCS_DIR / "ALLEX_DISSECTION.md")
    parser.add_argument("--json", type=Path, default=paths.DOCS_DIR / "allex_dissection.json")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    write_report(run(args.workers), args.markdown, args.json)
    print(args.markdown)
    print(args.json)


if __name__ == "__main__":
    main()
