"""Generate the right-hand MJCF, pen scene and URDF under ``assets/generated``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from allex_pen_spin import paths
from allex_pen_spin.assets.builder import build_all


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=paths.GENERATED_ASSET_DIR)
    parser.add_argument("--coupling-mode", choices=("quartic", "linear"), default="quartic", help="MJCF only. The URDF is always linear.")
    args = parser.parse_args()
    built = build_all(args.out_dir, coupling_mode=args.coupling_mode)
    for path in (built.hand_mjcf, built.pen_scene_mjcf, built.hand_urdf):
        print(path)


if __name__ == "__main__":
    main()
