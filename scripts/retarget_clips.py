"""Retarget the Dex5s pen-spinning clips to ALLEX and report their quality."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # Clips run in parallel processes.

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from allex_pen_spin import paths
from allex_pen_spin.analysis.clip_quality import kinematic_quality, open_loop_replay
from allex_pen_spin.assets.builder import build_all
from allex_pen_spin.core import allex_hand as hand
from allex_pen_spin.core.motion import CLIP_ARRAYS, FRAME_DT, INDEX_SCHEMA, PenSpinClip, sha256_file
from allex_pen_spin.core.retarget import HumanClip, RetargetConfig, Retargeter, Targets, build_targets, load_human_clip

# Recommended start trims from docs/REWARD_CEILINGS.md: the first 76 frames (1.52 s) of
# clip_010 and clip_011 open with the pen touching only the thumb and falling freely (8.2 mm / 40 ms).
RECOMMENDED_START_TRIMS: dict[str, int] = {
    "clip_010": 76,
    "clip_011": 76,
}


def parse_trim_specs(specs: list[str] | None, *, use_recommended: bool = False) -> dict[str, int]:
    """Parse ``--trim-start CLIP=FRAMES`` arguments, optionally layered over recommended trims."""
    trims = dict(RECOMMENDED_START_TRIMS) if use_recommended else {}
    for spec in specs or ():
        if "=" not in spec:
            raise ValueError(f"Expected CLIP=FRAMES for --trim-start, got {spec!r}")
        clip_id, raw_frames = spec.split("=", 1)
        clip_id = clip_id.strip()
        try:
            frames = int(raw_frames)
        except ValueError as exc:
            raise ValueError(f"Trim frame count must be an integer in {spec!r}") from exc
        if not clip_id or frames < 0:
            raise ValueError(f"Expected non-empty clip name and frames >= 0 in {spec!r}")
        trims[clip_id] = frames
    return trims


def trim_clip(clip: PenSpinClip, start_frame: int) -> PenSpinClip:
    """Drop ``start_frame`` leading frames while preserving exact velocity & coupling consistency."""
    if start_frame == 0:
        return clip
    if start_frame < 0 or start_frame >= clip.num_frames - 1:
        raise ValueError(f"{clip.name}: trim_start={start_frame} out of range for {clip.num_frames} frames")
    return PenSpinClip(
        name=clip.name,
        dt=clip.dt,
        **{name: getattr(clip, name)[start_frame:].copy() for name in CLIP_ARRAYS},
    )


def _trim_human_and_targets(human: HumanClip, targets: Targets, start_frame: int) -> tuple[HumanClip, Targets]:
    if start_frame == 0:
        return human, targets
    trimmed_human = HumanClip(
        name=human.name,
        dt=human.dt,
        keypoints=human.keypoints[start_frame:],
        pen_pos=human.pen_pos[start_frame:],
        pen_rot=human.pen_rot[start_frame:],
        alignment=human.alignment,
    )
    trimmed_targets = replace(
        targets,
        directions=targets.directions[start_frame:],
        thumb_tip=targets.thumb_tip[start_frame:],
        contact=targets.contact[start_frame:],
        fraction=targets.fraction[start_frame:],
        along=targets.along[start_frame:],
        offset=targets.offset[start_frame:],
        offset_weight=targets.offset_weight[start_frame:],
        pen_pos=targets.pen_pos[start_frame:],
        pen_rot=targets.pen_rot[start_frame:],
    )
    return trimmed_human, trimmed_targets


def process(
    source: Path,
    out_dir: Path,
    *,
    trim_start: int = 0,
    existing_clip: Path | None = None,
) -> tuple[str, dict]:
    began = time.monotonic()
    solver = Retargeter(config=RetargetConfig())
    if existing_clip is not None:
        clip = PenSpinClip.load(existing_clip)
        human = load_human_clip(source, solver.model, solver.config)
        targets = build_targets(human, solver.model, solver.config)
        cost_meta = None
    else:
        clip, human, targets, _, history = solver.retarget(source)
        cost_meta = {"initial": history[0], "final": history[-1], "iterations": len(history) - 1}

    clip = trim_clip(clip, trim_start)
    human, targets = _trim_human_and_targets(human, targets, trim_start)

    metadata: dict = {
        "source": f"unitree_dex5s_pen_spin/data/pen_spin/{source.name}",
        "source_sha256": sha256_file(source),
    }
    if trim_start > 0:
        metadata["trim_start"] = trim_start
    clip.save(out_dir / f"{clip.name}.npz", metadata)
    row = {
        **kinematic_quality(clip, human, targets, solver.model),
        "alignment": human.alignment,
        "open_loop_replay": open_loop_replay(clip),
        "seconds": time.monotonic() - began,
    }
    if trim_start > 0:
        row["trim_start"] = trim_start
    if cost_meta is not None:
        row["cost"] = cost_meta
    return clip.name, row


def summarize(rows: dict[str, dict]) -> dict:
    """Frame-weighted means of the averages and the worst case of the extremes."""
    frames = np.array([row["frames"] for row in rows.values()], dtype=float)

    def values(*keys):
        result = list(rows.values())
        for key in keys:
            result = [row[key] for row in result]
        return np.array(result)

    def mean(*keys):
        return float(np.average(values(*keys), weights=frames))

    return {
        "clips": len(rows),
        "frames": int(frames.sum()),
        "phalanx_direction_error_deg_mean": mean("phalanx_direction_error_deg", "mean"),
        "pen_correction_mm_mean": mean("pen_correction_mm", "mean"),
        "pen_correction_mm_max": float(values("pen_correction_mm", "max").max()),
        "pen_axis_correction_deg_mean": mean("pen_axis_correction_deg", "mean"),
        "pen_penetration_mm_worst_p99": float(values("pen_penetration_mm", "p99").max()),
        "pen_penetration_mm_max": float(values("pen_penetration_mm", "max").max()),
        "hand_self_penetration_mm_max": float(values("hand_self_penetration_mm", "max").max()),
        "human_contacts_reproduced": mean("human_contacts_reproduced"),
        "contact_side_agreement": mean("contact_side_agreement"),
        "contact_side_agreement_thumb": mean("contact_side_agreement_by_finger", "Thumb"),
        "contact_shift_along_pen_mm_median": mean("contact_shift_along_pen_mm", "median"),
        "frames_with_contact": mean("frames_with_contact"),
        "frames_with_two_or_more_links": mean("frames_with_two_or_more_links"),
        "joint_speed_rad_s_worst_p99": float(values("joint_speed_rad_s", "p99").max()),
        "joint_speed_rad_s_max": float(values("joint_speed_rad_s", "max").max()),
        "joint_speed_max_fraction_of_limit": float(values("joint_speed_max_fraction_of_limit").max()),
        "linear_coupling_fingertip_error_mm": float(values("linear_coupling_fingertip_error_mm").max()),
        "open_loop_median_survival_s": float(np.median(values("open_loop_replay", "median_survival_s"))),
        "open_loop_survived_2s": float(np.mean(values("open_loop_replay", "survived_horizon"))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=paths.DEX5S_CLIP_DIR)
    parser.add_argument("--out-dir", type=Path, default=paths.CLIP_DIR)
    parser.add_argument("--clips", nargs="*", help="Clip names. Default: all clips of the source index.")
    parser.add_argument(
        "--trim-start",
        action="append",
        default=[],
        metavar="CLIP=FRAMES",
        help="Drop leading frames from a clip after retargeting (repeatable, e.g. --trim-start clip_010=76).",
    )
    parser.add_argument(
        "--recommended-trims",
        action="store_true",
        help="Apply recommended opening trims from docs/REWARD_CEILINGS.md (clip_010=76, clip_011=76).",
    )
    parser.add_argument(
        "--trim-only",
        action="store_true",
        help="Trim existing retargeted clips from --existing-dir instead of re-running Gauss-Newton retargeting.",
    )
    parser.add_argument(
        "--existing-dir",
        type=Path,
        default=None,
        help="Existing retargeted clip directory used with --trim-only (default: data/allex_pen_spin).",
    )
    parser.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 2) * 5 // 8)))
    args = parser.parse_args()

    trims = parse_trim_specs(args.trim_start, use_recommended=args.recommended_trims)
    index = json.loads((args.source / "index.json").read_text(encoding="utf-8"))
    names = args.clips or [row["clip_id"] for row in index["clips"]]
    existing_dir = args.existing_dir or paths.CLIP_DIR
    build_all()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    rows: dict[str, dict] = {}
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [
            pool.submit(
                process,
                args.source / f"{name}.npz",
                args.out_dir,
                trim_start=trims.get(name, 0),
                existing_clip=(existing_dir / f"{name}.npz") if args.trim_only else None,
            )
            for name in names
        ]
        for job in as_completed(jobs):
            name, row = job.result()
            rows[name] = row
            replay = row["open_loop_replay"]
            trim_note = f" (trimmed {row['trim_start']}f)" if row.get("trim_start") else ""
            print(
                f"[{len(rows)}/{len(names)}] {name}{trim_note}: direction {row['phalanx_direction_error_deg']['mean']:.1f} deg, "
                f"penetration p99 {row['pen_penetration_mm']['p99']:.2f} max {row['pen_penetration_mm']['max']:.2f} mm, "
                f"contacts {row['human_contacts_reproduced']:.0%}, side {row['contact_side_agreement']:.0%}, speed {row['joint_speed_rad_s']['max']:.1f} rad/s, "
                f"open loop {replay['median_survival_s']:.2f} s, took {row['seconds']:.0f} s",
                flush=True,
            )
    rows = {name: rows[name] for name in names}

    if args.clips is None:  # A partial run must not overwrite the index of the complete set.
        report: dict = {
            "schema": "allex_retarget_report:1",
            "config": asdict(RetargetConfig()),
            "summary": summarize(rows),
            "clips": rows,
        }
        if any(trims.get(name, 0) > 0 for name in names):
            report["start_trims"] = {name: trims[name] for name in names if trims.get(name, 0) > 0}
        clip_entries = []
        for name in names:
            entry: dict = {
                "clip_id": name,
                "file": f"{name}.npz",
                "frames": rows[name]["frames"],
                "sha256": sha256_file(args.out_dir / f"{name}.npz"),
            }
            if trims.get(name, 0) > 0:
                entry["trim_start"] = trims[name]
            clip_entries.append(entry)
        document = {
            "schema": INDEX_SCHEMA,
            "frame_dt": FRAME_DT,
            "frame": hand.PALM_LINK_NAME,
            "quaternion_order": "wxyz",
            "attribution": "Retargeted from unitreerobotics/unitree_dex5s_pen_spin (BSD-3-Clause).",
            "clip_count": len(rows),
            "clips": clip_entries,
        }
        (args.out_dir / "retarget_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (args.out_dir / "index.json").write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report["summary"], indent=2))
    print(f"Finished in {time.monotonic() - began:.0f} s")


if __name__ == "__main__":
    main()
