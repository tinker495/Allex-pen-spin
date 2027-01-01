"""Clips and generated MuJoCo assets. Free of simulator imports, so other backends can use it."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Final, Literal

from ... import paths
from ...assets.builder import BuiltAssets, build_all
from ...core.allex_hand import CouplingMode
from ...core.motion import PenSpinClip, PenSpinMotionLibrary
from ...core.start_states import StartStates

MULTI_AXIS: Final = "multi_axis"  # Stands for the clips of ``multi_axis_clip_names``.
PALM_NORMAL: Final = "palm_normal"
PALM_SYNTH: Final = "palm_synth"  # Palm-normal spins from synthetic clips only, without any human demonstration.
ClipSelection = Sequence[str] | Literal["multi_axis", "palm_normal", "palm_synth"] | None
# Curated 12-clip multi-axis set screened for kinematic feasibility: 4 verified clean forward human demos (excluding
# outlier clip_002) + 8 verified synthetic clips (fast/medium palm CCW/CW, 20-deg tilted CCW/CW, tilted CCW in the
# other Y-hemisphere, and cradle hold). The Mimic teacher never completed synth_tilted_spin_cw_pos, whose failures
# then took 14% of the collected steps, so that clip is left out.
MULTI_AXIS_CLIPS: Final = (
    "clip_001", "clip_004", "clip_006", "clip_007",
    "synth_palm_spin_ccw", "synth_palm_spin_cw",
    "synth_palm_spin_ccw_med", "synth_palm_spin_cw_med",
    "synth_tilted_spin_ccw", "synth_tilted_spin_cw",
    "synth_tilted_spin_ccw_pos",
    "synth_hold_cradle",
)  # fmt: skip
PALM_NORMAL_CLIPS: Final = (
    "clip_001", "clip_004", "clip_006", "clip_007",
    "synth_palm_spin_ccw", "synth_palm_spin_cw",
    "synth_palm_spin_ccw_med", "synth_palm_spin_cw_med",
    "synth_hold_cradle",
)  # fmt: skip
PALM_SYNTH_CLIPS: Final = (
    "synth_palm_spin_ccw_fast_u", "synth_palm_spin_cw",
    "synth_palm_spin_ccw_mid", "synth_palm_spin_cw_mid",
    "synth_palm_spin_ccw_med_u", "synth_palm_spin_cw_med",
    "synth_palm_spin_ccw_slow", "synth_palm_spin_cw_slow",
    "synth_hold_cradle",
)  # fmt: skip
CURATED_CLIPS: Final[dict[str, tuple[str, ...]]] = {
    MULTI_AXIS: MULTI_AXIS_CLIPS,
    PALM_NORMAL: PALM_NORMAL_CLIPS,
    PALM_SYNTH: PALM_SYNTH_CLIPS,
}


def _verified_names(clip_dir: Path | str, names: tuple[str, ...]) -> tuple[str, ...]:
    index_path = Path(clip_dir) / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    indexed = {Path(row["file"]).stem for row in index["clips"]}
    if missing := sorted(set(names) - indexed):
        raise ValueError(f"Unknown clips {missing}, expected in {index_path}")
    return names


def multi_axis_clip_names(clip_dir: Path | str) -> tuple[str, ...]:
    """The curated multi-axis clips in training order."""
    return _verified_names(clip_dir, MULTI_AXIS_CLIPS)


def palm_normal_clip_names(clip_dir: Path | str) -> tuple[str, ...]:
    """The curated palm-normal clips in training order."""
    return _verified_names(clip_dir, PALM_NORMAL_CLIPS)


def palm_synth_clip_names(clip_dir: Path | str) -> tuple[str, ...]:
    """The pure-synthetic palm-normal clips in training order."""
    return _verified_names(clip_dir, PALM_SYNTH_CLIPS)


def load_library(
    clip_names: ClipSelection = None, coupling_mode: CouplingMode = "quartic",
    *, fixed_clip: str | int | None = None, fixed_start_frame: int | None = None, clip_dir: Path | str | None = None,
) -> PenSpinMotionLibrary:  # fmt: skip
    """All verified clips of the index, or those in ``clip_names``, or only ``fixed_clip`` out of these.

    ``clip_dir`` replaces ``paths.CLIP_DIR``. Select a curated set with ``multi_axis``, ``palm_normal`` or ``palm_synth``.
    """
    directory = paths.CLIP_DIR if clip_dir is None else Path(clip_dir)
    if isinstance(clip_names, str):
        if clip_names not in CURATED_CLIPS:
            raise ValueError(f"clip_names must be a sequence of names or one of {tuple(CURATED_CLIPS)}, got {clip_names!r}")
        clip_names = _verified_names(directory, CURATED_CLIPS[clip_names])
    library = PenSpinMotionLibrary.load(directory, coupling_mode)
    names = library.names if clip_names is None else tuple(clip_names)
    if fixed_clip is not None:
        names = (names[fixed_clip] if isinstance(fixed_clip, int) else fixed_clip,)
    if unknown := set(names) - set(library.names):
        raise ValueError(f"Unknown clips {sorted(unknown)}, expected some of {library.names}")
    if names != library.names:
        library = PenSpinMotionLibrary([PenSpinClip.load(directory / f"{name}.npz") for name in names], coupling_mode)
    if fixed_start_frame is not None and fixed_start_frame > library.lengths.min() - 2:
        raise ValueError(f"fixed_start_frame={fixed_start_frame} needs a successor in every selected clip")
    return library


def load_start_states(library: PenSpinMotionLibrary, path: Path | str | None = None) -> StartStates:
    """Recorded states from ``path``, in which a teacher holds the pen, or the poses of the clips."""
    return StartStates.from_clips(library) if path is None else StartStates.load(path, library)


def ensure_assets(coupling_mode: CouplingMode = "quartic") -> BuiltAssets:
    """Paths of the generated assets, built if missing. The quartic ones are those of ``build_assets.py``."""
    directory = paths.GENERATED_ASSET_DIR
    if coupling_mode != "quartic":
        directory = directory / coupling_mode
    built = BuiltAssets(*(directory / path.name for path in (paths.HAND_MJCF, paths.PEN_SCENE_MJCF, paths.HAND_URDF)))
    targets = (built.hand_mjcf, built.pen_scene_mjcf, built.hand_urdf)
    if not all(path.is_file() for path in targets):
        directory.mkdir(parents=True, exist_ok=True)
        # Vector environments start many processes at once. None of them may read a half-written file.
        with tempfile.TemporaryDirectory(dir=directory) as scratch:
            build_all(Path(scratch), coupling_mode=coupling_mode)
            for path in targets:
                os.replace(Path(scratch) / path.name, path)
    return built
