"""Synchronized 2x2 Multi-Axis 3D Evaluation & Comparison Grid CLI for ALLEX Pen-Spinning.

Evaluates ANY Blind Feel-to-Grasp FlashSAC / DAgger checkpoint — default 801D (H=32 dilated,
12 multi-scale taps x 60D + 81D current extras) or any custom history length ``60*H + 81`` (e.g.,
141D for H=1, 561D for H=8, 1041D for H=16), as well as ``zero`` and ``random`` baselines — across
a 4-command 3D suite (plus optional 5th ``Hold (0,0,0)`` metric or quadrant-4 Hold swap) on CPU
MuJoCo (zero GPU VRAM) via :class:`AllexReactiveGymEnv`.

Default 2x2 Quadrants
    1. ``CCW (+X)``:       ``(+2.50,  0.00,  0.00)`` rad/s
    2. ``CW (-X)``:        ``(-2.50,  0.00,  0.00)`` rad/s
    3. ``Tilted-A (20°)``: ``(+2.35, -0.60, -0.60)`` rad/s (aligned with ``synth_tilted_spin_ccw``)
    4. ``Tilted-B (20°)``: ``(+2.35, +0.60, -0.60)`` rad/s (aligned with ``synth_tilted_spin_ccw_pos``)

Outputs (written to ``<out>`` stem)
    - ``<out>.mp4`` (H.264 ``yuv420p``) and ``<out>.gif`` synchronized 2x2 comparison grid with
      live 3D commanded spin-axis arrow, per-quadrant banner, live telemetry HUD (``NET``,
      ``SPIN``, ``%max``, ``ω_cmd``, ``ω_act``, survival time, 15-joint torque bars), and
      ``[TERMINATED t=X.XXs]`` padding for early-ending quadrants.
    - ``<out>_metrics.json`` machine-readable per-axis, per-seed, and aggregated 3D metrics.
    - ``<out>_report.md`` Markdown quantitative evaluation report.

Examples::

    # Zero-action smoke test (CPU only, 0 GPU VRAM)
    CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu MUJOCO_GL=egl \\
      python \\
      scripts/eval_multi_axis_3d.py --mode zero --steps 100 --out docs/videos/multi_axis_zero

    # Evaluate an 801D Feel-to-Grasp Blind FlashSAC checkpoint across 3 seeds with 5th Hold metric
    CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu MUJOCO_GL=egl \\
      python \\
      scripts/eval_multi_axis_3d.py --mode checkpoint --checkpoint <run_dir> \\
      --num-seeds 3 --steps 500 --fps 50 --include-hold \\
      --out docs/videos/blind_multi_axis_grid
"""

from __future__ import annotations

import argparse
import ctypes.util
import json
import math
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from allex_pen_spin import paths
from allex_pen_spin.core import allex_hand as hand
from allex_pen_spin.core.blind_spec import (
    BLIND_ACTOR_CURRENT_DIM,
    BLIND_ACTOR_DEFAULT_OBS_DIM,
    BLIND_ACTOR_STEP_DIM,
    BLIND_DEFAULT_HISTORY_LEN,
    DEFAULT_BLIND_TASK,
    blind_actor_obs_dim,
    compute_transverse_ang_vel,
)
from allex_pen_spin.core.dr_spec import PenSpinDRSpec, resolve_dr_spec
from allex_pen_spin.training.tasks import HARDWARE_PRESETS
from allex_pen_spin.viz.hud import _load_font, draw_rollout_hud
from allex_pen_spin.viz.video import (
    make_comparison_grid,
    save_mp4_and_gif,
    vstack_frames,
)

MESA_EGL = Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json")

# Color palette (RGB)
_CYAN = (56, 189, 248)
_AMBER = (251, 191, 36)
_EMERALD = (52, 211, 153)
_VIOLET = (168, 85, 247)
_SLATE = (148, 163, 184)
_CORAL = (248, 113, 113)
_MASTER_BG = (11, 15, 22)
_BANNER_BG = (15, 21, 31)
_GRID_BG = (10, 14, 20)
_TEXT_MAIN = (244, 247, 252)
_TEXT_MUTED = (168, 182, 200)

_ACCENT_CYCLE: tuple[tuple[int, int, int], ...] = (_CYAN, _AMBER, _EMERALD, _VIOLET, _SLATE)

# 20-degree tilted axes matching scripts/generate_synthetic_clips.py scaled to 2.50 rad/s:
#   Tilted-A: (cos 20°, -sin 20°/√2, -sin 20°/√2) * 2.50 ≈ (+2.35, -0.60, -0.60)
#   Tilted-B: (cos 20°, +sin 20°/√2, -sin 20°/√2) * 2.50 ≈ (+2.35, +0.60, -0.60)
TILTED_A_OMEGA_CMD: tuple[float, float, float] = (2.35, -0.60, -0.60)
TILTED_B_OMEGA_CMD: tuple[float, float, float] = (2.35, 0.60, -0.60)
_TILT_25_RAD = math.radians(25.0)
# Unseen 25-degree tilted axis in the (-Y, +Z) quadrant (>= 25 deg from all canonical/synthetic axes).
UNSEEN_25DEG_OMEGA_CMD: tuple[float, float, float] = (
    round(2.50 * math.cos(_TILT_25_RAD), 4),
    round(-2.50 * math.sin(_TILT_25_RAD) / math.sqrt(2.0), 4),
    round(2.50 * math.sin(_TILT_25_RAD) / math.sqrt(2.0), 4),
)

PresetChoice = Literal["canonical", "unseen", "switch"]


def _unit_vec(v: Sequence[float]) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).ravel()
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 1e-12 else np.array((1.0, 0.0, 0.0), dtype=np.float64)


# All canonical & synthetic spin unit axes (both +/- hemispheres) excluded by >= 10 deg for unseen tests.
CANONICAL_SYNTHETIC_UNIT_AXES: np.ndarray = np.stack(
    (
        _unit_vec((1.0, 0.0, 0.0)),
        _unit_vec((-1.0, 0.0, 0.0)),
        _unit_vec(TILTED_A_OMEGA_CMD),
        -_unit_vec(TILTED_A_OMEGA_CMD),
        _unit_vec(TILTED_B_OMEGA_CMD),
        -_unit_vec(TILTED_B_OMEGA_CMD),
    ),
    axis=0,
)
CANONICAL_SYNTHETIC_UNIT_AXES.flags.writeable = False


def min_angular_separation_deg(vec: Sequence[float] | np.ndarray, ref_unit_axes: np.ndarray) -> float:
    """Smallest 3D angle in degrees between ``vec`` and every unit vector in ``ref_unit_axes (M, 3)``."""
    u = _unit_vec(vec)
    dots = np.clip(ref_unit_axes @ u, -1.0, 1.0)
    return float(np.min(np.degrees(np.arccos(dots))))


@dataclass(frozen=True)
class SwitchSchedule:
    """Dynamic mid-episode command schedule switching targets every ``switch_interval`` steps."""

    key: str
    label: str
    short_label: str
    phases: tuple[CommandSpec, ...]
    switch_interval: int = 200
    accent_rgb: tuple[int, int, int] = _CYAN
    description: str = ""

    def active_phase_index(self, step_1based: int) -> int:
        if self.switch_interval < 1 or len(self.phases) <= 1:
            return 0
        return min(max(0, step_1based - 1) // self.switch_interval, len(self.phases) - 1)

    def to_command_spec(self) -> CommandSpec:
        first = self.phases[0]
        return CommandSpec(
            key=self.key,
            label=self.label,
            short_label=self.short_label,
            omega_cmd=first.omega_cmd,
            accent_rgb=self.accent_rgb,
            description=self.description,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "short_label": self.short_label,
            "switch_interval_steps": self.switch_interval,
            "phases": [phase.to_dict() for phase in self.phases],
            "description": self.description,
        }


@dataclass(frozen=True)
class CommandSpec:
    """One fixed 3D angular-velocity evaluation target in ``R_Palm_Link`` frame."""

    key: str
    label: str
    short_label: str
    omega_cmd: tuple[float, float, float]
    accent_rgb: tuple[int, int, int] = _CYAN
    description: str = ""

    @property
    def speed_rad_s(self) -> float:
        return float(np.linalg.norm(np.asarray(self.omega_cmd, dtype=np.float64)))

    @property
    def is_hold(self) -> bool:
        return self.speed_rad_s < 1e-3

    @property
    def tilt_deg(self) -> float:
        spd = self.speed_rad_s
        if spd < 1e-6:
            return 0.0
        cos_t = np.clip(abs(self.omega_cmd[0]) / spd, 0.0, 1.0)
        return float(math.degrees(math.acos(cos_t)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "short_label": self.short_label,
            "omega_cmd_rad_s": [float(v) for v in self.omega_cmd],
            "speed_rad_s": self.speed_rad_s,
            "tilt_deg": self.tilt_deg,
            "is_hold": self.is_hold,
            "description": self.description,
        }


DEFAULT_QUADRANT_COMMANDS: tuple[CommandSpec, ...] = (
    CommandSpec(
        key="ccw_x",
        label="CCW (+X)",
        short_label="CCW +X",
        omega_cmd=(2.50, 0.00, 0.00),
        accent_rgb=_CYAN,
        description="Palm-normal counter-clockwise spin (+X)",
    ),
    CommandSpec(
        key="cw_x",
        label="CW (-X)",
        short_label="CW -X",
        omega_cmd=(-2.50, 0.00, 0.00),
        accent_rgb=_AMBER,
        description="Palm-normal clockwise spin (-X)",
    ),
    CommandSpec(
        key="tilted_a",
        label="Tilted-A (20°)",
        short_label="Tilted-A 20°",
        omega_cmd=TILTED_A_OMEGA_CMD,
        accent_rgb=_EMERALD,
        description="20-deg tilted axis aligned with synth_tilted_spin_ccw (cos 20°, -sin 20°/√2, -sin 20°/√2)",
    ),
    CommandSpec(
        key="tilted_b",
        label="Tilted-B (20°)",
        short_label="Tilted-B 20°",
        omega_cmd=TILTED_B_OMEGA_CMD,
        accent_rgb=_VIOLET,
        description="20-deg orthogonal opposite-Y tilted axis aligned with synth_tilted_spin_ccw_pos (cos 20°, +sin 20°/√2, -sin 20°/√2)",
    ),
)

HOLD_COMMAND = CommandSpec(
    key="hold",
    label="Hold (0,0,0)",
    short_label="Hold (0,0,0)",
    omega_cmd=(0.00, 0.00, 0.00),
    accent_rgb=_SLATE,
    description="Zero angular velocity stabilization hold",
)

UNSEEN_25DEG_COMMAND = CommandSpec(
    key="unseen_25deg",
    label="Unseen 25° Tilted",
    short_label="Unseen 25°",
    omega_cmd=UNSEEN_25DEG_OMEGA_CMD,
    accent_rgb=_VIOLET,
    description="Unseen 25-deg tilted axis (-Y, +Z quadrant), >= 25 deg from all canonical/synthetic axes",
)


def sample_unseen_3d_commands(
    count: int,
    *,
    seed: int = 2026,
    max_tilt_deg: float = 35.0,
    min_separation_deg: float = 10.0,
    speed_rad_s: float = 2.50,
    key_prefix: str = "unseen",
) -> tuple[CommandSpec, ...]:
    """Deterministically sample ``count`` unseen 3D spin axes inside the ``±max_tilt_deg`` cone.

    Every sampled axis is guaranteed to have at least ``min_separation_deg`` angular separation
    from all canonical/synthetic axes AND from every other sampled unseen axis.
    """
    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")
    if count == 0:
        return ()
    rng = np.random.default_rng(seed)
    cos_min = math.cos(math.radians(max_tilt_deg))
    accepted_units: list[np.ndarray] = []
    specs: list[CommandSpec] = []
    max_attempts = max(2000, count * 1000)

    for idx in range(count):
        sign = 1.0 if idx % 2 == 0 else -1.0
        chosen: np.ndarray | None = None
        for _ in range(max_attempts):
            cos_theta = float(rng.uniform(cos_min, 1.0))
            sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
            phi = float(rng.uniform(-math.pi, math.pi))
            cand = np.array(
                (sign * cos_theta, sin_theta * math.cos(phi), sin_theta * math.sin(phi)),
                dtype=np.float64,
            )
            cand /= float(np.linalg.norm(cand))
            if min_angular_separation_deg(cand, CANONICAL_SYNTHETIC_UNIT_AXES) < min_separation_deg:
                continue
            if accepted_units and min_angular_separation_deg(cand, np.stack(accepted_units, axis=0)) < min_separation_deg:
                continue
            chosen = cand
            break
        if chosen is None:
            raise RuntimeError(
                f"Failed to sample {count} unseen 3D axes with min_separation_deg={min_separation_deg} inside ±{max_tilt_deg} deg"
            )
        accepted_units.append(chosen)
        tilt = math.degrees(math.acos(np.clip(abs(float(chosen[0])), 0.0, 1.0)))
        sgn_tag = "+" if chosen[0] >= 0.0 else "-"
        omega = tuple(round(float(speed_rad_s * c), 4) for c in chosen)
        specs.append(
            CommandSpec(
                key=f"{key_prefix}_{idx + 1}",
                label=f"Unseen-{idx + 1} ({sgn_tag}{tilt:.1f}°)",
                short_label=f"Unseen-{idx + 1} ({sgn_tag}{tilt:.0f}°)",
                omega_cmd=omega,
                accent_rgb=_ACCENT_CYCLE[idx % len(_ACCENT_CYCLE)],
                description=(
                    f"Deterministic unseen random 3D axis (seed={seed}, tilt={tilt:.1f} deg, "
                    f">={min_separation_deg:.0f} deg from canonical/synthetic axes)"
                ),
            )
        )
    return tuple(specs)


def build_switch_schedules(switch_interval: int = 200) -> tuple[SwitchSchedule, ...]:
    """Return the 4 canonical mid-episode live target-switching schedules."""
    if switch_interval < 1:
        raise ValueError(f"switch_interval must be >= 1, got {switch_interval}")
    ccw, cw, tilted_a, tilted_b = DEFAULT_QUADRANT_COMMANDS
    return (
        SwitchSchedule(
            key="switch_ccw_cw",
            label="CCW (+X) → CW (-X)",
            short_label="CCW → CW",
            phases=(ccw, cw),
            switch_interval=switch_interval,
            accent_rgb=_CYAN,
            description="Live reversal from CCW (+2.5,0,0) to CW (-2.5,0,0) without reset",
        ),
        SwitchSchedule(
            key="switch_tilted_a_b",
            label="Tilted-A → Tilted-B",
            short_label="Tilt-A → Tilt-B",
            phases=(tilted_a, tilted_b),
            switch_interval=switch_interval,
            accent_rgb=_AMBER,
            description="Live 3D cone transition from Tilted-A (+2.35,-0.60,-0.60) to Tilted-B (+2.35,+0.60,-0.60)",
        ),
        SwitchSchedule(
            key="switch_ccw_hold_ccw",
            label="CCW → Hold → CCW",
            short_label="CCW → Hold → CCW",
            phases=(ccw, HOLD_COMMAND, ccw),
            switch_interval=switch_interval,
            accent_rgb=_EMERALD,
            description="Live stop-and-restart: CCW (+2.5,0,0) -> Hold (0,0,0) -> CCW (+2.5,0,0)",
        ),
        SwitchSchedule(
            key="switch_cw_unseen25",
            label="CW (-X) → Unseen 25°",
            short_label="CW → Unseen 25°",
            phases=(cw, UNSEEN_25DEG_COMMAND),
            switch_interval=switch_interval,
            accent_rgb=_VIOLET,
            description="Live transition from CW (-2.5,0,0) to unseen 25-deg tilted axis",
        ),
    )


def apply_live_omega_cmd(env: Any, omega_cmd: Sequence[float]) -> dict[str, np.ndarray] | None:
    """Update ``AllexReactiveGymEnv``'s target angular velocity mid-episode without resetting."""
    vec = np.asarray(omega_cmd, dtype=np.float32).reshape(3)
    setter = getattr(env, "set_omega_cmd", None)
    if callable(setter):
        setter(vec, lock=True)
    else:
        if hasattr(env, "commands") and hasattr(env.commands, "omega_cmd_palm"):
            env.commands.omega_cmd_palm[0] = vec
        if hasattr(env, "fixed_omega_cmd"):
            env.fixed_omega_cmd = (float(vec[0]), float(vec[1]), float(vec[2]))
        episode = getattr(env, "_episode", None)
        if episode is not None and getattr(episode, "state", None) is not None:
            episode.state = replace(episode.state, omega_cmd_palm=env.commands.omega_cmd_palm.copy(), target_spin_dir=None)
    observe = getattr(env, "_observe", None)
    return observe() if callable(observe) else None


# --- CPU-safe rendering & configuration helpers ---------------------------------------------------
def configure_cpu_rendering(renderer: str = "cpu") -> str:
    """Enforce strict CPU-only execution (zero GPU VRAM) before MuJoCo or JAX are initialized."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JAX_PLATFORMS"] = "cpu"
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")

    if renderer == "osmesa":
        os.environ["MUJOCO_GL"] = "osmesa"
        return "osmesa"

    if renderer == "cpu":
        if os.environ.get("MUJOCO_GL") == "osmesa" and ctypes.util.find_library("OSMesa"):
            return "osmesa"
        if MESA_EGL.is_file():
            os.environ["MUJOCO_GL"] = "egl"
            os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(MESA_EGL)
            os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
            os.environ.setdefault("EGL_LOG_LEVEL", "fatal")
            os.environ.setdefault("LP_NUM_THREADS", "4")
            return "egl(mesa-cpu)"
        if ctypes.util.find_library("OSMesa"):
            os.environ["MUJOCO_GL"] = "osmesa"
            return "osmesa"
        os.environ.setdefault("MUJOCO_GL", "egl")
        return os.environ["MUJOCO_GL"]

    os.environ.setdefault("MUJOCO_GL", "egl")
    return os.environ["MUJOCO_GL"]


def _optimize_cpu_software_render(env: Any) -> None:
    """Disable shadow maps and MSAA under CPU software rendering for faster crisp output."""
    model = getattr(env, "model", None)
    if model is None:
        return
    if hasattr(model, "light_castshadow"):
        model.light_castshadow[:] = 0
    if hasattr(model, "vis") and hasattr(model.vis, "quality"):
        model.vis.quality.offsamples = 0


def infer_history_len_from_actor_dim(
    actor_dim: int,
    *,
    explicit_history_len: int | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> int:
    """Infer Blind ``history_len`` from a Feel-to-Grasp FlashSAC checkpoint's actor input width.

    - ``801`` (default ``BLIND_ACTOR_DEFAULT_OBS_DIM``) -> ``32`` (12 multi-scale dilated taps x 60D + 81D)
    - ``60 * H + 81`` for ``H != 32`` (e.g., ``141`` -> ``1``, ``561`` -> ``8``, ``1041`` -> ``16``) -> ``H``
    """
    rem = actor_dim - BLIND_ACTOR_CURRENT_DIM
    if rem <= 0 or rem % BLIND_ACTOR_STEP_DIM != 0:
        raise ValueError(
            f"Cannot infer Blind history_len from actor_dim={actor_dim}. "
            f"Expected num_taps * {BLIND_ACTOR_STEP_DIM} + {BLIND_ACTOR_CURRENT_DIM} "
            f"({BLIND_ACTOR_DEFAULT_OBS_DIM} for default H={BLIND_DEFAULT_HISTORY_LEN}, {blind_actor_obs_dim(1)} for H=1)."
        )
    num_taps = rem // BLIND_ACTOR_STEP_DIM
    if explicit_history_len is not None:
        expected_dim = blind_actor_obs_dim(explicit_history_len)
        if actor_dim != expected_dim:
            raise ValueError(
                f"--history-len {explicit_history_len} expects actor_dim={expected_dim}, "
                f"but checkpoint has actor_dim={actor_dim}"
            )
        return int(explicit_history_len)
    if metadata is not None:
        meta_h = metadata.get("history")
        if isinstance(meta_h, int) and meta_h >= 1 and blind_actor_obs_dim(meta_h) == actor_dim:
            return meta_h
    if actor_dim == BLIND_ACTOR_DEFAULT_OBS_DIM:
        return BLIND_DEFAULT_HISTORY_LEN
    return num_taps


def _slugify(label: str) -> str:
    chars = [c.lower() if c.isalnum() else "_" for c in label]
    slug = "".join(chars).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug or "cmd"


def parse_commands_arg(raw_commands: Sequence[str] | None) -> tuple[CommandSpec, ...]:
    """Parse ``--commands`` entries into 4 :class:`CommandSpec` entries for the 2x2 grid.

    Accepted formats:
    - Four separate tokens: ``"CCW +X:2.5,0,0" "CW -X:-2.5,0,0" "Tilted-A:2.35,-0.6,-0.6" "Tilted-B:2.35,0.6,-0.6"``
    - Single semicolon-separated string: ``"2.5,0,0;-2.5,0,0;2.35,-0.6,-0.6;2.35,0.6,-0.6"``
    """
    if not raw_commands:
        return DEFAULT_QUADRANT_COMMANDS

    tokens: list[str] = []
    for item in raw_commands:
        for part in item.split(";"):
            part = part.strip()
            if part:
                tokens.append(part)

    if len(tokens) != 4:
        raise ValueError(
            f"--commands must specify exactly 4 quadrants for the 2x2 grid, got {len(tokens)}: {tokens}"
        )

    parsed: list[CommandSpec] = []
    used_keys: set[str] = set()
    for idx, token in enumerate(tokens):
        if ":" in token:
            label_part, vec_part = token.split(":", 1)
            label = label_part.strip()
        else:
            vec_part = token
            label = ""
        comps = [c.strip() for c in vec_part.split(",")]
        if len(comps) != 3:
            raise ValueError(f"Expected 3 comma-separated floats for command #{idx + 1}, got {token!r}")
        try:
            wx, wy, wz = (float(c) for c in comps)
        except ValueError as exc:
            raise ValueError(f"Invalid float in command #{idx + 1} ({token!r})") from exc
        if not all(math.isfinite(v) for v in (wx, wy, wz)):
            raise ValueError(f"Command #{idx + 1} contains non-finite value: {(wx, wy, wz)}")
        if not label:
            if math.hypot(wx, math.hypot(wy, wz)) < 1e-3:
                label = "Hold (0,0,0)"
            else:
                label = f"Cmd {idx + 1} ({wx:+.2f},{wy:+.2f},{wz:+.2f})"
        base_key = _slugify(label)
        key = base_key
        suffix = 2
        while key in used_keys:
            key = f"{base_key}_{suffix}"
            suffix += 1
        used_keys.add(key)
        parsed.append(
            CommandSpec(
                key=key,
                label=label,
                short_label=label,
                omega_cmd=(wx, wy, wz),
                accent_rgb=_ACCENT_CYCLE[idx % len(_ACCENT_CYCLE)],
                description=f"Custom command ({wx:+.2f}, {wy:+.2f}, {wz:+.2f}) rad/s",
            )
        )
    return tuple(parsed)


def build_command_suite(
    raw_commands: Sequence[str] | None = None,
    *,
    preset: PresetChoice = "canonical",
    unseen_seed: int = 2026,
    unseen_random_axes: int = 0,
    switch_interval: int = 200,
    include_hold: bool = False,
    swap_quadrant4_hold: bool = False,
) -> tuple[tuple[CommandSpec, ...], tuple[CommandSpec, ...]]:
    """Return ``(grid_commands_4, extra_commands)`` for video + quantitative evaluation."""
    if raw_commands:
        grid = list(parse_commands_arg(raw_commands))
    elif preset == "unseen":
        grid = list(sample_unseen_3d_commands(4, seed=unseen_seed))
    elif preset == "switch":
        grid = [sched.to_command_spec() for sched in build_switch_schedules(switch_interval)]
    else:
        grid = list(DEFAULT_QUADRANT_COMMANDS)
    if swap_quadrant4_hold and preset != "switch":
        grid[3] = HOLD_COMMAND

    extra: list[CommandSpec] = []
    if include_hold and not any(cmd.is_hold for cmd in grid):
        extra.append(HOLD_COMMAND)
    if unseen_random_axes > 0:
        extra_seed = unseen_seed if preset != "unseen" else unseen_seed + 1000
        key_prefix = "unseen_extra" if preset == "unseen" else "unseen"
        extra.extend(sample_unseen_3d_commands(unseen_random_axes, seed=extra_seed, key_prefix=key_prefix))
    return tuple(grid), tuple(extra)


# --- Pure step spin math & per-axis metrics -------------------------------------------------------
def compute_step_spin_metrics(
    pen_ang_vel_palm: Sequence[float] | np.ndarray,
    pen_axis_palm: Sequence[float] | np.ndarray,
    omega_cmd_palm: Sequence[float] | np.ndarray,
    *,
    dt: float = 0.02,
    speed_eps: float = 1e-3,
) -> dict[str, Any]:
    """Compute drill-proof 3D spin tracking metrics for a single step.

    Removes axial roll along ``pen_axis_palm`` so only true transverse pen rotation
    ``omega_perp`` contributes to signed progress and tracking accuracy.
    """
    ang_vel = np.asarray(pen_ang_vel_palm, dtype=np.float64).ravel()
    axis = np.asarray(pen_axis_palm, dtype=np.float64).ravel()
    cmd = np.asarray(omega_cmd_palm, dtype=np.float64).ravel()
    if ang_vel.shape != (3,) or axis.shape != (3,) or cmd.shape != (3,):
        raise ValueError("Expected 3D vectors for pen_ang_vel_palm, pen_axis_palm, and omega_cmd_palm")

    omega_perp = compute_transverse_ang_vel(ang_vel, axis)
    cmd_speed = float(np.linalg.norm(cmd))
    if cmd_speed > speed_eps:
        u_cmd = cmd / cmd_speed
        spin_rate_along_cmd = float(np.dot(omega_perp, u_cmd))
        signed_rev_delta = float(dt * spin_rate_along_cmd / math.tau)
    else:
        spin_rate_along_cmd = 0.0
        signed_rev_delta = 0.0

    omega_err_rad_s = float(np.linalg.norm(omega_perp - cmd))
    return {
        "omega_perp": omega_perp,
        "spin_rate_along_cmd": spin_rate_along_cmd,
        "signed_rev_delta": signed_rev_delta,
        "omega_err_rad_s": omega_err_rad_s,
    }


@dataclass
class AxisTrialMetrics:
    command_key: str
    label: str
    omega_cmd_rad_s: list[float]
    seed: int
    steps: int
    max_steps_budget: int
    survival_s: float
    terminated: bool
    truncated: bool
    termination_reason: str
    cum_reward: float
    mean_step_reward: float
    max_step_reward: float
    max_possible_return: float
    reward_frac_of_max: float
    return_frac_of_max: float
    signed_net_rev: float
    unsigned_spin_rev: float
    mean_spin_rate_rad_s: float
    mean_omega_err_rad_s: float
    mean_omega_perp_palm: list[float]
    peak_vel_ratio: float
    mean_abs_torque_norm: float
    mean_abs_torque_pct: float
    peak_abs_torque_norm: float
    switch_metrics: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _AxisTracker:
    spec: CommandSpec
    seed: int
    dt: float
    max_steps_budget: int
    max_step_reward: float
    max_possible_return: float
    schedule: SwitchSchedule | None = None
    phase_idx: int = 0
    steps: int = 0
    cum_reward: float = 0.0
    last_reward: float = 0.0
    terminated: bool = False
    truncated: bool = False
    status: str = "start"
    signed_net_rev: float = 0.0
    unsigned_spin_rev: float = 0.0
    spin_rates: list[float] = field(default_factory=list)
    omega_errs: list[float] = field(default_factory=list)
    omega_perps: list[np.ndarray] = field(default_factory=list)
    vel_ratios: list[float] = field(default_factory=list)
    torque_means: list[float] = field(default_factory=list)
    torque_peaks: list[float] = field(default_factory=list)
    step_phases: list[int] = field(default_factory=list)
    step_rewards: list[float] = field(default_factory=list)
    step_signed_rev_deltas: list[float] = field(default_factory=list)
    last_torque_norm: np.ndarray | None = None
    last_omega_perp: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    last_vel_ratio: float = 0.0
    frozen_panel: np.ndarray | None = None

    @property
    def active_spec(self) -> CommandSpec:
        if self.schedule is not None:
            return self.schedule.phases[self.phase_idx]
        return self.spec

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated

    @property
    def reward_frac_of_max(self) -> float:
        denom = max(1, self.steps) * self.max_step_reward
        return float(self.cum_reward / denom) if denom > 0.0 else 0.0

    @property
    def return_frac_of_max(self) -> float:
        return float(self.cum_reward / self.max_possible_return) if self.max_possible_return > 0.0 else 0.0

    def record_step(
        self,
        *,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: Mapping[str, Any],
        env: Any,
    ) -> None:
        self.steps += 1
        self.last_reward = float(reward)
        self.cum_reward += float(reward)
        self.terminated = bool(terminated)
        self.truncated = bool(truncated)

        # Read post-step state for torque + live 3D omega_perp visualization, while preferring
        # info's scored pre-event scalars so vanish/reappear events never skew step metrics.
        state = getattr(getattr(env, "_episode", None), "state", None)
        if state is None:
            state = env.get_state()

        active = self.active_spec
        step_math = compute_step_spin_metrics(
            state.pen_ang_vel_palm[0],
            state.pen_axis_palm[0],
            active.omega_cmd,
            dt=self.dt,
        )
        omega_perp = step_math["omega_perp"]
        spin_rate = 0.0 if active.is_hold else float(info.get("spin_rate_along_cmd", step_math["spin_rate_along_cmd"]))
        omega_err = float(info.get("omega_err_rad_s", step_math["omega_err_rad_s"]))
        vel_ratio = float(info.get("joint_vel_max_ratio", 0.0))
        pen_spin_rad = float(info.get("pen_spin_rad", 0.0))

        self.last_omega_perp = omega_perp
        self.last_vel_ratio = vel_ratio if math.isfinite(vel_ratio) else 0.0
        clean_spin = spin_rate if math.isfinite(spin_rate) else 0.0
        clean_err = omega_err if math.isfinite(omega_err) else 0.0
        rev_delta = (self.dt * clean_spin / math.tau) if not active.is_hold else 0.0
        self.spin_rates.append(clean_spin)
        self.omega_errs.append(clean_err)
        self.omega_perps.append(omega_perp)
        self.vel_ratios.append(self.last_vel_ratio)
        self.step_phases.append(self.phase_idx)
        self.step_rewards.append(float(reward))
        self.step_signed_rev_deltas.append(rev_delta)
        self.signed_net_rev += rev_delta
        if math.isfinite(pen_spin_rad):
            self.unsigned_spin_rev = max(self.unsigned_spin_rev, pen_spin_rad / math.tau)

        torque = getattr(state, "actuator_torque", None)
        if torque is not None:
            t_norm = np.asarray(torque, dtype=np.float64).reshape(-1, hand.NUM_ACTIVE)[0] / hand.EFFORT_LIMIT
            if np.isfinite(t_norm).all():
                self.last_torque_norm = t_norm
                self.torque_means.append(float(np.mean(np.abs(t_norm))))
                self.torque_peaks.append(float(np.max(np.abs(t_norm))))

        if self.done:
            conditions = getattr(env, "conditions", {}) or {}
            reason = next((name for name, flag in conditions.items() if bool(flag)), None)
            self.status = reason or ("terminated" if self.terminated else "time_out")
        else:
            self.status = "tracking"

    def _build_switch_metrics(self) -> dict[str, Any] | None:
        if self.schedule is None:
            return None
        sched = self.schedule
        interval = sched.switch_interval
        n_steps = self.steps
        indices_all = list(range(n_steps))

        def _slice_stats(idxs: Sequence[int]) -> dict[str, Any]:
            if not idxs:
                return {
                    "steps": 0,
                    "survival_s": 0.0,
                    "signed_net_rev": 0.0,
                    "mean_spin_rate_rad_s": 0.0,
                    "mean_omega_err_rad_s": 0.0,
                    "reward_frac_of_max": 0.0,
                }
            r_sum = sum(self.step_rewards[i] for i in idxs)
            denom = len(idxs) * self.max_step_reward
            return {
                "steps": len(idxs),
                "survival_s": float(len(idxs) * self.dt),
                "signed_net_rev": float(sum(self.step_signed_rev_deltas[i] for i in idxs)),
                "mean_spin_rate_rad_s": float(np.mean([self.spin_rates[i] for i in idxs])),
                "mean_omega_err_rad_s": float(np.mean([self.omega_errs[i] for i in idxs])),
                "reward_frac_of_max": float(r_sum / denom) if denom > 0.0 else 0.0,
            }

        pre_idxs = [i for i in indices_all if i < interval]
        post_idxs = [i for i in indices_all if i >= interval]
        phases_out = []
        for p_idx, phase_spec in enumerate(sched.phases):
            p_idxs = [i for i in indices_all if self.step_phases[i] == p_idx]
            phases_out.append(
                {
                    "phase_idx": p_idx,
                    "label": phase_spec.label,
                    "omega_cmd_rad_s": [float(v) for v in phase_spec.omega_cmd],
                    **_slice_stats(p_idxs),
                }
            )
        post_budget = max(0, self.max_steps_budget - interval)
        return {
            "switch_interval_steps": interval,
            "switch_times_s": [float((k + 1) * interval * self.dt) for k in range(len(sched.phases) - 1)],
            "survived_first_switch": bool(n_steps > interval),
            "post_switch_survival_s": float(len(post_idxs) * self.dt),
            "survived_full_post_switch": bool(not self.terminated and len(post_idxs) >= post_budget),
            "pre_switch": {
                "label": sched.phases[0].label,
                "omega_cmd_rad_s": [float(v) for v in sched.phases[0].omega_cmd],
                **_slice_stats(pre_idxs),
            },
            "post_switch": _slice_stats(post_idxs),
            "phases": phases_out,
        }

    def to_metrics(self) -> AxisTrialMetrics:
        mean_perp = (
            np.mean(np.stack(self.omega_perps, axis=0), axis=0).tolist()
            if self.omega_perps
            else [0.0, 0.0, 0.0]
        )
        mean_tq = float(np.mean(self.torque_means)) if self.torque_means else 0.0
        return AxisTrialMetrics(
            command_key=self.spec.key,
            label=self.spec.label,
            omega_cmd_rad_s=[float(v) for v in self.spec.omega_cmd],
            seed=self.seed,
            steps=self.steps,
            max_steps_budget=self.max_steps_budget,
            survival_s=float(self.steps * self.dt),
            terminated=self.terminated,
            truncated=self.truncated,
            termination_reason=self.status if self.done else "running",
            cum_reward=float(self.cum_reward),
            mean_step_reward=float(self.cum_reward / max(1, self.steps)),
            max_step_reward=float(self.max_step_reward),
            max_possible_return=float(self.max_possible_return),
            reward_frac_of_max=self.reward_frac_of_max,
            return_frac_of_max=self.return_frac_of_max,
            signed_net_rev=float(self.signed_net_rev),
            unsigned_spin_rev=float(self.unsigned_spin_rev),
            mean_spin_rate_rad_s=float(np.mean(self.spin_rates)) if self.spin_rates else 0.0,
            mean_omega_err_rad_s=float(np.mean(self.omega_errs)) if self.omega_errs else 0.0,
            mean_omega_perp_palm=[float(v) for v in mean_perp],
            peak_vel_ratio=float(np.max(self.vel_ratios)) if self.vel_ratios else 0.0,
            mean_abs_torque_norm=mean_tq,
            mean_abs_torque_pct=float(100.0 * mean_tq),
            peak_abs_torque_norm=float(np.max(self.torque_peaks)) if self.torque_peaks else 0.0,
            switch_metrics=self._build_switch_metrics(),
        )


# --- Visual rendering & 2x2 grid assembly ---------------------------------------------------------
def _prepend_panel_banner(
    frame: np.ndarray,
    *,
    quadrant_idx: int,
    spec: CommandSpec,
    live_omega_cmd: tuple[float, float, float] | None = None,
    title_override: str | None = None,
) -> np.ndarray:
    """Attach a crisp per-quadrant title banner above the HUD-annotated camera view."""
    h, w = frame.shape[:2]
    banner_h = max(36, min(48, h // 9))
    canvas = Image.new("RGB", (w, banner_h), _BANNER_BG)
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(max(13, min(17, w // 28)), "bold")
    f_sub = _load_font(max(10, min(12, w // 42)), "mono")

    # Left accent bar + bottom hairline
    draw.rectangle((0, 0, 5, banner_h), fill=spec.accent_rgb)
    draw.line((0, banner_h - 1, w, banner_h - 1), fill=(52, 68, 92), width=1)

    q_tag = f"Q{quadrant_idx + 1}"
    tb_tag = draw.textbbox((0, 0), q_tag, font=f_sub)
    tag_w = (tb_tag[2] - tb_tag[0]) + 10
    tag_h = (tb_tag[3] - tb_tag[1]) + 6
    tag_x0, tag_y0 = 12, (banner_h - tag_h) // 2
    draw.rounded_rectangle((tag_x0, tag_y0, tag_x0 + tag_w, tag_y0 + tag_h), radius=4, fill=spec.accent_rgb)
    draw.text((tag_x0 + 5, tag_y0 + 3 - tb_tag[1]), q_tag, fill=(10, 14, 20), font=f_sub)

    title_text = title_override or spec.short_label
    title_x = tag_x0 + tag_w + 10
    tb_t = draw.textbbox((0, 0), title_text, font=f_title)
    draw.text((title_x, (banner_h - (tb_t[3] - tb_t[1])) // 2 - tb_t[1]), title_text, fill=_TEXT_MAIN, font=f_title)

    wx, wy, wz = live_omega_cmd if live_omega_cmd is not None else spec.omega_cmd
    cmd_str = f"cmd=({wx:+.2f},{wy:+.2f},{wz:+.2f}) rad/s"
    tb_c = draw.textbbox((0, 0), cmd_str, font=f_sub)
    cw = tb_c[2] - tb_c[0]
    if title_x + (tb_t[2] - tb_t[0]) + 12 + cw <= w - 8:
        draw.text((w - 10 - cw, (banner_h - (tb_c[3] - tb_c[1])) // 2 - tb_c[1]), cmd_str, fill=_TEXT_MUTED, font=f_sub)

    return vstack_frames([np.asarray(canvas, dtype=np.uint8), frame], gap=0)


def _stamp_terminated_badge(
    panel: np.ndarray,
    *,
    survival_s: float,
    terminated: bool,
    reason: str,
) -> np.ndarray:
    """Dim a finished quadrant slightly and stamp ``[TERMINATED t=X.XXs]`` clearly."""
    h, w = panel.shape[:2]
    base = Image.fromarray(panel).convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (10, 14, 20, 88))
    draw = ImageDraw.Draw(overlay)

    tag = "TERMINATED" if terminated else "COMPLETED"
    main_text = f"[{tag} t={survival_s:.2f}s]"
    sub_text = f"reason: {reason}" if reason else ""

    f_main = _load_font(max(14, min(20, w // 22)), "bold")
    f_sub = _load_font(max(11, min(14, w // 32)), "mono")
    mb = draw.textbbox((0, 0), main_text, font=f_main)
    mw, mh = mb[2] - mb[0], mb[3] - mb[1]
    sb = draw.textbbox((0, 0), sub_text, font=f_sub) if sub_text else (0, 0, 0, 0)
    sw, sh = sb[2] - sb[0], sb[3] - sb[1]

    pad_x, pad_y = 14, 8
    box_w = max(mw, sw) + 2 * pad_x
    box_h = mh + (sh + 5 if sub_text else 0) + 2 * pad_y
    x0 = max(8, (w - box_w) // 2)
    y0 = max(44, (h - box_h) // 2)

    border_col = (*_CORAL, 240) if terminated else (*_EMERALD, 240)
    draw.rounded_rectangle(
        (x0, y0, x0 + box_w, y0 + box_h),
        radius=7,
        fill=(14, 19, 27, 232),
        outline=border_col,
        width=2,
    )
    draw.text(
        (x0 + (box_w - mw) // 2, y0 + pad_y - mb[1]),
        main_text,
        fill=(*_CORAL, 255) if terminated else (*_EMERALD, 255),
        font=f_main,
    )
    if sub_text:
        draw.text(
            (x0 + (box_w - sw) // 2, y0 + pad_y + mh + 5 - sb[1]),
            sub_text,
            fill=(*_TEXT_MUTED, 255),
            font=f_sub,
        )

    return np.asarray(Image.alpha_composite(base, overlay).convert("RGB"), dtype=np.uint8)


def _prepend_master_banner(
    grid: np.ndarray,
    *,
    title: str,
    subtitle: str,
    sim_time_s: float,
    trackers: Sequence[_AxisTracker],
) -> np.ndarray:
    """Attach a unified master title + synchronized live readout header above the 2x2 grid."""
    _, w = grid.shape[:2]
    banner_h = 54
    canvas = Image.new("RGB", (w, banner_h), _MASTER_BG)
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(max(15, min(20, w // 56)), "bold")
    f_sub = _load_font(max(11, min(13, w // 82)), "mono")

    draw.line((0, banner_h - 1, w, banner_h - 1), fill=(64, 102, 148), width=2)
    tb = draw.textbbox((0, 0), title, font=f_title)
    draw.text((14, 7 - tb[1]), title, fill=_TEXT_MAIN, font=f_title)

    time_str = f"t = {sim_time_s:5.2f}s"
    ttb = draw.textbbox((0, 0), time_str, font=f_title)
    draw.text((w - 14 - (ttb[2] - ttb[0]), 7 - ttb[1]), time_str, fill=_CYAN, font=f_title)

    live_parts = [
        f"{tr.spec.short_label}: NET {tr.signed_net_rev:+.2f}rev ({100.0 * tr.reward_frac_of_max:3.0f}%max)"
        for tr in trackers
    ]
    row2 = f"{subtitle}  |  " + "  ·  ".join(live_parts)
    if draw.textlength(row2, font=f_sub) > w - 28:
        row2 = "  |  ".join(
            f"{tr.spec.short_label} {tr.signed_net_rev:+.2f}r/{100.0 * tr.reward_frac_of_max:.0f}%"
            for tr in trackers
        )
    sb = draw.textbbox((0, 0), row2, font=f_sub)
    draw.text((14, 32 - sb[1]), row2, fill=_TEXT_MUTED, font=f_sub)

    return vstack_frames([np.asarray(canvas, dtype=np.uint8), grid], gap=0)


def _render_quadrant_frame(
    env: Any,
    tracker: _AxisTracker,
    quadrant_idx: int,
    *,
    show_terminated_pad: bool,
) -> np.ndarray:
    """Render one quadrant panel, padding cleanly with frozen final frame + badge if ended."""
    if tracker.frozen_panel is not None:
        if show_terminated_pad:
            return _stamp_terminated_badge(
                tracker.frozen_panel,
                survival_s=tracker.steps * tracker.dt,
                terminated=tracker.terminated,
                reason=tracker.status,
            )
        return tracker.frozen_panel

    raw = env.render()
    if raw is None:
        raise RuntimeError(f"AllexReactiveGymEnv.render() returned None for quadrant {tracker.spec.label!r}")
    frame = np.asarray(raw, dtype=np.uint8)
    active = tracker.active_spec
    hud_title = (
        f"{tracker.spec.short_label} [{active.short_label}]"
        if tracker.schedule is not None
        else tracker.spec.short_label
    )
    frame = draw_rollout_hud(
        frame,
        title=hud_title,
        step=tracker.steps,
        sim_time_s=tracker.steps * tracker.dt,
        reward=tracker.last_reward if tracker.steps > 0 else 0.0,
        cum_reward=tracker.cum_reward,
        reward_frac_of_max=tracker.reward_frac_of_max,
        spin_rev=tracker.unsigned_spin_rev,
        signed_spin_rev=tracker.signed_net_rev,
        max_vel_ratio=tracker.last_vel_ratio,
        omega_cmd=active.omega_cmd,
        omega_perp=tracker.last_omega_perp,
        status=tracker.status.upper(),
        torque_norm=tracker.last_torque_norm,
    )
    panel = _prepend_panel_banner(
        frame,
        quadrant_idx=quadrant_idx,
        spec=tracker.spec,
        live_omega_cmd=active.omega_cmd,
        title_override=hud_title if tracker.schedule is not None else None,
    )
    if tracker.done:
        tracker.frozen_panel = panel
        if show_terminated_pad:
            return _stamp_terminated_badge(
                panel,
                survival_s=tracker.steps * tracker.dt,
                terminated=tracker.terminated,
                reason=tracker.status,
            )
    return panel


# --- Environment & policy builders ----------------------------------------------------------------
def build_reactive_env(
    cmd_spec: CommandSpec,
    *,
    history_len: int,
    dr_spec: PenSpinDRSpec,
    max_steps: int,
    render_mode: str | None,
    camera: str,
    width: int,
    height: int,
    renderer: str,
) -> Any:
    """Instantiate :class:`AllexReactiveGymEnv` directly for one fixed 3D spin command."""
    from allex_pen_spin.backends.gym_env.reactive_env import AllexReactiveGymEnv

    dt = DEFAULT_BLIND_TASK.timing.control_dt
    task_spec = replace(
        DEFAULT_BLIND_TASK,
        timing=replace(DEFAULT_BLIND_TASK.timing, episode_length_s=float(max_steps) * dt),
    )
    env = AllexReactiveGymEnv(
        render_mode=render_mode,
        camera_name=camera,
        render_width=width,
        render_height=height,
        history_len=history_len,
        dr_spec=dr_spec,
        fixed_omega_cmd=cmd_spec.omega_cmd,
        obs_noise=False,
        pos_jitter_m=0.0,
        yaw_jitter_rad=0.0,
        show_spin_axis=True,
        init_grasp_pool=False,
        task_spec=task_spec,
    )
    if render_mode == "rgb_array" and renderer in ("cpu", "osmesa"):
        _optimize_cpu_software_render(env)
    return env


def build_policy(
    args: argparse.Namespace,
) -> tuple[Callable[[Any], np.ndarray], dict[str, Any], int]:
    """Build deterministic policy callable and resolve its history length."""
    if args.mode == "checkpoint":
        if not args.checkpoint:
            raise SystemExit("--checkpoint is required when --mode checkpoint is selected")
        from allex_pen_spin.viz.eval_policy import load_flashsac_policy

        policy = load_flashsac_policy(
            args.checkpoint,
            use_eval_snapshot=not args.no_eval_snapshot,
            backend=args.policy_backend,
            jax_baseline_root=args.jax_baseline_root,
        )
        history_len = infer_history_len_from_actor_dim(
            policy.actor_dim,
            explicit_history_len=args.history_len,
            metadata=policy.metadata,
        )
        policy_meta = {"mode": "checkpoint", **policy.metadata}
        return policy, policy_meta, history_len

    history_len = int(args.history_len if args.history_len is not None else BLIND_DEFAULT_HISTORY_LEN)

    if args.mode == "zero":
        zeros = np.zeros(hand.NUM_ACTIVE, dtype=np.float32)
        return (lambda _obs: zeros), {"mode": "zero"}, history_len

    if args.mode == "random":
        rng = np.random.default_rng(args.seed)
        return (
            lambda _obs: rng.uniform(-1.0, 1.0, size=(hand.NUM_ACTIVE,)).astype(np.float32)
        ), {"mode": "random", "seed": args.seed}, history_len

    raise ValueError(f"Unsupported mode: {args.mode!r}")


# --- Synchronized 2x2 grid runner & headless extra runner -----------------------------------------
def run_synchronized_grid_trial(
    envs: Sequence[Any],
    cmd_specs: Sequence[CommandSpec],
    policy_fn: Callable[[Any], np.ndarray],
    *,
    max_steps: int,
    seed: int,
    record_video: bool,
    fps: int,
    render_stride: int | None,
    master_title: str,
    master_subtitle: str,
    schedules: Sequence[SwitchSchedule | None] | None = None,
) -> tuple[list[AxisTrialMetrics], list[np.ndarray], float]:
    """Run all 4 quadrants in lockstep from the same ``seed`` and assemble synchronized 2x2 frames."""
    if len(envs) != 4 or len(cmd_specs) != 4:
        raise ValueError(f"Expected 4 quadrants, got {len(envs)} envs and {len(cmd_specs)} specs")
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")
    sched_list: list[SwitchSchedule | None] = list(schedules) if schedules is not None else [None] * 4
    if len(sched_list) != 4:
        raise ValueError(f"Expected 4 schedules, got {len(sched_list)}")

    obs_list: list[Any] = []
    trackers: list[_AxisTracker] = []
    dt = float(envs[0].task_spec.timing.control_dt)

    for env, spec, sched in zip(envs, cmd_specs, sched_list, strict=True):
        if sched is not None and hasattr(env, "fixed_omega_cmd"):
            env.fixed_omega_cmd = sched.phases[0].omega_cmd
        obs, _ = env.reset(seed=seed)
        obs_list.append(obs)
        trackers.append(
            _AxisTracker(
                spec=spec,
                seed=seed,
                dt=dt,
                max_steps_budget=max_steps,
                max_step_reward=float(env.max_step_reward),
                max_possible_return=float(env.max_step_reward * max_steps),
                schedule=sched,
                phase_idx=0,
            )
        )

    stride = render_stride if render_stride is not None else max(1, round((1.0 / dt) / max(1, fps)))
    effective_fps = max(1.0, (1.0 / dt) / stride) if render_stride is not None else float(fps)
    frames: list[np.ndarray] = []

    def _capture(step_idx: int) -> None:
        if not record_video:
            return
        any_alive = any(not tr.done for tr in trackers)
        panels: list[np.ndarray] = []
        for idx, (env, tr) in enumerate(zip(envs, trackers, strict=True)):
            # Stamp [TERMINATED t=...] whenever this quadrant terminated OR finished earlier than peers.
            show_pad = tr.done and (tr.terminated or any_alive)
            panels.append(_render_quadrant_frame(env, tr, idx, show_terminated_pad=show_pad))
        # Assemble exact 2x2 grid (top row: Q1|Q2, bottom row: Q3|Q4)
        grid = make_comparison_grid(panels, ncols=2, gap=6, bg=_GRID_BG)
        grid = _prepend_master_banner(
            grid,
            title=master_title,
            subtitle=master_subtitle,
            sim_time_s=step_idx * dt,
            trackers=trackers,
        )
        frames.append(grid)

    _capture(0)

    for step_idx in range(1, max_steps + 1):
        if all(tr.done for tr in trackers):
            break

        just_finished = False
        just_switched = False
        for idx, (env, tr) in enumerate(zip(envs, trackers, strict=True)):
            if tr.done:
                continue
            action = np.asarray(policy_fn(obs_list[idx]), dtype=np.float32)
            obs, reward, terminated, truncated, info = env.step(action)
            obs_list[idx] = obs
            tr.record_step(
                reward=float(reward),
                terminated=bool(terminated),
                truncated=bool(truncated),
                info=info,
                env=env,
            )
            if tr.done:
                just_finished = True
            elif tr.schedule is not None and step_idx < max_steps:
                next_phase = tr.schedule.active_phase_index(step_idx + 1)
                if next_phase != tr.phase_idx:
                    tr.phase_idx = next_phase
                    updated_obs = apply_live_omega_cmd(env, tr.active_spec.omega_cmd)
                    if updated_obs is not None:
                        obs_list[idx] = updated_obs
                    just_switched = True

        if record_video and (step_idx % stride == 0 or just_finished or just_switched or step_idx == max_steps):
            _capture(step_idx)

    if record_video and frames:
        hold_frames = max(4, min(25, round(0.5 * effective_fps)))
        frames.extend([frames[-1]] * hold_frames)

    return [tr.to_metrics() for tr in trackers], frames, effective_fps


def run_headless_axis_trial(
    env: Any,
    spec: CommandSpec,
    policy_fn: Callable[[Any], np.ndarray],
    *,
    max_steps: int,
    seed: int,
    schedule: SwitchSchedule | None = None,
) -> AxisTrialMetrics:
    """Execute one headless evaluation rollout for a single command or live switch schedule."""
    dt = float(env.task_spec.timing.control_dt)
    if schedule is not None and hasattr(env, "fixed_omega_cmd"):
        env.fixed_omega_cmd = schedule.phases[0].omega_cmd
    obs, _ = env.reset(seed=seed)
    tracker = _AxisTracker(
        spec=spec,
        seed=seed,
        dt=dt,
        max_steps_budget=max_steps,
        max_step_reward=float(env.max_step_reward),
        max_possible_return=float(env.max_step_reward * max_steps),
        schedule=schedule,
        phase_idx=0,
    )
    for step_idx in range(1, max_steps + 1):
        if tracker.done:
            break
        action = np.asarray(policy_fn(obs), dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        tracker.record_step(
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
            info=info,
            env=env,
        )
        if not tracker.done and schedule is not None and step_idx < max_steps:
            next_phase = schedule.active_phase_index(step_idx + 1)
            if next_phase != tracker.phase_idx:
                tracker.phase_idx = next_phase
                updated_obs = apply_live_omega_cmd(env, tracker.active_spec.omega_cmd)
                if updated_obs is not None:
                    obs = updated_obs
    return tracker.to_metrics()


# --- Aggregation & Markdown reporting -------------------------------------------------------------
def aggregate_axis_trials(trials: Sequence[AxisTrialMetrics]) -> dict[str, Any]:
    """Compute mean/std/min/max across seeds for one command."""
    if not trials:
        raise ValueError("trials must be non-empty")
    scalar_fields = (
        "steps",
        "survival_s",
        "cum_reward",
        "reward_frac_of_max",
        "return_frac_of_max",
        "signed_net_rev",
        "unsigned_spin_rev",
        "mean_spin_rate_rad_s",
        "mean_omega_err_rad_s",
        "peak_vel_ratio",
        "mean_abs_torque_norm",
        "mean_abs_torque_pct",
        "peak_abs_torque_norm",
    )
    first = trials[0]
    agg: dict[str, Any] = {
        "command_key": first.command_key,
        "label": first.label,
        "omega_cmd_rad_s": list(first.omega_cmd_rad_s),
        "num_seeds": len(trials),
        "completed_count": sum(1 for t in trials if not t.terminated),
        "terminated_count": sum(1 for t in trials if t.terminated),
        "survival_rate": float(sum(1 for t in trials if not t.terminated) / len(trials)),
    }
    for fname in scalar_fields:
        vals = [float(getattr(t, fname)) for t in trials]
        agg[fname] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
    perps = np.asarray([t.mean_omega_perp_palm for t in trials], dtype=np.float64)
    agg["mean_omega_perp_palm"] = [float(v) for v in perps.mean(axis=0)]

    if all(t.switch_metrics is not None for t in trials):
        sw_list = [t.switch_metrics for t in trials if t.switch_metrics is not None]

        def _agg_sub(section: str, key: str) -> dict[str, float]:
            vals = [float(sw[section][key]) for sw in sw_list]
            return {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }

        num_phases = len(sw_list[0]["phases"])
        phase_aggs = []
        for p_idx in range(num_phases):
            p0 = sw_list[0]["phases"][p_idx]
            p_agg: dict[str, Any] = {
                "phase_idx": p_idx,
                "label": p0["label"],
                "omega_cmd_rad_s": list(p0["omega_cmd_rad_s"]),
            }
            for k in ("steps", "survival_s", "signed_net_rev", "mean_spin_rate_rad_s", "mean_omega_err_rad_s", "reward_frac_of_max"):
                vals = [float(sw["phases"][p_idx][k]) for sw in sw_list]
                p_agg[k] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                }
            phase_aggs.append(p_agg)

        agg["switch_summary"] = {
            "switch_interval_steps": sw_list[0]["switch_interval_steps"],
            "switch_times_s": list(sw_list[0]["switch_times_s"]),
            "survived_first_switch_rate": float(np.mean([1.0 if sw["survived_first_switch"] else 0.0 for sw in sw_list])),
            "survived_full_post_switch_rate": float(np.mean([1.0 if sw["survived_full_post_switch"] else 0.0 for sw in sw_list])),
            "pre_switch": {
                "label": sw_list[0]["pre_switch"]["label"],
                "omega_cmd_rad_s": list(sw_list[0]["pre_switch"]["omega_cmd_rad_s"]),
                **{k: _agg_sub("pre_switch", k) for k in ("steps", "survival_s", "signed_net_rev", "mean_spin_rate_rad_s", "mean_omega_err_rad_s", "reward_frac_of_max")},
            },
            "post_switch": {
                k: _agg_sub("post_switch", k)
                for k in ("steps", "survival_s", "signed_net_rev", "mean_spin_rate_rad_s", "mean_omega_err_rad_s", "reward_frac_of_max")
            },
            "phases": phase_aggs,
        }
    return agg


def build_overall_summary(per_command_agg: Mapping[str, dict[str, Any]], grid_keys: Sequence[str]) -> dict[str, Any]:
    """Summarize performance across the 4 grid quadrants (and all evaluated commands)."""
    grid_rows = [per_command_agg[k] for k in grid_keys]
    spin_rows = [r for r in grid_rows if float(np.linalg.norm(r["omega_cmd_rad_s"])) > 1e-3]

    def _avg(rows: Sequence[dict[str, Any]], key: str) -> float:
        return float(np.mean([r[key]["mean"] for r in rows])) if rows else 0.0

    return {
        "grid_command_keys": list(grid_keys),
        "mean_survival_s": _avg(grid_rows, "survival_s"),
        "mean_reward_frac_of_max": _avg(grid_rows, "reward_frac_of_max"),
        "mean_return_frac_of_max": _avg(grid_rows, "return_frac_of_max"),
        "mean_signed_net_rev_spin_axes": _avg(spin_rows, "signed_net_rev"),
        "mean_unsigned_spin_rev_spin_axes": _avg(spin_rows, "unsigned_spin_rev"),
        "mean_spin_rate_rad_s_spin_axes": _avg(spin_rows, "mean_spin_rate_rad_s"),
        "mean_omega_err_rad_s": _avg(grid_rows, "mean_omega_err_rad_s"),
        "peak_vel_ratio_max": float(max(r["peak_vel_ratio"]["max"] for r in grid_rows)) if grid_rows else 0.0,
        "mean_abs_torque_pct": _avg(grid_rows, "mean_abs_torque_pct"),
    }


def render_markdown_report(payload: Mapping[str, Any]) -> str:
    """Format a stakeholder-readable Markdown summary table from the JSON metrics payload."""
    cfg = payload["config"]
    per_cmd = payload["per_command"]
    overall = payload["overall_grid_summary"]
    grid_keys = payload["grid_command_keys"]
    extra_keys = payload["extra_command_keys"]

    lines: list[str] = [
        f"# {cfg['title']}",
        "",
        "## Evaluation Configuration",
        "",
        f"- **Policy mode**: `{cfg['policy']['mode']}`"
        + (f" (`{cfg['checkpoint']}`)" if cfg.get("checkpoint") else ""),
        f"- **Preset**: `{cfg.get('preset', 'canonical')}`"
        + (f" (`switch_interval={cfg['switch_interval']}` steps)" if cfg.get("preset") == "switch" else "")
        + (f" (`unseen_seed={cfg['unseen_seed']}`)" if cfg.get("preset") == "unseen" or cfg.get("unseen_random_axes", 0) > 0 else ""),
        f"- **Observation history**: `H={cfg['history_len']}`",
        f"- **Hardware**: `{cfg['hardware']}` (`obs_noise=False`, `pos_jitter=0`, `yaw_jitter=0`)",
        (f"- **Horizon**: `{cfg['steps']}` steps (`{cfg['steps'] * cfg['control_dt']:.2f} s` at `{1.0 / cfg['control_dt']:.0f} Hz`), "
        f"**Seeds**: `{cfg['num_seeds']}` (`{cfg['seeds']}`)"),
        f"- **Renderer**: `{cfg['renderer_effective']}` (CPU only, 0 GPU VRAM)",
        (f"- **Artifacts**: `{Path(payload['outputs']['mp4']).name}`, `{Path(payload['outputs']['gif']).name}`, "
        f"`{Path(payload['outputs']['metrics_json']).name}`"),
        "",
        "## Per-Axis 3D Performance Summary",
        "",
        "| Command | ω_cmd (rad/s) | Survival (s) | NET rev | SPIN rev | Mean ω_axis (rad/s) | 3D Err ‖ω⊥−ω_cmd‖ (rad/s) | Step %max | Return %max | Peak Vel (×URDF) | Mean Torque (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    def _fmt_ms(entry: Mapping[str, float], fmt: str, num_seeds: int) -> str:
        mean_v = entry["mean"]
        if num_seeds > 1:
            return f"{mean_v:{fmt}} ± {entry['std']:{fmt.lstrip('+')}}"
        return f"{mean_v:{fmt}}"

    all_keys = list(grid_keys) + list(extra_keys)
    n_seeds = int(cfg["num_seeds"])
    for key in all_keys:
        row = per_cmd[key]
        wx, wy, wz = row["omega_cmd_rad_s"]
        tag = f"Q{grid_keys.index(key) + 1} · {row['label']}" if key in grid_keys else f"Extra · {row['label']}"
        lines.append(
            f"| {tag} "
            f"| `({wx:+.2f}, {wy:+.2f}, {wz:+.2f})` "
            f"| {_fmt_ms(row['survival_s'], '.2f', n_seeds)} "
            f"| {_fmt_ms(row['signed_net_rev'], '+.2f', n_seeds)} "
            f"| {_fmt_ms(row['unsigned_spin_rev'], '.2f', n_seeds)} "
            f"| {_fmt_ms(row['mean_spin_rate_rad_s'], '+.2f', n_seeds)} "
            f"| {_fmt_ms(row['mean_omega_err_rad_s'], '.2f', n_seeds)} "
            f"| {100.0 * row['reward_frac_of_max']['mean']:.1f}% "
            f"| {100.0 * row['return_frac_of_max']['mean']:.1f}% "
            f"| {row['peak_vel_ratio']['max']:.2f}× "
            f"| {row['mean_abs_torque_pct']['mean']:.1f}% |"
        )

    switch_keys = [k for k in grid_keys if "switch_summary" in per_cmd[k]]
    if switch_keys:
        lines.extend(
            [
                "",
                "## Mid-Episode Live Switch Analysis (Pre-Switch vs Post-Switch)",
                "",
                "| Schedule | Pre-Switch NET rev | Pre-Switch 3D Err | Post-Switch Survival (s) | Post-Switch NET rev | Post-Switch 3D Err | Survived Switch |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for key in switch_keys:
            row = per_cmd[key]
            sw = row["switch_summary"]
            pre, post = sw["pre_switch"], sw["post_switch"]
            lines.append(
                f"| Q{grid_keys.index(key) + 1} · {row['label']} "
                f"| {_fmt_ms(pre['signed_net_rev'], '+.2f', n_seeds)} "
                f"| {_fmt_ms(pre['mean_omega_err_rad_s'], '.2f', n_seeds)} "
                f"| {_fmt_ms(post['survival_s'], '.2f', n_seeds)} "
                f"| {_fmt_ms(post['signed_net_rev'], '+.2f', n_seeds)} "
                f"| {_fmt_ms(post['mean_omega_err_rad_s'], '.2f', n_seeds)} "
                f"| {100.0 * sw['survived_first_switch_rate']:.0f}% |"
            )

    unseen_summary = payload.get("unseen_axes_summary")
    if unseen_summary:
        lines.extend(
            [
                "",
                f"## Unseen Random 3D Axes Summary ({len(unseen_summary['grid_command_keys'])} axes, seed={cfg['unseen_seed']})",
                "",
                f"- **Mean survival**: `{unseen_summary['mean_survival_s']:.2f} s`",
                (f"- **Mean signed NET spin**: `{unseen_summary['mean_signed_net_rev_spin_axes']:+.2f} rev` "
                f"(mean ω_axis `{unseen_summary['mean_spin_rate_rad_s_spin_axes']:+.2f} rad/s`)"),
                f"- **Mean 3D velocity error `‖ω⊥ − ω_cmd‖`**: `{unseen_summary['mean_omega_err_rad_s']:.2f} rad/s`",
                f"- **Mean step quality**: `{100.0 * unseen_summary['mean_reward_frac_of_max']:.1f}%max`",
            ]
        )

    lines.extend(
        [
            "",
            "## 2×2 Grid Aggregate",
            "",
            f"- **Mean survival**: `{overall['mean_survival_s']:.2f} s`",
            (f"- **Mean signed NET spin (spin axes)**: `{overall['mean_signed_net_rev_spin_axes']:+.2f} rev` "
            f"(unsigned SPIN `{overall['mean_unsigned_spin_rev_spin_axes']:.2f} rev`, "
            f"mean ω_axis `{overall['mean_spin_rate_rad_s_spin_axes']:+.2f} rad/s`)"),
            f"- **Mean 3D velocity error `‖ω⊥ − ω_cmd‖`**: `{overall['mean_omega_err_rad_s']:.2f} rad/s`",
            (f"- **Mean step quality**: `{100.0 * overall['mean_reward_frac_of_max']:.1f}%max` "
            f"(budget return `{100.0 * overall['mean_return_frac_of_max']:.1f}%max`)"),
            f"- **Peak URDF speed ratio (max across grid)**: `{overall['peak_vel_ratio_max']:.2f}×`",
            f"- **Mean actuator torque**: `{overall['mean_abs_torque_pct']:.1f}%`",
            "",
        ]
    )
    return "\n".join(lines)


# --- CLI argument parsing & entrypoint ------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--mode",
        choices=("checkpoint", "zero", "random"),
        default="checkpoint",
        help="Policy source for the 4-axis evaluation (default: checkpoint)",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="jax-baseline FlashSAC run dir or params/ dir")
    parser.add_argument(
        "--preset",
        choices=("canonical", "unseen", "switch"),
        default="canonical",
        help="2x2 suite preset: canonical (4 axes), unseen (4 random 3D axes >=10 deg from canonical), or switch (live mid-episode transitions)",
    )
    parser.add_argument(
        "--unseen-seed",
        type=int,
        default=2026,
        help="Deterministic seed for sampling unseen random 3D axes (default: 2026)",
    )
    parser.add_argument(
        "--switch-interval",
        type=int,
        default=200,
        help="Control steps between live mid-episode target switches in --preset switch (default: 200 = 4.0s)",
    )
    parser.add_argument(
        "--unseen-random-axes",
        type=int,
        default=0,
        help="Optional extra number of deterministic unseen random 3D axes to evaluate and append to JSON/Markdown",
    )
    parser.add_argument(
        "--history-len",
        type=int,
        default=None,
        help=f"Blind proprioceptive history length H (default: auto-inferred for checkpoints, {BLIND_DEFAULT_HISTORY_LEN} = {BLIND_ACTOR_DEFAULT_OBS_DIM}D dilated for zero/random)",
    )
    parser.add_argument(
        "--hardware",
        choices=HARDWARE_PRESETS,
        default="nominal",
        help="Fixed hand parameters for every rollout",
    )
    parser.add_argument(
        "--commands",
        nargs="+",
        default=None,
        help="Optional 4 custom quadrant commands ('Label:wx,wy,wz' or 'wx,wy,wz', or semicolon-separated string)",
    )
    parser.add_argument(
        "--include-hold",
        action="store_true",
        help="Also evaluate a 5th Hold (0,0,0) command in the JSON and Markdown report",
    )
    parser.add_argument(
        "--swap-quadrant4-hold",
        action="store_true",
        help="Replace quadrant 4 (Tilted-B 20°) in the 2x2 grid with Hold (0,0,0)",
    )
    parser.add_argument("--steps", type=int, default=500, help="Max control steps per rollout (default: 500 = 10.0s)")
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=1,
        help="Number of seeds to evaluate (records seed 0 video, aggregates metrics across all seeds)",
    )
    parser.add_argument("--seed", type=int, default=0, help="Starting seed (seeds = seed .. seed + num_seeds - 1)")
    parser.add_argument("--fps", type=int, default=50, help="Output video/GIF framerate (default: 50)")
    parser.add_argument("--render-stride", type=int, default=None, help="Optional explicit control-step render stride")
    parser.add_argument("--camera", type=str, default="demo", help="MuJoCo camera name (default: demo)")
    parser.add_argument("--width", type=int, default=480, help="Per-quadrant render width (default: 480)")
    parser.add_argument("--height", type=int, default=360, help="Per-quadrant render height (default: 360)")
    parser.add_argument("--gif-scale", type=float, default=0.65, help="GIF spatial downscale factor (default: 0.65)")
    parser.add_argument("--max-gif-frames", type=int, default=200, help="Max frames encoded into GIF (default: 200)")
    parser.add_argument(
        "--renderer",
        choices=("cpu", "osmesa", "egl"),
        default="cpu",
        help="MuJoCo OpenGL backend (default: cpu = Mesa software EGL, 0 GPU VRAM)",
    )
    parser.add_argument(
        "--policy-backend",
        choices=("numpy", "flax"),
        default="numpy",
        help="FlashSAC inference backend (default: numpy for zero GPU VRAM overhead)",
    )
    parser.add_argument(
        "--no-eval-snapshot",
        action="store_true",
        help="Use live training policy_params instead of eval_snapshot",
    )
    parser.add_argument("--jax-baseline-root", type=Path, default=None, help="Optional path to jax-baseline repo")
    parser.add_argument("--title", type=str, default=None, help="Custom master video/report title")
    parser.add_argument(
        "--out",
        type=Path,
        default=paths.DOCS_DIR / "videos" / "multi_axis_3d_eval",
        help="Output stem (writes <out>.mp4, <out>.gif, <out>_metrics.json, <out>_report.md)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.steps < 1:
        raise SystemExit("--steps must be >= 1")
    if args.num_seeds < 1:
        raise SystemExit("--num-seeds must be >= 1")
    if args.switch_interval < 1:
        raise SystemExit("--switch-interval must be >= 1")
    if args.unseen_random_axes < 0:
        raise SystemExit("--unseen-random-axes must be >= 0")

    effective_renderer = configure_cpu_rendering(args.renderer)
    grid_schedules: tuple[SwitchSchedule | None, ...] = (
        build_switch_schedules(args.switch_interval)
        if args.preset == "switch" and not args.commands
        else (None, None, None, None)
    )
    grid_cmds, extra_cmds = build_command_suite(
        args.commands,
        preset=args.preset,
        unseen_seed=args.unseen_seed,
        unseen_random_axes=args.unseen_random_axes,
        switch_interval=args.switch_interval,
        include_hold=args.include_hold,
        swap_quadrant4_hold=args.swap_quadrant4_hold,
    )
    all_cmds = (*grid_cmds, *extra_cmds)
    schedule_by_key: dict[str, SwitchSchedule | None] = {
        cmd.key: sched for cmd, sched in zip(grid_cmds, grid_schedules, strict=True)
    }

    policy_fn, policy_meta, history_len = build_policy(args)
    dr_spec = resolve_dr_spec(args.hardware)

    seeds = [args.seed + i for i in range(args.num_seeds)]
    preset_tag = "" if args.preset == "canonical" else f" · {args.preset.upper()}"
    default_title = f"ALLEX 2×2 Multi-Axis 3D Evaluation [BLIND H={history_len} | {args.mode}{preset_tag}]"
    master_title = args.title or default_title
    master_subtitle = f"blind H={history_len} · hardware={args.hardware} · preset={args.preset}"

    trials_by_key: dict[str, list[AxisTrialMetrics]] = {cmd.key: [] for cmd in all_cmds}
    video_frames: list[np.ndarray] = []
    effective_fps = float(args.fps)

    # Seed 0 (first seed): render synchronized 2x2 grid video across the 4 quadrants.
    grid_envs_render = [
        build_reactive_env(
            cmd,
            history_len=history_len,
            dr_spec=dr_spec,
            max_steps=args.steps,
            render_mode="rgb_array",
            camera=args.camera,
            width=args.width,
            height=args.height,
            renderer=args.renderer,
        )
        for cmd in grid_cmds
    ]
    try:
        seed0_grid_metrics, video_frames, effective_fps = run_synchronized_grid_trial(
            grid_envs_render,
            grid_cmds,
            policy_fn,
            max_steps=args.steps,
            seed=seeds[0],
            record_video=True,
            fps=args.fps,
            render_stride=args.render_stride,
            master_title=master_title,
            master_subtitle=master_subtitle,
            schedules=grid_schedules,
        )
        for m in seed0_grid_metrics:
            trials_by_key[m.command_key].append(m)
    finally:
        for env in grid_envs_render:
            env.close()

    # Remaining seeds for the 4 grid quadrants (headless for fast CPU throughput) + extra commands (Hold, unseen axes).
    headless_cmds = list(extra_cmds) if len(seeds) == 1 else list(all_cmds)
    for cmd in headless_cmds:
        seed_subset = seeds if cmd in extra_cmds else seeds[1:]
        if not seed_subset:
            continue
        env = build_reactive_env(
            cmd,
            history_len=history_len,
            dr_spec=dr_spec,
            max_steps=args.steps,
            render_mode=None,
            camera=args.camera,
            width=args.width,
            height=args.height,
            renderer=args.renderer,
        )
        try:
            for s in seed_subset:
                m = run_headless_axis_trial(
                    env,
                    cmd,
                    policy_fn,
                    max_steps=args.steps,
                    seed=s,
                    schedule=schedule_by_key.get(cmd.key),
                )
                trials_by_key[cmd.key].append(m)
        finally:
            env.close()

    # Save 2x2 MP4 + GIF + JSON + Markdown report
    out_stem = args.out
    if out_stem.suffix.lower() in {".mp4", ".gif"}:
        out_stem = out_stem.with_suffix("")
    out_stem.parent.mkdir(parents=True, exist_ok=True)

    mp4_path, gif_path = save_mp4_and_gif(
        video_frames,
        out_stem,
        fps=effective_fps,
        gif_scale=args.gif_scale,
        max_gif_frames=args.max_gif_frames,
    )
    metrics_json_path = out_stem.with_name(out_stem.name + "_metrics.json")
    report_md_path = out_stem.with_name(out_stem.name + "_report.md")

    per_command_agg = {cmd.key: aggregate_axis_trials(trials_by_key[cmd.key]) for cmd in all_cmds}
    grid_keys = [cmd.key for cmd in grid_cmds]
    extra_keys = [cmd.key for cmd in extra_cmds]
    overall_summary = build_overall_summary(per_command_agg, grid_keys)

    unseen_extra_keys = [cmd.key for cmd in extra_cmds if cmd.key.startswith("unseen")]
    unseen_keys = unseen_extra_keys if unseen_extra_keys else (grid_keys if args.preset == "unseen" and not args.commands else [])
    unseen_summary = build_overall_summary(per_command_agg, unseen_keys) if unseen_keys else None

    payload: dict[str, Any] = {
        "schema": "allex_multi_axis_3d_eval:1",
        "config": {
            "title": master_title,
            "policy": policy_meta,
            "checkpoint": str(args.checkpoint) if args.checkpoint else None,
            "preset": args.preset,
            "unseen_seed": args.unseen_seed,
            "switch_interval": args.switch_interval,
            "unseen_random_axes": args.unseen_random_axes,
            "history_len": history_len,
            "hardware": args.hardware,
            "steps": args.steps,
            "control_dt": float(DEFAULT_BLIND_TASK.timing.control_dt),
            "num_seeds": args.num_seeds,
            "seeds": seeds,
            "fps": effective_fps,
            "width": args.width,
            "height": args.height,
            "camera": args.camera,
            "renderer_effective": effective_renderer,
            "include_hold": args.include_hold,
            "swap_quadrant4_hold": args.swap_quadrant4_hold,
        },
        "commands": [cmd.to_dict() for cmd in all_cmds],
        "switch_schedules": [s.to_dict() for s in grid_schedules if s is not None],
        "grid_command_keys": grid_keys,
        "extra_command_keys": extra_keys,
        "per_command": per_command_agg,
        "overall_grid_summary": overall_summary,
        "unseen_axes_summary": unseen_summary,
        "trials": {key: [t.to_dict() for t in trials] for key, trials in trials_by_key.items()},
        "outputs": {
            "mp4": str(mp4_path),
            "gif": str(gif_path),
            "metrics_json": str(metrics_json_path),
            "report_md": str(report_md_path),
            "num_video_frames": len(video_frames),
            "video_resolution": [int(video_frames[0].shape[1]), int(video_frames[0].shape[0])],
        },
    }

    metrics_json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    report_md = render_markdown_report(payload)
    report_md_path.write_text(report_md, encoding="utf-8")

    print(report_md)
    print(f"MP4:    {mp4_path} ({mp4_path.stat().st_size / 1024:.1f} KB)")
    print(f"GIF:    {gif_path} ({gif_path.stat().st_size / 1024:.1f} KB)")
    print(f"JSON:   {metrics_json_path}")
    print(f"REPORT: {report_md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
