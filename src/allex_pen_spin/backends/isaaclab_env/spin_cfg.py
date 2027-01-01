"""Factories for demo-free blind proprioceptive and randomized Isaac Lab tasks."""

from dataclasses import asdict
from typing import Literal

from isaaclab.managers import ActionTermCfg, ObservationTermCfg
from isaaclab.utils import configclass

from allex_pen_spin.backends.gym_env.reactive_tasks import (
    PLAY_COMMANDS,
    VARIANTS,
    ReactiveOptions,
    play_options,
)
from allex_pen_spin.core.blind_spec import (
    BLIND_DEFAULT_HISTORY_LEN,
    TILTED_3D_SPIN_CMD,
    BlindActionSpec,
    SpinCommandSpec,
)
from allex_pen_spin.core.dr_spec import NOMINAL_DR, PenSpinDRSpec

from . import spin_mdp
from .actions import BlindActionTerm
from .env_cfg import ActionsCfg, ObservationsCfg, VectorCfg, make_physics, make_task_cfg
from .spin_command import SpinCommandCfg


@configclass
class SpinCommandsCfg:
    spin: SpinCommandCfg = SpinCommandCfg()


def make_spin_cfg(
    engine: Literal["Newton", "PhysX"] = "Newton",
    *,
    cmd_spec: SpinCommandSpec = TILTED_3D_SPIN_CMD,
    action_spec: BlindActionSpec | None = None,
    init_grasp_pool: bool = True,
    grasp_exclude_prefixes: tuple[str, ...] = (),
    grasp_include_clips: tuple[str, ...] | None = None,
    grasp_source_shares: tuple[tuple[str, float], ...] | None = None,
    dr_spec: PenSpinDRSpec = NOMINAL_DR,
    history_len: int = BLIND_DEFAULT_HISTORY_LEN,
    play: bool = False,
    fixed_omega_cmd: tuple[float, float, float] | None = None,
    enable_vanish_reappear: bool | None = None,
):
    options = {
        "history_len": history_len,
        "cmd_spec": cmd_spec,
        "action_spec": action_spec,
        "init_grasp_pool": init_grasp_pool,
        "grasp_exclude_prefixes": grasp_exclude_prefixes,
        "grasp_include_clips": grasp_include_clips,
        "grasp_source_shares": grasp_source_shares,
        "dr_spec": dr_spec,
        "enable_vanish_reappear": enable_vanish_reappear,
        "coupling_mode": "linear",
    }
    if play:
        options = play_options(options)
    if fixed_omega_cmd is not None:
        options["fixed_omega_cmd"] = fixed_omega_cmd
    options = ReactiveOptions(**options)
    task = options.resolve()
    spin = SpinCommandCfg(
        cmd_params=asdict(task.command),
        action_params=asdict(task.action),
        init_grasp_pool=options.init_grasp_pool,
        grasp_exclude_prefixes=options.grasp_exclude_prefixes,
        grasp_include_clips=options.grasp_include_clips,
        grasp_source_shares=options.grasp_source_shares,
        dr_params=asdict(options.dr_spec),
        history_len=history_len,
        fixed_omega_cmd=options.fixed_omega_cmd,
        obs_noise=options.obs_noise,
        pos_jitter_m=options.pos_jitter_m,
        yaw_jitter_rad=options.yaw_jitter_rad,
        enable_vanish_reappear=task.vanish_reappear.enabled,
    )
    failures = ("unstable", "dropped", "far_from_palm")
    if task.command.cradle_bridge.max_bridge_fail_steps is not None:
        failures += ("bridge_stuck",)
    if task.command.cradle_bridge.max_spin_stall_steps is not None:
        failures += ("spin_stuck",)
    return make_task_cfg(
        make_physics(engine),
        play,
        task.timing,
        SpinCommandsCfg(spin=spin),
        ActionsCfg(fingers=ActionTermCfg(class_type=BlindActionTerm, asset_name="hand")),
        ObservationsCfg(
            policy=VectorCfg(state=ObservationTermCfg(func=spin_mdp.policy)),
            critic=VectorCfg(state=ObservationTermCfg(func=spin_mdp.critic)),
        ),
        spin_mdp,
        spin.reward_spec,
        failures,
        ("time_out",),
    )


def registered_cfg(engine, variant, play):
    fixed = PLAY_COMMANDS.get(variant) if play else None
    return make_spin_cfg(engine, play=play, fixed_omega_cmd=fixed, **VARIANTS[variant])
