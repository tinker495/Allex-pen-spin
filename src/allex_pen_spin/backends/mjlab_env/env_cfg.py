"""Configuration of the mjlab environment, generated from ``core.task_spec``."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import (
    EventTermCfg,
    MetricsTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.viewer import ViewerConfig

from ...core import task_spec as task
from ...core.allex_hand import CouplingMode
from ...core.dr_spec import NOMINAL_DR, PenSpinDRSpec
from ..gym_env.resources import ClipSelection
from .mdp import (
    ACTION,
    COMMAND,
    AdvanceDisturbances,
    PenSpinCommandTermCfg,
    PenSpinResidualActionTermCfg,
    RandomizeModel,
    Term,
)
from .scene import make_scene_cfg

FAILURES = ("unstable", "pen_pos_limit", "pen_axis_limit", "dropped")
TRUNCATIONS = ("clip_completed", "time_out")
# How the metrics manager summarizes the value of every step over an episode.
METRICS = {
    "pen_pos_err_mm": "mean", "pen_axis_err_deg": "mean", "fingertip_err_mm": "mean",
    "joint_vel_max_ratio": "max", "pen_spin_rad": "sum", "clip_progress": "last", "episode_steps": "sum",
    "reward_frac_of_max": "mean", "clip_return_frac_of_max": "sum", "max_possible_return": "last",
}  # fmt: skip
# The options of the generated scene. A test compares every field of the compiled models.
MUJOCO = {"integrator": "implicitfast", "cone": "elliptic", "impratio": 2.0, "ccd_iterations": 35}


def _observation_group(layout: Sequence[task.ObservationTerm], *, noisy: bool, source: str = "observed") -> ObservationGroupCfg:
    def term_cfg(term: task.ObservationTerm) -> ObservationTermCfg:
        noise = None
        if noisy and np.any(term.noise):
            width = tuple(np.broadcast_to(term.noise, term.dim).astype(float).tolist())
            noise = UniformNoiseCfg(n_min=tuple(-w for w in width), n_max=width)
        return ObservationTermCfg(func=Term(source, term.name), noise=noise, scale=term.scale if term.scale != 1 else None)

    return ObservationGroupCfg(terms={term.name: term_cfg(term) for term in layout}, enable_corruption=noisy)


def make_env_cfg(
    *,
    coupling_mode: CouplingMode = "quartic",
    clip_names: ClipSelection = None,
    clip_dir: Path | str | None = None,
    obs_noise: bool = True,
    fixed_clip: str | int | None = None,
    fixed_start_frame: int | None = None,
    start_states: Path | str | None = None,
    show_ghost_target: bool = False,
    task_spec: task.PenSpinTaskSpec = task.DEFAULT_TASK,
    dr_spec: PenSpinDRSpec = NOMINAL_DR,
) -> ManagerBasedRlEnvCfg:
    """The options have the same meaning as those of ``AllexPenSpinGymEnv``."""
    timing = task_spec.timing
    command = PenSpinCommandTermCfg(
        task_spec=task_spec, coupling_mode=coupling_mode, clip_names=clip_names, clip_dir=clip_dir,
        fixed_clip=fixed_clip, fixed_start_frame=fixed_start_frame, start_states=start_states,
        obs_noise=obs_noise, show_ghost_target=show_ghost_target, dr_spec=dr_spec,
    )  # fmt: skip
    events = {}
    if dr_spec.enabled:
        events["randomize_model"] = EventTermCfg(func=RandomizeModel(), mode="reset")
        if dr_spec.disturbance.enabled:
            events["disturbance_pulses"] = EventTermCfg(func=AdvanceDisturbances(), mode="step")
    actor_source = "actor_observed" if dr_spec.enabled else "observed"
    return ManagerBasedRlEnvCfg(
        scene=make_scene_cfg(coupling_mode),
        # Random actions reach 35 contacts and 204 constraints per hand in CPU MuJoCo. nconmax is an average.
        sim=SimulationCfg(nconmax=48, njmax=360 if dr_spec.enabled else 300, mujoco=MujocoCfg(timestep=timing.sim_dt, **MUJOCO)),
        decimation=timing.decimation,
        episode_length_s=timing.episode_length_s,
        commands={COMMAND: command},
        actions={ACTION: PenSpinResidualActionTermCfg()},
        observations={
            "actor": _observation_group(task.ACTOR_OBSERVATIONS, noisy=obs_noise, source=actor_source),
            "critic": _observation_group(task.CRITIC_OBSERVATIONS, noisy=False),
        },
        rewards={name: RewardTermCfg(func=Term("rewards", name), weight=weight) for name, weight in task_spec.reward.weights().items()},
        terminations={
            **{name: TerminationTermCfg(func=Term("conditions", name)) for name in FAILURES},
            **{name: TerminationTermCfg(func=Term("conditions", name), time_out=True) for name in TRUNCATIONS},
        },
        metrics={name: MetricsTermCfg(func=Term("metrics", name), reduce=reduce) for name, reduce in METRICS.items()},
        events=events,  # Empty when nominal; reset DR and step disturbance pulses when dr_spec.enabled.
        # The view of the "demo" camera. mjlab renders with a free camera only.
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.WORLD,
            lookat=(-0.03, 0.0, 0.29),
            distance=0.6958,
            azimuth=132.98,
            elevation=-30.20,
            fovy=42.0,
            width=640,
            height=480,
            max_extra_envs=0,
        ),
    )
