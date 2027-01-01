"""Configuration of the blind reactive 3D spin tasks in mjlab, generated from ``core.blind_spec``."""

from __future__ import annotations

from typing import Any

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

from ...core.blind_spec import BLIND_CRITIC_OBSERVATIONS
from ..gym_env.reactive_tasks import ReactiveOptions
from .env_cfg import MUJOCO, make_env_cfg
from .reactive_mdp import (
    ACTION,
    COMMAND,
    AdvanceEvents,
    RandomizeModel,
    SpinActionTermCfg,
    SpinCommandTermCfg,
    SpinTerm,
)
from .scene import make_scene_cfg

FAILURES, TRUNCATIONS = ("unstable", "dropped", "far_from_palm"), ("time_out",)
# How the metrics manager summarizes the value of every step over an episode.
METRICS = {
    "omega_err_rad_s": "mean", "spin_rate_along_cmd": "mean", "pen_spin_rad": "sum", "joint_vel_max_ratio": "max",
    "episode_steps": "sum", "reward_frac_of_max": "mean", "episode_return_frac_of_max": "sum",
    "max_possible_return": "last",
}  # fmt: skip


def make_reactive_env_cfg(**kwargs: Any) -> ManagerBasedRlEnvCfg:
    """The keyword arguments are the fields of :class:`ReactiveOptions`, as in ``AllexReactiveGymEnv``."""
    options = ReactiveOptions(**kwargs)
    spec = options.resolve()
    timing = spec.timing
    scene = make_scene_cfg(options.coupling_mode)
    events = {}
    if spec.dr.enabled:
        events["randomize_model"] = EventTermCfg(func=RandomizeModel(), mode="reset")
    if spec.vanish_reappear.enabled or spec.dr.disturbance.enabled:
        events["pen_events"] = EventTermCfg(func=AdvanceEvents(), mode="step")

    def critic_term(term) -> ObservationTermCfg:
        return ObservationTermCfg(func=SpinTerm("critic", term.name), scale=term.scale if term.scale != 1 else None)

    # The command term adds the noise of the actor when it records a frame, so that a second read sees the same.
    actor = {name: ObservationTermCfg(func=SpinTerm("actor", name)) for name in options.actor_layout}
    return ManagerBasedRlEnvCfg(
        scene=scene,
        # Actions over the full range reach 44 contacts and 221 constraints per hand in CPU MuJoCo. nconmax is an average.
        sim=SimulationCfg(nconmax=48, njmax=360, mujoco=MujocoCfg(timestep=timing.sim_dt, **MUJOCO)),
        decimation=timing.decimation,
        episode_length_s=timing.episode_length_s,
        commands={COMMAND: SpinCommandTermCfg(options=options)},
        actions={ACTION: SpinActionTermCfg()},
        observations={
            "actor": ObservationGroupCfg(terms=actor, enable_corruption=False),
            "critic": ObservationGroupCfg(
                terms={term.name: critic_term(term) for term in BLIND_CRITIC_OBSERVATIONS}, enable_corruption=False
            ),
        },
        rewards={name: RewardTermCfg(func=SpinTerm("rewards", name), weight=weight) for name, weight in spec.reward.weights().items()},
        terminations={
            **{name: TerminationTermCfg(func=SpinTerm("conditions", name)) for name in FAILURES},
            **{name: TerminationTermCfg(func=SpinTerm("conditions", name), time_out=True) for name in TRUNCATIONS},
        },
        metrics={name: MetricsTermCfg(func=SpinTerm("metrics", name), reduce=reduce) for name, reduce in METRICS.items()},
        events=events,
        viewer=make_env_cfg().viewer,
    )
