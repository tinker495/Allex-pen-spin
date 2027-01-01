"""Shared Isaac Lab MDP with Newton as primary engine and PhysX preserved alongside."""

from dataclasses import asdict

import gymnasium as gym
import numpy as np
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from isaaclab.envs.common import ViewerCfg
from isaaclab.managers import (
    ActionTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import (
    ArticulationRootPropertiesCfg,
    DistantLightCfg,
    DomeLightCfg,
    SimulationCfg,
    UsdFileCfg,
)
from isaaclab.utils import configclass

from allex_pen_spin.backends.gym_env import MULTI_AXIS_OPTIONS
from allex_pen_spin.core import allex_hand as hand
from allex_pen_spin.core.dr_spec import NOMINAL_DR, PenSpinDRSpec
from allex_pen_spin.core.task_spec import DEFAULT_TASK
from allex_pen_spin.paths import GENERATED_ASSET_DIR

from . import mdp
from .actions import PenSpinResidualActionTerm
from .commands import PenSpinCommandCfg

USD_DIR = GENERATED_ASSET_DIR / "usd"


class PenSpinEnv(ManagerBasedRLEnv):
    """Keep the stock step and reset. Declare the actual normalized Gym bounds."""

    def _configure_gym_env_spaces(self):
        super()._configure_gym_env_spaces()
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, (hand.NUM_ACTIVE,), dtype=np.float32)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, self.num_envs)


class MimicResidualActionTerm(PenSpinResidualActionTerm):
    """Residual action term supporting DR encoder bias."""

    def process_actions(self, actions):
        self.prev_prev_action.copy_(self.prev_action)
        self.prev_action.copy_(self.action)
        self.action.copy_(actions.clamp(-1, 1))
        m = self.motion
        m.begin_step()
        successor = m.target_joint_pos()
        self.target, self.filtered = m.task.joint_target(self.action, self.filtered, successor)

    def apply_actions(self):
        target = self.motion.drive(self.target)
        self._asset.set_joint_position_target_index(target=target, joint_ids=self.motion.active)


@configclass
class SceneCfg(InteractiveSceneCfg):
    hand: ArticulationCfg = None
    pen: RigidObjectCfg = None
    light: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/Lamp", spawn=DomeLightCfg(intensity=50.0, color=(0.58, 0.74, 1.0))
    )
    key_light: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/KeyLight", spawn=DistantLightCfg(intensity=500.0, angle=8.0)
    )


@configclass
class VectorCfg(ObservationGroupCfg):
    state: ObservationTermCfg = None


@configclass
class ObservationsCfg:
    policy: VectorCfg = None
    critic: VectorCfg = None


@configclass
class ActionsCfg:
    fingers: ActionTermCfg = ActionTermCfg(class_type=MimicResidualActionTerm, asset_name="hand")


@configclass
class CommandsCfg:
    motion: PenSpinCommandCfg = PenSpinCommandCfg()


def _by_name(values):
    return dict(zip(hand.ACTIVE_JOINT_NAMES, map(float, values), strict=True))


def _scene(play):
    scene = SceneCfg(num_envs=1 if play else 256, env_spacing=1.0)
    scene.hand = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Hand",
        spawn=UsdFileCfg(
            usd_path=str(USD_DIR / "allex_right_hand.usd"),
            activate_contact_sensors=True,
            articulation_props=ArticulationRootPropertiesCfg(
                fix_root_link=True,
                enabled_self_collisions=True,
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=4,
            ),
        ),
        actuators={
            "fingers": ImplicitActuatorCfg(
                joint_names_expr=list(hand.ACTIVE_JOINT_NAMES),
                stiffness=_by_name(hand.KP),
                damping=_by_name(hand.KV),
                armature=_by_name(hand.ARMATURE),
                friction=_by_name(hand.FRICTIONLOSS),
                dynamic_friction=_by_name(hand.FRICTIONLOSS),
                viscous_friction=0.0,
                effort_limit_sim=_by_name(hand.EFFORT_LIMIT),
                velocity_limit_sim=_by_name(hand.VELOCITY_LIMIT),
            )
        },
    )
    scene.pen = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Pen",
        spawn=UsdFileCfg(usd_path=str(USD_DIR / "cylinder_pen.usd")),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0, 0, 0.5)),
    )
    # Cover R_Palm_Link + all 20 finger links (contains all 16 c_full links and all self-collision links).
    for body in mdp.CONTACT_LINKS:
        setattr(
            scene,
            body,
            ContactSensorCfg(
                prim_path="{ENV_REGEX_NS}/Hand/" + body,
                filter_prim_paths_expr=["{ENV_REGEX_NS}/Pen"],
            ),
        )
    return scene


def make_mimic_cfg(
    engine: str = "Newton",
    *,
    play: bool = False,
    clip_names: str | tuple[str, ...] | None = None,
    clip_dir: str | None = None,
    fixed_clip: int | str | None = None,
    fixed_start_frame: int | None = None,
    start_states: str | None = None,
    dr_spec: PenSpinDRSpec = NOMINAL_DR,
):
    """Build a base or multi-axis Mimic task config."""
    motion = PenSpinCommandCfg(
        clip_names=clip_names,
        clip_dir=None if clip_dir is None else str(clip_dir),
        fixed_clip=fixed_clip,
        fixed_start_frame=0 if play and fixed_start_frame is None else fixed_start_frame,
        start_states=None if start_states is None else str(start_states),
        obs_noise=not play,
        dr_params=asdict(dr_spec),
    )
    commands = CommandsCfg(motion=motion)
    groups = ObservationsCfg(
        policy=VectorCfg(
            state=ObservationTermCfg(func=mdp.observations, params={"critic": False, "noisy": not play})
        ),
        critic=VectorCfg(state=ObservationTermCfg(func=mdp.observations, params={"critic": True, "noisy": False})),
    )
    failures = ("unstable", "pen_pos_limit", "pen_axis_limit", "dropped")
    timeouts = ("clip_completed", "time_out")
    return make_task_cfg(
        make_physics(engine),
        play,
        DEFAULT_TASK.timing,
        commands,
        ActionsCfg(),
        groups,
        mdp,
        DEFAULT_TASK.reward,
        failures,
        timeouts,
    )


def registered_mimic_cfg(engine: str, variant: str, play: bool):
    """Create a base or multi-axis Mimic task for the chosen engine."""
    if variant == "":
        return make_mimic_cfg(
            engine,
            play=play,
            fixed_clip="clip_007" if play else None,
            fixed_start_frame=0 if play else None,
        )
    if variant == "MultiAxis":
        return make_mimic_cfg(
            engine,
            play=play,
            **MULTI_AXIS_OPTIONS,
            dr_spec=NOMINAL_DR,
        )
    raise ValueError(f"Unknown Isaac Lab mimic variant {variant!r}")


def make_task_cfg(physics, play, timing, commands, actions, groups, terms, reward, failures, timeouts):
    """Use the same scene, control clock and manager wiring across Mimic and Blind tasks."""
    return ManagerBasedRLEnvCfg(
        scene=_scene(play),
        sim=SimulationCfg(dt=timing.sim_dt, render_interval=timing.decimation, physics=physics),
        decimation=timing.decimation,
        episode_length_s=timing.episode_length_s,
        viewer=ViewerCfg(eye=(0.26, -0.52, 0.70), lookat=(-0.07, 0, 0.32), origin_type="env"),
        commands=commands,
        actions=actions,
        observations=groups,
        events={},
        rewards={
            name: RewardTermCfg(func=terms.reward, params={"name": name}, weight=weight)
            for name, weight in reward.weights().items()
        },
        terminations={
            name: TerminationTermCfg(func=terms.termination, params={"name": name}, time_out=name in timeouts)
            for name in (*failures, *timeouts)
        },
    )


def make_physics(engine):
    if engine == "Newton":
        from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

        solver = MJWarpSolverCfg(integrator="implicitfast", nconmax=96, njmax=384)
        return NewtonCfg(solver_cfg=solver)
    if engine != "PhysX":
        raise ValueError(f"Unknown Isaac Lab engine {engine!r}")
    from isaaclab_physx.physics import PhysxCfg

    # Default buffers target much larger scenes. Allow hundreds of contact
    # points per world at the configured 256 workers on a 16 GiB GPU.
    return PhysxCfg(
        gpu_max_rigid_contact_count=2**18,
        gpu_max_rigid_patch_count=2**16,
        gpu_found_lost_pairs_capacity=2**18,
        gpu_found_lost_aggregate_pairs_capacity=2**20,
        gpu_total_aggregate_pairs_capacity=2**18,
        enable_external_forces_every_iteration=True,
    )


def physx(play=False):
    return registered_mimic_cfg("PhysX", "", play)


def newton(play=False):
    return registered_mimic_cfg("Newton", "", play)


def physx_play():
    return physx(play=True)


def newton_play():
    return newton(play=True)
