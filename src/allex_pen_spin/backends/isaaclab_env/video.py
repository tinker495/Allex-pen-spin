"""Headless Isaac Sim replay, with a visual-only reference and per-transition HUD.

Launch with cameras enabled (Newton is the default engine). With --blind-variant,
--omega-cmd-palm WX WY WZ selects the orange 3D arrow (rad/s, right-hand rule).
The CLI holds the ready grasp for Blind tasks and uses zero residuals for Mimic.
For a trained Torch policy, call record() or record_spin() in an already launched process.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from allex_pen_spin.core.pen import NOMINAL_PEN


class TargetMarkers:
    """Stage-local USD visuals. No rigid bodies, colliders or simulator state writes."""

    def __init__(self, stage, *, ghost=True, arrow=False, path="/World/SpinTargets"):
        from pxr import Gf, Sdf, UsdGeom, UsdShade

        self.stage, self.path = stage, path
        if stage.GetPrimAtPath(path):
            raise ValueError(f"Target marker path already exists: {path}")
        UsdGeom.Xform.Define(stage, path)

        def marker(name, color, opacity):
            root = UsdGeom.Xform.Define(stage, f"{path}/{name}")
            material = UsdShade.Material.Define(stage, f"{path}/{name}/Material")
            shader = UsdShade.Shader.Define(stage, f"{path}/{name}/Material/Surface")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
            shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(color * 0.35)
            shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(root.GetPrim()).Bind(material)
            return root.AddTranslateOp(), root.AddOrientOp()

        self.ghost = self.arrow = None
        if ghost:
            self.ghost = marker("Ghost", Gf.Vec3f(0.02, 1.0, 0.22), 0.40)
            shaft = UsdGeom.Cylinder.Define(stage, f"{path}/Ghost/Shaft")
            shaft.CreateAxisAttr("X")
            shaft.CreateRadiusAttr(NOMINAL_PEN.radius)
            shaft.CreateHeightAttr(NOMINAL_PEN.length)
            self.visibility = shaft.CreateVisibilityAttr(UsdGeom.Tokens.inherited)
        if arrow:
            self.arrow = marker("Axis", Gf.Vec3f(1.0, 0.48, 0.025), 0.92)
            for kind, name, radius, length, center in (
                (UsdGeom.Cylinder, "Stem", 0.002, 0.090, 0.045),
                (UsdGeom.Cone, "Tip", 0.007, 0.018, 0.099),
            ):
                part = kind.Define(stage, f"{path}/Axis/{name}")
                part.CreateAxisAttr("Z")
                part.CreateRadiusAttr(radius)
                part.CreateHeightAttr(length)
                part.AddTranslateOp().Set((0, 0, center))

    def update(self, position_w, quat_xyzw=None, spin_axis_w=None):
        """Place either marker independently, including an axis-only blind command."""
        from pxr import Gf

        position = Gf.Vec3d(*map(float, position_w))
        if self.ghost:
            x, y, z, w = map(float, quat_xyzw)
            self.ghost[0].Set(position)
            self.ghost[1].Set(Gf.Quatf(w, x, y, z).GetNormalized())
        if self.arrow:
            axis = np.asarray(spin_axis_w, dtype=float)
            if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-9:
                raise ValueError("spin_axis_w must be a finite nonzero 3-vector")
            direction = Gf.Vec3d(*axis).GetNormalized()
            rotation = Gf.Rotation(Gf.Vec3d(0, 0, 1), direction)
            self.arrow[0].Set(position)
            self.arrow[1].Set(Gf.Quatf(rotation.GetQuat()))

    def update_command(self, position_w, omega_cmd_palm):
        """A hold command has no axis, so hide the arrow until spinning resumes."""
        from pxr import UsdGeom

        from allex_pen_spin.core.allex_hand import palm_rotation_w
        from allex_pen_spin.core.blind_spec import BlindRewardSpec

        axis = palm_rotation_w() @ np.asarray(omega_cmd_palm)
        visible = np.linalg.norm(axis) > BlindRewardSpec().cmd_speed_eps_rad_s
        root = UsdGeom.Xform.Get(self.stage, f"{self.path}/Axis")
        root.CreateVisibilityAttr().Set(UsdGeom.Tokens.inherited if visible else UsdGeom.Tokens.invisible)
        if visible:
            self.update(position_w, spin_axis_w=axis)

    def capture(self, camera):
        """Keep the ghost see-through even when RTX treats preview opacity as a cutout.

        Both exposures use the same 3D scene, depth testing and physics state.
        The hand and actual pen still occlude any part of the target behind them.
        """
        import cv2
        from pxr import UsdGeom

        if not self.ghost:
            return camera.render_rgb_array()
        self.visibility.Set(UsdGeom.Tokens.invisible)
        try:
            clean = camera.render_rgb_array().copy()
        finally:
            self.visibility.Set(UsdGeom.Tokens.inherited)
        target = camera.render_rgb_array()
        return cv2.addWeighted(clean, 0.45, target, 0.55, 0.0)

    def close(self):
        self.stage.RemovePrim(self.path)


@dataclass(frozen=True)
class Episode:
    clip: str
    steps: int
    horizon: int
    reason: str
    reward: float
    reward_frac_of_max: float
    clip_return_frac_of_max: float
    spin_rev: float
    mean_pos_mm: float
    mean_axis_deg: float


def _camera(env):
    # Newton's default GL viewer renders its physics model, omitting USD-only
    # markers. Both engines sync to Fabric with cameras enabled, so use Kit.
    from isaaclab_physx.video_recording.isaacsim_kit_perspective_video import (
        IsaacsimKitPerspectiveVideo,
    )
    from isaaclab_physx.video_recording.isaacsim_kit_perspective_video_cfg import (
        IsaacsimKitPerspectiveVideoCfg,
    )

    cfg = IsaacsimKitPerspectiveVideoCfg(
        eye=(0.44, 0.16, 0.61),
        lookat=(0.058, 0.0, 0.308),
        window_width=1280,
        window_height=720,
    )
    camera = IsaacsimKitPerspectiveVideo(cfg)
    env.sim.render()
    for _ in range(32):
        if camera.render_rgb_array().std() > 1:
            return camera
    raise RuntimeError("No RGB data from the Isaac Sim perspective recorder")


class _Recorder:
    """Capture the successor while the terminal pose is still on the stage."""

    def __init__(self, engine, title, spin_axis_w):
        self.title = title or f"ALLEX  |  Isaac Lab {engine}"
        self.spin_axis_w = spin_axis_w
        self.camera = self.markers = None

    def recorder_cfg(self):
        from isaaclab.managers import RecorderTermCfg
        from isaaclab.managers.recorder_manager import (
            DatasetExportMode,
            RecorderManagerBaseCfg,
            RecorderTerm,
        )

        class Capture(RecorderTerm):
            def record_post_step(term):
                self.capture(term._env)
                return None, None

        cfg = RecorderManagerBaseCfg(
            dataset_export_mode=DatasetExportMode.EXPORT_NONE, export_in_record_pre_reset=False
        )
        cfg.rollout = RecorderTermCfg(class_type=Capture)
        return cfg

    def save(self, env, output):
        from allex_pen_spin.viz.video import save_mp4_and_gif

        paths = save_mp4_and_gif(
            self.frames, output, fps=1 / env.step_dt, gif_scale=0.625, max_gif_frames=math.ceil(self.steps / 2)
        )
        self.frames.clear()
        for path in paths:
            print(f"{path} ({path.stat().st_size} bytes)", flush=True)
        return paths


class _Rollout(_Recorder):
    def start(self, env, clip, video):
        from .mdp import pen_pose

        motion = env.command_manager.get_term("motion")
        self.clip, self.video = clip, video
        pos, axis = pen_pose(motion)
        ref = motion.library.lookup(motion.clip_ids, motion.time_step)
        if (
            motion.library.names[motion.clip_ids.item()] != clip
            or motion.time_step.item() != 0
            or (pos - ref["pen_pos_palm"]).norm().item() > 1e-5
            or (axis - ref["pen_axis_palm"]).norm().item() > 1e-5
        ):
            raise RuntimeError(f"Reset did not reproduce the starting pose of {clip}")
        self.axis = axis[0].cpu().numpy()
        self.steps = 0
        self.reward = self.travel = self.pos_sum = self.angle_sum = 0.0
        self.reason = ""
        self.frames = []
        if video:
            from isaaclab.sim.utils.stage import get_current_stage

            if self.markers is None:
                self.markers = TargetMarkers(get_current_stage(), arrow=self.spin_axis_w is not None)
            self._target(motion, ref)
            if self.camera is None:
                self.camera = _camera(env)

    def _target(self, motion, ref):
        pose = motion.reference_pose_w(ref)[0].cpu().numpy()
        self.markers.update(pose[:3], pose[3:], self.spin_axis_w)

    def capture(self, env):
        from allex_pen_spin.core.task_spec import pen_axis_error

        from .mdp import pen_pose

        motion = env.command_manager.get_term("motion")
        ref = motion.library.lookup(motion.clip_ids, motion.time_step + 1)
        pos, axis = pen_pose(motion)
        axis = axis[0].cpu().numpy()
        mm = 1000 * (pos - ref["pen_pos_palm"]).norm().item()
        deg = math.degrees(pen_axis_error(axis, ref["pen_axis_palm"][0].cpu().numpy()))
        self.travel += math.atan2(np.linalg.norm(np.cross(self.axis, axis)), np.dot(self.axis, axis))
        self.axis = axis
        self.pos_sum += mm
        self.angle_sum += deg
        self.steps += 1
        reward = env.reward_buf.item()
        self.reward += reward
        if env.reset_buf.item():
            terms = env.termination_manager
            self.reason = next(name for name in terms.active_terms if terms.get_term(name).item())
        if self.video:
            from allex_pen_spin.viz.hud import draw_rollout_hud

            from .mdp import _state

            state = _state(env, motion)
            self._target(motion, ref)
            env.sim.render()
            image = self.markers.capture(self.camera)
            fraction = self.reward / (self.steps * motion.task.max_step_reward)
            self.frames.append(
                draw_rollout_hud(
                    image,
                    title=f"{self.title}  |  {self.clip}",
                    step=self.steps,
                    sim_time_s=self.steps * env.step_dt,
                    reward=reward,
                    cum_reward=self.reward,
                    pen_pos_err_mm=mm,
                    pen_axis_err_deg=deg,
                    spin_rev=self.travel / math.tau,
                    max_vel_ratio=(state.joint_vel.abs() / motion.task.velocity_limit).amax().item(),
                    torque_norm=(state.actuator_torque / motion.task.effort_limit)[0].cpu().numpy(),
                    status=self.reason or "tracking",
                    extra_tags={"MAX": f"{fraction:.1%}", "GREEN": "reference"},
                )
            )

    def finish(self, env, horizon, output):
        motion = env.command_manager.get_term("motion")
        if self.reason:
            log = env.extras["log"]
            fraction = log["Episode_Metrics/reward_frac_of_max"]
            clip_fraction = log["Episode_Metrics/clip_return_frac_of_max"]
        else:
            fraction = motion.metrics["reward_frac_of_max"].item()
            clip_fraction = motion.metrics["clip_return_frac_of_max"].item()
        if self.video:
            self.save(env, output)
        return Episode(
            self.clip,
            self.steps,
            horizon,
            self.reason or "frame_limit",
            self.reward,
            fraction,
            clip_fraction,
            self.travel / math.tau,
            self.pos_sum / self.steps,
            self.angle_sum / self.steps,
        )


def evaluate(
    engine="Newton",
    policy=None,
    *,
    variant="",
    clips=None,
    video_clip=None,
    output=None,
    frames=None,
    title=None,
    spin_axis_w=None,
):
    """Play selected Mimic clips once each from frame zero, stopping on the first terminal transition.

    The policy accepts a batched Torch actor observation (187D). Supply an output stem to
    capture video_clip (or the first selected clip). Run one engine per process.
    """
    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    from .register import register

    if frames is not None and frames < 1:
        raise ValueError("frames must be positive")
    register()
    prefix = f"{variant}-" if variant else ""
    task = f"AllexPenSpin-{prefix}IsaacLab-{engine}-Play-v0"
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=1)
    cfg.seed = 0
    cfg.commands.motion.fixed_clip = None
    cfg.commands.motion.fixed_start_frame = 0
    if output is not None:
        cfg.sim.render.enable_translucency = True
    rollout = _Rollout(engine, title, spin_axis_w)
    cfg.recorders = rollout.recorder_cfg()
    env = gym.make(task, cfg=cfg).unwrapped
    # The recorder explicitly renders once both world poses are current.
    env.render_enabled = False
    try:
        if engine.lower() not in env.sim.physics_manager.__name__.lower():
            raise RuntimeError(f"Unexpected physics manager: {env.sim.physics_manager}")
        motion = env.command_manager.get_term("motion")
        names = motion.library.names
        clips = names if clips is None else clips
        if not clips or set(clips) - set(names):
            raise ValueError(f"Expected clips from {names}, got {clips}")
        video_clip = video_clip or clips[0]
        if output is not None and video_clip not in clips:
            raise ValueError(f"Video clip {video_clip} is not in {clips}")
        zero = torch.zeros(env.action_space.shape, device=env.device)
        for clip in clips:
            with torch.inference_mode():
                index = names.index(clip)
                motion.episodes.fill_(index)  # Fixed-start resets cycle through the library.
                obs, _ = env.reset()
                horizon = int(motion.library.lengths[index]) - 1
                rollout.start(env, clip, output is not None and clip == video_clip)
                for _ in range(horizon if frames is None else min(frames, horizon)):
                    action = zero if policy is None else policy(obs["policy"])
                    obs, _, terminated, truncated, _ = env.step(torch.as_tensor(action, device=env.device))
                    if (terminated | truncated).item():
                        break
                episode = rollout.finish(env, horizon, output)
            yield episode
    finally:
        if rollout.markers is not None:
            rollout.markers.close()
        env.close()


def record(
    output: Path, engine: str = "Newton", frames: int = 150, policy=None, *, variant="", clip="clip_007", spin_axis_w=None
):
    """Record up to frames steps of a single Mimic play episode as MP4 and GIF."""
    (episode,) = evaluate(
        engine, policy, variant=variant, clips=[clip], output=output, frames=frames, spin_axis_w=spin_axis_w
    )
    return episode


class _SpinRollout(_Recorder):
    def start(self, env):
        from isaaclab.sim.utils.stage import get_current_stage

        self.frames = []
        self.steps = 0
        self.reward = self.travel = 0.0
        self.markers = TargetMarkers(get_current_stage(), ghost=False, arrow=True)
        self.camera = _camera(env)

    def capture(self, env):
        from allex_pen_spin.backends.mjlab_env.reactive_torch_task import (
            transverse_velocity,
        )
        from allex_pen_spin.viz.hud import draw_rollout_hud

        m = env.command_manager.get_term("spin")
        state = m.outcome.state
        omega = state.omega_cmd_palm[0].cpu().numpy()
        self.markers.update_command(m.pen.data.root_link_pose_w.torch[0, :3].cpu().numpy(), omega)
        env.sim.render()
        image = self.markers.capture(self.camera)
        self.steps += 1
        reward = env.reward_buf.item()
        self.reward += reward
        self.travel += m.outcome.travel.item()
        terms = env.termination_manager
        status = next((name for name in terms.active_terms if terms.get_term(name).item()), "blind")
        self.frames.append(
            draw_rollout_hud(
                image,
                title=self.title,
                step=self.steps,
                sim_time_s=self.steps * env.step_dt,
                reward=reward,
                cum_reward=self.reward,
                reward_frac_of_max=self.reward / (self.steps * m.max_step_reward),
                omega_cmd=omega,
                omega_perp=transverse_velocity(state)[0].cpu().numpy(),
                spin_rev=self.travel / math.tau,
                max_vel_ratio=m.outcome.velocity_ratio.item(),
                torque_norm=(state.actuator_torque / m.task.effort_limit)[0].cpu().numpy(),
                status=status,
            )
        )


def record_spin(output, engine="Newton", frames=150, policy=None, *, variant="Blind", fixed_omega_cmd=None):
    """Record one blind reactive play episode through the terminal frame. Return MP4 and GIF paths."""
    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    from allex_pen_spin.backends.gym_env.reactive_tasks import VARIANTS

    from .register import register

    if frames < 1 or variant not in VARIANTS:
        raise ValueError(f"Expected positive frames and variant in {tuple(VARIANTS)}, got {variant!r}")
    register()
    task = f"AllexPenSpin-{variant}-IsaacLab-{engine}-Play-v0"
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=1)
    cfg.seed = 0
    if fixed_omega_cmd is not None:
        cfg.commands.spin.fixed_omega_cmd = tuple(fixed_omega_cmd)
    rollout = _SpinRollout(engine, f"ALLEX  |  Isaac Lab {engine}  |  {variant}", None)
    cfg.recorders = rollout.recorder_cfg()
    env = gym.make(task, cfg=cfg).unwrapped
    env.render_enabled = False
    try:
        with torch.inference_mode():
            obs, _ = env.reset()
            rollout.start(env)
            hold = env.command_manager.get_term("spin").default_action[None]
            for _ in range(frames):
                action = hold if policy is None else policy(obs["policy"])
                obs, _, terminated, truncated, _ = env.step(torch.as_tensor(action, device=env.device))
                if (terminated | truncated).item():
                    break
            return rollout.save(env, output)
    finally:
        if rollout.markers is not None:
            rollout.markers.close()
        env.close()


def main():
    from isaaclab.app import AppLauncher

    from allex_pen_spin.backends.gym_env.reactive_tasks import VARIANTS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--engine", choices=("Newton", "PhysX"), default="Newton")
    parser.add_argument("--frames", type=int, default=150)
    parser.add_argument("--clip", default="clip_007")
    parser.add_argument("--mimic-variant", choices=("", "MultiAxis"), default="")
    parser.add_argument("--spin-axis-w", type=float, nargs=3, metavar=("X", "Y", "Z"))
    parser.add_argument("--blind-variant", choices=tuple(VARIANTS))
    parser.add_argument("--omega-cmd-palm", type=float, nargs=3, metavar=("WX", "WY", "WZ"))
    args = parser.parse_args()
    if args.omega_cmd_palm is not None and args.blind_variant is None:
        parser.error("--omega-cmd-palm requires --blind-variant")
    sys.argv = sys.argv[:1]
    app = AppLauncher(headless=True, device="cuda:0", enable_cameras=True).app
    try:
        if args.blind_variant:
            result = record_spin(
                args.output,
                args.engine,
                args.frames,
                variant=args.blind_variant,
                fixed_omega_cmd=args.omega_cmd_palm,
            )
        else:
            result = record(
                args.output,
                args.engine,
                args.frames,
                variant=args.mimic_variant,
                clip=args.clip,
                spin_axis_w=args.spin_axis_w,
            )
        print(result, flush=True)
    except BaseException:
        import traceback

        traceback.print_exc()
        app.close(exit_code=1)
        raise
    else:
        app.close()


if __name__ == "__main__":
    main()
