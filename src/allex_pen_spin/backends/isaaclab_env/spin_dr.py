"""Apply a batch of episode parameters to only the resetting Isaac worlds."""

from dataclasses import replace

import numpy as np
import torch
import warp as wp

from allex_pen_spin.core.dr_spec import NOMINAL_DR, EpisodeDRParams, encode_dr_privileged, sample_dr_params


def _physx_params(params, spec):
    # PhysX's runtime tensor API cannot resize a cooked cylinder or change its
    # torsional patch. Encode the realized geometry, and bound the total number
    # of distinct PhysX materials across millions of resets (64k scene limit).
    lo, hi = spec.sliding_friction
    friction = params.sliding_friction
    if hi > lo:
        bucket = np.rint(255 * (friction - lo) / (hi - lo))
        friction = (lo + bucket * ((hi - lo) / 255)).astype(np.float32)
    return replace(
        params,
        sliding_friction=friction,
        diameter_m=np.full_like(friction, NOMINAL_DR.diameter_m[0]),
        length_m=np.full_like(friction, NOMINAL_DR.length_m[0]),
        torsional_friction=np.full_like(friction, NOMINAL_DR.torsional_friction[0]),
    )


def _physx(m, ids, params, com, friction, damping):
    m.hand.write_joint_friction_coefficient_to_sim_index(
        joint_friction_coeff=friction,
        joint_dynamic_friction_coeff=friction,
        joint_viscous_friction_coeff=damping,
        joint_ids=m.active,
        env_ids=ids,
    )
    pose = torch.zeros((len(ids), 1, 7), device=m.device)
    pose[..., :3] = com
    pose[..., 6] = 1
    m.pen.set_coms_index(coms=wp.from_torch(pose, dtype=wp.transformf), env_ids=ids)
    rows = ids.cpu()
    materials = m.pen.root_view.get_material_properties()
    wp.to_torch(materials)[rows, :, :2] = torch.from_numpy(params.sliding_friction)[:, None, None]
    m.pen.root_view.set_material_properties(materials, wp.from_torch(rows, dtype=wp.int32))


def _newton(m, ids, params, com, friction, damping):
    from isaaclab_newton.physics import NewtonManager
    from newton.solvers import SolverNotifyFlags

    model = NewtonManager.get_model()

    def binding(asset, name):
        return wp.to_torch(asset.root_view.get_attribute(name, model)[:, 0])

    m.hand.write_joint_friction_coefficient_to_sim_index(
        joint_friction_coeff=friction,
        joint_ids=m.active,
        env_ids=ids,
    )
    # MJWarp stores passive damping separately from the position drive's Kd.
    binding(m.hand, "mujoco.dof_passive_damping")[ids[:, None], m.active] = damping
    m.pen.set_coms_index(coms=wp.from_torch(com, dtype=wp.vec3f), env_ids=ids)
    binding(m.pen, "shape_material_mu")[ids] = m.tensor(params.sliding_friction)[:, None]
    binding(m.pen, "shape_material_mu_torsional")[ids] = m.tensor(params.torsional_friction)[:, None]
    # Only the long cylinder is a collider. The short end caps are visual.
    size = binding(m.pen, "shape_scale")
    shaft = size[0, :, 1] > 0.05
    size[ids[:, None], shaft.nonzero().flatten(), :2] = m.tensor(
        np.stack((params.pen_radius_m, params.length_m * 0.5), axis=1)
    )[:, None]
    NewtonManager.add_model_change(SolverNotifyFlags.SHAPE_PROPERTIES)


def resample_physics(m, ids):
    """Keep the encoded vector, motor model and solver parameters in sync."""
    spec = m.task.spec.dr
    if not spec.enabled:
        return
    newton = m.hand.data.__backend_name__ == "newton"
    params: EpisodeDRParams = sample_dr_params(spec, len(ids), m.rng)
    if not newton:
        params = _physx_params(params, spec)
    m.dr_params = m.dr_params.replace_envs(ids.cpu().numpy(), params)
    m.dr_encoded[ids] = m.tensor(encode_dr_privileged(params, spec))
    m.half_length[ids] = m.tensor(params.length_m * 0.5)
    m.radius[ids] = m.tensor(params.pen_radius_m)
    m.bias[ids] = m.tensor(params.encoder_bias_rad)
    kp, kv = m.tensor(params.effective_kp), m.tensor(params.effective_kv)
    m.kp[ids], m.kv[ids] = kp, kv
    joint_args = {"joint_ids": m.active, "env_ids": ids}
    m.hand.write_joint_stiffness_to_sim_index(stiffness=kp, **joint_args)
    m.hand.write_joint_damping_to_sim_index(damping=kv, **joint_args)
    m.hand.write_joint_armature_to_sim_index(armature=m.tensor(params.effective_armature), **joint_args)
    m.pen.set_masses_index(masses=m.tensor(params.mass_kg)[:, None], env_ids=ids)
    inertia = torch.diag_embed(m.tensor(params.pen_inertia_diag)).reshape(len(ids), 1, 9)
    m.pen.set_inertias_index(inertias=inertia, env_ids=ids)
    com = torch.zeros((len(ids), 1, 3), device=m.device)
    com[:, 0, 0] = m.tensor(params.com_axial_m)
    apply = _newton if newton else _physx
    apply(m, ids, params, com, m.tensor(params.effective_frictionloss), m.tensor(params.effective_damping))
