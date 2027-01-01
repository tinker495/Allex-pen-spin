"""Writes the randomized pen and hand of each environment into the MuJoCo Warp model.

mjlab would then call ``set_const`` for the constants that MuJoCo derives from mass and armature. That launches
several thousand kernels: 13.5 ms on an RTX 4080 SUPER against 36 ms for a control step of 64 environments, on
almost every step, because some row always resets. The fixed mount splits the mass matrix at ``qpos0`` into a constant
hand block plus the armature and the block of one free body. The same constants follow from one small inverse per row.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import mujoco
import numpy as np
import torch
from torch import Tensor

from ...core import allex_hand as hand
from ...core.pen import PEN_BODY_NAME, PEN_GEOM_NAME, PEN_JOINT_NAME
from ...core.rotations import quat_to_matrix
from .reactive_torch_task import TorchDRParams
from .scene import HAND, PEN

if TYPE_CHECKING:
    from mjlab.sim import Simulation

# Fields that need a value per environment. All of them are covered by the state preservation of JAXBL.
MODEL_FIELDS: Final = (
    "dof_frictionloss", "dof_damping", "dof_armature", "actuator_gainprm", "actuator_biasprm",
    "body_mass", "body_inertia", "body_ipos", "geom_friction", "geom_size", "geom_pos", "geom_rbound", "geom_aabb",
    "body_subtreemass", "body_invweight0", "dof_invweight0",
)  # fmt: skip


class ModelRandomizer:
    def __init__(self, sim: Simulation):
        self.sim, model = sim, sim.mj_model
        device = sim.device

        def constant(values, dtype=torch.float32) -> Tensor:
            return torch.as_tensor(np.asarray(values), device=device).to(dtype)

        def ids(values) -> Tensor:
            return constant([int(value) for value in values], torch.long)

        self._active = ids(model.joint(f"{HAND}/{name}").dofadr[0] for name in hand.ACTIVE_JOINT_NAMES)
        self._actuators = ids(model.actuator(f"{HAND}/{name}").id for name in hand.ACTUATOR_NAMES)
        self._pen = model.body(f"{PEN}/{PEN_BODY_NAME}").id
        self._pen_dof = int(model.joint(f"{PEN}/{PEN_JOINT_NAME}").dofadr[0])
        self._geoms = ids(model.geom(f"{PEN}/{name}").id for name in (PEN_GEOM_NAME, "pen_front_cap", "pen_back_cap"))
        self._principal = constant(np.square(quat_to_matrix(model.body_iquat[self._pen])))
        self._size, self._pos = constant(model.geom_size[self._geoms.cpu()]), constant(model.geom_pos[self._geoms.cpu()])
        self._ends = constant((0.0, 1.0, -1.0))
        self._other_mass = float(model.body_subtreemass[0] - model.body_mass[self._pen])

        # Mass matrix of the hand and Jacobians of its links in the reference configuration.
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        mass = np.empty((model.nv, model.nv))
        mujoco.mj_fullM(model, data, mass)
        joints = [model.joint(f"{HAND}/{name}").dofadr[0] for name in hand.JOINT_NAMES]
        links = [body for body in range(model.nbody) if body != self._pen and model.body_weldid[body] != 0]
        jacobians = np.zeros((len(links), 6, model.nv))
        for jacobian, body in zip(jacobians, links, strict=True):
            mujoco.mj_jacBodyCom(model, data, jacobian[:3], jacobian[3:], body)
        self._joints, self._links = ids(joints), ids(links)
        self._driven = ids(joints.index(int(dof)) for dof in self._active)
        self._mass = constant(mass[np.ix_(joints, joints)], torch.float64)
        self._jacobians = constant(jacobians[:, :, joints], torch.float64)

    def write(self, env_ids: Tensor, dr: TorchDRParams) -> None:
        """Copy the rows ``env_ids`` of ``dr`` into the model."""
        model, rows = self.sim.model, env_ids[:, None]
        kp, armature = dr.kp[env_ids], dr.armature[env_ids]
        model.dof_frictionloss[rows, self._active] = dr.frictionloss[env_ids]
        model.dof_damping[rows, self._active] = dr["joint_damping"][env_ids]
        model.dof_armature[rows, self._active] = armature
        model.actuator_gainprm[rows, self._actuators, 0] = kp
        model.actuator_biasprm[rows, self._actuators, 1] = -kp
        model.actuator_biasprm[rows, self._actuators, 2] = -dr.kv[env_ids]

        mass, inertia, offset = dr["mass_kg"][env_ids], dr.inertia[env_ids], dr["com_axial_m"][env_ids]
        model.body_mass[env_ids, self._pen] = mass
        model.body_inertia[env_ids, self._pen] = inertia @ self._principal
        model.body_ipos[env_ids, self._pen, 0] = offset
        friction = torch.stack((dr["sliding_friction"][env_ids], dr["torsional_friction"][env_ids]), dim=1)
        model.geom_friction[env_ids, self._geoms[0], :2] = friction
        self._write_geometry(rows, dr.radius[env_ids], dr.half_length[env_ids])

        model.body_subtreemass[env_ids, self._pen] = mass
        model.body_subtreemass[env_ids, 0] = self._other_mass + mass
        self._write_inverse_weights(env_ids, armature.double(), mass, inertia, offset)

    def _write_geometry(self, rows: Tensor, radius: Tensor, half_length: Tensor) -> None:
        """Only the shaft collides. The coloured caps keep their length and follow its ends."""
        model = self.sim.model
        wider, longer = (radius - self._size[0, 0])[:, None], (half_length - self._size[0, 1])[:, None]
        size = self._size.repeat(len(rows), 1, 1)
        size[:, :, 0] += wider
        size[:, :1, 1] += longer
        pos = self._pos.repeat(len(rows), 1, 1)
        pos[:, :, 0] += longer * self._ends
        model.geom_size[rows, self._geoms], model.geom_pos[rows, self._geoms] = size, pos
        model.geom_rbound[rows, self._geoms] = torch.linalg.vector_norm(size[:, :, :2], dim=2)
        model.geom_aabb[rows, self._geoms, 1] = size[:, :, [0, 0, 1]]

    def _write_inverse_weights(self, env_ids: Tensor, armature: Tensor, mass: Tensor, inertia: Tensor, offset: Tensor) -> None:
        """Mean diagonals of the inverse inertia, as in ``mj_setConst``. They scale the constraint forces."""
        model, rows = self.sim.model, env_ids[:, None]
        matrix = self._mass.repeat(len(env_ids), 1, 1)
        matrix[:, self._driven, self._driven] += armature - self.sim.get_default_field("dof_armature")[self._active].double()
        inverse = torch.linalg.inv(matrix)
        links = torch.einsum("bri,nij,brj->nbr", self._jacobians, inverse, self._jacobians)
        model.dof_invweight0[rows, self._joints] = inverse.diagonal(dim1=1, dim2=2).float()
        model.body_invweight0[rows, self._links] = links.unflatten(2, (2, 3)).mean(3).float()
        # The pen joint moves the body origin, which an offset centre of mass makes easier to accelerate.
        turning, moving = (1 / inertia).mean(1), 1 / mass
        model.body_invweight0[env_ids, self._pen] = torch.stack((moving, turning), dim=1)
        dof = self._pen_dof
        model.dof_invweight0[env_ids, dof : dof + 3] = (moving + offset**2 * (1 / inertia[:, 1:]).sum(1) / 3)[:, None]
        model.dof_invweight0[env_ids, dof + 3 : dof + 6] = turning[:, None]
