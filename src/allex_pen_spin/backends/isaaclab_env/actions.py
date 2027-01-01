"""Position targets in canonical active-joint order."""

import torch
from isaaclab.managers import ActionTerm

from allex_pen_spin.core import allex_hand as hand
from allex_pen_spin.core.start_states import ACTION_ARRAYS


class PenSpinResidualActionTerm(ActionTerm):
    """Filter offsets once per control step and hold them across physics substeps."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.motion = env.command_manager.get_term("motion")
        self.action = torch.zeros(self.num_envs, hand.NUM_ACTIVE, device=self.device)
        self.prev_action = torch.zeros_like(self.action)
        self.prev_prev_action = torch.zeros_like(self.action)
        self.filtered = torch.zeros_like(self.action)
        self.target = torch.zeros_like(self.action)

    @property
    def action_dim(self):
        return hand.NUM_ACTIVE

    @property
    def raw_actions(self):
        return self.action

    @property
    def processed_actions(self):
        return self.target

    def reset(self, env_ids=None):
        for buf in (self.action, self.prev_action, self.prev_prev_action, self.filtered, self.target):
            buf[env_ids] = 0

    def start(self, env_ids, start):
        """Continue the action filter and history of a start state. ``target`` is the joint target."""
        for name in ACTION_ARRAYS:
            getattr(self, "target" if name == "joint_target" else name)[env_ids] = start[name]

    def process_actions(self, actions):
        self.prev_prev_action.copy_(self.prev_action)
        self.prev_action.copy_(self.action)
        self.action.copy_(actions.clamp(-1, 1))
        m = self.motion
        successor = m.library.lookup(m.clip_ids, m.time_step + 1)["joint_pos"]
        self.target, self.filtered = m.task.joint_target(self.action, self.filtered, successor)
        self.motion.begin_step()

    def apply_actions(self):
        self._asset.set_joint_position_target_index(target=self.target, joint_ids=self.motion.active)


class BlindActionTerm(ActionTerm):
    """Absolute or incremental commands filtered from the episode's starting grasp."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.spin = env.command_manager.get_term("spin")
        self.filtered = self.spin.default_q.repeat(self.num_envs, 1)
        self.drive = self.filtered.clone()
        self.action = self.spin.default_action.repeat(self.num_envs, 1)
        self.prev_action = self.action.clone()
        self.prev_prev_action = self.action.clone()

    @property
    def action_dim(self):
        return hand.NUM_ACTIVE

    @property
    def raw_actions(self):
        return self.action

    @property
    def target(self):
        """The unbiased target is also the filter state for the next action."""
        return self.filtered

    @property
    def processed_actions(self):
        return self.target

    def reset(self, env_ids=None, *, initial_target=None, hold=None):
        self.filtered[env_ids] = self.spin.default_q if initial_target is None else initial_target
        action = self.spin.default_action if hold is None else hold
        for buf in (self.action, self.prev_action, self.prev_prev_action):
            buf[env_ids] = action

    def process_actions(self, actions):
        self.prev_prev_action.copy_(self.prev_action)
        self.prev_action.copy_(self.action)
        self.action.copy_(actions.clamp(-1, 1))
        spin = self.spin
        self.filtered = spin.task.joint_target(self.action, self.filtered)
        self.drive = spin.drive(self.target)
        spin.begin_step()

    def apply_actions(self):
        self._asset.set_joint_position_target_index(target=self.drive, joint_ids=self.spin.active)
