import torch

from genesis.utils.geom import quat_to_R

from envs.scenario1_env import HoverEnv as BaseHoverEnv


class HoverEnv(BaseHoverEnv):
    """Scenario 2: payload targeting.

    The quadrotor remains the actuator, but waypoint progress and waypoint
    completion are measured using the payload position. The observation keeps
    the same 26-dimensional layout used by existing scenario2 policies.
    """

    def _at_target(self):
        at_target = (
            (torch.norm(self.rel_pos_payload, dim=1) < self.env_cfg["at_target_threshold"])
            .nonzero(as_tuple=False)
            .flatten()
        )
        return at_target

    def _reward_target(self):
        target_rew = torch.square(self.last_rel_pos_payload) - torch.square(self.rel_pos_payload)
        return torch.sum(target_rew, dim=1)

    def _build_observations(self, last_actions=None):
        if last_actions is None:
            last_actions = self.last_actions
        rotmat = quat_to_R(self.base_quat)
        rotmat_flat = rotmat.reshape(self.num_envs, 9)
        self.obs_buf = torch.cat(
            [
                torch.clip(self.rel_pos[:, 0:2] * self.obs_scales["rel_pos_xy"], -1, 1),
                torch.clip(self.rel_pos[:, 2:3] * self.obs_scales["rel_pos_z"], -1, 1),
                torch.clip(self.rel_pos_payload[:, 0:2] * self.obs_scales["rel_pos_xy"], -1, 1),
                torch.clip(self.rel_pos_payload[:, 2:3] * self.obs_scales["rel_pos_z"], -1, 1),
                torch.clip(self.base_lin_vel[:, 0:2] * self.obs_scales["lin_vel_xy"], -1, 1),
                torch.clip(self.base_lin_vel[:, 2:3] * self.obs_scales["lin_vel_z"], -1, 1),
                rotmat_flat,
                last_actions,
                torch.clip(self.cable_angle * self.obs_scales.get("cable_angle", 1.0), -1, 1),
                torch.clip(self.cable_angle_vel * self.obs_scales.get("cable_angle_vel", 0.1), -1, 1),
            ],
            axis=-1,
        )
        return self.obs_buf

    def step(self, actions):
        obs_last_actions = self.last_actions.clone()
        _, privileged_obs, rewards, dones, extras = super().step(actions)
        return self._build_observations(obs_last_actions), privileged_obs, rewards, dones, extras

    def reset(self):
        _, privileged_obs = super().reset()
        return self._build_observations(), privileged_obs
