import csv
from types import MethodType

import torch


def load_waypoints_csv(path, device):
    waypoints = []
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Waypoint file has no header: {path}")

        field_map = {name.strip().lower(): name for name in reader.fieldnames}
        required_sets = [
            ("goal_x", "goal_y", "goal_z"),
            ("x", "y", "z"),
        ]

        selected = None
        for keys in required_sets:
            if all(key in field_map for key in keys):
                selected = tuple(field_map[key] for key in keys)
                break
        if selected is None:
            raise ValueError(
                f"Waypoint file {path} must contain either goal_x,goal_y,goal_z or x,y,z columns"
            )

        for row in reader:
            waypoints.append([float(row[selected[0]]), float(row[selected[1]]), float(row[selected[2]])])

    if not waypoints:
        raise ValueError(f"Waypoint file is empty: {path}")

    return torch.tensor(waypoints, device=device, dtype=torch.float32)


def attach_fixed_waypoint_sequence(env, waypoint_tensor):
    env.fixed_waypoints = waypoint_tensor
    env.fixed_waypoint_count = int(waypoint_tensor.shape[0])
    env.fixed_waypoint_cursor = torch.zeros((env.num_envs,), device=env.device, dtype=torch.long)
    env.fixed_waypoint_active_idx = torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)
    env.fixed_waypoint_finished = torch.zeros((env.num_envs,), device=env.device, dtype=torch.bool)

    def _resample_commands_fixed(self, envs_idx):
        if len(envs_idx) == 0:
            return

        if not torch.is_tensor(envs_idx):
            envs_idx = torch.as_tensor(envs_idx, device=self.device, dtype=torch.long)

        for env_id in envs_idx.tolist():
            next_idx = int(self.fixed_waypoint_cursor[env_id].item())

            if next_idx >= self.fixed_waypoint_count:
                self.fixed_waypoint_finished[env_id] = True
                self.next_commands[env_id] = self.commands[env_id]
                continue

            self.commands[env_id] = self.fixed_waypoints[next_idx]
            self.fixed_waypoint_active_idx[env_id] = next_idx
            next_preview_idx = min(next_idx + 1, self.fixed_waypoint_count - 1)
            self.next_commands[env_id] = self.fixed_waypoints[next_preview_idx]
            self.fixed_waypoint_cursor[env_id] = next_idx + 1

    env._resample_commands = MethodType(_resample_commands_fixed, env)
    return env
