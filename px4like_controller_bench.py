import argparse
import csv
import math
import os
import pickle
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import genesis as gs
import matplotlib.pyplot as plt
import numpy as np
import torch
from genesis.utils.geom import inv_quat, quat_to_R, transform_by_quat, transform_quat_by_quat

from utils.config import get_cfgs
from utils.genesis_geometric_controller import GenesisGeometricController
from utils.ppc_controller import PPCControllerAdapter
from utils.px4_like_controller import PX4LikeVelController

RAD2DEG = 180.0 / math.pi
SUSPENDED_SYSTEM_URDF = str(Path(__file__).resolve().parent / "assets" / "suspended_system" / "real_sus_exp.urdf")


def controller_attitude_gain_scale(env_cfg):
    return float(env_cfg.get("controller_attitude_gain_scale", env_cfg.get("px4_atti_gain_scale", 0.26)))


def controller_rate_gain_scale(env_cfg):
    return float(env_cfg.get("controller_rate_gain_scale", env_cfg.get("px4_rate_gain_scale", 0.18)))


def controller_hover_thrust(env_cfg):
    return float(env_cfg.get("controller_hover_thrust", env_cfg.get("hover_collective", 0.60)))


def controller_total_mass(env_cfg):
    quad_mass = float(env_cfg.get("m_quad", env_cfg.get("quad_mass", 0.30)))
    payload_mass = float(env_cfg.get("m_load", env_cfg.get("payload_mass", 0.068)))
    cable_mass = float(env_cfg.get("cable_mass", 0.0064))
    return quad_mass + payload_mass + cable_mass


def parse_quad_urdf_dynamics(urdf_path: str) -> dict[str, float | tuple[float, float, float] | None]:
    root = ET.parse(urdf_path).getroot()

    total_mass = 0.0
    base_inertia = None
    for link in root.findall("link"):
        inertial = link.find("inertial")
        if inertial is None:
            continue
        mass_node = inertial.find("mass")
        inertia_node = inertial.find("inertia")
        if mass_node is not None:
            total_mass += float(mass_node.attrib.get("value", 0.0))
        if link.attrib.get("name") == "base_link" and inertia_node is not None:
            base_inertia = (
                float(inertia_node.attrib.get("ixx", 0.0)),
                float(inertia_node.attrib.get("iyy", 0.0)),
                float(inertia_node.attrib.get("izz", 0.0)),
            )

    props = root.find("properties")
    arm = kf = km = thrust_to_weight = None
    if props is not None:
        arm_attr = props.attrib.get("arm")
        kf_attr = props.attrib.get("kf")
        km_attr = props.attrib.get("km")
        twr_attr = props.attrib.get("thrust2weight")
        arm = float(arm_attr) if arm_attr is not None else None
        kf = float(kf_attr) if kf_attr is not None else None
        km = float(km_attr) if km_attr is not None else None
        thrust_to_weight = float(twr_attr) if twr_attr is not None else None

    return {
        "total_mass": total_mass if total_mass > 0.0 else None,
        "base_inertia": base_inertia,
        "arm": arm,
        "kf": kf,
        "km": km,
        "thrust_to_weight": thrust_to_weight,
    }


def resolved_min_hover_scale(args):
    if getattr(args, "disable_hover_accel_clip", False):
        return None
    if getattr(args, "min_hover_scale", None) is not None:
        return float(args.min_hover_scale)
    return 0.75


def resolved_max_hover_scale(args):
    if getattr(args, "disable_hover_accel_clip", False):
        return None
    if getattr(args, "max_hover_scale", None) is not None:
        return float(args.max_hover_scale)
    return 1.35


def controller_scalar(value, *idx):
    if hasattr(value, "detach"):
        data = value.detach().cpu().numpy()
    else:
        data = np.asarray(value)
    if data.ndim == 0:
        return float(data)
    if data.ndim == 1:
        if len(idx) == 0:
            return float(data[-1])
        return float(data[idx[-1]])
    for i in idx:
        data = data[i]
    return float(data)


def controller_vector_list(value, fallback_length: int = 3) -> list[float]:
    if value is None:
        return [0.0] * fallback_length
    if hasattr(value, "detach"):
        data = value.detach().cpu().numpy()
    else:
        data = np.asarray(value)
    if data.ndim == 0:
        return [float(data)] * fallback_length
    if data.ndim == 1:
        return [float(v) for v in data.tolist()]
    return [float(v) for v in data[-1].tolist()]


def quat_to_xyz_safe(quat: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat.unbind(dim=-1)

    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = torch.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    half_pi = torch.full_like(sinp, math.pi / 2.0)
    pitch = torch.where(torch.abs(sinp) >= 1.0, torch.sign(sinp) * half_pi, torch.asin(sinp))

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = torch.atan2(siny_cosp, cosy_cosp)

    return torch.stack([roll, pitch, yaw], dim=-1)


def world_ang_to_body(ang_world: torch.Tensor, quat_wxyz: torch.Tensor) -> torch.Tensor:
    return transform_by_quat(ang_world, inv_quat(quat_wxyz))


def load_env_cfg(current_dir, exp_name):
    logs_root = os.path.join(current_dir, "logs")
    if exp_name is None:
        env_cfg, _, _, _ = get_cfgs(current_dir=current_dir, config_name="s1_env_vel_px4_full_config", subfolder="envs")
        timestamp = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
        log_dir = os.path.join(logs_root, f"px4like_controller_bench_{timestamp}")
        os.makedirs(log_dir, exist_ok=True)
        return env_cfg, log_dir

    log_dir = os.path.join(logs_root, exp_name)
    cfg_path = os.path.join(log_dir, "cfgs.pkl")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"Could not find cfgs.pkl in {log_dir}")
    env_cfg, _, _, _, _ = pickle.load(open(cfg_path, "rb"))
    return env_cfg, log_dir


def commanded_velocity(sequence, t, args):
    if sequence == "hover":
        return 0.0, 0.0, 0.0, 0.0
    if t < args.warmup_s:
        return 0.0, 0.0, 0.0, 0.0

    local_t = t - args.warmup_s
    if sequence == "vx_step":
        return args.vx, 0.0, 0.0, 0.0
    if sequence == "vy_step":
        return 0.0, args.vy, 0.0, 0.0
    if sequence == "vz_step":
        return 0.0, 0.0, args.vz, 0.0
    if sequence == "circle_xy":
        omega = 2.0 * math.pi * args.circle_hz
        return (
            args.circle_speed * math.cos(omega * local_t),
            args.circle_speed * math.sin(omega * local_t),
            0.0,
            0.0,
        )
    if sequence == "xyz_wave":
        return (
            args.vx * math.sin(2.0 * math.pi * args.vx_hz * local_t),
            args.vy * math.sin(2.0 * math.pi * args.vy_hz * local_t + args.vy_phase_rad),
            args.vz * math.sin(2.0 * math.pi * args.vz_hz * local_t + args.vz_phase_rad),
            0.0,
        )
    raise ValueError(f"Unsupported sequence: {sequence}")


def commanded_body_rate(sequence, t, args):
    if sequence not in {"roll_rate_step", "pitch_rate_step", "yaw_rate_step"}:
        raise ValueError(f"Unsupported body-rate sequence: {sequence}")
    if t < args.warmup_s:
        return 0.0, 0.0, 0.0
    if sequence == "roll_rate_step":
        return args.roll_rate_step, 0.0, 0.0
    if sequence == "pitch_rate_step":
        return 0.0, args.pitch_rate_step, 0.0
    return 0.0, 0.0, args.yaw_rate_step


def commanded_target_position(sequence, t, args, base_init_pos):
    target = np.array(base_init_pos, dtype=np.float64).copy()
    yaw = math.radians(args.target_yaw_deg)
    if sequence == "hover" or t < args.warmup_s:
        return target, yaw
    if sequence == "pos_step":
        target[0] += args.pos_step_x
        target[1] += args.pos_step_y
        target[2] += args.pos_step_z
        return target, yaw
    raise ValueError(f"Unsupported PPC target sequence: {sequence}")


def parse_sweep_frequencies(spec: str) -> list[float]:
    spec = spec.strip()
    if "," in spec:
        return [float(x.strip()) for x in spec.split(",") if x.strip()]
    if ":" in spec:
        parts = [float(x.strip()) for x in spec.split(":")]
        if len(parts) != 3:
            raise ValueError("Frequency sweep range must be start:stop:step")
        start, stop, step = parts
        if step <= 0:
            raise ValueError("Frequency sweep step must be > 0")
        values = []
        cur = start
        while cur <= stop + 1e-9:
            values.append(round(cur, 6))
            cur += step
        return values
    return [float(spec)]


def rmse(cmd: np.ndarray, actual: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(cmd - actual))))


def estimate_phase_lag_seconds(cmd: np.ndarray, actual: np.ndarray, dt: float, max_lag_s: float = 2.0) -> float:
    cmd_centered = cmd - np.mean(cmd)
    actual_centered = actual - np.mean(actual)
    max_lag_steps = min(int(max_lag_s / dt), len(cmd_centered) - 1)
    if max_lag_steps <= 1:
        return 0.0

    best_lag = 0
    best_score = -np.inf
    for lag in range(-max_lag_steps, max_lag_steps + 1):
        if lag < 0:
            c = cmd_centered[-lag:]
            a = actual_centered[: len(c)]
        elif lag > 0:
            c = cmd_centered[:-lag]
            a = actual_centered[lag:]
        else:
            c = cmd_centered
            a = actual_centered
        if len(c) < 10:
            continue
        score = float(np.dot(c, a))
        if score > best_score:
            best_score = score
            best_lag = lag
    return float(best_lag * dt)


def amplitude_ratio(cmd: np.ndarray, actual: np.ndarray) -> float:
    cmd_amp = 0.5 * (np.max(cmd) - np.min(cmd))
    actual_amp = 0.5 * (np.max(actual) - np.min(actual))
    if cmd_amp < 1e-6:
        return 0.0
    return float(actual_amp / cmd_amp)


class PX4ControllerBench:
    def __init__(
        self,
        env_cfg,
        urdf_path=SUSPENDED_SYSTEM_URDF,
        device="cuda",
        show_viewer=False,
        record=False,
        vel_p_xy=1.5,
        vel_p_z=2.0,
        vel_i_xy=0.0,
        vel_i_z=0.3,
        vel_d_xy=0.0,
        vel_d_z=0.0,
        att_p_xy_base=6.5,
        att_p_yaw_base=2.8,
        rate_p_xy_base=0.5,
        rate_p_yaw_base=0.2,
        rate_i_xy_base=0.08,
        rate_i_yaw_base=0.05,
        rate_d_xy_base=0.001,
        controller_mode="velocity_stack",
        min_hover_scale=None,
        max_hover_scale=None,
        use_paper_exact_fz=False,
        protect_b_term_low_thrust=False,
        b_term_scale_floor=0.15,
        b_term_protect_band=0.35,
        protect_yaw_ppc_boundary=False,
        yaw_xi_clip=0.98,
        protect_b_term_hard_limit=False,
        b_term_limit_rad_s=2.0,
        ppc_freeze_rho=False,
        genesis_geo_disturbance_alpha=0.0,
    ):
        self.device = torch.device(device)
        self.env_cfg = env_cfg
        self.urdf_path = str(urdf_path)
        self.urdf_stem = Path(self.urdf_path).stem
        self.urdf_dynamics = parse_quad_urdf_dynamics(self.urdf_path)
        self.dt = 0.01
        self.record = record
        self.controller_mode = controller_mode
        self.attitude_gain_scale = controller_attitude_gain_scale(env_cfg)
        self.rate_gain_scale = controller_rate_gain_scale(env_cfg)
        self.hover_thrust = controller_hover_thrust(env_cfg)
        self.vehicle_mass = float(self.urdf_dynamics["total_mass"] or controller_total_mass(env_cfg))
        base_inertia = self.urdf_dynamics["base_inertia"] or (5.6e-4, 5.6e-4, 8.6e-4)
        self.vehicle_inertia = tuple(float(v) for v in base_inertia)
        self.vehicle_arm = float(self.urdf_dynamics["arm"] or 0.08)
        self.vehicle_kf = float(self.urdf_dynamics["kf"] or 3.16e-10)
        self.vehicle_km = float(self.urdf_dynamics["km"] or 7.94e-12)
        self.vehicle_twr_max = float(env_cfg["TWR_max"])

        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=2),
            viewer_options=gs.options.ViewerOptions(
                max_FPS=env_cfg["max_visualize_FPS"],
                camera_pos=(0.0, 7.0, 3.0),
                camera_lookat=(0.0, 0.0, 2.0),
                camera_fov=40,
            ),
            vis_options=gs.options.VisOptions(rendered_envs_idx=[0], background_color=(0.9, 0.9, 0.9)),
            rigid_options=gs.options.RigidOptions(
                dt=self.dt,
                constraint_solver=gs.constraint_solver.Newton,
                enable_collision=False,
                enable_joint_limit=False,
            ),
            show_viewer=show_viewer,
        )

        self.scene.add_entity(
            morph=gs.morphs.Plane(),
            surface=gs.surfaces.Default(
                diffuse_texture=gs.textures.ImageTexture(image_path="urdf/plane/checker_blue.png"),
            ),
        )

        if record:
            self.cam = self.scene.add_camera(
                res=(1920, 1080),
                pos=(0.0, 10.0, 3.0),
                lookat=(0.0, 0.0, 1.5),
                fov=30,
                GUI=True,
            )
        else:
            self.cam = None

        self.base_init_pos = torch.tensor(env_cfg["base_init_pos"], device=self.device, dtype=gs.tc_float)
        self.base_init_quat = torch.tensor(env_cfg["base_init_quat"], device=self.device, dtype=gs.tc_float)
        self.inv_base_init_quat = inv_quat(self.base_init_quat)

        self.drone = self.scene.add_entity(
            morph=gs.morphs.Drone(file=self.urdf_path),
            surface=gs.surfaces.Rough(
                diffuse_texture=gs.textures.ColorTexture(color=(1.0, 0.2, 0.2)),
            ),
        )
        self.scene.build(n_envs=1)
        try:
            self.payload_link = self.drone.get_link(name="end_sphere")
            self.has_payload = True
        except Exception:
            self.payload_link = None
            self.has_payload = False

        if controller_mode == "velocity_stack":
            self.controller = PX4LikeVelController(
                num_envs=1,
                device=str(self.device),
                vel_p=(vel_p_xy, vel_p_xy, vel_p_z),
                vel_i=(vel_i_xy, vel_i_xy, vel_i_z),
                vel_d=(vel_d_xy, vel_d_xy, vel_d_z),
                att_p=(
                    att_p_xy_base * self.attitude_gain_scale,
                    att_p_xy_base * self.attitude_gain_scale,
                    att_p_yaw_base * self.attitude_gain_scale,
                ),
                rate_p=(
                    rate_p_xy_base * self.rate_gain_scale,
                    rate_p_xy_base * self.rate_gain_scale,
                    rate_p_yaw_base * self.rate_gain_scale,
                ),
                rate_i=(
                    rate_i_xy_base * self.rate_gain_scale,
                    rate_i_xy_base * self.rate_gain_scale,
                    rate_i_yaw_base * self.rate_gain_scale,
                ),
                rate_d=(
                    rate_d_xy_base * self.rate_gain_scale,
                    rate_d_xy_base * self.rate_gain_scale,
                    0.0,
                ),
                hover_thrust=self.hover_thrust,
            )
        elif controller_mode in {"ppc", "ppc_velocity"}:
            self.controller = PPCControllerAdapter(
                hover_thrust=self.hover_thrust,
                mass=self.vehicle_mass,
                inertia_diag=self.vehicle_inertia,
                arm_length=self.vehicle_arm,
                kf=self.vehicle_kf,
                km=self.vehicle_km,
                thrust_to_weight=self.vehicle_twr_max,
                min_hover_scale=min_hover_scale,
                max_hover_scale=max_hover_scale,
                use_paper_exact_fz=use_paper_exact_fz,
                protect_b_term_low_thrust=protect_b_term_low_thrust,
                b_term_scale_floor=b_term_scale_floor,
                b_term_protect_band=b_term_protect_band,
                protect_yaw_ppc_boundary=protect_yaw_ppc_boundary,
                yaw_xi_clip=yaw_xi_clip,
                protect_b_term_hard_limit=protect_b_term_hard_limit,
                b_term_limit_rad_s=b_term_limit_rad_s,
                freeze_rho=ppc_freeze_rho,
            )
        elif controller_mode == "genesis_geo":
            self.controller = GenesisGeometricController(
                num_envs=1,
                device=str(self.device),
                mass=self.vehicle_mass,
                hover_thrust=self.hover_thrust,
                disturbance_alpha=genesis_geo_disturbance_alpha,
            )
        else:
            raise ValueError(f"Unsupported controller_mode: {controller_mode}")

        self.mixer_matrix = torch.tensor(
            [
                [1.0, -1.0, -1.0, -1.0],
                [1.0, -1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0, -1.0],
                [1.0, 1.0, -1.0, 1.0],
            ],
            device=self.device,
            dtype=gs.tc_float,
        )

        self.base_pos = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.last_base_pos = torch.zeros_like(self.base_pos)
        self.base_quat = torch.zeros((1, 4), device=self.device, dtype=gs.tc_float)
        self.base_euler = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.base_lin_vel = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.base_ang_vel_world = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.base_ang_vel = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.payload_pos = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.last_payload_pos = torch.zeros_like(self.payload_pos)
        self.payload_init_pos = torch.zeros((3,), device=self.device, dtype=gs.tc_float)
        self.payload_lin_vel = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.cable_angle = torch.zeros((1, 2), device=self.device, dtype=gs.tc_float)
        self.last_cable_angle = torch.zeros_like(self.cable_angle)
        self.cable_angle_vel = torch.zeros_like(self.cable_angle)
        self.cable_body_angle = torch.zeros((1,), device=self.device, dtype=gs.tc_float)

        self.last_vel_sp = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.last_target_pos = self.base_init_pos.unsqueeze(0).clone()
        self.last_target_yaw = torch.zeros((1,), device=self.device, dtype=gs.tc_float)
        self.last_ppc_time = torch.zeros((1,), device=self.device, dtype=gs.tc_float)
        self.last_pos_err = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.last_rho_pos = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.last_xi_pos = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.last_epsilon_pos = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.last_r_pos_diag = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.last_vel_err = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.last_rho_vel = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.last_xi_vel = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.last_epsilon_vel = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.last_r_vel_diag = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.last_thrust_xy_denom = torch.zeros((1,), device=self.device, dtype=gs.tc_float)
        self.last_tilt_ref_raw = torch.zeros((1, 2), device=self.device, dtype=gs.tc_float)
        self.last_tilt_ref = torch.zeros((1, 2), device=self.device, dtype=gs.tc_float)
        self.last_current_tilt = torch.zeros((1, 2), device=self.device, dtype=gs.tc_float)
        self.last_z_term_base = torch.zeros((1,), device=self.device, dtype=gs.tc_float)
        self.last_z_term_feedback = torch.zeros((1,), device=self.device, dtype=gs.tc_float)
        self.last_z_term_feedback_safe = torch.zeros((1,), device=self.device, dtype=gs.tc_float)
        self.last_thrust_acc_raw = torch.zeros((1,), device=self.device, dtype=gs.tc_float)
        self.last_thrust_acc_clipped = torch.zeros((1,), device=self.device, dtype=gs.tc_float)
        self.last_rho_angular = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.last_epsilon_angular = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.last_r_angular_diag = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.last_tilt_err = torch.zeros((1, 2), device=self.device, dtype=gs.tc_float)
        self.last_yaw_err = torch.zeros((1,), device=self.device, dtype=gs.tc_float)
        self.last_a_term = torch.zeros((1, 2), device=self.device, dtype=gs.tc_float)
        self.last_b_term = torch.zeros((1,), device=self.device, dtype=gs.tc_float)
        self.last_cos_theta = torch.zeros((1,), device=self.device, dtype=gs.tc_float)
        self.last_j_phitheta_det = torch.zeros((1,), device=self.device, dtype=gs.tc_float)
        self.last_omega_err = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.last_rho_omega = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.last_xi_omega = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.last_epsilon_omega = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.last_r_omega_diag = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.last_tau_inertial = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.last_angular_err = torch.zeros((1, 3), device=self.device, dtype=gs.tc_float)
        self.last_motor_outputs = torch.zeros((1, 4), device=self.device, dtype=gs.tc_float)
        self.last_motor_sat_frac = torch.zeros((1,), device=self.device, dtype=gs.tc_float)
        self.last_controls = torch.zeros((1, 4), device=self.device, dtype=gs.tc_float)
        self.yaw_sp = torch.zeros((1,), device=self.device, dtype=gs.tc_float)
        self.yaw_rate_cmd = torch.zeros((1,), device=self.device, dtype=gs.tc_float)

        self.reset()

    def reset(self):
        self.drone.set_pos(self.base_init_pos.unsqueeze(0), zero_velocity=True, envs_idx=[0])
        self.drone.set_quat(self.base_init_quat.unsqueeze(0), zero_velocity=True, envs_idx=[0])
        self.drone.zero_all_dofs_velocity([0])

        self.controller.reset()
        self.yaw_sp.zero_()
        self.yaw_rate_cmd.zero_()
        self.last_vel_sp.zero_()
        self.last_motor_outputs.zero_()
        self.last_motor_sat_frac.zero_()
        self.last_controls.zero_()
        self.last_controls[:, 0] = self.hover_thrust
        self.last_target_pos[:] = self.base_init_pos.unsqueeze(0)
        self.last_target_yaw.zero_()
        self.last_ppc_time.zero_()
        self.last_pos_err.zero_()
        self.last_vel_err.zero_()
        self.last_rho_vel.zero_()
        self.last_xi_vel.zero_()
        self.last_epsilon_vel.zero_()
        self.last_r_vel_diag.zero_()
        self.last_thrust_xy_denom.zero_()
        self.last_tilt_ref_raw.zero_()
        self.last_tilt_ref.zero_()
        self.last_current_tilt.zero_()
        self.last_z_term_base.zero_()
        self.last_z_term_feedback.zero_()
        self.last_z_term_feedback_safe.zero_()
        self.last_thrust_acc_raw.zero_()
        self.last_thrust_acc_clipped.zero_()
        self.last_rho_angular.zero_()
        self.last_epsilon_angular.zero_()
        self.last_r_angular_diag.zero_()
        self.last_tilt_err.zero_()
        self.last_yaw_err.zero_()
        self.last_a_term.zero_()
        self.last_b_term.zero_()
        self.last_cos_theta.zero_()
        self.last_j_phitheta_det.zero_()
        self.last_omega_err.zero_()
        self.last_rho_omega.zero_()
        self.last_xi_omega.zero_()
        self.last_epsilon_omega.zero_()
        self.last_r_omega_diag.zero_()
        self.last_tau_inertial.zero_()
        self.last_angular_err.zero_()
        self.update_state_buffers()
        self.payload_init_pos[:] = self.payload_pos[0]

    def update_state_buffers(self):
        self.last_base_pos[:] = self.base_pos[:]
        self.base_pos[:] = self.drone.get_pos()
        self.base_quat[:] = self.drone.get_quat()
        self.base_euler = quat_to_xyz_safe(
            transform_quat_by_quat(torch.ones_like(self.base_quat) * self.inv_base_init_quat, self.base_quat)
        )
        self.base_lin_vel[:] = self.drone.get_vel()
        self.base_ang_vel_world[:] = self.drone.get_ang()
        self.base_ang_vel[:] = world_ang_to_body(self.base_ang_vel_world, self.base_quat)
        self.last_payload_pos[:] = self.payload_pos[:]
        if self.has_payload:
            self.payload_pos[:] = self.payload_link.get_pos()
            self.payload_lin_vel[:] = self.payload_link.get_vel()

            self.last_cable_angle[:] = self.cable_angle[:]
            cable_vector = self.payload_pos - self.base_pos
            self.cable_angle[:, 0] = torch.atan2(cable_vector[:, 0], -cable_vector[:, 2])
            self.cable_angle[:, 1] = torch.atan2(cable_vector[:, 1], -cable_vector[:, 2])
            self.cable_angle_vel[:] = (self.cable_angle - self.last_cable_angle) / self.dt

            cable_vector_normalized = cable_vector / torch.clamp(torch.norm(cable_vector, dim=1, keepdim=True), min=1e-6)
            rotmat = quat_to_R(self.base_quat)
            body_z_axis = -rotmat[:, :, 2]
            dot_product = torch.sum(cable_vector_normalized * body_z_axis, dim=1)
            self.cable_body_angle = torch.acos(torch.clamp(dot_product, -1.0, 1.0))
        else:
            self.payload_pos[:] = self.base_pos[:]
            self.payload_lin_vel[:] = self.base_lin_vel[:]
            self.last_cable_angle.zero_()
            self.cable_angle.zero_()
            self.cable_angle_vel.zero_()
            self.cable_body_angle.zero_()

    def step_velocity_command(self, vx, vy, vz, yaw_rate):
        if self.controller_mode != "velocity_stack":
            raise RuntimeError("step_velocity_command is only valid in velocity_stack mode")
        cur_vel = self.drone.get_vel()
        cur_quat = self.drone.get_quat()
        cur_ang_body = world_ang_to_body(self.drone.get_ang(), cur_quat)

        self.yaw_rate_cmd[:] = cur_vel.new_tensor([yaw_rate])
        vel_sp = cur_vel.new_tensor([[vx, vy, vz]])
        self.last_vel_sp = vel_sp.clone()
        self.yaw_sp = (self.yaw_sp + self.yaw_rate_cmd * self.dt + math.pi) % (2.0 * math.pi) - math.pi

        thrust_cmd, torque_cmd, _, _ = self.controller.update(
            vel_sp=vel_sp,
            vel_world=cur_vel,
            quat_wxyz=cur_quat,
            ang_vel_body=cur_ang_body,
            dt=self.dt,
            yaw_sp=self.yaw_sp,
        )
        controls = torch.cat([thrust_cmd.unsqueeze(-1), torque_cmd], dim=-1)
        motor_outputs = torch.matmul(controls, self.mixer_matrix.t()).clamp(0.0, 1.0)
        motor_sat_mask = (motor_outputs <= 1e-4) | (motor_outputs >= 1.0 - 1e-4)
        self.last_controls = controls.clone()
        self.last_motor_outputs = motor_outputs.clone()
        self.last_motor_sat_frac = motor_sat_mask.sum(dim=-1).to(gs.tc_float) / motor_outputs.shape[-1]

        self.drone.set_propellels_rpm(
            motor_outputs * torch.sqrt(torch.tensor(self.vehicle_twr_max, device=self.device)) * 14468.429183500699 * 4.71
        )
        self.scene.step()
        self.update_state_buffers()

    def step_body_rate_command(self, p_cmd, q_cmd, r_cmd):
        if self.controller_mode != "velocity_stack":
            raise RuntimeError("step_body_rate_command is only valid in velocity_stack mode")
        cur_ang_body = world_ang_to_body(self.drone.get_ang(), self.drone.get_quat())
        rate_sp = cur_ang_body.new_tensor([[p_cmd, q_cmd, r_cmd]])
        torque_cmd = self.controller.rate_to_torque(rate_sp, cur_ang_body, self.dt)
        thrust_cmd = cur_ang_body.new_tensor([self.hover_thrust])
        self.controller.last_rate_sp = rate_sp.clone()
        self.controller.last_thrust_cmd = thrust_cmd.clone()
        self.last_vel_sp.zero_()
        self.yaw_rate_cmd[:] = cur_ang_body.new_tensor([r_cmd])

        controls = torch.cat([thrust_cmd.unsqueeze(-1), torque_cmd], dim=-1)
        motor_outputs = torch.matmul(controls, self.mixer_matrix.t()).clamp(0.0, 1.0)
        motor_sat_mask = (motor_outputs <= 1e-4) | (motor_outputs >= 1.0 - 1e-4)
        self.last_controls = controls.clone()
        self.last_motor_outputs = motor_outputs.clone()
        self.last_motor_sat_frac = motor_sat_mask.sum(dim=-1).to(gs.tc_float) / motor_outputs.shape[-1]

        self.drone.set_propellels_rpm(
            motor_outputs * torch.sqrt(torch.tensor(self.vehicle_twr_max, device=self.device)) * 14468.429183500699 * 4.71
        )
        self.scene.step()
        self.update_state_buffers()

    def step_genesis_geo_velocity_command(self, vx, vy, vz, yaw_rate):
        if self.controller_mode != "genesis_geo":
            raise RuntimeError("step_genesis_geo_velocity_command is only valid in genesis_geo mode")
        cur_vel = self.drone.get_vel()
        cur_quat = self.drone.get_quat()
        cur_ang_body = world_ang_to_body(self.drone.get_ang(), cur_quat)

        self.yaw_rate_cmd[:] = cur_vel.new_tensor([yaw_rate])
        vel_sp = cur_vel.new_tensor([[vx, vy, vz]])
        target_pos = self.base_pos + vel_sp * self.dt
        target_acc = torch.zeros_like(vel_sp)
        self.last_vel_sp = vel_sp.clone()
        self.last_target_pos[:] = target_pos
        self.yaw_sp = (self.yaw_sp + self.yaw_rate_cmd * self.dt + math.pi) % (2.0 * math.pi) - math.pi
        self.last_target_yaw[:] = self.yaw_sp[:]

        thrust_cmd, torque_cmd, _, _ = self.controller.update(
            pos=self.base_pos,
            vel=cur_vel,
            quat_wxyz=cur_quat,
            ang_vel_body=cur_ang_body,
            target_pos=None,
            target_vel=vel_sp,
            target_acc=target_acc,
            yaw_sp=self.yaw_sp,
            yaw_rate_sp=self.yaw_rate_cmd,
            last_collective=self.last_controls[:, 0],
            dt=self.dt,
        )
        controls = torch.cat([thrust_cmd.unsqueeze(-1), torque_cmd], dim=-1)
        motor_outputs = torch.matmul(controls, self.mixer_matrix.t()).clamp(0.0, 1.0)
        motor_sat_mask = (motor_outputs <= 1e-4) | (motor_outputs >= 1.0 - 1e-4)
        self.last_controls = controls.clone()
        self.last_motor_outputs = motor_outputs.clone()
        self.last_motor_sat_frac = motor_sat_mask.sum(dim=-1).to(gs.tc_float) / motor_outputs.shape[-1]

        self.drone.set_propellels_rpm(
            motor_outputs * torch.sqrt(torch.tensor(self.vehicle_twr_max, device=self.device)) * 14468.429183500699 * 4.71
        )
        self.scene.step()
        self.update_state_buffers()

    def step_position_command(self, target_pos, target_yaw, t):
        if self.controller_mode != "ppc":
            raise RuntimeError("step_position_command is only valid in ppc mode")

        cur_vel = self.drone.get_vel()
        self.last_target_pos[:] = cur_vel.new_tensor([target_pos])
        self.yaw_sp[:] = cur_vel.new_tensor([target_yaw])
        self.last_target_yaw[:] = cur_vel.new_tensor([target_yaw])

        state = np.concatenate(
            [
                self.base_pos[0].detach().cpu().numpy(),
                self.base_lin_vel[0].detach().cpu().numpy(),
                self.base_euler[0].detach().cpu().numpy(),
                self.base_ang_vel[0].detach().cpu().numpy(),
            ]
        )
        thrust_cmd, torque_cmd_np = self.controller.update(
            state=state,
            target_pos=target_pos,
            target_yaw=target_yaw,
            t=t,
        )
        debug = self.controller.export_debug_tensors(self.device)
        self.last_vel_sp = debug["last_vel_ref"].to(dtype=gs.tc_float)
        self.last_pos_err = debug["last_pos_err"].to(dtype=gs.tc_float)
        self.last_rho_pos = debug["last_rho_pos"].to(dtype=gs.tc_float)
        self.last_xi_pos = debug["last_xi_pos"].to(dtype=gs.tc_float)
        self.last_epsilon_pos = debug["last_epsilon_pos"].to(dtype=gs.tc_float)
        self.last_r_pos_diag = debug["last_r_pos_diag"].to(dtype=gs.tc_float)
        self.last_vel_err = debug["last_vel_err"].to(dtype=gs.tc_float)
        self.last_rho_vel = debug["last_rho_vel"].to(dtype=gs.tc_float)
        self.last_xi_vel = debug["last_xi_vel"].to(dtype=gs.tc_float)
        self.last_epsilon_vel = debug["last_epsilon_vel"].to(dtype=gs.tc_float)
        self.last_r_vel_diag = debug["last_r_vel_diag"].to(dtype=gs.tc_float)
        self.last_thrust_xy_denom = debug["last_thrust_xy_denom"].to(dtype=gs.tc_float)
        self.last_tilt_ref_raw = debug["last_tilt_ref_raw"].to(dtype=gs.tc_float)
        self.last_tilt_ref = debug["last_tilt_ref"].to(dtype=gs.tc_float)
        self.last_current_tilt = debug["last_current_tilt"].to(dtype=gs.tc_float)
        self.last_z_term_base = debug["last_z_term_base"].to(dtype=gs.tc_float)
        self.last_z_term_feedback = debug["last_z_term_feedback"].to(dtype=gs.tc_float)
        self.last_z_term_feedback_safe = debug["last_z_term_feedback_safe"].to(dtype=gs.tc_float)
        self.last_thrust_acc_raw = debug["last_thrust_acc_raw"].to(dtype=gs.tc_float)
        self.last_thrust_acc_clipped = debug["last_thrust_acc_clipped"].to(dtype=gs.tc_float)
        self.last_rho_angular = debug["last_rho_angular"].to(dtype=gs.tc_float)
        self.last_epsilon_angular = debug["last_epsilon_angular"].to(dtype=gs.tc_float)
        self.last_r_angular_diag = debug["last_r_angular_diag"].to(dtype=gs.tc_float)
        self.last_tilt_err = debug["last_tilt_err"].to(dtype=gs.tc_float)
        self.last_yaw_err = debug["last_yaw_err"].to(dtype=gs.tc_float)
        self.last_a_term = debug["last_a_term"].to(dtype=gs.tc_float)
        self.last_b_term = debug["last_b_term"].to(dtype=gs.tc_float)
        self.last_cos_theta = debug["last_cos_theta"].to(dtype=gs.tc_float)
        self.last_j_phitheta_det = debug["last_j_phitheta_det"].to(dtype=gs.tc_float)
        self.last_omega_err = debug["last_omega_err"].to(dtype=gs.tc_float)
        self.last_rho_omega = debug["last_rho_omega"].to(dtype=gs.tc_float)
        self.last_xi_omega = debug["last_xi_omega"].to(dtype=gs.tc_float)
        self.last_epsilon_omega = debug["last_epsilon_omega"].to(dtype=gs.tc_float)
        self.last_r_omega_diag = debug["last_r_omega_diag"].to(dtype=gs.tc_float)
        self.last_tau_inertial = debug["last_tau_inertial"].to(dtype=gs.tc_float)
        self.last_angular_err = debug["last_angular_err"].to(dtype=gs.tc_float)
        self.last_ppc_time[:] = cur_vel.new_tensor([self.controller.last_time])
        self.yaw_rate_cmd.zero_()
        controls = torch.cat(
            [
                debug["last_thrust_cmd"].to(dtype=gs.tc_float).unsqueeze(-1),
                debug["last_torque_cmd"].to(dtype=gs.tc_float),
            ],
            dim=-1,
        )
        self.last_controls = controls.clone()
        motor_outputs = torch.matmul(controls, self.mixer_matrix.t()).clamp(0.0, 1.0)
        motor_sat_mask = (motor_outputs <= 1e-4) | (motor_outputs >= 1.0 - 1e-4)
        self.last_motor_outputs = motor_outputs.clone()
        self.last_motor_sat_frac = motor_sat_mask.sum(dim=-1).to(gs.tc_float) / motor_outputs.shape[-1]

        self.drone.set_propellels_rpm(
            motor_outputs * torch.sqrt(torch.tensor(self.vehicle_twr_max, device=self.device)) * 14468.429183500699 * 4.71
        )
        self.scene.step()
        self.update_state_buffers()

    def step_ppc_velocity_command(self, vx, vy, vz, yaw_rate, t):
        if self.controller_mode != "ppc_velocity":
            raise RuntimeError("step_ppc_velocity_command is only valid in ppc_velocity mode")

        cur_vel = self.drone.get_vel()
        self.last_target_pos[:] = self.base_pos[:]
        self.yaw_rate_cmd[:] = cur_vel.new_tensor([yaw_rate])
        self.yaw_sp = (self.yaw_sp + self.yaw_rate_cmd * self.dt + math.pi) % (2.0 * math.pi) - math.pi
        self.last_target_yaw[:] = self.yaw_sp[:]

        state = np.concatenate(
            [
                self.base_pos[0].detach().cpu().numpy(),
                self.base_lin_vel[0].detach().cpu().numpy(),
                self.base_euler[0].detach().cpu().numpy(),
                self.base_ang_vel[0].detach().cpu().numpy(),
            ]
        )
        vel_cmd = np.array([vx, vy, vz], dtype=np.float64)
        thrust_cmd, torque_cmd = self.controller.update_velocity_mode(
            state=state,
            vel_cmd=vel_cmd,
            target_yaw=float(self.yaw_sp[0].item()),
            t=t,
        )
        debug = self.controller.export_debug_tensors(self.device)
        self.last_vel_sp = debug["last_vel_ref"].to(dtype=gs.tc_float)
        self.last_pos_err = debug["last_pos_err"].to(dtype=gs.tc_float)
        self.last_rho_pos = debug["last_rho_pos"].to(dtype=gs.tc_float)
        self.last_xi_pos = debug["last_xi_pos"].to(dtype=gs.tc_float)
        self.last_epsilon_pos = debug["last_epsilon_pos"].to(dtype=gs.tc_float)
        self.last_r_pos_diag = debug["last_r_pos_diag"].to(dtype=gs.tc_float)
        self.last_vel_err = debug["last_vel_err"].to(dtype=gs.tc_float)
        self.last_rho_vel = debug["last_rho_vel"].to(dtype=gs.tc_float)
        self.last_xi_vel = debug["last_xi_vel"].to(dtype=gs.tc_float)
        self.last_epsilon_vel = debug["last_epsilon_vel"].to(dtype=gs.tc_float)
        self.last_r_vel_diag = debug["last_r_vel_diag"].to(dtype=gs.tc_float)
        self.last_thrust_xy_denom = debug["last_thrust_xy_denom"].to(dtype=gs.tc_float)
        self.last_tilt_ref_raw = debug["last_tilt_ref_raw"].to(dtype=gs.tc_float)
        self.last_tilt_ref = debug["last_tilt_ref"].to(dtype=gs.tc_float)
        self.last_current_tilt = debug["last_current_tilt"].to(dtype=gs.tc_float)
        self.last_z_term_base = debug["last_z_term_base"].to(dtype=gs.tc_float)
        self.last_z_term_feedback = debug["last_z_term_feedback"].to(dtype=gs.tc_float)
        self.last_z_term_feedback_safe = debug["last_z_term_feedback_safe"].to(dtype=gs.tc_float)
        self.last_thrust_acc_raw = debug["last_thrust_acc_raw"].to(dtype=gs.tc_float)
        self.last_thrust_acc_clipped = debug["last_thrust_acc_clipped"].to(dtype=gs.tc_float)
        self.last_rho_angular = debug["last_rho_angular"].to(dtype=gs.tc_float)
        self.last_epsilon_angular = debug["last_epsilon_angular"].to(dtype=gs.tc_float)
        self.last_r_angular_diag = debug["last_r_angular_diag"].to(dtype=gs.tc_float)
        self.last_tilt_err = debug["last_tilt_err"].to(dtype=gs.tc_float)
        self.last_yaw_err = debug["last_yaw_err"].to(dtype=gs.tc_float)
        self.last_a_term = debug["last_a_term"].to(dtype=gs.tc_float)
        self.last_b_term = debug["last_b_term"].to(dtype=gs.tc_float)
        self.last_cos_theta = debug["last_cos_theta"].to(dtype=gs.tc_float)
        self.last_j_phitheta_det = debug["last_j_phitheta_det"].to(dtype=gs.tc_float)
        self.last_omega_err = debug["last_omega_err"].to(dtype=gs.tc_float)
        self.last_rho_omega = debug["last_rho_omega"].to(dtype=gs.tc_float)
        self.last_xi_omega = debug["last_xi_omega"].to(dtype=gs.tc_float)
        self.last_epsilon_omega = debug["last_epsilon_omega"].to(dtype=gs.tc_float)
        self.last_r_omega_diag = debug["last_r_omega_diag"].to(dtype=gs.tc_float)
        self.last_tau_inertial = debug["last_tau_inertial"].to(dtype=gs.tc_float)
        self.last_angular_err = debug["last_angular_err"].to(dtype=gs.tc_float)
        self.last_ppc_time[:] = cur_vel.new_tensor([self.controller.last_time])

        controls = torch.cat(
            [
                debug["last_thrust_cmd"].to(dtype=gs.tc_float).unsqueeze(-1),
                debug["last_torque_cmd"].to(dtype=gs.tc_float),
            ],
            dim=-1,
        )
        self.last_controls = controls.clone()
        motor_outputs = torch.matmul(controls, self.mixer_matrix.t()).clamp(0.0, 1.0)
        motor_sat_mask = (motor_outputs <= 1e-4) | (motor_outputs >= 1.0 - 1e-4)
        self.last_motor_outputs = motor_outputs.clone()
        self.last_motor_sat_frac = motor_sat_mask.sum(dim=-1).to(gs.tc_float) / motor_outputs.shape[-1]

        self.drone.set_propellels_rpm(
            motor_outputs * torch.sqrt(torch.tensor(self.vehicle_twr_max, device=self.device)) * 14468.429183500699 * 4.71
        )
        self.scene.step()
        self.update_state_buffers()

def build_trace_row(bench, step_idx, sequence_name):
    row = {
        "step": int(step_idx),
        "time": float(step_idx * bench.dt),
        "controller_mode": bench.controller_mode,
        "sequence": sequence_name,
        "has_payload": int(bench.has_payload),
        "uav_x": float(bench.base_pos[0, 0].item()),
        "uav_y": float(bench.base_pos[0, 1].item()),
        "uav_z": float(bench.base_pos[0, 2].item()),
        "target_x": float(bench.last_target_pos[0, 0].item()),
        "target_y": float(bench.last_target_pos[0, 1].item()),
        "target_z": float(bench.last_target_pos[0, 2].item()),
        "target_yaw_deg": float(bench.last_target_yaw[0].item() * RAD2DEG),
        "uav_vx": float(bench.base_lin_vel[0, 0].item()),
        "uav_vy": float(bench.base_lin_vel[0, 1].item()),
        "uav_vz": float(bench.base_lin_vel[0, 2].item()),
        "vx_cmd": float(bench.last_vel_sp[0, 0].item()),
        "vy_cmd": float(bench.last_vel_sp[0, 1].item()),
        "vz_cmd": float(bench.last_vel_sp[0, 2].item()),
        "yaw_rate_cmd": float(bench.yaw_rate_cmd[0].item()),
        "vel_err_x": float((bench.last_vel_sp[0, 0] - bench.base_lin_vel[0, 0]).item()),
        "vel_err_y": float((bench.last_vel_sp[0, 1] - bench.base_lin_vel[0, 1]).item()),
        "vel_err_z": float((bench.last_vel_sp[0, 2] - bench.base_lin_vel[0, 2]).item()),
        "acc_cmd_x": controller_scalar(bench.controller.last_acc_cmd, -1, 0),
        "acc_cmd_y": controller_scalar(bench.controller.last_acc_cmd, -1, 1),
        "acc_cmd_z": controller_scalar(bench.controller.last_acc_cmd, -1, 2),
        "rate_sp_x": controller_scalar(bench.controller.last_rate_sp, -1, 0),
        "rate_sp_y": controller_scalar(bench.controller.last_rate_sp, -1, 1),
        "rate_sp_z": controller_scalar(bench.controller.last_rate_sp, -1, 2),
        "p_cmd": controller_scalar(bench.controller.last_rate_sp, -1, 0),
        "q_cmd": controller_scalar(bench.controller.last_rate_sp, -1, 1),
        "r_cmd": controller_scalar(bench.controller.last_rate_sp, -1, 2),
        "thrust_cmd": controller_scalar(bench.controller.last_thrust_cmd, -1),
        "torque_x": controller_scalar(bench.controller.last_torque_cmd, -1, 0),
        "torque_y": controller_scalar(bench.controller.last_torque_cmd, -1, 1),
        "torque_z": controller_scalar(bench.controller.last_torque_cmd, -1, 2),
        "motor_0": float(bench.last_motor_outputs[0, 0].item()),
        "motor_1": float(bench.last_motor_outputs[0, 1].item()),
        "motor_2": float(bench.last_motor_outputs[0, 2].item()),
        "motor_3": float(bench.last_motor_outputs[0, 3].item()),
        "motor_sat_frac": float(bench.last_motor_sat_frac[0].item()),
        "roll_deg": float(bench.base_euler[0, 0].item() * RAD2DEG),
        "pitch_deg": float(bench.base_euler[0, 1].item() * RAD2DEG),
        "yaw_deg": float(bench.base_euler[0, 2].item() * RAD2DEG),
        "roll_rate": float(bench.base_ang_vel[0, 0].item()),
        "pitch_rate": float(bench.base_ang_vel[0, 1].item()),
        "yaw_rate": float(bench.base_ang_vel[0, 2].item()),
        "p": float(bench.base_ang_vel[0, 0].item()),
        "q": float(bench.base_ang_vel[0, 1].item()),
        "r": float(bench.base_ang_vel[0, 2].item()),
        "roll_rate_world": float(bench.base_ang_vel_world[0, 0].item()),
        "pitch_rate_world": float(bench.base_ang_vel_world[0, 1].item()),
        "yaw_rate_world": float(bench.base_ang_vel_world[0, 2].item()),
    }
    if bench.has_payload:
        cable_vector_world = (bench.payload_pos - bench.base_pos)[0]
        rotmat = quat_to_R(bench.base_quat)[0]
        cable_vector_body = torch.matmul(rotmat.transpose(0, 1), cable_vector_world)
        cable_pitch_body = float(torch.atan2(cable_vector_body[0], -cable_vector_body[2]).item())
        cable_roll_body = float(torch.atan2(cable_vector_body[1], -cable_vector_body[2]).item())
        row.update(
            {
                "payload_x": float(bench.payload_pos[0, 0].item()),
                "payload_y": float(bench.payload_pos[0, 1].item()),
                "payload_z": float(bench.payload_pos[0, 2].item()),
                "payload_vx": float(bench.payload_lin_vel[0, 0].item()),
                "payload_vy": float(bench.payload_lin_vel[0, 1].item()),
                "payload_vz": float(bench.payload_lin_vel[0, 2].item()),
                "cable_pitch_body_deg": cable_pitch_body * RAD2DEG,
                "cable_roll_body_deg": cable_roll_body * RAD2DEG,
                "cable_cone_angle_body_deg": float(bench.cable_body_angle[0].item() * RAD2DEG),
            }
        )
    if bench.controller_mode in {"ppc", "ppc_velocity"}:
        row.update(
            {
                "ppc_time": float(bench.last_ppc_time[0].item()),
                "ppc_vel_ref_x": float(bench.last_vel_sp[0, 0].item()),
                "ppc_vel_ref_y": float(bench.last_vel_sp[0, 1].item()),
                "ppc_vel_ref_z": float(bench.last_vel_sp[0, 2].item()),
                "ppc_pos_err_x": float(bench.last_pos_err[0, 0].item()),
                "ppc_pos_err_y": float(bench.last_pos_err[0, 1].item()),
                "ppc_pos_err_z": float(bench.last_pos_err[0, 2].item()),
                "ppc_rho_pos_x": float(bench.last_rho_pos[0, 0].item()),
                "ppc_rho_pos_y": float(bench.last_rho_pos[0, 1].item()),
                "ppc_rho_pos_z": float(bench.last_rho_pos[0, 2].item()),
                "ppc_xi_pos_x": float(bench.last_xi_pos[0, 0].item()),
                "ppc_xi_pos_y": float(bench.last_xi_pos[0, 1].item()),
                "ppc_xi_pos_z": float(bench.last_xi_pos[0, 2].item()),
                "ppc_epsilon_pos_x": float(bench.last_epsilon_pos[0, 0].item()),
                "ppc_epsilon_pos_y": float(bench.last_epsilon_pos[0, 1].item()),
                "ppc_epsilon_pos_z": float(bench.last_epsilon_pos[0, 2].item()),
                "ppc_r_pos_x": float(bench.last_r_pos_diag[0, 0].item()),
                "ppc_r_pos_y": float(bench.last_r_pos_diag[0, 1].item()),
                "ppc_r_pos_z": float(bench.last_r_pos_diag[0, 2].item()),
                "ppc_vel_err_x": float(bench.last_vel_err[0, 0].item()),
                "ppc_vel_err_y": float(bench.last_vel_err[0, 1].item()),
                "ppc_vel_err_z": float(bench.last_vel_err[0, 2].item()),
                "ppc_rho_vel_x": float(bench.last_rho_vel[0, 0].item()),
                "ppc_rho_vel_y": float(bench.last_rho_vel[0, 1].item()),
                "ppc_rho_vel_z": float(bench.last_rho_vel[0, 2].item()),
                "ppc_xi_vel_x": float(bench.last_xi_vel[0, 0].item()),
                "ppc_xi_vel_y": float(bench.last_xi_vel[0, 1].item()),
                "ppc_xi_vel_z": float(bench.last_xi_vel[0, 2].item()),
                "ppc_epsilon_vel_x": float(bench.last_epsilon_vel[0, 0].item()),
                "ppc_epsilon_vel_y": float(bench.last_epsilon_vel[0, 1].item()),
                "ppc_epsilon_vel_z": float(bench.last_epsilon_vel[0, 2].item()),
                "ppc_r_vel_x": float(bench.last_r_vel_diag[0, 0].item()),
                "ppc_r_vel_y": float(bench.last_r_vel_diag[0, 1].item()),
                "ppc_r_vel_z": float(bench.last_r_vel_diag[0, 2].item()),
                "ppc_thrust_xy_denom": float(bench.last_thrust_xy_denom[0].item()),
                "ppc_tilt_ref_raw_x": float(bench.last_tilt_ref_raw[0, 0].item()),
                "ppc_tilt_ref_raw_y": float(bench.last_tilt_ref_raw[0, 1].item()),
                "ppc_tilt_ref_x": float(bench.last_tilt_ref[0, 0].item()),
                "ppc_tilt_ref_y": float(bench.last_tilt_ref[0, 1].item()),
                "ppc_current_tilt_x": float(bench.last_current_tilt[0, 0].item()),
                "ppc_current_tilt_y": float(bench.last_current_tilt[0, 1].item()),
                "ppc_z_term_base": float(bench.last_z_term_base[0].item()),
                "ppc_z_term_feedback": float(bench.last_z_term_feedback[0].item()),
                "ppc_z_term_feedback_safe": float(bench.last_z_term_feedback_safe[0].item()),
                "ppc_thrust_acc_raw": float(bench.last_thrust_acc_raw[0].item()),
                "ppc_thrust_acc_clipped": float(bench.last_thrust_acc_clipped[0].item()),
                "ppc_rho_ang_x": float(bench.last_rho_angular[0, 0].item()),
                "ppc_rho_ang_y": float(bench.last_rho_angular[0, 1].item()),
                "ppc_rho_ang_z": float(bench.last_rho_angular[0, 2].item()),
                "ppc_epsilon_ang_x": float(bench.last_epsilon_angular[0, 0].item()),
                "ppc_epsilon_ang_y": float(bench.last_epsilon_angular[0, 1].item()),
                "ppc_epsilon_ang_z": float(bench.last_epsilon_angular[0, 2].item()),
                "ppc_r_ang_x": float(bench.last_r_angular_diag[0, 0].item()),
                "ppc_r_ang_y": float(bench.last_r_angular_diag[0, 1].item()),
                "ppc_r_ang_z": float(bench.last_r_angular_diag[0, 2].item()),
                "ppc_e_tilt_x": float(bench.last_tilt_err[0, 0].item()),
                "ppc_e_tilt_y": float(bench.last_tilt_err[0, 1].item()),
                "ppc_e_yaw": float(bench.last_yaw_err[0].item()),
                "ppc_a_term_x": float(bench.last_a_term[0, 0].item()),
                "ppc_a_term_y": float(bench.last_a_term[0, 1].item()),
                "ppc_b_term_raw": float(bench.controller.last_b_term_raw),
                "ppc_b_term_scale": float(bench.controller.last_b_term_scale),
                "ppc_b_term": float(bench.last_b_term[0].item()),
                "ppc_cos_theta": float(bench.last_cos_theta[0].item()),
                "ppc_det_j_phitheta": float(bench.last_j_phitheta_det[0].item()),
                "ppc_omega_err_x": float(bench.last_omega_err[0, 0].item()),
                "ppc_omega_err_y": float(bench.last_omega_err[0, 1].item()),
                "ppc_omega_err_z": float(bench.last_omega_err[0, 2].item()),
                "ppc_rho_omega_x": float(bench.last_rho_omega[0, 0].item()),
                "ppc_rho_omega_y": float(bench.last_rho_omega[0, 1].item()),
                "ppc_rho_omega_z": float(bench.last_rho_omega[0, 2].item()),
                "ppc_xi_omega_x": float(bench.last_xi_omega[0, 0].item()),
                "ppc_xi_omega_y": float(bench.last_xi_omega[0, 1].item()),
                "ppc_xi_omega_z": float(bench.last_xi_omega[0, 2].item()),
                "ppc_epsilon_omega_x": float(bench.last_epsilon_omega[0, 0].item()),
                "ppc_epsilon_omega_y": float(bench.last_epsilon_omega[0, 1].item()),
                "ppc_epsilon_omega_z": float(bench.last_epsilon_omega[0, 2].item()),
                "ppc_r_omega_x": float(bench.last_r_omega_diag[0, 0].item()),
                "ppc_r_omega_y": float(bench.last_r_omega_diag[0, 1].item()),
                "ppc_r_omega_z": float(bench.last_r_omega_diag[0, 2].item()),
                "ppc_tau_inertial_x": float(bench.last_tau_inertial[0, 0].item()),
                "ppc_tau_inertial_y": float(bench.last_tau_inertial[0, 1].item()),
                "ppc_tau_inertial_z": float(bench.last_tau_inertial[0, 2].item()),
                "ppc_angular_err_x": float(bench.last_angular_err[0, 0].item()),
                "ppc_angular_err_y": float(bench.last_angular_err[0, 1].item()),
                "ppc_angular_err_z": float(bench.last_angular_err[0, 2].item()),
            }
        )
    if bench.controller_mode == "genesis_geo":
        debug = bench.controller.export_debug_tensors()
        row.update(
            {
                "geo_disturbance_x": float(debug["disturbance_acc"][0, 0].item()),
                "geo_disturbance_y": float(debug["disturbance_acc"][0, 1].item()),
                "geo_disturbance_z": float(debug["disturbance_acc"][0, 2].item()),
                "geo_disturbance_raw_x": float(debug["disturbance_raw"][0, 0].item()),
                "geo_disturbance_raw_y": float(debug["disturbance_raw"][0, 1].item()),
                "geo_disturbance_raw_z": float(debug["disturbance_raw"][0, 2].item()),
                "geo_pos_err_x": float(debug["pos_err"][0, 0].item()),
                "geo_pos_err_y": float(debug["pos_err"][0, 1].item()),
                "geo_pos_err_z": float(debug["pos_err"][0, 2].item()),
                "geo_vel_err_x": float(debug["vel_err"][0, 0].item()),
                "geo_vel_err_y": float(debug["vel_err"][0, 1].item()),
                "geo_vel_err_z": float(debug["vel_err"][0, 2].item()),
            }
        )
    return row


def maybe_plot(current_dir, csv_path):
    script_dir = os.path.join(current_dir, "analysis")
    csv_dir = os.path.dirname(csv_path)
    stem, _ = os.path.splitext(os.path.basename(csv_path))
    vel_png = os.path.join(csv_dir, f"{stem}_vel.png")
    diag_png = os.path.join(csv_dir, f"{stem}_diag.png")
    thrust_png = os.path.join(csv_dir, f"{stem}_thrust.png")
    ppc_diag_png = os.path.join(csv_dir, f"{stem}_ppc_diag.png")
    ang_frames_png = os.path.join(csv_dir, f"{stem}_ang_frames.png")
    ppc_angular_png = os.path.join(csv_dir, f"{stem}_ppc_angular.png")

    plot_cmds = [
        [
            sys.executable,
            os.path.join(script_dir, "plot_high_level_velocity_single.py"),
            "--csv",
            csv_path,
            "--output",
            vel_png,
            "--label",
            "px4_bench",
        ],
        [
            sys.executable,
            os.path.join(script_dir, "plot_px4_diagnostics_single.py"),
            "--csv",
            csv_path,
            "--output",
            diag_png,
        ],
        [
            sys.executable,
            os.path.join(script_dir, "plot_px4_thrust_single.py"),
            "--csv",
            csv_path,
            "--output",
            thrust_png,
        ],
    ]

    if os.path.basename(csv_path):
        with open(csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
        if {"roll_rate", "pitch_rate", "yaw_rate", "roll_rate_world", "pitch_rate_world", "yaw_rate_world"} <= set(fieldnames):
            plot_cmds.append(
                [
                    sys.executable,
                    os.path.join(script_dir, "plot_ang_rate_frames_single.py"),
                    "--csv",
                    csv_path,
                    "--output",
                    ang_frames_png,
                ]
            )
        if "ppc_vel_err_z" in fieldnames:
            plot_cmds.append(
                [
                    sys.executable,
                    os.path.join(script_dir, "plot_ppc_velocity_diagnostics_single.py"),
                    "--csv",
                    csv_path,
                    "--output",
                    ppc_diag_png,
                ]
            )
        if {"ppc_e_tilt_x", "ppc_rho_ang_x", "ppc_a_term_x", "ppc_b_term", "ppc_cos_theta", "ppc_det_j_phitheta"} <= set(fieldnames):
            plot_cmds.append(
                [
                    sys.executable,
                    os.path.join(script_dir, "plot_ppc_angular_diagnostics_single.py"),
                    "--csv",
                    csv_path,
                    "--output",
                    ppc_angular_png,
                ]
            )

    for cmd in plot_cmds:
        subprocess.run(cmd, check=True, cwd=current_dir)
    saved = [vel_png, diag_png, thrust_png]
    if os.path.exists(ang_frames_png):
        saved.append(ang_frames_png)
    if os.path.exists(ppc_diag_png):
        saved.append(ppc_diag_png)
    if os.path.exists(ppc_angular_png):
        saved.append(ppc_angular_png)
    print(f"saved plots to {', '.join(saved)}")


def plot_sweep_summary(summary_rows, output_path):
    freqs = np.array([row["freq_hz"] for row in summary_rows], dtype=np.float64)
    has_payload_metrics = "cable_angle_deg_mean" in summary_rows[0]

    fig, axes = plt.subplots(3, 2, figsize=(13, 12), sharex=True)
    axes = axes.reshape(3, 2)

    axes[0, 0].plot(freqs, [row["vx_rmse"] for row in summary_rows], marker="o", label="vx_rmse")
    axes[0, 0].plot(freqs, [row["vy_rmse"] for row in summary_rows], marker="o", label="vy_rmse")
    axes[0, 0].plot(freqs, [row["vz_rmse"] for row in summary_rows], marker="o", label="vz_rmse")
    axes[0, 0].set_title("RMSE vs Frequency")
    axes[0, 0].set_ylabel("m/s")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()

    axes[0, 1].plot(freqs, [row["vx_amp_ratio"] for row in summary_rows], marker="o", label="vx_amp")
    axes[0, 1].plot(freqs, [row["vy_amp_ratio"] for row in summary_rows], marker="o", label="vy_amp")
    axes[0, 1].plot(freqs, [row["vz_amp_ratio"] for row in summary_rows], marker="o", label="vz_amp")
    axes[0, 1].axhline(1.0, color="k", linestyle="--", linewidth=1.0, alpha=0.6)
    axes[0, 1].set_title("Amplitude Ratio vs Frequency")
    axes[0, 1].set_ylabel("actual / cmd")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    axes[1, 0].plot(freqs, [row["vx_phase_lag_s"] for row in summary_rows], marker="o", label="vx_lag")
    axes[1, 0].plot(freqs, [row["vy_phase_lag_s"] for row in summary_rows], marker="o", label="vy_lag")
    axes[1, 0].plot(freqs, [row["vz_phase_lag_s"] for row in summary_rows], marker="o", label="vz_lag")
    axes[1, 0].set_title("Estimated Phase Lag vs Frequency")
    axes[1, 0].set_ylabel("s")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()

    axes[1, 1].plot(freqs, [row["motor_sat_frac_mean"] for row in summary_rows], marker="o", label="sat_mean")
    axes[1, 1].plot(freqs, [row["motor_sat_frac_max"] for row in summary_rows], marker="o", label="sat_max")
    axes[1, 1].set_title("Motor Saturation vs Frequency")
    axes[1, 1].set_ylabel("fraction")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()

    if has_payload_metrics:
        axes[2, 0].plot(freqs, [row["cable_angle_deg_mean"] for row in summary_rows], marker="o", label="cable_mean")
        axes[2, 0].plot(freqs, [row["cable_angle_deg_max"] for row in summary_rows], marker="o", label="cable_max")
        axes[2, 0].set_title("Cable Angle vs Frequency")
        axes[2, 0].set_ylabel("deg")
        axes[2, 0].legend()
    else:
        axes[2, 0].text(0.5, 0.5, "No payload metrics", ha="center", va="center", transform=axes[2, 0].transAxes)
        axes[2, 0].set_title("Payload Diagnostics")
    axes[2, 0].set_xlabel("Frequency (Hz)")
    axes[2, 0].grid(True, alpha=0.3)

    axes[2, 1].plot(freqs, [row["pitch_deg_abs_max"] for row in summary_rows], marker="o", label="|pitch|max")
    axes[2, 1].plot(freqs, [row["roll_deg_abs_max"] for row in summary_rows], marker="o", label="|roll|max")
    axes[2, 1].set_title("Attitude Excursion vs Frequency")
    axes[2, 1].set_xlabel("Frequency (Hz)")
    axes[2, 1].set_ylabel("deg")
    axes[2, 1].grid(True, alpha=0.3)
    axes[2, 1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"saved plot to {output_path}")


def run_single_trace(bench, args):
    max_steps = int(args.duration_s / bench.dt)
    rows = []

    if args.record:
        bench.cam.start_recording()

    with torch.no_grad():
        ppc_step_started = False
        for step_idx in range(max_steps):
            t = step_idx * bench.dt
            if args.sequence in {"roll_rate_step", "pitch_rate_step", "yaw_rate_step"}:
                p_cmd, q_cmd, r_cmd = commanded_body_rate(args.sequence, t, args)
                bench.step_body_rate_command(p_cmd, q_cmd, r_cmd)
                cmd_values = [round(v, 3) for v in [p_cmd, q_cmd, r_cmd]]
            elif bench.controller_mode == "ppc":
                target_pos, target_yaw = commanded_target_position(args.sequence, t, args, bench.base_init_pos.detach().cpu().tolist())
                if args.sequence == "pos_step":
                    step_active = t >= args.warmup_s
                    if step_active and not ppc_step_started:
                        bench.controller.reset_time_origin(t)
                        ppc_step_started = True
                    if not step_active:
                        bench.controller.reset_time_origin(t)
                bench.step_position_command(target_pos, target_yaw, t)
                cmd_values = [round(v, 3) for v in target_pos.tolist()] + [round(math.degrees(target_yaw), 1)]
            elif bench.controller_mode == "ppc_velocity":
                vx, vy, vz, yaw_rate = commanded_velocity(args.sequence, t, args)
                bench.step_ppc_velocity_command(vx, vy, vz, yaw_rate, t)
                cmd_values = [round(v, 3) for v in [vx, vy, vz, yaw_rate]]
            elif bench.controller_mode == "genesis_geo":
                vx, vy, vz, yaw_rate = commanded_velocity(args.sequence, t, args)
                bench.step_genesis_geo_velocity_command(vx, vy, vz, yaw_rate)
                cmd_values = [round(v, 3) for v in [vx, vy, vz, yaw_rate]]
            else:
                vx, vy, vz, yaw_rate = commanded_velocity(args.sequence, t, args)
                bench.step_velocity_command(vx, vy, vz, yaw_rate)
                cmd_values = [round(v, 3) for v in [vx, vy, vz, yaw_rate]]

            if args.dump_csv:
                rows.append(build_trace_row(bench, step_idx, args.sequence))

            if args.debug_every > 0 and step_idx % args.debug_every == 0:
                print(
                    f"step={step_idx:04d} t={t:5.2f} "
                    f"cmd={cmd_values} "
                    f"vel={[round(v, 3) for v in bench.base_lin_vel[0].detach().cpu().tolist()]} "
                    f"euler_deg={[round(v * RAD2DEG, 2) for v in bench.base_euler[0].detach().cpu().tolist()]} "
                    f"rate_cmd={[round(v, 3) for v in controller_vector_list(getattr(bench.controller, 'last_rate_sp', None))]} "
                    f"rate_body={[round(v, 3) for v in bench.base_ang_vel[0].detach().cpu().tolist()]} "
                    f"sat_frac={bench.last_motor_sat_frac[0].item():.2f}"
                )

            if args.record:
                bench.cam.render()

    return rows


def summarize_wave_trace(rows, warmup_s: float):
    filtered = [row for row in rows if row["time"] >= warmup_s]
    if len(filtered) < 20:
        raise ValueError("Not enough post-warmup samples to summarize")

    t = np.array([row["time"] for row in filtered], dtype=np.float64)
    dt = float(np.mean(np.diff(t))) if len(t) > 1 else 0.01

    metrics = {}
    for axis in ("x", "y", "z"):
        cmd = np.array([row[f"v{axis}_cmd"] for row in filtered], dtype=np.float64)
        actual = np.array([row[f"uav_v{axis}"] for row in filtered], dtype=np.float64)
        metrics[f"v{axis}_rmse"] = rmse(cmd, actual)
        metrics[f"v{axis}_amp_ratio"] = amplitude_ratio(cmd, actual)
        metrics[f"v{axis}_phase_lag_s"] = estimate_phase_lag_seconds(cmd, actual, dt)

    motor_sat = np.array([row["motor_sat_frac"] for row in filtered], dtype=np.float64)
    pitch_deg = np.array([row["pitch_deg"] for row in filtered], dtype=np.float64)
    roll_deg = np.array([row["roll_deg"] for row in filtered], dtype=np.float64)

    metrics["motor_sat_frac_mean"] = float(np.mean(motor_sat))
    metrics["motor_sat_frac_max"] = float(np.max(motor_sat))
    metrics["pitch_deg_abs_max"] = float(np.max(np.abs(pitch_deg)))
    metrics["roll_deg_abs_max"] = float(np.max(np.abs(roll_deg)))
    if "cable_cone_angle_body_deg" in filtered[0]:
        cable_angle = np.array([row["cable_cone_angle_body_deg"] for row in filtered], dtype=np.float64)
        metrics["cable_angle_deg_mean"] = float(np.mean(cable_angle))
        metrics["cable_angle_deg_max"] = float(np.max(cable_angle))
    return metrics


def run_xyz_wave_sweep(current_dir, log_dir, env_cfg, args):
    freq_values = parse_sweep_frequencies(args.sweep_freqs)
    csv_dir = os.path.join(log_dir, "eval")
    os.makedirs(csv_dir, exist_ok=True)
    summary_rows = []

    for freq in freq_values:
        bench = PX4ControllerBench(
            env_cfg=env_cfg,
            urdf_path=args.urdf,
            device=args.device,
            show_viewer=False,
            record=False,
            vel_p_xy=args.vel_p_xy,
            vel_p_z=args.vel_p_z,
            vel_i_xy=args.vel_i_xy,
            vel_i_z=args.vel_i_z,
            vel_d_xy=args.vel_d_xy,
            vel_d_z=args.vel_d_z,
            att_p_xy_base=args.att_p_xy_base,
            att_p_yaw_base=args.att_p_yaw_base,
            rate_p_xy_base=args.rate_p_xy_base,
            rate_p_yaw_base=args.rate_p_yaw_base,
            rate_i_xy_base=args.rate_i_xy_base,
            rate_i_yaw_base=args.rate_i_yaw_base,
            rate_d_xy_base=args.rate_d_xy_base,
            controller_mode=args.controller_mode,
            min_hover_scale=resolved_min_hover_scale(args),
            max_hover_scale=resolved_max_hover_scale(args),
            use_paper_exact_fz=args.ppc_paper_exact_fz,
            protect_b_term_low_thrust=args.protect_b_term_low_thrust,
            b_term_scale_floor=args.b_term_scale_floor,
            b_term_protect_band=args.b_term_protect_band,
            protect_yaw_ppc_boundary=args.protect_yaw_ppc_boundary,
            yaw_xi_clip=args.yaw_xi_clip,
            protect_b_term_hard_limit=args.protect_b_term_hard_limit,
            b_term_limit_rad_s=args.b_term_limit_rad_s,
            ppc_freeze_rho=args.ppc_freeze_rho,
            genesis_geo_disturbance_alpha=args.genesis_geo_disturbance_alpha,
        )
        sweep_args = argparse.Namespace(**vars(args))
        sweep_args.sequence = "xyz_wave"
        sweep_args.vx_hz = freq
        sweep_args.vy_hz = freq
        sweep_args.vz_hz = freq
        sweep_args.record = False
        sweep_args.vis = False
        sweep_args.plot = False
        sweep_args.debug_every = 0
        sweep_args.dump_csv = True

        rows = run_single_trace(bench, sweep_args)
        stem = f"{args.sweep_csv_prefix}_f{str(freq).replace('.', 'p')}"
        trace_path = os.path.join(csv_dir, f"{stem}.csv")
        with open(trace_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        metrics = summarize_wave_trace(rows, args.warmup_s)
        summary_rows.append({"freq_hz": freq, "trace_csv": trace_path, **metrics})
        print(
            f"freq={freq:.3f} "
            f"vx_rmse={metrics['vx_rmse']:.3f} vy_rmse={metrics['vy_rmse']:.3f} vz_rmse={metrics['vz_rmse']:.3f} "
            f"vx_lag={metrics['vx_phase_lag_s']:.3f}s vy_lag={metrics['vy_phase_lag_s']:.3f}s "
            f"sat_mean={metrics['motor_sat_frac_mean']:.3f}"
        )

    summary_name = args.sweep_summary_name or f"{args.sweep_csv_prefix}_summary.csv"
    summary_path = os.path.join(csv_dir, summary_name)
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"saved sweep summary to {summary_path}")

    plot_sweep_summary(summary_rows, os.path.join(csv_dir, os.path.splitext(summary_name)[0] + ".png"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default=None)
    parser.add_argument("--vis", action="store_true", default=False)
    parser.add_argument(
        "--sequence",
        choices=[
            "hover",
            "pos_step",
            "vx_step",
            "vy_step",
            "vz_step",
            "circle_xy",
            "xyz_wave",
            "xyz_wave_sweep",
            "roll_rate_step",
            "pitch_rate_step",
            "yaw_rate_step",
        ],
        required=True,
    )
    parser.add_argument(
        "--controller_mode",
        choices=["velocity_stack", "ppc", "ppc_velocity", "genesis_geo"],
        default="velocity_stack",
    )
    parser.add_argument("--duration_s", type=float, default=8.0)
    parser.add_argument("--warmup_s", type=float, default=1.0)
    parser.add_argument("--vx", type=float, default=1.0)
    parser.add_argument("--vy", type=float, default=1.0)
    parser.add_argument("--vz", type=float, default=0.3)
    parser.add_argument("--roll_rate_step", type=float, default=0.15)
    parser.add_argument("--pitch_rate_step", type=float, default=0.15)
    parser.add_argument("--yaw_rate_step", type=float, default=0.10)
    parser.add_argument("--pos_step_x", type=float, default=0.5)
    parser.add_argument("--pos_step_y", type=float, default=0.0)
    parser.add_argument("--pos_step_z", type=float, default=0.0)
    parser.add_argument("--target_yaw_deg", type=float, default=0.0)
    parser.add_argument("--circle_speed", type=float, default=1.0)
    parser.add_argument("--circle_hz", type=float, default=0.2)
    parser.add_argument("--vx_hz", type=float, default=0.20)
    parser.add_argument("--vy_hz", type=float, default=0.27)
    parser.add_argument("--vz_hz", type=float, default=0.16)
    parser.add_argument("--vy_phase_rad", type=float, default=1.57079632679)
    parser.add_argument("--vz_phase_rad", type=float, default=0.78539816339)
    parser.add_argument("--debug_every", type=int, default=20)
    parser.add_argument("--record", action="store_true", default=False)
    parser.add_argument("--dump_csv", action="store_true", default=False)
    parser.add_argument("--csv_name", type=str, default=None)
    parser.add_argument("--plot", action="store_true", default=False)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--urdf", type=str, default=SUSPENDED_SYSTEM_URDF)
    parser.add_argument("--vel_p_xy", type=float, default=1.5)
    parser.add_argument("--vel_p_z", type=float, default=2.0)
    parser.add_argument("--vel_i_xy", type=float, default=0.0)
    parser.add_argument("--vel_i_z", type=float, default=0.3)
    parser.add_argument("--vel_d_xy", type=float, default=0.0)
    parser.add_argument("--vel_d_z", type=float, default=0.0)
    parser.add_argument("--hover_thrust", type=float, default=None)
    parser.add_argument("--min_hover_scale", type=float, default=None)
    parser.add_argument("--max_hover_scale", type=float, default=None)
    parser.add_argument("--disable_hover_accel_clip", action="store_true", default=False)
    parser.add_argument("--ppc_paper_exact_fz", action="store_true", default=False)
    parser.add_argument("--protect_b_term_low_thrust", action="store_true", default=False)
    parser.add_argument("--b_term_scale_floor", type=float, default=0.15)
    parser.add_argument("--b_term_protect_band", type=float, default=0.35)
    parser.add_argument("--protect_yaw_ppc_boundary", action="store_true", default=False)
    parser.add_argument("--yaw_xi_clip", type=float, default=0.98)
    parser.add_argument("--protect_b_term_hard_limit", action="store_true", default=False)
    parser.add_argument("--b_term_limit_rad_s", type=float, default=2.0)
    parser.add_argument("--ppc_freeze_rho", action="store_true", default=False)
    parser.add_argument("--attitude_gain_scale", type=float, default=None)
    parser.add_argument("--rate_gain_scale", type=float, default=None)
    parser.add_argument("--att_p_xy_base", type=float, default=6.5)
    parser.add_argument("--att_p_yaw_base", type=float, default=2.8)
    parser.add_argument("--rate_p_xy_base", type=float, default=0.5)
    parser.add_argument("--rate_p_yaw_base", type=float, default=0.2)
    parser.add_argument("--rate_i_xy_base", type=float, default=0.08)
    parser.add_argument("--rate_i_yaw_base", type=float, default=0.05)
    parser.add_argument("--rate_d_xy_base", type=float, default=0.001)
    parser.add_argument("--genesis_geo_disturbance_alpha", type=float, default=0.0)
    parser.add_argument("--sweep_freqs", type=str, default="0.10:0.40:0.05")
    parser.add_argument("--sweep_csv_prefix", type=str, default="bench_xyz_wave_sweep")
    parser.add_argument("--sweep_summary_name", type=str, default=None)
    args = parser.parse_args()
    if args.plot:
        args.dump_csv = True

    gs.init()

    current_dir = os.path.dirname(os.path.abspath(__file__))
    env_cfg, log_dir = load_env_cfg(current_dir, args.exp_name)
    env_cfg["visualize_camera"] = args.record
    env_cfg["max_visualize_FPS"] = 60
    if args.hover_thrust is not None:
        env_cfg["controller_hover_thrust"] = args.hover_thrust
    if args.attitude_gain_scale is not None:
        env_cfg["controller_attitude_gain_scale"] = args.attitude_gain_scale
    if args.rate_gain_scale is not None:
        env_cfg["controller_rate_gain_scale"] = args.rate_gain_scale

    if args.sequence == "xyz_wave_sweep":
        if args.controller_mode != "velocity_stack":
            raise ValueError("xyz_wave_sweep is only supported in velocity_stack mode")
        run_xyz_wave_sweep(current_dir, log_dir, env_cfg, args)
        return

    bench = PX4ControllerBench(
        env_cfg=env_cfg,
        urdf_path=args.urdf,
        device=args.device,
        show_viewer=args.vis,
        record=args.record,
        vel_p_xy=args.vel_p_xy,
        vel_p_z=args.vel_p_z,
        vel_i_xy=args.vel_i_xy,
        vel_i_z=args.vel_i_z,
        vel_d_xy=args.vel_d_xy,
        vel_d_z=args.vel_d_z,
        att_p_xy_base=args.att_p_xy_base,
        att_p_yaw_base=args.att_p_yaw_base,
        rate_p_xy_base=args.rate_p_xy_base,
        rate_p_yaw_base=args.rate_p_yaw_base,
        rate_i_xy_base=args.rate_i_xy_base,
        rate_i_yaw_base=args.rate_i_yaw_base,
        rate_d_xy_base=args.rate_d_xy_base,
        controller_mode=args.controller_mode,
        min_hover_scale=resolved_min_hover_scale(args),
        max_hover_scale=resolved_max_hover_scale(args),
        use_paper_exact_fz=args.ppc_paper_exact_fz,
        protect_b_term_low_thrust=args.protect_b_term_low_thrust,
        b_term_scale_floor=args.b_term_scale_floor,
        b_term_protect_band=args.b_term_protect_band,
        protect_yaw_ppc_boundary=args.protect_yaw_ppc_boundary,
        yaw_xi_clip=args.yaw_xi_clip,
        protect_b_term_hard_limit=args.protect_b_term_hard_limit,
        b_term_limit_rad_s=args.b_term_limit_rad_s,
        ppc_freeze_rho=args.ppc_freeze_rho,
        genesis_geo_disturbance_alpha=args.genesis_geo_disturbance_alpha,
    )
    rows = run_single_trace(bench, args)

    if args.record:
        video_path = os.path.join(log_dir, f"bench_{bench.urdf_stem}_{args.sequence}.mp4")
        bench.cam.stop_recording(save_to_filename=video_path, fps=env_cfg["max_visualize_FPS"])
        print(f"saved video to {video_path}")

    if args.dump_csv and rows:
        csv_dir = os.path.join(log_dir, "eval")
        os.makedirs(csv_dir, exist_ok=True)
        csv_path = os.path.join(csv_dir, args.csv_name or f"bench_{bench.urdf_stem}_{args.sequence}.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"saved csv to {csv_path}")

        if args.plot:
            maybe_plot(current_dir, csv_path)


if __name__ == "__main__":
    main()
