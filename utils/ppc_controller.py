import math

import numpy as np
import torch


class PPCControllerAdapter:
    """NumPy PPC controller wrapped for the local Genesis bench.

    The original PPC draft was written around position targets and body-torque
    outputs. This adapter keeps that structure, adds a hover-gravity bias so
    hover is well-defined, and exposes the same debug fields used by the
    existing bench.
    """

    def __init__(
        self,
        hover_thrust: float = 0.60,
        gravity: float = 9.81,
        thrust_limits=(0.0, 1.0),
        torque_limits=(1.0, 1.0, 0.5),
        mass: float = 0.30,
        inertia_diag=(5.6e-4, 5.6e-4, 8.6e-4),
        arm_length: float = 0.08,
        kf: float = 3.16e-10,
        km: float = 7.94e-12,
        thrust_to_weight: float = 3.5,
        freeze_rho: bool = False,
        min_hover_scale: float | None = 0.15,
        max_hover_scale: float | None = 1.35,
        use_paper_exact_fz: bool = False,
        protect_b_term_low_thrust: bool = False,
        b_term_scale_floor: float = 0.15,
        b_term_protect_band: float = 0.35,
        protect_yaw_ppc_boundary: bool = False,
        yaw_xi_clip: float = 0.98,
        protect_b_term_hard_limit: bool = False,
        b_term_limit_rad_s: float = 2.0,
    ):
        self.hover_thrust = float(hover_thrust)
        self.gravity = float(gravity)
        self.torque_limits = np.asarray(torque_limits, dtype=np.float64)
        self.thrust_min, self.thrust_max = thrust_limits
        self.mass = float(mass)
        self.inertia_diag = np.asarray(inertia_diag, dtype=np.float64)
        self.inertia = np.diag(self.inertia_diag)
        self.arm_length = float(arm_length)
        self.kf = float(kf)
        self.km = float(km)
        self.thrust_to_weight = max(float(thrust_to_weight), 1e-6)
        self.freeze_rho = bool(freeze_rho)
        self.max_total_thrust = self.mass * self.gravity * self.thrust_to_weight
        yaw_moment_per_thrust = abs(self.km / self.kf) if abs(self.kf) > 1e-12 else 0.0
        self.torque_capacity = np.array(
            [
                max(self.arm_length * self.max_total_thrust * 0.5, 1e-6),
                max(self.arm_length * self.max_total_thrust * 0.5, 1e-6),
                max(yaw_moment_per_thrust * self.max_total_thrust * 0.5, 1e-6),
            ],
            dtype=np.float64,
        )
        self.min_hover_scale = None if min_hover_scale is None else float(min_hover_scale)
        self.max_hover_scale = None if max_hover_scale is None else float(max_hover_scale)
        self.use_paper_exact_fz = bool(use_paper_exact_fz)
        self.protect_b_term_low_thrust = bool(protect_b_term_low_thrust)
        self.b_term_scale_floor = float(b_term_scale_floor)
        self.b_term_protect_band = float(b_term_protect_band)
        self.protect_yaw_ppc_boundary = bool(protect_yaw_ppc_boundary)
        self.yaw_xi_clip = float(yaw_xi_clip)
        self.protect_b_term_hard_limit = bool(protect_b_term_hard_limit)
        self.b_term_limit_rad_s = float(b_term_limit_rad_s)

        self.rho_para = {
            "position": {
                "px": (12.0, 0.2, 0.4),
                "py": (12.0, 0.2, 0.4),
                "pz": (12.0, 0.2, 0.4),
            },
            "velocity": {
                "vx": (3.0, 0.5, 0.5),
                "vy": (3.0, 0.5, 0.5),
                "vz": (5.0, 1.2, 0.25),
            },
            "angular": {
                "phitheta1": (0.5, 0.25, 0.5),
                "phitheta2": (0.5, 0.25, 0.5),
                "psi": (0.4, 0.05, 0.1),
            },
            "omega": {
                "omega_phi": (1.5, 0.1, 0.5),
                "omega_theta": (1.5, 0.1, 0.5),
                "omega_psi": (1.5, 0.1, 0.5),
            },
        }

        self.kp = np.diag([1.25, 1.25, 4.0])
        self.kd = np.array([0.0, 0.0, 0.0])
        self.kvz = 6.0
        self.kvxy = np.diag([1.6, 1.6])
        self.kphitheta = np.diag([5.0, 5.0])
        self.kpsi = 1.0
        self.komega = np.eye(3) * 0.01

        self.reset()

    def clip_hover_accel(self, thrust_acc_cmd: float) -> float:
        lower = None if self.min_hover_scale is None else self.min_hover_scale * self.gravity
        upper = None if self.max_hover_scale is None else self.max_hover_scale * self.gravity
        if lower is None and upper is None:
            return float(thrust_acc_cmd)
        if lower is None:
            return float(min(thrust_acc_cmd, upper))
        if upper is None:
            return float(max(thrust_acc_cmd, lower))
        return float(np.clip(thrust_acc_cmd, lower, upper))

    def b_term_low_thrust_scale(self, thrust_acc_cmd: float) -> float:
        if not self.protect_b_term_low_thrust:
            return 1.0
        if self.min_hover_scale is None:
            return 1.0
        lower = self.min_hover_scale * self.gravity
        band = max(self.b_term_protect_band * self.gravity, 1e-6)
        alpha = (float(thrust_acc_cmd) - lower) / band
        alpha = float(np.clip(alpha, 0.0, 1.0))
        return float(self.b_term_scale_floor + (1.0 - self.b_term_scale_floor) * alpha)

    def clip_b_term(self, b_term: float) -> float:
        if not self.protect_b_term_hard_limit:
            return float(b_term)
        limit = max(float(self.b_term_limit_rad_s), 1e-6)
        return float(np.clip(b_term, -limit, limit))

    def reset(self):
        self.time_origin = None
        self.last_vel_ref = np.zeros(3, dtype=np.float64)
        self.last_rate_sp = np.zeros(3, dtype=np.float64)
        self.last_torque_cmd = np.zeros(3, dtype=np.float64)
        self.last_thrust_cmd = 0.0
        self.last_acc_cmd = np.zeros(3, dtype=np.float64)
        self.last_pos_err = np.zeros(3, dtype=np.float64)
        self.last_rho_pos = np.zeros(3, dtype=np.float64)
        self.last_xi_pos = np.zeros(3, dtype=np.float64)
        self.last_epsilon_pos = np.zeros(3, dtype=np.float64)
        self.last_r_pos_diag = np.zeros(3, dtype=np.float64)
        self.last_vel_err = np.zeros(3, dtype=np.float64)
        self.last_rho_vel = np.zeros(3, dtype=np.float64)
        self.last_xi_vel = np.zeros(3, dtype=np.float64)
        self.last_epsilon_vel = np.zeros(3, dtype=np.float64)
        self.last_r_vel_diag = np.zeros(3, dtype=np.float64)
        self.last_thrust_xy_denom = 0.0
        self.last_tilt_ref_raw = np.zeros(2, dtype=np.float64)
        self.last_tilt_ref = np.zeros(2, dtype=np.float64)
        self.last_current_tilt = np.zeros(2, dtype=np.float64)
        self.last_z_term_base = 0.0
        self.last_z_term_feedback = 0.0
        self.last_z_term_feedback_safe = 0.0
        self.last_thrust_acc_raw = 0.0
        self.last_thrust_acc_clipped = 0.0
        self.last_rho_angular = np.zeros(3, dtype=np.float64)
        self.last_epsilon_angular = np.zeros(3, dtype=np.float64)
        self.last_r_angular_diag = np.zeros(3, dtype=np.float64)
        self.last_tilt_err = np.zeros(2, dtype=np.float64)
        self.last_yaw_err = 0.0
        self.last_a_term = np.zeros(2, dtype=np.float64)
        self.last_b_term_raw = 0.0
        self.last_b_term_scale = 1.0
        self.last_b_term = 0.0
        self.last_cos_theta = 1.0
        self.last_j_phitheta_det = 0.0
        self.last_omega_err = np.zeros(3, dtype=np.float64)
        self.last_rho_omega = np.zeros(3, dtype=np.float64)
        self.last_xi_omega = np.zeros(3, dtype=np.float64)
        self.last_epsilon_omega = np.zeros(3, dtype=np.float64)
        self.last_r_omega_diag = np.zeros(3, dtype=np.float64)
        self.last_tau_inertial = np.zeros(3, dtype=np.float64)
        self.last_tau_body = np.zeros(3, dtype=np.float64)
        self.last_tau_body_phys = np.zeros(3, dtype=np.float64)
        self.last_angular_err = np.zeros(3, dtype=np.float64)
        self.last_target_pos = np.zeros(3, dtype=np.float64)
        self.last_target_yaw = 0.0
        self.last_time = 0.0

    def reset_time_origin(self, t: float):
        self.time_origin = float(t)

    def rho_calculation(self, layer, axis, t):
        rho0, rho_inf, decay = self.rho_para[layer][axis]
        if self.freeze_rho:
            return float(rho0)
        return (rho0 - rho_inf) * np.exp(-decay * t) + rho_inf

    def transformation(self, err, rho):
        xi = np.clip(err / rho, -0.999, 0.999)
        return 0.5 * np.log((1.0 + xi) / (1.0 - xi))

    def transformation_derivative(self, err, rho):
        xi = np.clip(err / rho, -0.999, 0.999)
        return np.diag(1.0 / (1.0 - xi**2))

    def angular_ppc_terms(self, e_angular, rho_angular):
        xi_angular = np.clip(e_angular / rho_angular, -0.999, 0.999)
        if self.protect_yaw_ppc_boundary:
            yaw_clip = max(1e-6, min(self.yaw_xi_clip, 0.999))
            xi_angular[2] = float(np.clip(xi_angular[2], -yaw_clip, yaw_clip))
        epsilon_angular = 0.5 * np.log((1.0 + xi_angular) / (1.0 - xi_angular))
        r_angular = np.diag(1.0 / (1.0 - xi_angular**2))
        return xi_angular, epsilon_angular, r_angular

    @staticmethod
    def rz(yaw):
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    @staticmethod
    def ry(pitch):
        c, s = np.cos(pitch), np.sin(pitch)
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])

    @staticmethod
    def rx(roll):
        c, s = np.cos(roll), np.sin(roll)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])

    def w_eta(self, phi, theta):
        cphi, sphi = np.cos(phi), np.sin(phi)
        ctheta, stheta = np.cos(theta), np.sin(theta)
        return np.array(
            [
                [1.0, 0.0, -stheta],
                [0.0, cphi, ctheta * sphi],
                [0.0, -sphi, ctheta * cphi],
            ]
        )

    def w_eta_inv(self, phi, theta):
        sphi, cphi = np.sin(phi), np.cos(phi)
        ctheta = np.clip(np.cos(theta), 1e-4, None)
        stheta = np.sin(theta)
        ttheta = np.clip(stheta / ctheta, -10.0, 10.0)
        return np.array(
            [
                [1.0, sphi * ttheta, cphi * ttheta],
                [0.0, cphi, -sphi],
                [0.0, sphi / ctheta, cphi / ctheta],
            ]
        )

    def update(self, state, target_pos, target_yaw, t):
        if self.time_origin is None:
            self.time_origin = float(t)
        local_t = max(0.0, float(t) - self.time_origin)

        current_pos = np.asarray(state[0:3], dtype=np.float64)
        current_vel = np.asarray(state[3:6], dtype=np.float64)
        phi, theta, psi = np.asarray(state[6:9], dtype=np.float64)
        current_omega_body = np.asarray(state[9:12], dtype=np.float64)
        target_pos = np.asarray(target_pos, dtype=np.float64)

        e_pos = current_pos - target_pos
        rho_pos = np.array([self.rho_calculation("position", axis, local_t) for axis in ("px", "py", "pz")])
        epsilon_pos = self.transformation(e_pos, rho_pos)
        r_pos = self.transformation_derivative(e_pos, rho_pos)
        vel_ref = -self.kp @ np.diag(1.0 / rho_pos) @ r_pos @ epsilon_pos - self.kd * np.diag(r_pos)

        e_vel = current_vel - vel_ref
        rho_vel = np.array([self.rho_calculation("velocity", axis, local_t) for axis in ("vx", "vy", "vz")])
        epsilon_vel = self.transformation(e_vel, rho_vel)
        r_vel = self.transformation_derivative(e_vel, rho_vel)
        xi_vel = np.clip(e_vel / rho_vel, -0.999, 0.999)

        z_term_feedback = self.kvz * (1.0 / rho_vel[2]) * r_vel[2, 2] * epsilon_vel[2]
        if self.use_paper_exact_fz:
            # Paper Eq. (17): Fz = -kvz * rho_vz^{-1} * r_vz * epsilon_vz
            z_term_base = 0.0
            z_term_feedback_safe = float(z_term_feedback)
            thrust_acc_cmd_raw = -z_term_feedback_safe
        else:
            # Engineering hover-biased variant used by the local bench.
            z_term_base = self.gravity
            z_term_feedback_safe = float(z_term_feedback)
            thrust_acc_cmd_raw = z_term_base - z_term_feedback_safe
        thrust_acc_cmd = self.clip_hover_accel(thrust_acc_cmd_raw)

        cphi, sphi = np.cos(phi), np.sin(phi)
        ctheta, stheta = np.cos(theta), np.sin(theta)
        cpsi, spsi = np.cos(psi), np.sin(psi)

        r_psi = np.array([[cpsi, -spsi], [spsi, cpsi]])
        # Paper Eq. (18) divides by Fz. In bench mode we use the hover-biased
        # acceleration command instead.
        thrust_xy_denom_source = thrust_acc_cmd_raw if self.use_paper_exact_fz else thrust_acc_cmd
        thrust_xy_denom = math.copysign(max(abs(thrust_xy_denom_source), 1e-3), thrust_xy_denom_source)
        t_phitheta_ref_raw = (
            -self.kvxy @ r_psi.T @ np.diag(1.0 / rho_vel[0:2]) @ r_vel[:2, :2] @ epsilon_vel[:2] / thrust_xy_denom
        )
        t_phitheta_ref = np.clip(t_phitheta_ref_raw, -0.6, 0.6)

        current_t_phitheta = np.array([stheta * cphi, -sphi])
        e_t_phitheta = current_t_phitheta - t_phitheta_ref

        e_yaw = math.atan2(math.sin(psi - target_yaw), math.cos(psi - target_yaw))
        e_angular = np.concatenate((e_t_phitheta, [e_yaw]))
        rho_angular = np.array(
            [self.rho_calculation("angular", axis, local_t) for axis in ("phitheta1", "phitheta2", "psi")]
        )
        _, epsilon_angular, r_angular = self.angular_ppc_terms(e_angular, rho_angular)

        r_phitheta = np.array([[cpsi / max(ctheta, 1e-4), spsi / max(ctheta, 1e-4)], [-spsi, cpsi]])
        j_phitheta = np.array([[-stheta * sphi, ctheta * cphi], [-cphi, 0.0]])
        if abs(np.linalg.det(j_phitheta)) < 1e-5:
            j_phitheta = j_phitheta + np.eye(2) * 1e-3

        current_omega_inertial = self.w_eta_inv(phi, theta) @ current_omega_body
        a_term = (
            self.kphitheta
            @ np.linalg.inv(r_phitheta)
            @ np.linalg.inv(j_phitheta)
            @ np.diag(1.0 / rho_angular[0:2])
            @ r_angular[:2, :2]
            @ epsilon_angular[:2]
        )
        b_term_raw = (
            self.kpsi * (1.0 / rho_angular[2]) * r_angular[2, 2] * epsilon_angular[2]
            + current_omega_inertial[0] * cpsi * np.tan(theta)
            + current_omega_inertial[1] * spsi * np.tan(theta)
        )
        b_term_scale = self.b_term_low_thrust_scale(thrust_acc_cmd)
        b_term = self.clip_b_term(b_term_scale * b_term_raw)
        omega_ref_inertial = -np.concatenate((a_term, [b_term]))
        omega_ref_body = self.w_eta(phi, theta) @ omega_ref_inertial

        e_omega = current_omega_inertial - omega_ref_inertial
        rho_omega = np.array(
            [self.rho_calculation("omega", axis, local_t) for axis in ("omega_phi", "omega_theta", "omega_psi")]
        )
        epsilon_omega = self.transformation(e_omega, rho_omega)
        r_omega = self.transformation_derivative(e_omega, rho_omega)
        xi_omega = np.clip(e_omega / rho_omega, -0.999, 0.999)
        tau_inertial = -self.komega @ np.diag(1.0 / rho_omega) @ r_omega @ epsilon_omega
        rot_ib = self.rz(psi) @ self.ry(theta) @ self.rx(phi)
        tau_body = rot_ib.T @ tau_inertial
        tau_body_phys = self.inertia @ tau_body

        collective = self.hover_thrust * thrust_acc_cmd / self.gravity
        collective = float(np.clip(collective, self.thrust_min, self.thrust_max))
        torque_cmd = np.clip(tau_body_phys / self.torque_capacity, -self.torque_limits, self.torque_limits)

        self.last_vel_ref = vel_ref
        self.last_rate_sp = omega_ref_body
        self.last_torque_cmd = torque_cmd
        self.last_thrust_cmd = collective
        # Equivalent acceleration demand implied by the PPC velocity and thrust layers.
        self.last_acc_cmd = np.array(
            [
                float(t_phitheta_ref[0] * thrust_xy_denom),
                float(t_phitheta_ref[1] * thrust_xy_denom),
                thrust_acc_cmd,
            ],
            dtype=np.float64,
        )
        self.last_pos_err = e_pos
        self.last_rho_pos = rho_pos
        self.last_xi_pos = np.clip(e_pos / rho_pos, -0.999, 0.999)
        self.last_epsilon_pos = epsilon_pos
        self.last_r_pos_diag = np.diag(r_pos)
        self.last_vel_err = e_vel
        self.last_rho_vel = rho_vel
        self.last_xi_vel = xi_vel
        self.last_epsilon_vel = epsilon_vel
        self.last_r_vel_diag = np.diag(r_vel)
        self.last_thrust_xy_denom = float(thrust_xy_denom)
        self.last_tilt_ref_raw = t_phitheta_ref_raw
        self.last_tilt_ref = t_phitheta_ref
        self.last_current_tilt = current_t_phitheta
        self.last_z_term_base = float(z_term_base)
        self.last_z_term_feedback = float(z_term_feedback)
        self.last_z_term_feedback_safe = float(z_term_feedback_safe)
        self.last_thrust_acc_raw = float(thrust_acc_cmd_raw)
        self.last_thrust_acc_clipped = float(thrust_acc_cmd)
        self.last_rho_angular = rho_angular
        self.last_epsilon_angular = epsilon_angular
        self.last_r_angular_diag = np.diag(r_angular)
        self.last_tilt_err = e_t_phitheta
        self.last_yaw_err = float(e_yaw)
        self.last_a_term = a_term
        self.last_b_term_raw = float(b_term_raw)
        self.last_b_term_scale = float(b_term_scale)
        self.last_b_term = float(b_term)
        self.last_cos_theta = float(ctheta)
        self.last_j_phitheta_det = float(np.linalg.det(j_phitheta))
        self.last_omega_err = e_omega
        self.last_rho_omega = rho_omega
        self.last_xi_omega = xi_omega
        self.last_epsilon_omega = epsilon_omega
        self.last_r_omega_diag = np.diag(r_omega)
        self.last_tau_inertial = tau_inertial
        self.last_tau_body = tau_body
        self.last_tau_body_phys = tau_body_phys
        self.last_angular_err = e_angular
        self.last_target_pos = target_pos.copy()
        self.last_target_yaw = float(target_yaw)
        self.last_time = local_t

        return collective, torque_cmd

    def update_velocity_mode(self, state, vel_cmd, target_yaw, t):
        if self.time_origin is None:
            self.time_origin = float(t)
        local_t = max(0.0, float(t) - self.time_origin)

        current_pos = np.asarray(state[0:3], dtype=np.float64)
        current_vel = np.asarray(state[3:6], dtype=np.float64)
        phi, theta, psi = np.asarray(state[6:9], dtype=np.float64)
        current_omega_body = np.asarray(state[9:12], dtype=np.float64)
        vel_ref = np.asarray(vel_cmd, dtype=np.float64)

        e_pos = np.zeros(3, dtype=np.float64)
        e_vel = current_vel - vel_ref
        rho_vel = np.array([self.rho_calculation("velocity", axis, local_t) for axis in ("vx", "vy", "vz")])
        epsilon_vel = self.transformation(e_vel, rho_vel)
        r_vel = self.transformation_derivative(e_vel, rho_vel)
        xi_vel = np.clip(e_vel / rho_vel, -0.999, 0.999)

        z_term_feedback = self.kvz * (1.0 / rho_vel[2]) * r_vel[2, 2] * epsilon_vel[2]
        if self.use_paper_exact_fz:
            # Paper Eq. (17): Fz = -kvz * rho_vz^{-1} * r_vz * epsilon_vz
            z_term_base = 0.0
            z_term_feedback_safe = float(z_term_feedback)
            thrust_acc_cmd_raw = -z_term_feedback_safe
        else:
            z_term_base = self.gravity
            z_term_feedback_safe = float(z_term_feedback)
            thrust_acc_cmd_raw = z_term_base - z_term_feedback_safe
        thrust_acc_cmd = self.clip_hover_accel(thrust_acc_cmd_raw)

        cphi, sphi = np.cos(phi), np.sin(phi)
        ctheta, stheta = np.cos(theta), np.sin(theta)
        cpsi, spsi = np.cos(psi), np.sin(psi)

        r_psi = np.array([[cpsi, -spsi], [spsi, cpsi]])
        thrust_xy_denom_source = thrust_acc_cmd_raw if self.use_paper_exact_fz else thrust_acc_cmd
        thrust_xy_denom = math.copysign(max(abs(thrust_xy_denom_source), 1e-3), thrust_xy_denom_source)
        t_phitheta_ref_raw = (
            -self.kvxy @ r_psi.T @ np.diag(1.0 / rho_vel[0:2]) @ r_vel[:2, :2] @ epsilon_vel[:2] / thrust_xy_denom
        )
        t_phitheta_ref = np.clip(t_phitheta_ref_raw, -0.6, 0.6)

        current_t_phitheta = np.array([stheta * cphi, -sphi])
        e_t_phitheta = current_t_phitheta - t_phitheta_ref

        e_yaw = math.atan2(math.sin(psi - target_yaw), math.cos(psi - target_yaw))
        e_angular = np.concatenate((e_t_phitheta, [e_yaw]))
        rho_angular = np.array(
            [self.rho_calculation("angular", axis, local_t) for axis in ("phitheta1", "phitheta2", "psi")]
        )
        _, epsilon_angular, r_angular = self.angular_ppc_terms(e_angular, rho_angular)

        r_phitheta = np.array([[cpsi / max(ctheta, 1e-4), spsi / max(ctheta, 1e-4)], [-spsi, cpsi]])
        j_phitheta = np.array([[-stheta * sphi, ctheta * cphi], [-cphi, 0.0]])
        if abs(np.linalg.det(j_phitheta)) < 1e-5:
            j_phitheta = j_phitheta + np.eye(2) * 1e-3

        current_omega_inertial = self.w_eta_inv(phi, theta) @ current_omega_body
        a_term = (
            self.kphitheta
            @ np.linalg.inv(r_phitheta)
            @ np.linalg.inv(j_phitheta)
            @ np.diag(1.0 / rho_angular[0:2])
            @ r_angular[:2, :2]
            @ epsilon_angular[:2]
        )
        b_term_raw = (
            self.kpsi * (1.0 / rho_angular[2]) * r_angular[2, 2] * epsilon_angular[2]
            + current_omega_inertial[0] * cpsi * np.tan(theta)
            + current_omega_inertial[1] * spsi * np.tan(theta)
        )
        b_term_scale = self.b_term_low_thrust_scale(thrust_acc_cmd)
        b_term = self.clip_b_term(b_term_scale * b_term_raw)
        omega_ref_inertial = -np.concatenate((a_term, [b_term]))
        omega_ref_body = self.w_eta(phi, theta) @ omega_ref_inertial

        e_omega = current_omega_inertial - omega_ref_inertial
        rho_omega = np.array(
            [self.rho_calculation("omega", axis, local_t) for axis in ("omega_phi", "omega_theta", "omega_psi")]
        )
        epsilon_omega = self.transformation(e_omega, rho_omega)
        r_omega = self.transformation_derivative(e_omega, rho_omega)
        xi_omega = np.clip(e_omega / rho_omega, -0.999, 0.999)
        tau_inertial = -self.komega @ np.diag(1.0 / rho_omega) @ r_omega @ epsilon_omega
        rot_ib = self.rz(psi) @ self.ry(theta) @ self.rx(phi)
        tau_body = rot_ib.T @ tau_inertial
        tau_body_phys = self.inertia @ tau_body

        collective = self.hover_thrust * thrust_acc_cmd / self.gravity
        collective = float(np.clip(collective, self.thrust_min, self.thrust_max))
        torque_cmd = np.clip(tau_body_phys / self.torque_capacity, -self.torque_limits, self.torque_limits)

        self.last_vel_ref = vel_ref
        self.last_rate_sp = omega_ref_body
        self.last_torque_cmd = torque_cmd
        self.last_thrust_cmd = collective
        self.last_acc_cmd = np.array(
            [
                float(t_phitheta_ref[0] * thrust_xy_denom),
                float(t_phitheta_ref[1] * thrust_xy_denom),
                thrust_acc_cmd,
            ],
            dtype=np.float64,
        )
        self.last_pos_err = e_pos
        self.last_rho_pos = np.ones(3, dtype=np.float64)
        self.last_xi_pos = np.zeros(3, dtype=np.float64)
        self.last_epsilon_pos = np.zeros(3, dtype=np.float64)
        self.last_r_pos_diag = np.ones(3, dtype=np.float64)
        self.last_vel_err = e_vel
        self.last_rho_vel = rho_vel
        self.last_xi_vel = xi_vel
        self.last_epsilon_vel = epsilon_vel
        self.last_r_vel_diag = np.diag(r_vel)
        self.last_thrust_xy_denom = float(thrust_xy_denom)
        self.last_tilt_ref_raw = t_phitheta_ref_raw
        self.last_tilt_ref = t_phitheta_ref
        self.last_current_tilt = current_t_phitheta
        self.last_z_term_base = float(z_term_base)
        self.last_z_term_feedback = float(z_term_feedback)
        self.last_z_term_feedback_safe = float(z_term_feedback_safe)
        self.last_thrust_acc_raw = float(thrust_acc_cmd_raw)
        self.last_thrust_acc_clipped = float(thrust_acc_cmd)
        self.last_rho_angular = rho_angular
        self.last_epsilon_angular = epsilon_angular
        self.last_r_angular_diag = np.diag(r_angular)
        self.last_tilt_err = e_t_phitheta
        self.last_yaw_err = float(e_yaw)
        self.last_a_term = a_term
        self.last_b_term_raw = float(b_term_raw)
        self.last_b_term_scale = float(b_term_scale)
        self.last_b_term = float(b_term)
        self.last_cos_theta = float(ctheta)
        self.last_j_phitheta_det = float(np.linalg.det(j_phitheta))
        self.last_omega_err = e_omega
        self.last_rho_omega = rho_omega
        self.last_xi_omega = xi_omega
        self.last_epsilon_omega = epsilon_omega
        self.last_r_omega_diag = np.diag(r_omega)
        self.last_tau_inertial = tau_inertial
        self.last_tau_body = tau_body
        self.last_tau_body_phys = tau_body_phys
        self.last_angular_err = e_angular
        self.last_target_pos = current_pos.copy()
        self.last_target_yaw = float(target_yaw)
        self.last_time = local_t

        return collective, torque_cmd

    def export_debug_tensors(self, device):
        return {
            "last_vel_ref": torch.tensor(self.last_vel_ref, device=device, dtype=torch.float32).unsqueeze(0),
            "last_rate_sp": torch.tensor(self.last_rate_sp, device=device, dtype=torch.float32).unsqueeze(0),
            "last_torque_cmd": torch.tensor(self.last_torque_cmd, device=device, dtype=torch.float32).unsqueeze(0),
            "last_acc_cmd": torch.tensor(self.last_acc_cmd, device=device, dtype=torch.float32).unsqueeze(0),
            "last_thrust_cmd": torch.tensor([self.last_thrust_cmd], device=device, dtype=torch.float32),
            "last_pos_err": torch.tensor(self.last_pos_err, device=device, dtype=torch.float32).unsqueeze(0),
            "last_rho_pos": torch.tensor(self.last_rho_pos, device=device, dtype=torch.float32).unsqueeze(0),
            "last_xi_pos": torch.tensor(self.last_xi_pos, device=device, dtype=torch.float32).unsqueeze(0),
            "last_epsilon_pos": torch.tensor(self.last_epsilon_pos, device=device, dtype=torch.float32).unsqueeze(0),
            "last_r_pos_diag": torch.tensor(self.last_r_pos_diag, device=device, dtype=torch.float32).unsqueeze(0),
            "last_vel_err": torch.tensor(self.last_vel_err, device=device, dtype=torch.float32).unsqueeze(0),
            "last_rho_vel": torch.tensor(self.last_rho_vel, device=device, dtype=torch.float32).unsqueeze(0),
            "last_xi_vel": torch.tensor(self.last_xi_vel, device=device, dtype=torch.float32).unsqueeze(0),
            "last_epsilon_vel": torch.tensor(self.last_epsilon_vel, device=device, dtype=torch.float32).unsqueeze(0),
            "last_r_vel_diag": torch.tensor(self.last_r_vel_diag, device=device, dtype=torch.float32).unsqueeze(0),
            "last_thrust_xy_denom": torch.tensor([self.last_thrust_xy_denom], device=device, dtype=torch.float32),
            "last_tilt_ref_raw": torch.tensor(self.last_tilt_ref_raw, device=device, dtype=torch.float32).unsqueeze(0),
            "last_tilt_ref": torch.tensor(self.last_tilt_ref, device=device, dtype=torch.float32).unsqueeze(0),
            "last_current_tilt": torch.tensor(self.last_current_tilt, device=device, dtype=torch.float32).unsqueeze(0),
            "last_z_term_base": torch.tensor([self.last_z_term_base], device=device, dtype=torch.float32),
            "last_z_term_feedback": torch.tensor([self.last_z_term_feedback], device=device, dtype=torch.float32),
            "last_z_term_feedback_safe": torch.tensor([self.last_z_term_feedback_safe], device=device, dtype=torch.float32),
            "last_thrust_acc_raw": torch.tensor([self.last_thrust_acc_raw], device=device, dtype=torch.float32),
            "last_thrust_acc_clipped": torch.tensor([self.last_thrust_acc_clipped], device=device, dtype=torch.float32),
            "last_rho_angular": torch.tensor(self.last_rho_angular, device=device, dtype=torch.float32).unsqueeze(0),
            "last_epsilon_angular": torch.tensor(self.last_epsilon_angular, device=device, dtype=torch.float32).unsqueeze(0),
            "last_r_angular_diag": torch.tensor(self.last_r_angular_diag, device=device, dtype=torch.float32).unsqueeze(0),
            "last_tilt_err": torch.tensor(self.last_tilt_err, device=device, dtype=torch.float32).unsqueeze(0),
            "last_yaw_err": torch.tensor([self.last_yaw_err], device=device, dtype=torch.float32),
            "last_a_term": torch.tensor(self.last_a_term, device=device, dtype=torch.float32).unsqueeze(0),
            "last_b_term_raw": torch.tensor([self.last_b_term_raw], device=device, dtype=torch.float32),
            "last_b_term_scale": torch.tensor([self.last_b_term_scale], device=device, dtype=torch.float32),
            "last_b_term": torch.tensor([self.last_b_term], device=device, dtype=torch.float32),
            "last_cos_theta": torch.tensor([self.last_cos_theta], device=device, dtype=torch.float32),
            "last_j_phitheta_det": torch.tensor([self.last_j_phitheta_det], device=device, dtype=torch.float32),
            "last_omega_err": torch.tensor(self.last_omega_err, device=device, dtype=torch.float32).unsqueeze(0),
            "last_rho_omega": torch.tensor(self.last_rho_omega, device=device, dtype=torch.float32).unsqueeze(0),
            "last_xi_omega": torch.tensor(self.last_xi_omega, device=device, dtype=torch.float32).unsqueeze(0),
            "last_epsilon_omega": torch.tensor(self.last_epsilon_omega, device=device, dtype=torch.float32).unsqueeze(0),
            "last_r_omega_diag": torch.tensor(self.last_r_omega_diag, device=device, dtype=torch.float32).unsqueeze(0),
            "last_tau_inertial": torch.tensor(self.last_tau_inertial, device=device, dtype=torch.float32).unsqueeze(0),
            "last_angular_err": torch.tensor(self.last_angular_err, device=device, dtype=torch.float32).unsqueeze(0),
        }
