# ppc_controller.py
import numpy as np
import math
from scipy.spatial.transform import Rotation as R

class PPCController:
    def __init__(self):
            

            self.rho_para = {
            'position': {
                'px': (12.0, 0.2, 0.4),
                'py': (12.0, 0.2, 0.4),
                'pz': (12.0, 0.2, 0.4)
            },
            'velocity': {
                'vx': (3.0, 0.5, 0.5),
                'vy': (3.0, 0.5, 0.5),
                'vz': (5.0, 0.2, 1.5)
            },
            'angular': {
                'phitheta1': (0.5, 0.25, 0.5),
                'phitheta2': (0.5, 0.25, 0.5),
                'psi': (0.4, 0.05, 0.1)
            },
            'omega': {
                'omega_phi': (1.5, 0.1, 0.5),
                'omega_theta': (1.5, 0.1, 0.5),
                'omega_psi': (1.5, 0.1, 0.5)
            }

        }

        # Gains from the simulation section in the paper
            self.kp = np.diag([1.25, 1.25, 12.5])
            self.kd = np.array([0, 0, 0])
            self.kvz = 10.0
            self.kvxy = np.diag([1, 1])
            self.kphitheta = np.diag([5.0, 5.0])
            self.kpsi = 1
            self.komega = np.eye(3) * 0.01

            # self.kp = np.diag([1.25, 1.25, 12.5])
            # self.kd = np.array([0, 0, 0])
            # self.kvz = 5.0
            # self.kvxy = np.diag([0.5, 0.5])
            # self.kphitheta = np.diag([1.0, 1.0])
            # self.kpsi = 1.0
            # self.komega = np.eye(3) * 0.01
            

    
    #PPC CONTROLLER
    #############
    def rho_calculation(self, layer, axis, t): 
        rho0, rho_inf, l = self.rho_para[layer][axis]
        return (rho0 - rho_inf) * np.exp( -l * t) + rho_inf

    def transformation(self, e, rho):
        xi = e / rho
        xi = np.clip(xi, -0.999, 0.999)  
        return np.log((1 + xi) / (1 - xi)) /2 
    
    def transformation_derivative(self, e, rho):
        xi = e / rho
        xi = np.clip(xi, -0.999, 0.999)
        return np.diag(1.0 / (1.0 - xi**2)) 


#################
    #FRAME TRANSFORM: used in PX4
    def body_to_inertial(self, body, quat): 
        r = R.from_quat(quat)
        R_IB = r.as_matrix()
        inertial = R_IB @ body
        return inertial


    def inertial_to_body(self, inertial, quat):

        r = R.from_quat(quat)
        R_IB = r.as_matrix()
        R_BI = R_IB.T
        body = R_BI @ inertial
        return body

    #FRAME TRANSFORM
    @staticmethod
    def Rz(psi):
        c, s = np.cos(psi), np.sin(psi)
        return np.array([
            [ c, -s, 0.0],
            [ s,  c, 0.0],
            [0.0, 0.0, 1.0]
        ])

    @staticmethod
    def Ry(theta):
        c, s = np.cos(theta), np.sin(theta)
        return np.array([
            [ c, 0.0,  s],
            [0.0, 1.0, 0.0],
            [-s, 0.0,  c]
        ])

    @staticmethod
    def Rx(phi):
        c, s = np.cos(phi), np.sin(phi)
        return np.array([
            [1.0, 0.0, 0.0],
            [0.0,  c, -s],
            [0.0,  s,  c]
        ])
    
    def R_IB(self, phi, theta, psi):
        return self.Rz(psi) @ self.Ry(theta) @ self.Rx(phi)
    
    def W_eta(self, phi, theta):
        Cphi, Sphi = np.cos(phi), np.sin(phi)
        Ctheta, Stheta = np.cos(theta), np.sin(theta)
        return np.array([
            [1, 0, -Stheta],
            [0, Cphi, Ctheta * Sphi],
            [0, -Sphi, Ctheta * Cphi]
        ])


    def W_eta_inv(self, phi, theta):

        s_phi = np.sin(phi)
        c_phi = np.cos(phi)
        s_theta = np.sin(theta)
        c_theta = np.cos(theta)
        t_theta = np.tan(theta)

        W_inv = np.array([
            [1, s_phi * t_theta, c_phi * t_theta],
            [0, c_phi, -s_phi],
            [0, s_phi / c_theta, c_phi / c_theta]
        ])
        return W_inv

################

    def PPC(self, state, target_pos, target_yaw, t):


        current_pos = np.array(state[0:3])
        current_vel = np.array(state[3:6])
        current_euler = np.array(state[6:9])
        current_omega_body = np.array(state[9:12])#Angular velocity in body-fixed
        
        #quat = np.array(zeros(3))

        #########
        #position layer (# Velocity in NED frame)
        self.e_pos = current_pos - target_pos 

        self.rho_pos = np.array ([
            self.rho_calculation('position', axis, t) for axis in ['px', 'py', 'pz']
             ])

        self.xi_pos = self.e_pos / self.rho_pos
        self.xi_pos = np.clip(self.xi_pos, -0.999, 0.999)
        self.epsilon_pos = self.transformation(self.e_pos, self.rho_pos)
        self.r_pos = self.transformation_derivative(self.e_pos, self.rho_pos)
        
        rho_pos_inv = np.diag(1.0 / self.rho_pos)          # shape: (3,3)
        self.v_ref = -self.kp @ rho_pos_inv @ self.r_pos @ self.epsilon_pos - self.kd * np.diag(self.r_pos)  # shape: (3,)
        
        #########     
        #velocity layer (# Velocity in NED frame)
        self.e_vel = current_vel - self.v_ref 
        #print(self.e_vel)
 
   
        self.rho_vel = np.array ([
            self.rho_calculation('velocity', axis, t) for axis in ['vx', 'vy', 'vz']
             ])

        self.xi_vel = self.e_vel / self.rho_vel
        #print(self.xi_vel)
        self.xi_vel = np.clip(self.xi_vel, -0.999, 0.999)
        self.epsilon_vel = self.transformation(self.e_vel, self.rho_vel)
        self.r_vel = self.transformation_derivative(self.e_vel, self.rho_vel)

        rho_vz_inv = 1.0 / self.rho_vel[2]
        r_vz = self.r_vel[2, 2]  
        eps_vz = self.epsilon_vel[2]

        self.Fz_ref = -self.kvz * rho_vz_inv * r_vz * eps_vz
        #self.Fz_ref = 2 * (-9.81 + self.Fz_ref )


        #subscriber from phi, theta, psi
        phi, theta, psi = current_euler
        #print("EULER",phi, theta, psi)

        Cphi, Sphi = np.cos(phi), np.sin(phi) 
        Ctheta, Stheta = np.cos(theta), np.sin(theta)
        Cpsi, Spsi = np.cos(psi), np.sin(psi)
        Ttheta = Stheta / Ctheta
        #print("Ttheta",Ttheta)
        
        Ttheta_raw = Stheta / Ctheta
        if abs(Ttheta_raw) > 1.0:
            print(f"[WARN] tan(theta) = {Ttheta_raw:.2f}")
        
        # Ttheta = np.clip(Ttheta_raw, -5.0, 5.0) # add the limitation of tan(theta)

        self.R_psi = np.array([
            [Cpsi, -Spsi],
            [Spsi, Cpsi]
            ])


        rho_vel_xy_inv = np.diag(1 / self.rho_vel[0:2])
        epsilon_vxy = self.epsilon_vel[0:2]
        r_vxy = self.r_vel[:2, :2]        

        
        self.T_phitheta_r = - self.kvxy @ self.R_psi.T @ rho_vel_xy_inv @ r_vxy @ epsilon_vxy / self.Fz_ref

        T1, T2 = self.T_phitheta_r

        #angular layer 
        
        self.current_T_phitheta = np.array([Stheta * Cphi, -Sphi]) 
        self.e_T_phitheta = self.current_T_phitheta - self.T_phitheta_r 
        
        
        def wrap_to_pi(angle):
            return np.arctan2(np.sin(angle), np.cos(angle))

        self.e_yaw = wrap_to_pi(psi - target_yaw)
        #print("yaw_err_wrapped (deg):", np.degrees(self.e_yaw))


        self.e_angular = np.concatenate((self.e_T_phitheta, [self.e_yaw]))
        #print("e_angular =",self.e_angular)
       
        
        self.rho_angular = np.array ([
            self.rho_calculation('angular', axis, t) for axis in ['phitheta1', 'phitheta2', 'psi']
             ])
    
    
        self.xi_angular = self.e_angular / self.rho_angular
        self.xi_angular = np.clip(self.xi_angular, -0.999, 0.999)
        self.r_angular = self.transformation_derivative(self.e_angular, self.rho_angular)
        
        self.epsilon_angular = self.transformation(self.e_angular, self.rho_angular)
      
        self.R_phitheta = np.array([[Cpsi/Ctheta, Spsi/Ctheta],
                                   [-Spsi, Cpsi]
                                   ])
        self.J_phitheta = np.array([[-Stheta*Sphi, Ctheta*Cphi],
                                    [-Cphi, 0]
                                    ])

       
        rho_inv_phitheta = np.diag(1.0 / self.rho_angular[0:2])
        
        #r_phitheta = np.diag(self.r_angular[0:2])
        r_phitheta = self.r_angular[:2,:2]

        eps_phitheta = self.epsilon_angular[0:2]

        current_omega_inertial = self.W_eta_inv(phi, theta) @ current_omega_body

        A = self.kphitheta @ np.linalg.inv(self.R_phitheta) @ np.linalg.inv(self.J_phitheta) @ rho_inv_phitheta @ r_phitheta @ eps_phitheta
        B = self.kpsi * (1 / self.rho_angular[2]) * self.r_angular[2, 2]  * self.epsilon_angular[2] + current_omega_inertial[0] * Cpsi * Ttheta + current_omega_inertial[1]* Spsi * Ttheta

        self.omega_ref_inertial = -np.concatenate((A,[B]))
        self.omega_ref_body = self.W_eta(phi, theta) @ self.omega_ref_inertial

        #angular velocities
        self.e_omega = current_omega_inertial - self.omega_ref_inertial
        #print("self.e_omega", self.e_omega)
        
        self.rho_omega = np.array ([
          self.rho_calculation('omega', axis, t) for axis in ['omega_phi', 'omega_theta', 'omega_psi']
             ])
        
        self.xi_omega = self.e_omega / self.rho_omega
        self.xi_omega = np.clip(self.xi_omega, -0.999, 0.999)
        
        self.r_omega = self.transformation_derivative(self.e_omega, self.rho_omega)
        self.epsilon_omega = self.transformation(self.e_omega, self.rho_omega)
        
        rho_omega_inv = np.diag(1.0 / self.rho_omega)          # shape: (3,3)


        self.tau_inertial = - self.komega @ rho_omega_inv @ self.r_omega @ self.epsilon_omega

        R_IB = self.Rz(psi) @ self.Ry(theta) @ self.Rx(phi)
        R_BI = R_IB.T  # inverse rotation
        tau_B = R_IB @ self.tau_inertial

        

        return self.v_ref, self.omega_ref_body, tau_B, self.Fz_ref, self.e_pos, self.e_vel, self.e_omega, self.e_angular
    


    #################
