import os
import h5py
import numpy as np
from Equation_testing_v2 import SmartTankV2

class DataGeneratorV2:
    def __init__(self, num_samples=15000, seed=42): 
        self.num_samples = num_samples
        np.random.seed(seed)
        self.app_profiles = {'F1': [5.0, 0.35, 750.0, [-0.2, 0.0, 0.1]]}

    def generate_single_sequence(self, tank, steps=500, current_sample=0):
        sequence_data = {'q': [], 'dq': [], 'ddq': [], 'tau': [], 'voxel_grids': [], 'omega_car': [], 'd_omega_car': []}
        
        #FORCE_SLEW = 200.0  # Μέγιστη επιτρεπτή αλλαγή δύναμης ανά δευτερόλεπτο
        F_target = tank.F_external.copy()
        target_tau = np.zeros(2)

        for step in range(steps):
            # Υπολογισμός Συνολικής Μάζας για ρεαλιστικά Newtons (F = m * a)
            total_mass = tank.m_robot + tank.m_gasoline
            
            # --- ΔΥΝΑΜΙΚΑ ΦΑΙΝΟΜΕΝΑ ΣΤΟΝ ΧΡΟΝΟ ---
            if (1000 <= current_sample < 3500) or (7000 <= current_sample < 8000) or (current_sample >= 8000 and np.random.rand() > 0.5): 
                # Κυματισμός ~ 0.5 G (5 m/s^2)
                F_target[0] = total_mass * (5.0 * np.sin(2 * np.pi * step / steps) + np.random.uniform(-1.0, 1.0)) 
                F_target[1] = total_mass * (2.0 * np.cos(2 * np.pi * step / steps) + np.random.uniform(-0.5, 0.5)) 
                tank.d_omega_car[2] = 0.1 * np.sin(2 * np.pi * step / steps) + np.random.uniform(-0.02, 0.02)  
                
            elif 3500 <= current_sample < 5000:
                if step < 20:        
                    # Φρενάρισμα 4 Gs (40 m/s^2)
                    F_target[0] = -total_mass * 40.0 # <-- ΑΛΛΑΓΗ
                    F_target[1] = total_mass * 1.0   # <-- ΑΛΛΑΓΗ
                    tank.d_omega_car[2] = np.random.uniform(2.0, 5.0)   
                else:
                    F_target[0] = 0.0  
                    F_target[1] = 0.0
                       
                    tank.d_omega_car[2] = 0.0
            
            # 3. Gimbal Saturation
            if 5000 <= current_sample < 6000:
                
                if step == 15: 
                    tank.dq_current[3] = 0.0 
                    tank.dq_current[4] = 0.0 
                    #tank.d_omega_car[0] = 1.5 
                    #tank.d_omega_car[1] = 1.5

            if current_sample >= 11000:
                # Κάθε 20 steps (0.2 sec), αλλάζουμε τυχαία τον στόχο της ροπής στα μοτέρ
                if step % 20 == 0:
                    target_tau = np.random.uniform(-5.0, 5.0, size=2)
                # Περνάμε την εντολή από τα όρια της C++ συνάρτησης (Limits/Slew)
                applied_tau = tank.set_tau_gimbal(target_tau)
            else:
                # Στα προηγούμενα σενάρια, τα μοτέρ είναι σβηστά (παθητικό Gimbal)
                applied_tau = tank.set_tau_gimbal([0.0, 0.0])

            # Jerk = 200 m/s^3. Πολλαπλασιάζουμε με total_mass για να γίνει Ρυθμός Δύναμης (Newtons/sec)
            ACCEL_SLEW = 200.0  
            max_delta_force = total_mass * ACCEL_SLEW * tank.dt
            
            tank.F_external[:2] = np.clip(
                F_target[:2],
                tank.F_external[:2] - max_delta_force,
                tank.F_external[:2] + max_delta_force
            )
            _, _, ddq = tank.update_kinematics()
            
            
            theta = tank.q_current[5]
            phi = tank.q_current[6]
            grid = tank.generate_3d_grid(theta, phi, tank.radius_robot, tank.h)
            
            if current_sample >= 8000: 
                q_noisy = tank.q_current.copy()
                dq_noisy = tank.dq_current.copy()
                q_noisy[3:5] += np.random.normal(0, np.radians(0.5), size=2) 
                dq_noisy[0:2] += np.random.normal(0, 0.5, size=2)            
                dq_noisy[3:5] += np.random.normal(0, np.radians(1.0), size=2) 
                
                sequence_data['q'].append(q_noisy)
                sequence_data['dq'].append(dq_noisy)
                sequence_data['omega_car'].append(tank.omega_car.copy())
                sequence_data['d_omega_car'].append(tank.d_omega_car.copy())
            else:
                sequence_data['omega_car'].append(tank.omega_car.copy())
                sequence_data['d_omega_car'].append(tank.d_omega_car.copy())
                sequence_data['q'].append(tank.q_current.copy())
                sequence_data['dq'].append(tank.dq_current.copy())
            sequence_data['ddq'].append(ddq.copy())
            sequence_data['tau'].append(applied_tau.copy())    
            sequence_data['voxel_grids'].append(grid)
            
        return sequence_data

    def generate_dataset(self):
        from config import Config # Εισαγωγή του Config
        
        # Ορίζουμε ως app_dir κατευθείαν τον φάκελο F1 του Config!
        app_dir = Config.DATA_DIR 
        os.makedirs(app_dir, exist_ok=True)
        
        for app_name, profile in self.app_profiles.items():
            print(f"Ξεκινάει η παραγωγή : {app_name}")
            app_dir = os.path.join(base_dir, app_name)
            os.makedirs(app_dir, exist_ok=True)
            
            tank = SmartTankV2()
            tank.m_robot, tank.radius_robot, tank.p, r_cg = profile
            tank.r_tank_to_cg = np.array(r_cg)
            
            tank.generate_symbolic_equations()
            
            for sample in range(self.num_samples):
                tank.q_current = np.zeros(7)
                tank.dq_current = np.zeros(7)
                tank.F_external = np.zeros(3)
                tank.omega_car = np.zeros(3)
                tank.d_omega_car = np.zeros(3)
                tank.tau_gimbal = np.zeros(2)
                tank._tau_applied = np.zeros(2)

    
                if sample < 1000: tank.Fill_ratio = np.random.uniform(0.20, 0.90)
                elif sample < 3500: tank.Fill_ratio = np.random.uniform(0.20, 0.90)
                elif sample < 5000: tank.Fill_ratio = np.random.uniform(0.20, 0.90)
                elif sample < 6000: tank.Fill_ratio = np.random.uniform(0.20, 0.90)
                elif sample < 7000: tank.Fill_ratio = np.random.uniform(0.05, 0.15)
                elif sample < 8000: tank.Fill_ratio = np.random.uniform(0.05, 0.15)
                elif sample < 11000: tank.Fill_ratio = np.random.uniform(0.05, 0.95)
                else: tank.Fill_ratio = np.random.uniform(0.05, 0.40)

                
                tank.calculate_sloshing_masses_spherical_LUT()
                
                # Τώρα μπορούμε να βρούμε με ασφάλεια το total_mass για τις αρχικές δυνάμεις
                total_mass = tank.m_robot + tank.m_gasoline

               
                if sample < 1000:
                    tank.q_current[5:7] = np.random.normal(0, np.radians(5.0), size=2)
                    tank.dq_current[0] = 0.0
                    tank.dq_current[1] = 0.0
                    tank.dq_current[5:7] = np.random.normal(0, np.radians(10.0), size=2)
                    tank.F_external[0] = total_mass * np.random.uniform(-10.0, 10.0) # ~ 1G
                    tank.F_external[1] = total_mass * np.random.uniform(-5.0, 5.0)
                    tank.F_external[2] = total_mass * 9.81 
                    tank.omega_car[2] = np.random.uniform(-0.5, 0.5)

                elif sample < 3500:
                    tank.F_external[2] = total_mass * 9.81 
                    tank.q_current[5:7] = np.random.uniform(np.radians(-15.0), np.radians(15.0), size=2)
                    tank.dq_current[0] = 0.0
                    tank.dq_current[1] = 0.0
                    tank.dq_current[5:7] = np.random.normal(0, np.radians(11.0), size=2)
                    tank.omega_car[2] = np.random.normal(0, 0.05)

                elif sample < 5000:
                    tank.F_external[2] = total_mass * 9.81 
                    tank.q_current[5:7] = np.random.uniform(np.radians(-10.0), np.radians(10.0), size=2)
                    tank.dq_current[0] = 0.0
                    tank.dq_current[1] = 0.0
                    tank.dq_current[5:7] = np.random.normal(0, np.radians(15.0), size=2)
                    tank.omega_car[2] = np.random.normal(0, 0.1)

                elif sample < 6000:
                    tank.F_external[2] = total_mass * 9.81 
                    tank.dq_current[0] = 0.0
                    tank.dq_current[3] = np.random.uniform(-5.0, 5.0) 
                    tank.dq_current[4] = np.random.uniform(-5.0, 5.0) 

                elif sample < 7000:
                    tank.F_external[2] = total_mass * 9.81 
                    tank.q_current[5:7] = np.random.normal(0, np.radians(5.0), size=2)
                    tank.dq_current[0] = 0.0
                    tank.F_external[0] = total_mass * np.random.uniform(-10.0, 10.0)

                elif sample < 8000:
                    tank.F_external[2] = total_mass * 9.81 
                    tank.q_current[5:7] = np.random.uniform(np.radians(-15.0), np.radians(15.0), size=2)
                    tank.dq_current[0] = 0.0
                    tank.omega_car[2] = np.random.normal(0, 0.1)

                elif sample < 11000:
                    tank.F_external[2] = total_mass * 9.81 
                    tank.q_current[3:7] = np.random.uniform(np.radians(-20.0), np.radians(20.0), size=4)
                    tank.dq_current[0] = 0.0
                    tank.dq_current[3:7] = np.random.normal(0, np.radians(15.0), size=4)
                    tank.omega_car[2] = np.random.uniform(-1.0, 1.0)

                else:
                    tank.F_external[2] = total_mass * 9.81 
                    # Αφήνουμε το νερό να πάρει μεγάλες αρχικές κλίσεις (έως 25 μοίρες)
                    tank.q_current[5:7] = np.random.uniform(np.radians(-25.0), np.radians(25.0), size=2)
                    tank.dq_current[0] = 0.0
                    # Μεγάλη αρχική ταχύτητα ταλάντωσης
                    tank.dq_current[5:7] = np.random.normal(0, np.radians(20.0), size=2) 
                    # Έντονα G-Forces (έως 1.5G) για να αναδείξουμε την αστάθεια του low fuel
                    tank.F_external[0] = total_mass * np.random.uniform(-15.0, 15.0) 
                    tank.omega_car[2] = np.random.normal(0, 0.2)
                
                seq_data = self.generate_single_sequence(tank, steps=100, current_sample=sample)
                
                filename = os.path.join(app_dir, f"sequence_{sample:05d}.h5")
                with h5py.File(filename, 'w') as hf:
                    hf.create_dataset('q', data=np.array(seq_data['q']))
                    hf.create_dataset('dq', data=np.array(seq_data['dq']))
                    hf.create_dataset('ddq', data=np.array(seq_data['ddq']))
                    hf.create_dataset('omega_car', data=np.array(seq_data['omega_car']))
                    hf.create_dataset('d_omega_car', data=np.array(seq_data['d_omega_car']))
                    hf.create_dataset('voxel_grids', data=np.array(seq_data['voxel_grids']), compression="gzip")
                    hf.create_dataset('tau', data=np.array(seq_data['tau']))
                    hf.attrs['fill_ratio']    = tank.Fill_ratio
                    hf.attrs['damping_ratio'] = tank.damping_ratio
                    hf.attrs['m1']            = tank.m1
                    hf.attrs['omega_n']       = float(np.sqrt(tank.omega_sq))
                if sample % 500 == 0:
                    print(f"  Αποθηκεύτηκαν {sample}/{self.num_samples} σενάρια...")


if __name__ == "__main__":
    print("START")
    generator = DataGeneratorV2(num_samples=15000)
    generator.generate_dataset()
    print("FINISH")