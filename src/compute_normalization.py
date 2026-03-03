import os
import h5py
import numpy as np

def compute_normalization(data_dir):
    
    # Αρχικοποίηση αθροιστών (accumulators)
    sum_x = np.zeros(9)   # Για τα 9 Features της Εισόδου
    sum_x_sq = np.zeros(9)
    sum_y = np.zeros(6)   # Για τα 6 Features της Εξόδου
    sum_y_sq = np.zeros(6)
    
    total_count = 0
    file_count = 0

    # Περνάμε από όλα τα αρχεία του φακέλου
    for root, _, files in os.walk(data_dir):
        for file in files:
            if file.endswith('.h5'):
                file_path = os.path.join(root, file)

                with h5py.File(file_path, 'r') as f:
                    # 1. Ανάγνωση Δεδομένων
                    q_array = f['q'][:]
                    ddq_array = f['ddq'][:]
                    tau_array = f['tau'][:]
                    omega_car_array = f['omega_car'][:]
                    dq_array = f['dq'][:]
                    fill_ratio_val = f.attrs['fill_ratio']
                    
                    num_steps = q_array.shape[0] 

                    # 2. Κατασκευή του X (Lean 9 Features)
                    imu_accel = ddq_array[:, 0:3]                     # 3 features
                    imu_gyro_yaw = omega_car_array[:, 2:3]            # 1 feature (Yaw)
                    gimbal_q = q_array[:, 3:5]                        # 2 features (Roll, Pitch)
                    motor_tau = tau_array[:, 0:2]                     # 2 features (Ροπές)
                    fill_ratio_array = np.full((num_steps, 1), fill_ratio_val) # 1 feature
                    
                    # (num_steps, 9)
                    X_lean = np.concatenate((imu_accel, imu_gyro_yaw, gimbal_q, motor_tau, fill_ratio_array), axis=1)

                    # 3. Κατασκευή του Y (6 Features Υγρού)
                    target_q = q_array[:, 5:7]                        # 2 features
                    target_dq = dq_array[:, 5:7]                      # 2 features
                    target_ddq = ddq_array[:, 5:7]                    # 2 features
                    
                    # (num_steps, 6)
                    Y_lean = np.concatenate((target_q, target_dq, target_ddq), axis=1)

                    # 4. Προσθήκη στους αθροιστές
                    sum_x += np.sum(X_lean, axis=0)
                    sum_x_sq += np.sum(X_lean**2, axis=0)
                    sum_y += np.sum(Y_lean, axis=0)
                    sum_y_sq += np.sum(Y_lean**2, axis=0)
                    
                    total_count += num_steps
                    file_count += 1
                    
                    if file_count % 1000 == 0:
                        print(f"Επεξεργάστηκαν {file_count} αρχεία...")
    
    # 5. Υπολογισμός Mean και Std
    x_mean = sum_x / total_count
    # Προσθέτουμε ένα πολύ μικρό νούμερο (1e-8) για να μην έχουμε ποτέ διαίρεση με το μηδέν
    x_std = np.sqrt(np.maximum((sum_x_sq / total_count) - x_mean**2, 0.0) + 1e-8 )
    
    y_mean = sum_y / total_count
    y_std = np.sqrt(np.maximum((sum_y_sq / total_count) - y_mean**2, 0.0) + 1e-8)

    
    print("-" * 50)
    print("x_mean = np.array(" + np.array2string(x_mean, separator=', ', formatter={'float_kind':lambda x: "%.8e" % x}) + ")")
    print("x_std = np.array(" + np.array2string(x_std, separator=', ', formatter={'float_kind':lambda x: "%.8e" % x}) + ")")
    print("\n")
    print("y_mean = np.array(" + np.array2string(y_mean, separator=', ', formatter={'float_kind':lambda x: "%.8e" % x}) + ")")
    print("y_std = np.array(" + np.array2string(y_std, separator=', ', formatter={'float_kind':lambda x: "%.8e" % x}) + ")")
    print("-" * 50)

if __name__ == "__main__":
    from config import Config 
    
    
    compute_normalization(Config.DATA_DIR)