import torch
import numpy as np
import pandas as pd
import h5py
import os
from torch.utils.data import DataLoader
from config import Config
from fno_model import FNO3d
from fno_dataset import FNOSloshDataset

def determine_bin(sample_idx):
    if sample_idx < 1000: 
        return "Bin_1_Static_Random_1G"
    elif sample_idx < 3500: 
        return "Bin_2_SineWave_0.5G"
    elif sample_idx < 5000: 
        return "Bin_3_Hard_Braking_4G"            # Εδώ είναι το 4G Braking (-40 m/s^2)
    elif sample_idx < 6000: 
        return "Bin_4_Gimbal_Saturation"          # Εδώ μηδενίζονται τα dq_current[3,4] στο step 15
    elif sample_idx < 7000: 
        return "Bin_5_Longitudinal_1G"
    elif sample_idx < 8000: 
        return "Bin_6_LowFuel_SineWave"           # Fill ratio 0.05-0.15 με κυματισμό
    elif sample_idx < 11000: 
        return "Bin_7_Sensor_Noise_Dynamics"      # Εδώ μπαίνει θόρυβος q_noisy, dq_noisy
    else: 
        return "Bin_8_Active_Gimbal_Torque_Extrm" # Εδώ έχουμε target_tau στα μοτέρ και Extreme Gs

def evaluate_exact_physics(model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[ΕΝΑΡΞΗ] Φόρτωση μοντέλου στο {device} για Physics-Aware Αξιολόγηση...")
    
    # 1. Φόρτωση του Μοντέλου
    model = FNO3d().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # 2. Φόρτωση Δεδομένων (ΧΩΡΙΣ SHUFFLE για να ξέρουμε τα IDs)
    dataset = FNOSloshDataset(data_dir=Config.DATA_DIR, x_mean=Config.X_MEAN, x_std=Config.X_STD, y_mean=Config.Y_MEAN, y_std=Config.Y_STD, augment=False)
    eval_loader = DataLoader(dataset, batch_size=Config.BATCH_SIZE, shuffle=False)
    
    # Μεταβλητές απο-κανονικοποίησης
    y_mean = torch.tensor(Config.Y_MEAN, device=device)
    y_std = torch.tensor(Config.Y_STD, device=device)
    
    results = []
    scenario_idx = 0
    
    with torch.no_grad():
        for inputs, targets in eval_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            # Πρόβλεψη Νευρωνικού
            predictions = model(inputs)
            
            # Απο-κανονικοποίηση (Επιστροφή σε Radians και Rad/s)
            true_y = (targets * y_std) + y_mean
            pred_y = (predictions * y_std) + y_mean
            
            # Ανάλυση ανά σενάριο μέσα στο Batch
            for i in range(len(inputs)):
                current_bin = determine_bin(scenario_idx)
                
                # --- ΑΝΑΚΤΗΣΗ ΑΚΡΙΒΩΝ ΦΥΣΙΚΩΝ ΠΑΡΑΜΕΤΡΩΝ ΑΠΟ ΤΟ HDF5 ---
                filename = os.path.join(Config.DATA_DIR, f"sequence_{scenario_idx:05d}.h5")
                with h5py.File(filename, 'r') as hf:
                    omega_n = hf.attrs['omega_n']
                    m1 = hf.attrs['m1']
                
                # Υπολογισμός του ακριβούς μήκους εκκρεμούς (L1)
                g = 9.81
                L1 = g / (omega_n ** 2)
                
                # --- ΚΙΝΗΜΑΤΙΚΗ ---
                true_theta = true_y[i, 0].item()
                true_phi   = true_y[i, 1].item()
                
                pred_theta = pred_y[i, 0].item()
                pred_phi   = pred_y[i, 1].item()
                
                # --- ΥΠΟΛΟΓΙΣΜΟΣ ΚΕΝΤΡΟΥ ΜΑΖΑΣ (CoM) ΣΤΟΝ 3D ΧΩΡΟ ---
                # Αληθινό CoM
                true_com_x = L1 * np.sin(true_theta) * np.cos(true_phi)
                true_com_y = L1 * np.sin(true_theta) * np.sin(true_phi)
                true_com_z = -L1 * np.cos(true_theta)
                
                # Προβλεπόμενο CoM (Από το Νευρωνικό)
                pred_com_x = L1 * np.sin(pred_theta) * np.cos(pred_phi)
                pred_com_y = L1 * np.sin(pred_theta) * np.sin(pred_phi)
                pred_com_z = -L1 * np.cos(pred_theta)
                
                # Ευκλείδεια Απόσταση (Σφάλμα σε Μέτρα)
                com_error_meters = np.sqrt((true_com_x - pred_com_x)**2 + 
                                           (true_com_y - pred_com_y)**2 + 
                                           (true_com_z - pred_com_z)**2)
                
                # Αποθήκευση Δεδομένων
                results.append({
                    "Scenario_ID": scenario_idx,
                    "Bin": current_bin,
                    "Fluid_Mass_kg": m1,
                    "Pendulum_Length_m": L1,
                    "CoM_Error_Meters": com_error_meters,
                    "Theta_Error_Deg": np.degrees(abs(true_theta - pred_theta)), # Σε μοίρες για να το διαβάζουμε εύκολα
                    "Phi_Error_Deg": np.degrees(abs(true_phi - pred_phi))
                })
                
                scenario_idx += 1
                
    df = pd.DataFrame(results)
    
    print("ΦΥΣΙΚΗ ΑΞΙΟΛΟΓΗΣΗ ΑΝΑ ΚΑΤΗΓΟΡΙΑ (BINS)")
   
    # Ομαδοποίηση και υπολογισμός Μέσου Όρου Σφαλμάτων
    summary = df.groupby('Bin').agg({
        'CoM_Error_Meters': 'mean',
        'Theta_Error_Deg': 'mean',
        'Phi_Error_Deg': 'mean'
    }).reset_index()
    
    # Μετατροπή των μέτρων σε εκατοστά (cm) για το print, για καλύτερη ανάγνωση
    summary['CoM_Error_cm'] = summary['CoM_Error_Meters'] * 100
    summary = summary[['Bin', 'CoM_Error_cm', 'Theta_Error_Deg', 'Phi_Error_Deg']]
    
    print(summary.to_string(index=False, float_format="%.3f"))
    
    # Αποθήκευση του τεράστιου αρχείου με όλα τα 15.000 σενάρια
    csv_path = os.path.join(Config.ROOT_DIR, "physics_evaluation_metrics.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n Αναλυτικά αποτελέσματα σώθηκαν στο: {csv_path}")

if __name__ == "__main__":
    # Τρέχει την αξιολόγηση στο μοντέλο που έσωσε το train.py
    evaluate_exact_physics(Config.SAVE_MODEL_PATH)