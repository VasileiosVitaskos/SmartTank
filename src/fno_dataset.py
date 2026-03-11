import torch # Εισαγωγή της βασικής βιβλιοθήκης του PyTorch για δημιουργία τανυστών (tensors) και λειτουργίες Deep Learning.
from torch.utils.data import Dataset # Εισαγωγή της κλάσης Dataset που θα κληρονομήσουμε για να φτιάξουμε τον δικό μας Data Loader.
import h5py # Εισαγωγή της h5py για την ανάγνωση των συμπιεσμένων αρχείων δεδομένων μας (.h5).
import numpy as np # Εισαγωγή της numpy για γρήγορους μαθηματικούς υπολογισμούς και διαχείριση πινάκων στην CPU.
import os # Εισαγωγή της os για λειτουργίες συστήματος, όπως η πλοήγηση στους φακέλους του λειτουργικού.

class FNOSloshDataset(Dataset): # Ορισμός της κλάσης μας που κληρονομεί από το Dataset, ώστε να είναι συμβατή με τον DataLoader του PyTorch.
    def __init__(self, data_dir=None, dt=0.01, window_size=10, prediction_horizon=25, x_mean=None, x_std=None, y_mean=None, y_std=None, augment=True): # Ο κατασκευαστής. Σημείωση: το prediction_horizon έγινε default 25 (0.25s) για F1.
        self.dt = dt # Αποθήκευση του χρονικού βήματος (0.01s) της προσομοίωσης.
        self.window_size = window_size # Ορισμός του μεγέθους του ιστορικού παραθύρου (πόσα καρέ βλέπει στο παρελθόν).
        self.prediction_horizon = prediction_horizon # Ορισμός του χρονικού ορίζοντα (πόσα βήματα στο μέλλον πρέπει να προβλέψει).
        
        self.x_mean = x_mean # Αποθήκευση της μέσης τιμής των κινηματικών μεταβλητών για το Z-Score Normalization.
        self.x_std = x_std # Αποθήκευση της τυπικής απόκλισης των κινηματικών μεταβλητών για το Z-Score Normalization.
        self.y_mean = y_mean # Αποθήκευση της μέσης τιμής των μεταβλητών-στόχων (εξόδου) για κανονικοποίηση.
        self.y_std = y_std # Αποθήκευση της τυπικής απόκλισης των μεταβλητών-στόχων (εξόδου) για κανονικοποίηση.
        self.augment = augment
        # --- ΓΕΩΜΕΤΡΙΚΑ ΟΡΙΑ (MASK GRID) ---
        x_lin = np.linspace(-0.2, 0.2, 32) # Δημιουργία 1D πίνακα με 32 ισαπέχοντα σημεία από -0.2m έως 0.2m (τα όρια της δεξαμενής).
        X, Y, Z = np.meshgrid(x_lin, x_lin, x_lin, indexing='ij') # Δημιουργία 3D πλέγματος συντεταγμένων (32x32x32).
        dist = np.sqrt(X**2 + Y**2 + Z**2) # Υπολογισμός της Ευκλείδειας απόστασης κάθε σημείου (voxel) από το κέντρο.
        self.mask_grid = (dist <= 0.2).astype(np.float32) # Δημιουργία δυαδικής μάσκας (1.0 εντός σφαίρας, 0.0 εκτός) για ταχύτητα GPU.
        
        self.data = [] # Αρχικοποίηση κενής λίστας που θα κρατήσει τα μονοπάτια (paths) όλων των HDF5 αρχείων.
        for root, _, files in os.walk(data_dir): # Διάσχιση του φακέλου data_dir.
            for file in files: # Βρόχος που διατρέχει όλα τα αρχεία.
                if file.endswith('.h5'):  # Έλεγχος αν το αρχείο έχει κατάληξη .h5.
                    self.data.append(os.path.join(root, file)) # Δημιουργία του πλήρους path του αρχείου και προσθήκη του στη λίστα.
        self.data = sorted(self.data)  # Ταξινομεί τα αρχεία (sequence_00000.h5, sequence_00001.h5, κ.ο.κ.)

    def __len__(self): # Μέθοδος που απαιτείται από το PyTorch για να ξέρει πόσα δείγματα έχει συνολικά το dataset.
        return len(self.data) 
    
    def __getitem__(self, idx): # Μέθοδος που καλείται από τον DataLoader για να φέρει ένα συγκεκριμένο δείγμα.
        with h5py.File(self.data[idx], 'r') as f: 
            # 1. ΔΙΑΒΑΣΜΑ ΔΕΔΟΜΕΝΩΝ 
            q_array = f['q'][:] # Φόρτωση του πίνακα θέσεων (Gimbal και Υγρού).
            ddq_array = f['ddq'][:] # Φόρτωση του πίνακα επιταχύνσεων (IMU και Υγρού).
            voxel_grids_array = f['voxel_grids'][:] # Φόρτωση 3D Voxel Grids (υγρό).
            tau_array = f['tau'][:] # Φόρτωση των ροπών των μοτέρ.
            omega_car_array = f['omega_car'][:] # Φόρτωση των δεδομένων του γυροσκοπίου.
            dq_array = f['dq'][:] # Φόρτωση ταχυτήτων (για τον στόχο).
            
            fill_ratio_val = f.attrs['fill_ratio'] # Ανάγνωση της σταθεράς fill_ratio.

            # 2. ΧΡΟΝΙΚΑ ΠΑΡΑΘΥΡΑ
            total_steps = q_array.shape[0] # Συνολικά βήματα στο αρχείο.
            max_start_idx = total_steps - self.window_size - self.prediction_horizon # Μέγιστος δείκτης εκκίνησης.
            # --- Η ΔΙΟΡΘΩΣΗ: Σταθερό παράθυρο στο Eval, Τυχαίο στο Train ---
            if self.augment:
                start_idx = np.random.randint(0, max_start_idx + 1) # Τυχαία επιλογή της αρχής (Training)
            else:
                start_idx = 0  # Πάντα ξεκινάμε από την αρχή του σεναρίου στο Evaluation (ή max_start_idx // 2 για τη μέση)
            
            end_idx = start_idx + self.window_size # Ορισμός τέλους παραθύρου.
            target_idx = end_idx + self.prediction_horizon - 1 # Χρονική στιγμή Στόχου στο μέλλον.

            # 3. ΧΤΙΣΙΜΟ LEAN ΕΙΣΟΔΟΥ (KINEMATICS - 9 Features 1D)
            imu_accel = ddq_array[start_idx:end_idx, 0:3] # 3 γραμμικές επιταχύνσεις (ax, ay, az).
            imu_gyro_yaw = omega_car_array[start_idx:end_idx, 2:3] # ΜΟΝΟ Yaw (wz).
            gimbal_q = q_array[start_idx:end_idx, 3:5] # Γωνίες Roll και Pitch Gimbal.
            motor_tau = tau_array[start_idx:end_idx, 0:2] # Εντολές μοτέρ.
            fill_ratio_array = np.full((self.window_size, 1), fill_ratio_val) # Fill_ratio σταθερό.

            # Συνένωση σε (window_size, 9)
            kinematics_1d = np.concatenate((imu_accel, imu_gyro_yaw, gimbal_q, motor_tau, fill_ratio_array), axis=1)

            # --- 4. DATA AUGMENTATION: ZERO-ORDER HOLD (ZOH) ---
            # Προσομοίωση καθυστέρησης δικτύου ή χαμένου πακέτου στο CAN bus της F1.
            # Δεν πειράζουμε το πρώτο frame (index 0). Για τα υπόλοιπα, βάζουμε πιθανότητα "παγώματος".
            if self.augment:
                drop_probability = 0.20 # 20% πιθανότητα να κολλήσει το frame
              
                for t in range(1, self.window_size):
                    if np.random.rand() < drop_probability:
                        # Το σήμα κόλλησε! Αντιγράφουμε τις μετρήσεις του προηγούμενου χρονικού βήματος.
                        kinematics_1d[t] = kinematics_1d[t-1] 

            # 5. ΚΑΝΟΝΙΚΟΠΟΙΗΣΗ
            # Εφαρμόζεται ΠΡΙΝ το broadcasting για να είναι αριθμητικά σταθερά τα δεδομένα.
            if self.x_mean is not None and self.x_std is not None: 
                kinematics_1d = (kinematics_1d - self.x_mean) / (self.x_std + 1e-8) 

            # 6. BROADCASTING: ΜΕΤΑΤΡΟΠΗ 1D ΚΙΝΗΜΑΤΙΚΗΣ ΣΕ 3D ΚΑΝΑΛΙΑ
            # Reshape από (window_size, 9) σε (window_size, 9, 1, 1, 1).
            kinematics_expanded = kinematics_1d.reshape(self.window_size, 9, 1, 1, 1) 
            # "Ξεχείλωμα" σε (window_size, 9, 32, 32, 32).
            kinematics_3d = np.broadcast_to(kinematics_expanded, (self.window_size, 9, 32, 32, 32))

            # 7. ΤΑ ΔΥΝΑΜΙΚΑ ΔΕΔΟΜΕΝΑ (Υγρό + Κινηματική = 10 Κανάλια)
            # Reshape υγρού σε (window, 1, 32, 32, 32)
            fluid_3d = voxel_grids_array[start_idx:end_idx].reshape(self.window_size, 1, 32, 32, 32)
            
            # Ενώνουμε το Υγρό (1) με την Κινηματική (9) για κάθε χρονικό βήμα. 
            # Σχήμα: (10, 10, 32, 32, 32)
            dynamic_features = np.concatenate((fluid_3d, kinematics_3d), axis=1)
            
            # "Λιώνουμε" (flatten) τον Χρόνο και τα Κανάλια μαζί. 
            # Από (10, 10, 32, 32, 32) γίνεται (100, 32, 32, 32)
            dynamic_flattened = dynamic_features.reshape(self.window_size * 10, 32, 32, 32)

            # 8. ΤΟ ΣΤΑΤΙΚΟ ΔΕΔΟΜΕΝΟ (Η Μάσκα = 1 Κανάλι)
            # Παίρνουμε τη μάσκα ΜΙΑ ΦΟΡΑ. Σχήμα: (1, 32, 32, 32)
            mask_1d = self.mask_grid.reshape(1, 32, 32, 32)

            # Ο ΑΠΟΛΥΤΟΣ ΕΝΟΠΟΙΗΜΕΝΟΣ TENSOR (101 Κανάλια)
            # Τελικό Σχήμα: (101, 32, 32, 32)
            unified_input = np.concatenate((dynamic_flattened, mask_1d), axis=0)

            # 9. Ο ΣΤΟΧΟΣ ΣΤΟ ΜΕΛΛΟΝ (ΤΙ ΠΡΕΠΕΙ ΝΑ ΠΡΟΒΛΕΨΕΙ ΤΟ FNO - 6 Features)
            target_q = q_array[target_idx, 5:7] # Γωνίες υγρού (θl, φl) στο μέλλον.
            target_dq = dq_array[target_idx, 5:7] # Ταχύτητες υγρού (dθl, dφl) στο μέλλον.
            target_ddq = ddq_array[target_idx, 5:7] # Επιταχύνσεις υγρού (ddθl, ddφl) στο μέλλον.
            
            # Διάνυσμα στόχου (6 στοιχεία).
            fluid_target = np.concatenate((target_q, target_dq, target_ddq)) 

            # Z-Score Normalization στον στόχο.
            if self.y_mean is not None and self.y_std is not None: 
                fluid_target = (fluid_target - self.y_mean) / (self.y_std + 1e-8) 

        # Επιστρέφουμε τον υπερ-τανυστή 11 καναλιών και τον 1D στόχο.
        return torch.tensor(unified_input, dtype=torch.float32), torch.tensor(fluid_target, dtype=torch.float32)