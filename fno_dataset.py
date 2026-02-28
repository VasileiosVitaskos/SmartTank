import torch
from torch.utils.data import Dataset
import h5py
import numpy as np
import os

class FNOSloshDataset(Dataset):
    def __init__(self, data_dir = None, dt=0.01, window_size=10):
        self.dt = dt # Χρονικό βήμα μεταξύ των διαδοχικών δειγμάτων (s)
        self.window_size = window_size # Μέγεθος του παραθύρου για την επεξεργασία των δεδομένων
        self.data = [] # Λίστα που θα περιέχει τα paths όλων των αρχείων HDF5 που βρέθηκαν στο δεδομένο path
        # Διαβάζουμε τα δεδομένα από τα πολλά αρχεία HDF5 και αποθηκεύουμε μια path για κάθε ακολουθία
        for root, dirs, files in os.walk(data_dir): # Περνάμε από όλους τους υποφακέλους και αρχεία στο δεδομένο path
            for file in files: # Αν το αρχείο έχει κατάληξη .h5, το προσθέτουμε στη λίστα των δεδομένων μας
                if file.endswith('.h5'): 
                    self.data.append(os.path.join(root, file)) # Προσθέτουμε το πλήρες path του αρχείου στη λίστα των δεδομένων μας
            
                
    def __len__(self):
        return len(self.data) # Επιστρέφουμε το συνολικό αριθμό των ακολουθιών που βρέθηκαν στο δεδομένο path
    
    def __getitem__(self, idx):
        # Διαβάζουμε την ακολουθία από το αρχείο HDF5 που αντιστοιχεί στο idx
        with h5py.File(self.data[idx], 'r') as f: 
            q_array = f['q'][:] # Διαβάζουμε τις θέσεις (q) από το αρχείο HDF5
            dq_array = f['dq'][:] # Διαβάζουμε τις ταχύτητες (dq) από το αρχείο HDF5
            ddq_array = f['ddq'][:] # Διαβάζουμε τις επιταχύνσεις (ddq) από το αρχείο HDF5
            voxel_grids_array = f['voxel_grids'][:] # Διαβάζουμε τα voxel grids από το αρχείο HDF5
            tau_array = f['tau'][:] # Διαβάζουμε τις ροπές (tau) από το αρχείο HDF5
            
        # Επιστρέφουμε τα δεδομένα ως PyTorch tensors, μετατρέποντας τα numpy arrays σε tensors και διασφαλίζοντας ότι έχουν τον σωστό τύπο δεδομένων (float32)
        return torch.tensor(q_array, dtype=torch.float32), torch.tensor(dq_array, dtype=torch.float32), torch.tensor(ddq_array, dtype=torch.float32), torch.tensor(voxel_grids_array, dtype=torch.float32), torch.tensor(tau_array, dtype=torch.float32)