import h5py
import numpy as np
import matplotlib.pyplot as plt
import os

# Βάλε εδώ το σωστό path για ένα τυχαίο αρχείο (π.χ. το σενάριο 5000 που είναι το Gimbal Saturation)
file_path = r"C:\Users\user\Desktop\FNO_SLOSHING\F1\sequence_08091.h5"

if not os.path.exists(file_path):
    print(f"Το αρχείο {file_path} δεν βρέθηκε. Έλεγξε το path!")
else:
    with h5py.File(file_path, 'r') as hf:
        q = hf['q'][:]
        dq = hf['dq'][:]
        grid = hf['voxel_grids'][:]

    print("=== ΣΤΑΤΙΣΤΙΚΑ ΑΡΧΕΙΟΥ ===")
    print(f"Σχήμα q (Θέσεις/Γωνίες): {q.shape} -> (100 steps, 7 μεταβλητές)")
    print(f"Σχήμα dq (Ταχύτητες): {dq.shape} -> (100 steps, 7 μεταβλητές)")
    print(f"Σχήμα Voxel Grid: {grid.shape} -> (100 steps, X, Y, Z)")
    print("===========================")

    # Ας δούμε τι έκανε το υγρό στο βήμα 50!
    step_to_view = 0
    
    # Παίρνουμε μια 2D "φέτα" (slice) ακριβώς από τη μέση του ντεπόζιτου (Y = 16, αν το grid είναι 32x32x32)
    grid_size = grid.shape[2]
    mid_y = grid_size // 2
    
    slice_2d = grid[step_to_view, :, mid_y, :]

    plt.figure(figsize=(6, 6))
    plt.title(f"F1: Τομή Υγρού στο Step {step_to_view}\n(Φαίνεται η κλίση του υγρού)")
    # Χρησιμοποιούμε .T (transpose) για να είναι ο άξονας Z κατακόρυφος
    plt.imshow(slice_2d.T, origin='lower', cmap='Blues', vmin=0, vmax=1)
    plt.colorbar(label="Ποσοστό Υγρού (Fluid Fraction)")
    plt.xlabel("Άξονας X (Εμπρός-Πίσω)")
    plt.ylabel("Άξονας Z (Πάνω-Κάτω)")
    plt.show()