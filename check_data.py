import h5py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import os

# 1. Ρυθμίσεις Διαδρομών και Παραμέτρων
file_path = r"C:\Users\user\Desktop\FNO_SLOSHING\F1\sequence_11131.h5"
output_video_path = r"C:\Users\user\Desktop\FNO_SLOSHING\sequence_11131_3D_Visualization.mp4"

radius_robot = 0.2
grid_size = 32
threshold = 0.05  # Ελάχιστο όριο απεικόνισης Voxel για μείωση του θορύβου απεικόνισης

# 2. Φόρτωση Δεδομένων
with h5py.File(file_path, 'r') as hf:
    q = hf['q'][:]
    voxel_grids = hf['voxel_grids'][:]

num_steps = voxel_grids.shape[0]

# 3. Παραγωγή Χωρικού Πλέγματος Συντεταγμένων
x_lin = np.linspace(-radius_robot, radius_robot, grid_size)
y_lin = np.linspace(-radius_robot, radius_robot, grid_size)
z_lin = np.linspace(-radius_robot, radius_robot, grid_size)
X, Y, Z = np.meshgrid(x_lin, y_lin, z_lin, indexing='ij')

# 4. Αρχικοποίηση Γραφικού Περιβάλλοντος
fig = plt.figure(figsize=(10, 8), dpi=150)
ax = fig.add_subplot(111, projection='3d')

ax.set_box_aspect([1, 1, 1])
ax.set_xlim([-radius_robot, radius_robot])
ax.set_ylim([-radius_robot, radius_robot])
ax.set_zlim([-radius_robot, radius_robot])
ax.set_xlabel("X (m) - Διαμήκης Άξονας")
ax.set_ylabel("Y (m) - Εγκάρσιος Άξονας")
ax.set_zlabel("Z (m) - Κατακόρυφος Άξονας")
ax.set_title("3D Fluid Volume Distribution - Sloshing Dynamics")

# 5. Κατασκευή Ορίου Δεξαμενής (Spherical Tank Reference)
u = np.linspace(0, 2 * np.pi, 30)
v = np.linspace(0, np.pi, 30)
xs = radius_robot * np.outer(np.cos(u), np.sin(v))
ys = radius_robot * np.outer(np.sin(u), np.sin(v))
zs = radius_robot * np.outer(np.ones(np.size(u)), np.cos(v))
ax.plot_wireframe(xs, ys, zs, color='black', alpha=0.1, linewidth=0.5)

# 6. Αρχική Κατάσταση Υγρού (Step 0)
initial_grid = voxel_grids[0]
mask = initial_grid > threshold

sc = ax.scatter(X[mask], Y[mask], Z[mask],
                c=initial_grid[mask], cmap='Blues',
                marker='o', s=12, alpha=0.85, vmin=0, vmax=1)

cbar = fig.colorbar(sc, ax=ax, shrink=0.5, aspect=15)
cbar.set_label("Fluid Fraction (1.0 = m0 core, <1.0 = m1 interface)")

time_text = ax.text2D(0.05, 0.95, '', transform=ax.transAxes, fontsize=10, family='monospace')

# 7. Ορισμός Συνάρτησης Ανανέωσης Καρέ (Animation Update)
def update(frame):
    current_grid = voxel_grids[frame]
    mask = current_grid > threshold
    
    # Ανανέωση συντεταγμένων και χρωμάτων για μέγιστη απόδοση μνήμης
    sc._offsets3d = (X[mask], Y[mask], Z[mask])
    sc.set_array(current_grid[mask])
    
    theta_l = np.degrees(q[frame, 5])
    phi_l = np.degrees(q[frame, 6])
    
    text_info = (
        f"Time Step : {frame:03d}/{num_steps}\n"
        f"Theta (m1): {theta_l:+.2f} deg\n"
        f"Phi (m1)  : {phi_l:+.2f} deg"
    )
    time_text.set_text(text_info)
    
    return sc, time_text

# 8. Εκτέλεση και Εξαγωγή Animation


ani = animation.FuncAnimation(fig, update, frames=num_steps, interval=50, blit=False)

try:
    ani.save(output_video_path, writer='ffmpeg', fps=20)
    print(f"Το βίντεο αποθηκεύτηκε επιτυχώς: {output_video_path}")
except Exception as e:
    print("Αποτυχία χρήσης FFmpeg. Γίνεται αυτόματη μετάβαση σε αποθήκευση μορφής GIF.")
    gif_path = output_video_path.replace('.mp4', '.gif')
    ani.save(gif_path, writer='pillow', fps=20)
    print(f"Το αρχείο αποθηκεύτηκε επιτυχώς: {gif_path}")

plt.close(fig)