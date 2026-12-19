import h5py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import os
import sys

from config import Config 


file_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(Config.DATA_DIR, "sequence_11702.h5")


visuals_dir = os.path.join(Config.ROOT_DIR, "visuals")
os.makedirs(visuals_dir, exist_ok=True) 
output_video_path = os.path.join(visuals_dir, os.path.basename(file_path).replace(".h5", "_Pro_Visualization.mp4"))


def get_rotation_matrix(roll, pitch):
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    
    return Ry @ Rx # Πρώτα Roll, μετά Pitch

radius_robot = 0.2
grid_size = 32
threshold = 0.05 

# 2. Φόρτωση Δεδομένων
with h5py.File(file_path, 'r') as hf:
    q = hf['q'][:]
    ddq = hf['ddq'][:]
    omega_car = hf['omega_car'][:]
    voxel_grids = hf['voxel_grids'][:]
    fill_ratio = hf.attrs['fill_ratio']

num_steps = voxel_grids.shape[0]

# 3. Παραγωγή Χωρικού Πλέγματος Συντεταγμένων
x_lin = np.linspace(-radius_robot, radius_robot, grid_size)
y_lin = np.linspace(-radius_robot, radius_robot, grid_size)
z_lin = np.linspace(-radius_robot, radius_robot, grid_size)
X, Y, Z = np.meshgrid(x_lin, y_lin, z_lin, indexing='ij')

# Αποθηκεύουμε τα αρχικά σημεία της Σφαίρας για να τα περιστρέφουμε
u = np.linspace(0, 2 * np.pi, 30)
v = np.linspace(0, np.pi, 30)
xs_sphere = radius_robot * np.outer(np.cos(u), np.sin(v))
ys_sphere = radius_robot * np.outer(np.sin(u), np.sin(v))
zs_sphere = radius_robot * np.outer(np.ones(np.size(u)), np.cos(v))

# 4. Αρχικοποίηση Γραφικού Περιβάλλοντος
fig = plt.figure(figsize=(12, 9), dpi=150)
fig.patch.set_facecolor('#1a1a1a') # Σκούρο background

ax = fig.add_subplot(111, projection='3d')
ax.set_facecolor('#1a1a1a')
ax.grid(color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
ax.xaxis.pane.fill = False
ax.yaxis.pane.fill = False
ax.zaxis.pane.fill = False
ax.xaxis.label.set_color('white')
ax.yaxis.label.set_color('white')
ax.zaxis.label.set_color('white')
ax.tick_params(colors='white')

ax.set_box_aspect([1, 1, 1])
ax.set_xlim([-radius_robot, radius_robot])
ax.set_ylim([-radius_robot, radius_robot])
ax.set_zlim([-radius_robot, radius_robot])
ax.set_title("Advanced Sloshing Dynamics Simulator", color='white', pad=20, fontsize=14)

# 5. Αρχική Κατάσταση
initial_grid = voxel_grids[0]
mask = initial_grid > threshold

# Χρώμα βενζίνης: cmap='YlOrBr' (Κίτρινο/Πορτοκαλί)
sc = ax.scatter(X[mask], Y[mask], Z[mask],
                c=initial_grid[mask], cmap='YlOrBr',
                marker='o', s=15, alpha=0.9, vmin=0, vmax=1)

# Κάσα σφαίρας (αρχικά wireframe)
wireframe = ax.plot_wireframe(xs_sphere, ys_sphere, zs_sphere, color='white', alpha=0.15, linewidth=0.8)

# Panel Πληροφοριών
info_panel = fig.text(0.02, 0.95, '', color='cyan', family='monospace', fontsize=10, va='top', 
                      bbox=dict(facecolor='black', alpha=0.5, edgecolor='cyan', boxstyle='round,pad=0.5'))

# 6. Συνάρτηση Ανανέωσης
def update(frame):
    global wireframe
    current_grid = voxel_grids[frame]
    mask = current_grid > threshold
    
    # Διαβάζουμε γωνίες Gimbal
    roll_g = q[frame, 3]
    pitch_g = q[frame, 4]
    
    # Μαθηματικός Πίνακας Περιστροφής
    R = get_rotation_matrix(roll_g, pitch_g)
    
    # 6.1 Περιστροφή του Νερού (Voxel Grid)
    pts = np.vstack((X[mask], Y[mask], Z[mask])) # (3, N)
    rotated_pts = R @ pts
    sc._offsets3d = (rotated_pts[0, :], rotated_pts[1, :], rotated_pts[2, :])
    sc.set_array(current_grid[mask])
    
    # 6.2 Περιστροφή της Δεξαμενής (Σφαίρα)
    wireframe.remove() # Διαγραφή παλιού
    sphere_pts = np.vstack((xs_sphere.flatten(), ys_sphere.flatten(), zs_sphere.flatten()))
    rot_sphere_pts = R @ sphere_pts
    xs_rot = rot_sphere_pts[0, :].reshape(xs_sphere.shape)
    ys_rot = rot_sphere_pts[1, :].reshape(ys_sphere.shape)
    zs_rot = rot_sphere_pts[2, :].reshape(zs_sphere.shape)
    wireframe = ax.plot_wireframe(xs_rot, ys_rot, zs_rot, color='white', alpha=0.15, linewidth=0.8)
    
    # 6.3 Ενημέρωση Panel
    ax_g = ddq[frame, 0] / 9.81
    ay_g = ddq[frame, 1] / 9.81
    wz = omega_car[frame, 2]
    
    text_info = (
        f"TIME STEP   : {frame:03d}/{num_steps}\n"
        f"FILL RATIO  : {fill_ratio*100:.1f}%\n"
        f"----------------------\n"
        f"IMU (G-Force)\n"
        f"  X Accel   : {ax_g:+.2f} G\n"
        f"  Y Accel   : {ay_g:+.2f} G\n"
        f"  Yaw Vel   : {wz:+.2f} rad/s\n"
        f"----------------------\n"
        f"GIMBAL STATE\n"
        f"  Roll      : {np.degrees(roll_g):+.1f} deg\n"
        f"  Pitch     : {np.degrees(pitch_g):+.1f} deg\n"
        f"----------------------\n"
        f"LIQUID (PENDULUM)\n"
        f"  Theta     : {np.degrees(q[frame, 5]):+.1f} deg\n"
        f"  Phi       : {np.degrees(q[frame, 6]):+.1f} deg"
    )
    info_panel.set_text(text_info)
    
    return sc, info_panel

# 7. Εκτέλεση
ani = animation.FuncAnimation(fig, update, frames=num_steps, interval=50, blit=False)

try:
    ani.save(output_video_path, writer='ffmpeg', fps=20, dpi=200)
    print(f"Επιτυχία: {output_video_path}")
except Exception:
    gif_path = output_video_path.replace('.mp4', '.gif')
    ani.save(gif_path, writer='pillow', fps=20)
    print(f"Αποθηκεύτηκε ως GIF: {gif_path}")

plt.close(fig)