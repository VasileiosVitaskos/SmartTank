import numpy as np 

m_robot = 1 #kg
radius_robot = 0.2 #metrs
Fill_ratio = 0.5 # how much of the robot is filled with gasoline
q_current = np.array([0.0,0.0,0.0,0.1,0.0]) # current position of the robot and starting angles of gasoline in the robot, [x,y,z,gasoline_theta,gasoline_phi]
dq_current = np.array([0.0,0.0,0.0,0.0,0.0]) # current velocity of the robot and the change in angles of gasoline in the robot, [x_dot,y_dot,z_dot,gasoline_theta_dot,gasoline_phi_dot]
F_external = np.array([0.0,0.0,130.0]) # external forces acting on the robot, [F_x,F_y,F_z] forces of a motor or forces of gravity
dt = 0.01 #time step for real time balancing
g = 9.81 #acceleration due to gravity
h = Fill_ratio * (2*radius_robot) # height of the gasoline in the robot
V = np.pi * h**(2) * (radius_robot *3 - h) / 3 # volume of the gasoline in the robot
p = 740.0 # density of gasoline in g/m^3
m_gasoline = V * p # mass of the gasoline in the robot
print(m_gasoline)
z_com = 3 * ((2 * radius_robot - h)**2) / (4 * (3*radius_robot - h) ) 
L = abs(z_com - radius_robot) # distance from the center of mass of the gasoline to the center of the robot
print(L)

#from scipy.special import jvp, jn_zeros
# we use the Bessel function assuming cylindrical coordinates
def calculate_sloshing_masses_bessel(m_gasoline, radius_robot, h, g, z_com):
    r_gasoline_surface = np.sqrt(radius_robot**2 - (radius_robot - h)**2) # radius of the surface of the gasoline in the robot with pethagorean theorem
    xi_1 = 1.84118  # First zero of the derivative of the Bessel function J1
    omega_sq =  (g/r_gasoline_surface) * xi_1 * np.tanh(xi_1 * h / r_gasoline_surface) #natural frequency of the sloshing motion using the Bessel function approach
    m1 = m_gasoline * (2 * r_gasoline_surface/((xi_1 * h) * (xi_1**2 - 1))) * np.tanh(xi_1 * h / r_gasoline_surface) # mass of the sloshing mass that is contributing to the sloshing motion
    m0 = m_gasoline - m1 # mass of the sloshing mass that is not contributing to the sloshing motion
    L_pendulum = g / omega_sq # length of the equivalent pendulum for the sloshing mass
    h1 = radius_robot - L_pendulum # height of the center of mass of the sloshing mass from the bottom of the robot
    h0 = (m_gasoline * (radius_robot- z_com) - (m1 * h1)) / m0 # height of the center of mass of the non-sloshing mass from the bottom of the robot
    damping_ratio = 0.01 # damping ratio for the sloshing motion, this is a small value to account for energy dissipation in the system
    d_slosh = 2 * damping_ratio * m1 * np.sqrt(omega_sq) # damping coefficient for the sloshing motion
    return m0, m1, L_pendulum, h0, h1, d_slosh

m0, m1, L_pendulum, h0, h1, d_slosh = calculate_sloshing_masses_bessel(m_gasoline, radius_robot, h, g, z_com)
print(m0, m1, L_pendulum, h0, h1, d_slosh)


Pm1 = np.array([0.0,0.0,0.0]) # position of the center of mass of the sloshing mass in the robot, [x,y,z]
Pm1_relative = np.array([L_pendulum * np.sin(q_current[3]) * np.cos(q_current[4]), L_pendulum * np.sin(q_current[3]) * np.sin(q_current[4]), - L_pendulum * np.cos(q_current[3])]) # position of the center of mass of the slos
Pm1 = q_current[0:3] + Pm1_relative # position of the center of mass of the sloshing mass in the world frame, [x,y,z]

#jacobian jm1
jm1 = np.zeros((3,5)) # jacobian of the position of the center of mass of the sloshing mass with respect to the generalized coordinates of the system, [x,y,z,gasoline_theta,gasoline_phi]
jm1[0,0] = 1 # partial derivative of Pm1_x with respect to x
jm1[1,1] = 1 # partial derivative of Pm1_y with respect to y
jm1[2,2] = 1 # partial derivative of Pm1_z with respect to z
jm1[0,3] = L_pendulum * np.cos(q_current[3]) * np.cos(q_current[4]) # partial derivative of Pm1_x with respect to gasoline_theta
jm1[1,3] = L_pendulum * np.cos(q_current[3]) * np.sin(q_current[4]) # partial derivative of Pm1_y with respect to gasoline_theta
jm1[2,3] = L_pendulum * np.sin(q_current[3]) # partial derivative of Pm1_z with respect to gasoline_theta
jm1[0,4] = - L_pendulum * np.sin(q_current[3]) * np.sin(q_current[4]) # partial derivative of Pm1_x with respect to gasoline_phi
jm1[1,4] = L_pendulum * np.sin(q_current[3]) * np.cos(q_current[4]) # partial derivative of Pm1_y with respect to gasoline_phi
jm1[2,4] = 0 # partial derivative of Pm1_z with respect to gasoline_phi

M_q = np.zeros((5,5)) # mass matrix of the system in the generalized coordinates, this is the overall mass matrix of the system that includes the contribution of the sloshing mass and the base mass of the robot

M_base = np.diag([m_robot + m0 , m_robot + m0 , m_robot + m0 , 0, 0]) # mass matrix of the base of the robot in the generalized coordinates of the system, this is the contribution of the base mass to the overall mass matrix of the system

M_pendulum = m1 * (jm1.T @ jm1) # mass matrix of the sloshing mass in the generalized coordinates of the system, this is the contribution of the sloshing mass to the overall mass matrix of the system
epsilon = 1e-4
M_q = M_base + M_pendulum
M_q = M_q + np.eye(5) * epsilon # adding a small value to the diagonal of the mass matrix to avoid singularity issues when solving for the accelerations
theta = q_current[3]
phi = q_current[4]
d_theta = dq_current[3] # theta_dot
d_phi = dq_current[4]   # phi_dot

S_th = np.sin(theta)
C_th = np.cos(theta)
S_ph = np.sin(phi)
C_ph = np.cos(phi)

C_matrix = np.zeros((5, 5))

C_matrix[0, 3] = - m1 * L_pendulum * (d_theta * S_th * C_ph + d_phi * C_th * S_ph) 
C_matrix[0, 4] = - m1 * L_pendulum * (d_theta * C_th * S_ph + d_phi * S_th * C_ph) 
C_matrix[1, 3] = - m1 * L_pendulum * (d_theta * S_th * S_ph - d_phi * C_th * C_ph) 
C_matrix[1, 4] = m1 * L_pendulum * (d_theta * C_th * C_ph - d_phi * S_th * S_ph) 
C_matrix[2, 3] = - m1 * L_pendulum * d_theta * C_th
C_matrix[3,4] = - 0.5 * m1 * L_pendulum**2 * d_phi * np.sin(2*theta)
C_matrix[4,3] = 0.5 * m1 * L_pendulum**2 * d_phi * np.sin(2*theta)
C_matrix[4,4] = 0.5 * m1 * L_pendulum**2 * d_theta * np.sin(2*theta)

G_q = np.zeros(5) # gravity vector of the system in the generalized coordinates, this is the contribution of the gravitational forces acting on the system in the generalized coordinates of the system
G_q[2] = (m_gasoline + m_robot) * g # gravitational force acting on the system in the z direction in the generalized coordinates of the system
G_q[3] = m1 * g * L_pendulum * np.sin(theta) # gravitational force acting on the system in the gasoline_theta direction in the generalized coordinates of the system



D_coef_rot = d_slosh * (L_pendulum**2) # Μετατροπή σε στροφική απόσβεση
D_matrix = np.diag([0, 0, 0, D_coef_rot, D_coef_rot])


# Solving
F_generalized = np.array([F_external[0], F_external[1], F_external[2], 0.0, 0.0])
RHS = F_generalized - (C_matrix @ dq_current) - (D_matrix @ dq_current) - G_q

ddq = np.linalg.solve(M_q, RHS)

print("Gravity Vector (G):\n", G_q)
print("\nRight Hand Side (Forces):\n", RHS)
print("\nCALCULATED ACCELERATION (ddq):")
print(f"X_acc: {ddq[0]:.4f}")
print(f"Y_acc: {ddq[1]:.4f}")
print(f"Z_acc: {ddq[2]:.4f} (Αν F_ext=20 και Βάρος~130, πρέπει να πέφτει γρήγορα)")
print(f"Theta_acc: {ddq[3]:.4f} (Πρέπει να είναι αρνητική για να γυρίσει στο 0)")
print(f"Phi_acc:   {ddq[4]:.4f}")


def setup_secenario(Fill_ratio, q_current, dq_current, m_robot, radius_robot, p, g, damping_ratio):
    h = Fill_ratio * (2*radius_robot) # height of the gasoline in the robot
    V = np.pi * h**(2) * (radius_robot *3 - h) / 3 # volume of the gasoline in the robot
    m_gasoline = V * p # mass of the gasoline in the robot
    z_com = 3 * ((2 * radius_robot - h)**2) / (4 * (3*radius_robot - h) )   # height of the center of mass of the gasoline in the robot from the bottom of the robot
    m0, m1, L_pendulum, h0, h1, d_slosh = calculate_sloshing_masses_bessel(m_gasoline, radius_robot, h, g, z_com)

    return m0, m1, L_pendulum, d_slosh, q_current, dq_current, m_robot, m_gasoline

def step_simulation(m0, m1, L_pendulum, d_slosh, q_current, dq_current, m_robot, m_gasoline, F_external, g, dt):
    Pm1 = np.array([0.0,0.0,0.0]) # position of the center of mass of the sloshing mass in the robot, [x,y,z]
    Pm1_relative = np.array([L_pendulum * np.sin(q_current[3]) * np.cos(q_current[4]), L_pendulum * np.sin(q_current[3]) * np.sin(q_current[4]), - L_pendulum * np.cos(q_current[3])]) # position of the center of mass of the sloshing mass in the robot with respect to the center of the robot
    Pm1 = q_current[0:3] + Pm1_relative # position of the center of mass of the sloshing mass in the world frame, [x,y,z]   
    #jacobian jm1
    jm1 = np.zeros((3,5)) # jacobian of the position of the center of mass of the sloshing mass with respect to the generalized coordinates of the system, [x,y,z,gasoline_theta,gasoline_phi]
    jm1[0,0] = 1 # partial derivative of Pm1_x with respect to x
    jm1[1,1] = 1 # partial derivative of Pm1_y with respect to y
    jm1[2,2] = 1 # partial derivative of Pm1_z with respect to z
    jm1[0,3] = L_pendulum * np.cos(q_current[3]) * np.cos(q_current[4]) # partial derivative of Pm1_x with respect to gasoline_theta
    jm1[1,3] = L_pendulum * np.cos(q_current[3]) * np.sin(q_current[4]) # partial derivative of Pm1_y with respect to gasoline_theta
    jm1[2,3] = L_pendulum * np.sin(q_current[3]) # partial derivative of Pm1_z with respect to gasoline_theta
    jm1[0,4] = - L_pendulum * np.sin(q_current[3]) * np.sin(q_current[4]) # partial derivative of Pm1_x with respect to gasoline_phi
    jm1[1,4] = L_pendulum * np.sin(q_current[3]) * np.cos(q_current[4]) # partial derivative of Pm1_y with respect to gasoline_phi
    jm1[2,4] = 0 # partial derivative of Pm1_z with respect to gasoline_phi

    M_q = np.zeros((5,5)) # mass matrix of the system in the generalized coordinates, this is the overall mass matrix of the system that includes the contribution of the sloshing mass and the base mass of the robot

    M_base = np.diag([m_robot + m0 , m_robot + m0 , m_robot + m0 , 0, 0]) # mass matrix of the base of the robot in the generalized coordinates of the system, this is the contribution of the base mass to the overall mass matrix of the system

    M_pendulum = m1 * (jm1.T @ jm1) # mass matrix of the sloshing mass in the generalized coordinates of the system, this is the contribution of the sloshing mass to the overall mass matrix of the system
    epsilon = 1e-4
    M_q = M_base + M_pendulum
    M_q = M_q + np.eye(5) * epsilon # adding a small value to the diagonal of the mass matrix to avoid singularity issues when solving for the accelerations
    theta = q_current[3]
    phi = q_current[4]
    d_theta = dq_current[3] # theta_dot
    d_phi = dq_current[4]   # phi_dot

    S_th = np.sin(theta)
    C_th = np.cos(theta)
    S_ph = np.sin(phi)
    C_ph = np.cos(phi)

    C_matrix = np.zeros((5, 5))

    C_matrix[0, 3] = - m1 * L_pendulum * (d_theta * S_th * C_ph + d_phi * C_th * S_ph) 
    C_matrix[0, 4] = - m1 * L_pendulum * (d_theta * C_th * S_ph + d_phi * S_th * C_ph) 
    C_matrix[1, 3] = - m1 * L_pendulum * (d_theta * S_th * S_ph - d_phi * C_th * C_ph) 
    C_matrix[1, 4] = m1 * L_pendulum * (d_theta * C_th * C_ph - d_phi * S_th * S_ph) 
    C_matrix[2, 3] = - m1 * L_pendulum * d_theta * C_th
    C_matrix[3,4] = - 0.5 * m1 * L_pendulum**2 * d_phi * np.sin(2*theta)
    C_matrix[4,3] = 0.5 * m1 * L_pendulum**2 * d_phi * np.sin(2*theta)
    C_matrix[4,4] = 0.5 * m1 * L_pendulum**2 * d_theta * np.sin(2*theta)

    G_q = np.zeros(5) # gravity vector of the system in the generalized coordinates, this is the contribution of the gravitational forces acting on the system in the generalized coordinates of the system
    G_q[2] = (m_gasoline + m_robot) * g # gravitational force acting on the system in the z direction in the generalized coordinates of the system
    G_q[3] = m1 * g * L_pendulum * np.sin(theta) # gravitational force acting on the system in the gasoline_theta direction in the generalized coordinates of the system



    D_coef_rot = d_slosh * (L_pendulum**2) # Μετατροπή σε στροφική απόσβεση
    D_matrix = np.diag([0, 0, 0, D_coef_rot, D_coef_rot])


    # Solving
    F_generalized = np.array([F_external[0], F_external[1], F_external[2], 0.0, 0.0])
    RHS = F_generalized - (C_matrix @ dq_current) - (D_matrix @ dq_current) - G_q

    ddq = np.linalg.solve(M_q, RHS)

    # Update the state of the system using Euler integration
    q_next = q_current + dq_current * dt
    dq_next = dq_current + ddq * dt
    return q_next, dq_next, ddq

def generate_3d_grid(theta, phi, radius_robot, h, grid_size=32):
    # Δημιουργία τοπικών αξόνων
    x = np.linspace(-radius_robot, radius_robot, grid_size)
    y = np.linspace(-radius_robot, radius_robot, grid_size)
    z = np.linspace(-radius_robot, radius_robot, grid_size)

    # Υπολογίζουμε το ύψος ενός μοναδικού voxel (dz)
    dz = z[1] - z[0] 

    # 3D Πλέγμα
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

    # Εξίσωση επιφάνειας υγρού
    Z_surface = (X * np.cos(phi) + Y * np.sin(phi)) * np.tan(theta) + (-radius_robot + h)
   
    # Βρίσκουμε το κλάσμα γεμίσματος για κάθε voxel. 
    # Το +0.5 εξασφαλίζει ότι αν το Z_surface περνάει ακριβώς από το κέντρο του voxel, το voxel είναι 50% γεμάτο (0.5).
    fluid_fraction = np.clip((Z_surface - Z) / dz + 0.5, 0.0, 1.0)
    
    # Δημιουργούμε τη μάσκα της σφαίρας (1 αν είναι μέσα, 0 αν είναι έξω)
    sphere_mask = (X**2 + Y**2 + Z**2 <= radius_robot**2).astype(np.float32)
    
    # Το τελικό grid είναι το γέμισμα πολλαπλασιασμένο με τη μάσκα της σφαίρας
    # Έτσι, ό,τι είναι εκτός σφαίρας μηδενίζεται ακαριαία
    voxel_grid = fluid_fraction * sphere_mask
    
    return voxel_grid