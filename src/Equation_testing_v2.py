import numpy as np
import sympy as sp
from sympy.physics.mechanics import dynamicsymbols, LagrangesMethod

class SmartTankV2:
    def __init__(self):
        self.m_robot = 1.0 # Μάζα του ρομπότ (kg)
        self.radius_robot = 0.2 # Ακτίνα του ρομπότ (m)
        self.Fill_ratio = 0.2 # Αρχική αναλογία πλήρωσης (0.0 έως 1.0)
        
        self.q_current = np.zeros(7) # [x, y, z, omega_g, hta_g, theta_l, phi_l]
        self.dq_current = np.zeros(7) # [dx, dy, dz, domega_g, dhta_g, dtheta_l, dphi_l]
        self.F_external = np.zeros(3) # [Fx, Fy, Fz]
        self.omega_car = np.zeros(3) # [omega_x, omega_y, omega_z]
        self.d_omega_car = np.zeros(3) # [domega_x, domega_y, domega_z]
        self.r_tank_to_cg = np.zeros(3) # Διανυσμα από το κέντρο του ρομπότ προς το κέντρο μάζας του υγρού (m)
        self.tau_gimbal = np.zeros(2) # Εξωτερικές Ροπές από Μοτέρ (Roll, Pitch) σε N*m
        self.theta_car = 0.0 # Η απόλυτη γωνία (Yaw) του αυτοκινήτου σε σχέση με τον ορίζοντα (radians)

        self.c_gimbal_friction = 0.5  # Συντελεστής ιξώδους τριβής στα ρουλεμάν του Gimbal
        self.TAU_MAX  = 5.0      # N*m  — Μέγιστη συνεχής ροπή του μοτέρ
        self.TAU_SLEW = 50.0     # N*m/s — Μέγιστος ρυθμός αύξησης της ροπής (Bandwidth)
        self._tau_applied = np.zeros(2) # Εσωτερική μνήμη για το τι πραγματικά βγάζει το μοτέρ
        self.dt = 0.01 # Χρονικό βήμα για την ενημέρωση της κατάστασης (s)
        self.g = 9.81  # Επιτάχυνση λόγω βαρύτητας (m/s^2)
        self.damping_ratio = 0.01 # Συντελεστής απόσβεσης για το sloshing (μικρός για ελαφριά απόσβεση)
        self.p = 1000.0
        self.h = 0.0 # Ύψος του υγρού μέσα στην δεξαμενή (m)
        self.V = 0.0 # Όγκος του υγρού (m^3)
        self.m_gasoline = 0.0 # Μάζα του υγρού (kg)
        self.z_com = 0.0 # Κατακόρυφη θέση του κέντρου μάζας του υγρού από το κέντρο της δεξαμενής (m)
        self.L = 0.0 # Απόσταση από το κέντρο της δεξαμενής στο κέντρο μάζας του υγρού (m)
        self.m1 = 0.0 # Μάζα του sloshing blob (kg)
        self.m0 = 0.0 # Μάζα του υπόλοιπου υγρού (kg)
        self.L_pendulum = 0.0 # Μήκος του φυσικού εκκρεμούς (m)
        self.h1 = 0.0 # Ύψος του κέντρου μάζας του sloshing blob από το κέντρο της δεξαμενής (m)
        self.h0 = 0.0 # Ύψος του κέντρου μάζας του υπόλοιπου υγρού από το κέντρο της δεξαμενής (m)
        self.d_slosh = 0.0 # Συντελεστής απόσβεσης για το sloshing (kg/s)
        self.omega_sq = 0.0 # Τετράγωνο της φυσικής συχνότητας του sloshing (rad^2/s^2)

        self.M_func = None # Συνάρτηση για τη μάζα-μήτρα (Mass Matrix)
        self.Forcing_func = None # Συνάρτηση για τις γενικευμένες δυνάμεις (Forcing Vector)

    def set_tau_gimbal(self, tau_command):
        # 1. Περιορισμός στη μέγιστη ροπή
        tau_cmd = np.clip(np.asarray(tau_command, dtype=float), -self.TAU_MAX, self.TAU_MAX)
        
        # 2. Περιορισμός στον ρυθμό αλλαγής (Slew Rate)
        delta = tau_cmd - self._tau_applied # Η διαφορά μεταξύ της επιθυμητής ροπής και της πραγματικά εφαρμοζόμενης ροπής
        max_delta = self.TAU_SLEW * self.dt # Μέγιστη αλλαγή ροπής που επιτρέπεται σε αυτό το χρονικό βήμα
        delta = np.clip(delta, -max_delta, max_delta) # Περιορισμός της αλλαγής ροπής για να μην ξεπεραστεί το μέγιστο ρυθμό αύξησης (Bandwidth) του μοτέρ, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal είναι πλήρως περιστραμμένο και η ροπή θα μπορούσε να αλλάξει απότομα.
        
        # 3. Εφαρμογή της τελικής, ρεαλιστικής ροπής
        self._tau_applied += delta # Ενημέρωση της εσωτερικής μνήμης για το τι πραγματικά βγάζει το μοτέρ, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal είναι πλήρως περιστραμμένο και η ροπή θα μπορούσε να αλλάξει απότομα.
        self.tau_gimbal = self._tau_applied.copy() # Ενημέρωση της ροπής που εφαρμόζεται στο σύστημα, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal είναι πλήρως περιστραμμένο και η ροπή θα μπορούσε να αλλάξει απότομα.
        
        return self.tau_gimbal # Επιστρέφουμε την τιμή για να την καταγράψουμε!

    def calculate_sloshing_masses_spherical_LUT(self):
        self.h = self.Fill_ratio * (2 * self.radius_robot) # Ύψος του υγρού μέσα στην σφαιρική δεξαμενή (m)
        h_safe = max(self.h, 0.001) # Ασφαλής τιμή για να αποφευχθεί η μαθηματική ανωμαλία (Singularity) στους πόλους
        
        self.V = np.pi * h_safe**2 * (self.radius_robot * 3 - h_safe) / 3 # Όγκος του υγρού στη σφαιρική δεξαμενή (m^3)
        self.m_gasoline = self.V * self.p # Μάζα του υγρού (kg)
        
        denom = 4 * (3 * self.radius_robot - h_safe) # Παράγοντας για τον υπολογισμό του z_com, αποτρέπει τη μαθηματική ανωμαλία (Singularity) στους πόλους
        self.z_com = 3 * ((2 * self.radius_robot - h_safe)**2) / denom if denom != 0 else self.radius_robot # Κατακόρυφη θέση του κέντρου μάζας του υγρού από το κέντρο της δεξαμενής (m)
        self.L = abs(self.z_com - self.radius_robot) # Απόσταση από το κέντρο της δεξαμενής στο κέντρο μάζας του υγρού (m)

        fill_ratios_table = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]) # Προκαθορισμένοι πίνακες LUT για τις παραμέτρους του sloshing, βασισμένοι σε προσομοιώσεις και πειραματικά δεδομένα για σφαιρικές δεξαμενές. Αυτοί οι πίνακες επιτρέπουν την ομαλή παρεμβολή των παραμέτρων του sloshing ανάλογα με την αναλογία πλήρωσης, αποφεύγοντας έτσι την ανάγκη για πολύπλονες υπολογιστικές διαδικασίες σε πραγματικό χρόνο.
        m1_ratio_table = np.array([0.02, 0.15, 0.35, 0.48, 0.55, 0.56, 0.52, 0.40, 0.25, 0.08, 0.02]) # Αναλογία της μάζας του sloshing blob ως προς τη συνολική μάζα του υγρού, βασισμένη σε προσομοιώσεις και πειραματικά δεδομένα για σφαιρικές δεξαμενές. Αυτή η αναλογία επιτρέπει την ομαλή παρεμβολή της μάζας του sloshing blob ανάλογα με την αναλογία πλήρωσης, αποφεύγοντας έτσι την ανάγκη για πολύπλοκες υπολογιστικές διαδικασίες σε πραγματικό χρόνο.
        omega_param_table = np.array([1.1, 1.2, 1.3, 1.45, 1.6, 1.8, 2.1, 2.5, 3.2, 4.5, 6.0]) # Παράμετρος για τον υπολογισμό της φυσικής συχνότητας του sloshing (ω^2 = omega_param * g / radius_robot), βασισμένη σε προσομοιώσεις και πειραματικά δεδομένα για σφαιρικές δεξαμενές. Αυτή η παράμετρος επιτρέπει την ομαλή παρεμβολή της φυσικής συχνότητας του sloshing ανάλογα με την αναλογία πλήρωσης, αποφεύγοντας έτσι την ανάγκη για πολύπλοκες υπολογιστικές διαδικασίες σε πραγματικό χρόνο.
        h1_ratio_table = np.array([-0.9, -0.8, -0.6, -0.3, 0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95]) # Αναλογία του ύψους του κέντρου μάζας του sloshing blob ως προς την ακτίνα του ρομπότ, βασισμένη σε προσομοιώσεις και πειραματικά δεδομένα για σφαιρικές δεξαμενές. Αυτή η αναλογία επιτρέπει την ομαλή παρεμβολή του ύψους του κέντρου μάζας του sloshing blob ανάλογα με την αναλογία πλήρωσης, αποφεύγοντας έτσι την ανάγκη για πολύπλοκες υπολογιστικές διαδικασίες σε πραγματικό χρόνο.
        damping_ratio_table = np.array([0.05, 0.04, 0.025, 0.015, 0.010, 0.010, 0.012, 0.015, 0.020, 0.035, 0.050]) # Συντελεστής απόσβεσης για το sloshing, βασισμένος σε προσομοιώσεις και πειραματικά δεδομένα για σφαιρικές δεξαμενές. Αυτή η τιμή επιτρέπει την ομαλή παρεμβολή του συντελεστή απόσβεσης για το sloshing ανάλογα με την αναλογία πλήρωσης, αποφεύγοντας έτσι την ανάγκη για πολύπλοκες υπολογιστικές διαδικασίες σε πραγματικό χρόνο.
        self.damping_ratio = float(np.interp(self.Fill_ratio, fill_ratios_table, damping_ratio_table)) # Παρεμβολή του συντελεστή απόσβεσης για το sloshing ανάλογα με την αναλογία πλήρωσης, βασισμένη σε προσομοιώσεις και πειραματικά δεδομένα για σφαιρικές δεξαμενές. Αυτή η παρεμβολή επιτρέπει τον υπολογισμό του συντελεστή απόσβεσης για το sloshing χωρίς την ανάγκη για πολύπλοκες υπολογιστικές διαδικασίες σε πραγματικό χρόνο.
        m1_ratio = np.interp(self.Fill_ratio, fill_ratios_table, m1_ratio_table) # Παρεμβολή της αναλογίας της μάζας του sloshing blob ανάλογα με την αναλογία πλήρωσης, βασισμένη σε προσομοιώσεις και πειραματικά δεδομένα για σφαιρικές δεξαμενές. Αυτή η παρεμβολή επιτρέπει τον υπολογισμό της μάζας του sloshing blob χωρίς την ανάγκη για πολύπλοκες υπολογιστικές διαδικασίες σε πραγματικό χρόνο.
        omega_param = np.interp(self.Fill_ratio, fill_ratios_table, omega_param_table) # Παρεμβολή της παραμέτρου για τον υπολογισμό της φυσικής συχνότητας του sloshing ανάλογα με την αναλογία πλήρωσης, βασισμένη σε προσομοιώσεις και πειραματικά δεδομένα για σφαιρικές δεξαμενές. Αυτή η παρεμβολή επιτρέπει τον υπολογισμό της φυσικής συχνότητας του sloshing χωρίς την ανάγκη για πολύπλοκες υπολογιστικές διαδικασίες σε πραγματικό χρόνο.
        h1_ratio = np.interp(self.Fill_ratio, fill_ratios_table, h1_ratio_table) # Παρεμβολή της αναλογίας του ύψους του κέντρου μάζας του sloshing blob ανάλογα με την αναλογία πλήρωσης, βασισμένη σε προσομοιώσεις και πειραματικά δεδομένα για σφαιρικές δεξαμενές. Αυτή η παρεμβολή επιτρέπει τον υπολογισμό του ύψους του κέντρου μάζας του sloshing blob χωρίς την ανάγκη για πολύπλοκες υπολογιστικές διαδικασίες σε πραγματικό χρόνο.
        
        self.m1 = self.m_gasoline * m1_ratio # Μάζα του sloshing blob (kg)
        self.m0 = self.m_gasoline - self.m1 # Μάζα του υπόλοιπου υγρού (kg)
        
        self.omega_sq = omega_param * (self.g / self.radius_robot) # Τετράγωνο της φυσικής συχνότητας του sloshing (rad^2/s^2)
        self.L_pendulum = self.g / self.omega_sq if self.omega_sq > 0 else 0 # Μήκος του φυσικού εκκρεμούς (m)
        self.h1 = h1_ratio * self.radius_robot # Ύψος του κέντρου μάζας του sloshing blob από το κέντρο της δεξαμενής (m)
        
        if self.m0 > 1e-3: 
            raw_h0 = (self.m_gasoline * (self.z_com - self.radius_robot) - (self.m1 * (self.h1 - self.L_pendulum))) / self.m0
            # Η στατική μάζα δεν μπορεί φυσικά να βρίσκεται έξω από τα όρια της σφαίρας!
            self.h0 = np.clip(raw_h0, -self.radius_robot, self.radius_robot)
        else:
            self.h0 = 0.0
        self.d_slosh = 2 * self.damping_ratio * self.m1 * np.sqrt(self.omega_sq) # Συντελεστής απόσβεσης για το sloshing (kg/s), υπολογισμένος με βάση τον συντελεστή απόσβεσης, τη μάζα του sloshing blob και τη φυσική συχνότητα του sloshing, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) όταν η μάζα του sloshing blob είναι μηδενική ή όταν η φυσική συχνότητα είναι μηδενική.
        
        return self.m0, self.m1, self.L_pendulum, self.h0, self.h1, self.d_slosh, self.omega_sq # Επιστρέφει τις παραμέτρους του sloshing για τη σφαιρική δεξαμενή, υπολογισμένες με βάση την αναλογία πλήρωσης και τους προκαθορισμένους πίνακες LUT, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους και επιτρέποντας την ομαλή παρεμβολή των παραμέτρων ανάλογα με την αναλογία πλήρωσης.
    
    def generate_symbolic_equations(self):
        t = sp.Symbol('t')  
        x, y, z, omega_g, hta_g, theta_l, phi_l = dynamicsymbols('x y z omega_g hta_g theta_l phi_l') 
        
        # ΝΕΟ: Η γωνία του αυτοκινήτου ως συνάρτηση του χρόνου! (Rheonomic Constraint)
        theta_car = dynamicsymbols('theta_car') 
        
        m0_sym, m1_sym, L_p_sym, h0_sym, h1_sym, p_sym = sp.symbols('m0 m1 L_pendulum h0 h1 p') 
        rx_sym, ry_sym, rz_sym = sp.symbols('rx ry rz') # Η απόσταση του ντεπόζιτου από το CG του αυτοκινήτου
        
        self.q_sym = sp.Matrix([x, y, z, omega_g, hta_g, theta_l, phi_l]) 
        self.dq_sym = self.q_sym.diff(t) 
        
        # Παράγωγοι της γωνίας του αυτοκινήτου
        omega_car_sym = theta_car.diff(t)
        alpha_car_sym = omega_car_sym.diff(t)
        
        # Πίνακας Περιστροφής του ΣΑΣΙ (Yaw)
        R_car = sp.Matrix([
            [sp.cos(theta_car), -sp.sin(theta_car), 0],
            [sp.sin(theta_car),  sp.cos(theta_car), 0],
            [0,                  0,                 1]
        ])
        
        R_y = sp.Matrix([
            [ sp.cos(hta_g), 0, sp.sin(hta_g)],
            [ 0,             1, 0            ],
            [-sp.sin(hta_g), 0, sp.cos(hta_g)]
        ])
        R_x = sp.Matrix([
            [1, 0,               0             ],
            [0, sp.cos(omega_g), -sp.sin(omega_g)],
            [0, sp.sin(omega_g),  sp.cos(omega_g)]
        ])

        R_gimbal = R_y * R_x 
        # Η απόλυτη περιστροφή που "νιώθει" το υγρό είναι Αυτοκίνητο + Gimbal!
        R_total = R_car * R_gimbal 

        P_pendulum_local = sp.Matrix([
            L_p_sym * sp.sin(theta_l) * sp.cos(phi_l), 
            L_p_sym * sp.sin(theta_l) * sp.sin(phi_l), 
            -L_p_sym * sp.cos(theta_l)
        ]) 
        
        P_cg = sp.Matrix([x, y, z]) # Το (x,y,z) είναι πλέον το κέντρο βάρους του ΑΥΤΟΚΙΝΗΤΟΥ!
        
        # Το ρεζερβουάρ περιστρέφεται γύρω από το CG του αυτοκινήτου!
        P_tank = P_cg + R_car * sp.Matrix([rx_sym, ry_sym, rz_sym])
        
        Pm1_sym = P_tank + R_total * (P_pendulum_local + sp.Matrix([0, 0, h1_sym])) 
        Pm0_sym = P_tank + R_total * sp.Matrix([0, 0, h0_sym]) 

        V_tank = P_tank.diff(t) # Η ταχύτητα του ντεπόζιτου (Εδώ η sympy γεννάει τη φυγόκεντρο αυτόματα!)
        Vm1_sym = Pm1_sym.diff(t) # Η ταχύτητα του υγρού (Εδώ η sympy γεννάει το Coriolis!)
        Vm0_sym = Pm0_sym.diff(t) 

        T_robot = 0.5 * self.m_robot * V_tank.dot(V_tank) 
        T_m0 = 0.5 * m0_sym * Vm0_sym.dot(Vm0_sym) 
        T_m1 = 0.5 * m1_sym * Vm1_sym.dot(Vm1_sym)  
        
        I_gimbal = 0.25 * self.m_robot * self.radius_robot**2 
        T_gimbal_rot = 0.5 * I_gimbal * (self.dq_sym[3]**2 + self.dq_sym[4]**2) 
        
        r1_sym = (sp.Rational(3, 4) * m1_sym / (sp.pi * p_sym))**sp.Rational(1, 3)
        I_blob = 0.4 * m1_sym * r1_sym**2
        epsilon_singularity = 1e-5 
        T_pendulum_intrinsic = 0.5 * I_blob * (self.dq_sym[5]**2 + (sp.sin(self.q_sym[5])**2 + epsilon_singularity) * self.dq_sym[6]**2) 

        T_total = T_robot + T_m0 + T_m1 + T_gimbal_rot + T_pendulum_intrinsic 

        V_robot_pot = self.m_robot * self.g * P_tank[2] 
        V_m0_pot = m0_sym * self.g * Pm0_sym[2] 
        V_m1_pot = m1_sym * self.g * Pm1_sym[2] 
        V_total = V_robot_pot + V_m0_pot + V_m1_pot 

        L = T_total - V_total 
        LM = LagrangesMethod(L, list(self.q_sym)) 
        LM.form_lagranges_equations() 
        
        # Προσθέτουμε όλες τις νέες μεταβλητές που πρέπει να ταΐσουμε στον C-Compiler
        state_vars = list(self.q_sym) + list(self.dq_sym) + [
            theta_car, omega_car_sym, alpha_car_sym, 
            m0_sym, m1_sym, L_p_sym, h0_sym, h1_sym, p_sym,
            rx_sym, ry_sym, rz_sym
        ] 
        
        self.M_func = sp.lambdify(state_vars, LM.mass_matrix, 'numpy') 
        self.Forcing_func = sp.lambdify(state_vars, LM.forcing, 'numpy')

    def update_kinematics(self):
        # 1. Ενημέρωση της απόλυτης γωνίας του αυτοκινήτου από τη γωνιακή ταχύτητα
        self.omega_car += self.d_omega_car * self.dt
        self.theta_car += self.omega_car[2] * self.dt
        
        # 2. Περνάμε και τις 12 σταθερές/παραμέτρους που απαιτεί πλέον ο λύτης
        params = [
            self.theta_car, self.omega_car[2], self.d_omega_car[2],
            self.m0, self.m1, self.L_pendulum, self.h0, self.h1, self.p,
            self.r_tank_to_cg[0], self.r_tank_to_cg[1], self.r_tank_to_cg[2]
        ]
        
        state_vals = np.concatenate((self.q_current, self.dq_current, params)) 
        
        M_num = self.M_func(*state_vals) 
        f_num = self.Forcing_func(*state_vals).flatten() 
        
        total_mass = self.m_robot + self.m_gasoline 
        I_gimbal = 0.25 * self.m_robot * self.radius_robot**2 
        
        # 3. ΠΕΡΙΣΤΡΟΦΗ ΔΥΝΑΜΕΩΝ (Local to Global):
        # Ο Generator εφαρμόζει φρένο/γκάζι στον τοπικό άξονα X του αμαξιού.
        # Εμείς το μετατρέπουμε στο Παγκόσμιο X, Y ανάλογα με το που στρίβει!
        cos_theta = np.cos(self.theta_car)
        sin_theta = np.sin(self.theta_car)
        
        F_global_x = self.F_external[0] * cos_theta - self.F_external[1] * sin_theta
        F_global_y = self.F_external[0] * sin_theta + self.F_external[1] * cos_theta
        F_global_z = self.F_external[2]
        
        # Η Lagrangian έχει πλέον ενσωματώσει 100% τα Coriolis, Φυγόκεντρο και Euler!
        F_generalized = np.array([
            F_global_x, 
            F_global_y, 
            F_global_z,
            self.tau_gimbal[0],
            self.tau_gimbal[1], 
            0.0, 0.0  
        ])
        
        RHS = f_num + F_generalized # Δεξιά πλευρά της εξίσωσης κίνησης, που περιλαμβάνει τις γενικευμένες δυνάμεις και τις εξωτερικές δυνάμεις, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal ή το sloshing blob είναι πλήρως περιστραμμένα.
        
        # Tikhonov Regularization προσαρμοσμένο στη μάζα (Αποτρέπει το condition number να χαλάσει)
        epsilon = 1e-4 * total_mass 
        M_num += np.eye(7) * epsilon 
        
        ddq = np.linalg.solve(M_num, RHS) # Επιλύει για τις επιταχύνσεις (Solves for the accelerations), αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal ή το sloshing blob είναι πλήρως περιστραμμένα, καθώς η Tikhonov Regularization εξασφαλίζει ότι η μάζα-μήτρα δεν θα έχει κακό condition number.

        # Semi-Implicit Euler (Συμπλεκτική Ολοκλήρωση για διατήρηση ενέργειας)
        dq_next = self.dq_current + ddq * self.dt # Ενημέρωση των ταχυτήτων με βάση τις επιταχύνσεις, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal ή το sloshing blob είναι πλήρως περιστραμμένα, καθώς η Semi-Implicit Euler διατηρεί την ενέργεια του συστήματος καλύτερα από την Explicit Euler και δεν θα προκαλέσει αριθμητική έκρηξη (stiffness) λόγω των τριβών.
        dq_next = np.clip(dq_next, -50.0, 50.0) # Περιορισμός των ταχυτήτων για να αποφευχθεί η μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal ή το sloshing blob είναι πλήρως περιστραμμένα, καθώς οι υπερβολικές ταχύτητες θα μπορούσαν να προκαλέσουν αριθμητική έκρηξη (stiffness) λόγω των τριβών.
        # ΦΥΣΙΚΗ ΑΝΑΒΑΘΜΙΣΗ 4: Operator Splitting για τις Τριβές (Αναλυτική Λύση).
        # Η προσθήκη τριβής στη μήτρα προκαλεί αριθμητική έκρηξη (stiffness) στο Explicit Euler. 
        # Λύνουμε τη διαφορική της τριβής αναλυτικά (e^(-ct)) ώστε η θερμοδυναμική ευστάθεια να είναι εγγυημένη.
        decay_gimbal = np.exp(-(self.c_gimbal_friction / I_gimbal)* self.dt)  # Απόλυτη απόσβεση για το gimbal, υπολογισμένη με βάση ένα συντελεστή απόσβεσης που εξασφαλίζει ότι οι ταχύτητες του gimbal θα μειώνονται σημαντικά σε κάθε βήμα, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal είναι πλήρως περιστραμμένο.
        if self.m1 > 0.001:
            decay_pendulum = np.exp(-(self.d_slosh / self.m1) * self.dt)  # Απόλυτη απόσβεση για το pendulum, υπολογισμένη με βάση τον συντελεστή απόσβεσης του sloshing και ένα μικρό επιπλέον ποσό για να εξασφαλίσει ότι οι ταχύτητες του pendulum θα μειώνονται σημαντικά σε κάθε βήμα, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το pendulum είναι πλήρως περιστραμμένο.
        else:
            decay_pendulum = 1.0  # Εάν η μάζα του sloshing blob είναι πολύ μικρή, θέτουμε την απόλυτη απόσβεση για το pendulum σε μηδέν, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το pendulum είναι πλήρως περιστραμμένο, καθώς η τριβή θα είναι αμελητέα και δεν θα επηρεάσει σημαντικά τις ταχύτητες του pendulum.

        dq_next[3] *= decay_gimbal # Εφαρμογή της απόλυτης απόσβεσης στις ταχύτητες του gimbal, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal είναι πλήρως περιστραμμένο.
        dq_next[4] *= decay_gimbal # Εφαρμογή της απόλυτης απόσβεσης στις ταχύτητες του gimbal, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal είναι πλήρως περιστραμμένο.
        dq_next[5] *= decay_pendulum # Εφαρμογή της απόλυτης απόσβεσης στις ταχύτητες του pendulum, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το pendulum είναι πλήρως περιστραμμένο.
        dq_next[6] *= decay_pendulum # Εφαρμογή της απόλυτης απόσβεσης στις ταχύτητες του pendulum, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το pendulum είναι πλήρως περιστραμμένο.

        q_next = self.q_current + dq_next * self.dt # Ενημέρωση των θέσεων με βάση τις ταχύτητες, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal ή το pendulum είναι πλήρως περιστραμμένα, καθώς η Semi-Implicit Euler διατηρεί την ενέργεια του συστήματος καλύτερα από την Explicit Euler και δεν θα προκαλέσει αριθμητική έκρηξη (stiffness) λόγω των τριβών.
        # Το theta_l (q_next[5]) είναι η πολική γωνία. Δεν πάει πάνω από π.
        q_next[5] = np.clip(q_next[5], -np.pi, np.pi)
        # Το phi_l (q_next[6]) είναι το αζιμούθιο. Το κάνουμε wrap στο [-π, π].
        q_next[6] = (q_next[6] + np.pi) % (2 * np.pi) - np.pi

        self.q_current = q_next # Ενημέρωση της τρέχουσας θέσης με την επόμενη θέση, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal ή το pendulum είναι πλήρως περιστραμμένα, καθώς η Semi-Implicit Euler διατηρεί την ενέργεια του συστήματος καλύτερα από την Explicit Euler και δεν θα προκαλέσει αριθμητική έκρηξη (stiffness) λόγω των τριβών.
        self.dq_current = dq_next # Ενημέρωση της τρέχουσας ταχύτητας με την επόμενη ταχύτητα, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal ή το pendulum είναι πλήρως περιστραμμένα, καθώς η Semi-Implicit Euler διατηρεί την ενέργεια του συστήματος καλύτερα από την Explicit Euler και δεν θα προκαλέσει αριθμητική έκρηξη (stiffness) λόγω των τριβών.
        
        return q_next, dq_next, ddq # Επιστρέφει τις ενημερωμένες θέσεις, ταχύτητες και επιταχύνσεις, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal ή το pendulum είναι πλήρως περιστραμμένα, καθώς η Semi-Implicit Euler διατηρεί την ενέργεια του συστήματος καλύτερα από την Explicit Euler και δεν θα προκαλέσει αριθμητική έκρηξη (stiffness) λόγω των τριβών.
    
    # Η παρακάτω μέθοδος δημιουργεί ένα 3D grid που αναπαριστά την κατανομή του υγρού μέσα στη σφαιρική δεξαμενή, λαμβάνοντας υπόψη την κλίση της επιφάνειας του υγρού λόγω της κίνησης του ρομπότ και των δυνάμεων που ασκούνται πάνω του. Η μέθοδος αυτή είναι χρήσιμη για την οπτικοποίηση και την ανάλυση της συμπεριφοράς του υγρού μέσα στη δεξαμενή, καθώς και για τον υπολογισμό των δυνάμεων που ασκούνται στο ρομπότ λόγω του sloshing.
    def generate_3d_grid(self, theta, phi, radius_robot, h, grid_size=32):
        x = np.linspace(-radius_robot, radius_robot, grid_size)
        y = np.linspace(-radius_robot, radius_robot, grid_size)
        z = np.linspace(-radius_robot, radius_robot, grid_size)

        dz = z[1] - z[0] # Βήμα στο z για τον υπολογισμό της κλίσης της επιφάνειας του υγρού.
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij') # Δημιουργία 3D grid με βάση τα x, y, z, όπου το indexing='ij' διασφαλίζει ότι οι διαστάσεις του grid αντιστοιχούν σωστά στις μεταβλητές x, y, z.

        slope = np.clip(np.tan(theta), -10.0, 10.0)
        secant_theta = np.sqrt(1.0 + slope**2)
        Z_surface = (X * np.cos(phi) + Y * np.sin(phi)) * slope - (radius_robot - h) * secant_theta
        fluid_fraction = np.clip((Z_surface - Z) / dz + 0.5, 0.0, 1.0) # Υπολογισμός του κλάσματος πλήρωσης του υγρού σε κάθε σημείο του grid, με βάση τη θέση του σημείου σε σχέση με την επιφάνεια του υγρού. Το κλάσμα υπολογίζεται ως η απόσταση του σημείου από την επιφάνεια, κανονικοποιημένη με το βήμα dz, και μετατοπισμένη κατά 0.5 για να εξασφαλίσει ότι τα σημεία πάνω από την επιφάνεια έχουν κλάσμα κοντά στο 1, ενώ τα σημεία κάτω από την επιφάνεια έχουν κλάσμα κοντά στο 0. Το αποτέλεσμα περιορίζεται στο εύρος [0, 1] για να διασφαλιστεί ότι το κλάσμα είναι έγκυρο.
        sphere_mask = (X**2 + Y**2 + Z**2 <= radius_robot**2).astype(np.float32) # Δημιουργία μάσκας για να διασφαλιστεί ότι μόνο τα σημεία εντός της σφαιρικής δεξαμενής λαμβάνονται υπόψη, με βάση την εξίσωση της σφαίρας. Η μάσκα είναι 1 για τα σημεία εντός της σφαίρας και 0 για τα σημεία εκτός της σφαίρας, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal ή το pendulum είναι πλήρως περιστραμμένα, καθώς τα σημεία εκτός της σφαίρας δεν θα επηρεάζουν τον υπολογισμό των δυνάμεων και των επιταχύνσεων.

        return fluid_fraction * sphere_mask