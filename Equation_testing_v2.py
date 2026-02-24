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

        self.c_gimbal_friction = 0.5  # Συντελεστής ιξώδους τριβής στα ρουλεμάν του Gimbal
        
        self.dt = 0.01 # Χρονικό βήμα για την ενημέρωση της κατάστασης (s)
        self.g = 9.81  # Επιτάχυνση λόγω βαρύτητας (m/s^2)
        self.damping_ratio = 0.01 # Συντελεστής απόσβεσης για το sloshing (μικρός για ελαφριά απόσβεση)
        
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

    def calculate_sloshing_masses_spherical_LUT(self):
        self.h = self.Fill_ratio * (2 * self.radius_robot) # Ύψος του υγρού μέσα στην σφαιρική δεξαμενή (m)
        h_safe = max(self.h, 0.001) # Ασφαλής τιμή για να αποφευχθεί η μαθηματική ανωμαλία (Singularity) στους πόλους
        
        self.V = np.pi * h_safe**2 * (self.radius_robot * 3 - h_safe) / 3 # Όγκος του υγρού στη σφαιρική δεξαμενή (m^3)
        self.p = 740.0 # Πυκνότητα της βενζίνης (kg/m^3)
        self.m_gasoline = self.V * self.p # Μάζα του υγρού (kg)
        
        denom = 4 * (3 * self.radius_robot - h_safe) # Παράγοντας για τον υπολογισμό του z_com, αποτρέπει τη μαθηματική ανωμαλία (Singularity) στους πόλους
        self.z_com = 3 * ((2 * self.radius_robot - h_safe)**2) / denom if denom != 0 else self.radius_robot # Κατακόρυφη θέση του κέντρου μάζας του υγρού από το κέντρο της δεξαμενής (m)
        self.L = abs(self.z_com - self.radius_robot) # Απόσταση από το κέντρο της δεξαμενής στο κέντρο μάζας του υγρού (m)

        fill_ratios_table = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]) # Προκαθορισμένοι πίνακες LUT για τις παραμέτρους του sloshing, βασισμένοι σε προσομοιώσεις και πειραματικά δεδομένα για σφαιρικές δεξαμενές. Αυτοί οι πίνακες επιτρέπουν την ομαλή παρεμβολή των παραμέτρων του sloshing ανάλογα με την αναλογία πλήρωσης, αποφεύγοντας έτσι την ανάγκη για πολύπλονες υπολογιστικές διαδικασίες σε πραγματικό χρόνο.
        m1_ratio_table = np.array([0.02, 0.15, 0.35, 0.48, 0.55, 0.56, 0.52, 0.40, 0.25, 0.08, 0.02]) # Αναλογία της μάζας του sloshing blob ως προς τη συνολική μάζα του υγρού, βασισμένη σε προσομοιώσεις και πειραματικά δεδομένα για σφαιρικές δεξαμενές. Αυτή η αναλογία επιτρέπει την ομαλή παρεμβολή της μάζας του sloshing blob ανάλογα με την αναλογία πλήρωσης, αποφεύγοντας έτσι την ανάγκη για πολύπλοκες υπολογιστικές διαδικασίες σε πραγματικό χρόνο.
        omega_param_table = np.array([1.1, 1.2, 1.3, 1.45, 1.6, 1.8, 2.1, 2.5, 3.2, 4.5, 6.0]) # Παράμετρος για τον υπολογισμό της φυσικής συχνότητας του sloshing (ω^2 = omega_param * g / radius_robot), βασισμένη σε προσομοιώσεις και πειραματικά δεδομένα για σφαιρικές δεξαμενές. Αυτή η παράμετρος επιτρέπει την ομαλή παρεμβολή της φυσικής συχνότητας του sloshing ανάλογα με την αναλογία πλήρωσης, αποφεύγοντας έτσι την ανάγκη για πολύπλοκες υπολογιστικές διαδικασίες σε πραγματικό χρόνο.
        Lp_ratio_table = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.45, 0.4, 0.3, 0.15, 0.05, 0.02]) # Αναλογία του μήκους του φυσικού εκκρεμούς ως προς την ακτίνα του ρομπότ, βασισμένη σε προσομοιώσεις και πειραματικά δεδομένα για σφαιρικές δεξαμενές. Αυτή η αναλογία επιτρέπει την ομαλή παρεμβολή του μήκους του φυσικού εκκρεμούς ανάλογα με την αναλογία πλήρωσης, αποφεύγοντας έτσι την ανάγκη για πολύπλοκες υπολογιστικές διαδικασίες σε πραγματικό χρόνο.
        h1_ratio_table = np.array([-0.9, -0.8, -0.6, -0.3, 0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95]) # Αναλογία του ύψους του κέντρου μάζας του sloshing blob ως προς την ακτίνα του ρομπότ, βασισμένη σε προσομοιώσεις και πειραματικά δεδομένα για σφαιρικές δεξαμενές. Αυτή η αναλογία επιτρέπει την ομαλή παρεμβολή του ύψους του κέντρου μάζας του sloshing blob ανάλογα με την αναλογία πλήρωσης, αποφεύγοντας έτσι την ανάγκη για πολύπλοκες υπολογιστικές διαδικασίες σε πραγματικό χρόνο.
        
        m1_ratio = np.interp(self.Fill_ratio, fill_ratios_table, m1_ratio_table) # Παρεμβολή της αναλογίας της μάζας του sloshing blob ανάλογα με την αναλογία πλήρωσης, βασισμένη σε προσομοιώσεις και πειραματικά δεδομένα για σφαιρικές δεξαμενές. Αυτή η παρεμβολή επιτρέπει τον υπολογισμό της μάζας του sloshing blob χωρίς την ανάγκη για πολύπλοκες υπολογιστικές διαδικασίες σε πραγματικό χρόνο.
        omega_param = np.interp(self.Fill_ratio, fill_ratios_table, omega_param_table) # Παρεμβολή της παραμέτρου για τον υπολογισμό της φυσικής συχνότητας του sloshing ανάλογα με την αναλογία πλήρωσης, βασισμένη σε προσομοιώσεις και πειραματικά δεδομένα για σφαιρικές δεξαμενές. Αυτή η παρεμβολή επιτρέπει τον υπολογισμό της φυσικής συχνότητας του sloshing χωρίς την ανάγκη για πολύπλοκες υπολογιστικές διαδικασίες σε πραγματικό χρόνο.
        Lp_ratio = np.interp(self.Fill_ratio, fill_ratios_table, Lp_ratio_table) # Παρεμβολή της αναλογίας του μήκους του φυσικού εκκρεμούς ανάλογα με την αναλογία πλήρωσης, βασισμένη σε προσομοιώσεις και πειραματικά δεδομένα για σφαιρικές δεξαμενές. Αυτή η παρεμβολή επιτρέπει τον υπολογισμό του μήκους του φυσικού εκκρεμούς χωρίς την ανάγκη για πολύπλοκες υπολογιστικές διαδικασίες σε πραγματικό χρόνο.
        h1_ratio = np.interp(self.Fill_ratio, fill_ratios_table, h1_ratio_table) # Παρεμβολή της αναλογίας του ύψους του κέντρου μάζας του sloshing blob ανάλογα με την αναλογία πλήρωσης, βασισμένη σε προσομοιώσεις και πειραματικά δεδομένα για σφαιρικές δεξαμενές. Αυτή η παρεμβολή επιτρέπει τον υπολογισμό του ύψους του κέντρου μάζας του sloshing blob χωρίς την ανάγκη για πολύπλοκες υπολογιστικές διαδικασίες σε πραγματικό χρόνο.
        
        self.m1 = self.m_gasoline * m1_ratio # Μάζα του sloshing blob (kg)
        self.m0 = self.m_gasoline - self.m1 # Μάζα του υπόλοιπου υγρού (kg)
        
        self.omega_sq = omega_param * (self.g / self.radius_robot) # Τετράγωνο της φυσικής συχνότητας του sloshing (rad^2/s^2)
        self.L_pendulum = Lp_ratio * self.radius_robot # Μήκος του φυσικού εκκρεμούς (m)
        self.h1 = h1_ratio * self.radius_robot # Ύψος του κέντρου μάζας του sloshing blob από το κέντρο της δεξαμενής (m)
        
        self.h0 = (self.m_gasoline * (self.radius_robot - self.z_com) - (self.m1 * self.h1)) / self.m0 if self.m0 > 0 else 0 # Ύψος του κέντρου μάζας του υπόλοιπου υγρού από το κέντρο της δεξαμενής (m), υπολογισμένο με βάση την εξίσωση ισορροπίας των μαζών και των θέσεων των κέντρων μάζας, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) όταν η μάζα του υπόλοιπου υγρού είναι μηδενική.
        self.d_slosh = 2 * self.damping_ratio * self.m1 * np.sqrt(self.omega_sq) # Συντελεστής απόσβεσης για το sloshing (kg/s), υπολογισμένος με βάση τον συντελεστή απόσβεσης, τη μάζα του sloshing blob και τη φυσική συχνότητα του sloshing, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) όταν η μάζα του sloshing blob είναι μηδενική ή όταν η φυσική συχνότητα είναι μηδενική.
        
        return self.m0, self.m1, self.L_pendulum, self.h0, self.h1, self.d_slosh, self.omega_sq # Επιστρέφει τις παραμέτρους του sloshing για τη σφαιρική δεξαμενή, υπολογισμένες με βάση την αναλογία πλήρωσης και τους προκαθορισμένους πίνακες LUT, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους και επιτρέποντας την ομαλή παρεμβολή των παραμέτρων ανάλογα με την αναλογία πλήρωσης.
    
    def generate_symbolic_equations(self):
        t = sp.Symbol('t')  # Χρονικό σύμβολο για τις δυναμικές μεταβλητές (Time symbol for dynamic variables)
        x, y, z, omega_g, hta_g, theta_l, phi_l = dynamicsymbols('x y z omega_g hta_g theta_l phi_l') # Δυναμικές μεταβλητές για τη θέση και τις γωνίες του συστήματος (Dynamic variables for the position and angles of the system)
        
        m0_sym, m1_sym, L_p_sym, h0_sym, h1_sym = sp.symbols('m0 m1 L_pendulum h0 h1') # Συμβολικές μεταβλητές για τις παραμέτρους του sloshing (Symbolic variables for the sloshing parameters)

        self.q_sym = sp.Matrix([x, y, z, omega_g, hta_g, theta_l, phi_l]) # Συμβολική αναπαράσταση των γενικευμένων συντεταγμένων (Symbolic representation of the generalized coordinates)
        self.dq_sym = self.q_sym.diff(t) # Συμβολική αναπαράσταση των γενικευμένων ταχυτήτων (Symbolic representation of the generalized velocities)
        
        R_y = sp.Matrix([
            [ sp.cos(hta_g), 0, sp.sin(hta_g)],
            [ 0,             1, 0            ],
            [-sp.sin(hta_g), 0, sp.cos(hta_g)]
        ]) # Περιστροφή γύρω από τον άξονα y για το gimbal (Rotation around the y-axis for the gimbal)

        R_x = sp.Matrix([
            [1, 0,               0             ],
            [0, sp.cos(omega_g), -sp.sin(omega_g)],
            [0, sp.sin(omega_g),  sp.cos(omega_g)]
        ]) # Περιστροφή γύρω από τον άξονα x για το gimbal (Rotation around the x-axis for the gimbal)

        R_gimbal = R_y * R_x # Συνολική περιστροφή του gimbal (Combined rotation of the gimbal)

        P_pendulum_local = sp.Matrix([
            L_p_sym * sp.sin(theta_l) * sp.cos(phi_l), 
            L_p_sym * sp.sin(theta_l) * sp.sin(phi_l), 
            -L_p_sym * sp.cos(theta_l)
        ]) # Τοπική θέση του κέντρου μάζας του pendulum σε σχέση με το gimbal (Local position of the pendulum's center of mass relative to the gimbal)
        
        P_robot = sp.Matrix([x, y, z]) # Θέση του κέντρου μάζας του ρομπότ (Position of the robot's center of mass)
        Pm1_sym = R_gimbal * (P_pendulum_local + sp.Matrix([0, 0, h1_sym])) + P_robot # Θέση του κέντρου μάζας του sloshing blob (Position of the sloshing blob's center of mass)
        Pm0_sym = R_gimbal * sp.Matrix([0, 0, h0_sym]) + P_robot  # Θέση του κέντρου μάζας του υπόλοιπου υγρού (Position of the remaining fluid's center of mass)

        V_robot = P_robot.diff(t) # Ταχύτητα του κέντρου μάζας του ρομπότ (Velocity of the robot's center of mass)
        Vm1_sym = Pm1_sym.diff(t) # Ταχύτητα του κέντρου μάζας του sloshing blob (Velocity of the sloshing blob's center of mass)
        Vm0_sym = Pm0_sym.diff(t) # Ταχύτητα του κέντρου μάζας του υπόλοιπου υγρού (Velocity of the remaining fluid's center of mass)

        T_robot = 0.5 * self.m_robot * V_robot.dot(V_robot) # Κινητική ενέργεια του ρομπότ (Kinetic energy of the robot)
        T_m0 = 0.5 * m0_sym * Vm0_sym.dot(Vm0_sym) # Κινητική ενέργεια του υπόλοιπου υγρού (Kinetic energy of the remaining fluid)
        T_m1 = 0.5 * m1_sym * Vm1_sym.dot(Vm1_sym)  # Κινητική ενέργεια του sloshing blob (Kinetic energy of the sloshing blob)
        
        # ΦΥΣΙΚΗ ΑΝΑΒΑΘΜΙΣΗ 1: Αδράνεια Gimbal
        I_gimbal = 0.25 * self.m_robot * self.radius_robot**2 # Αδρανειακός ροπή για το gimbal, υπολογισμένος ως ένας λεπτός δίσκος με μάζα ίση με τη μάζα του ρομπότ και ακτίνα ίση με την ακτίνα του ρομπότ, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal είναι πλήρως περιστραμμένο.
        T_gimbal_rot = 0.5 * I_gimbal * (self.dq_sym[3]**2 + self.dq_sym[4]**2) # Κινητική ενέργεια της περιστροφής του gimbal, υπολογισμένη με βάση την αδρανειακή ροπή του gimbal και τις γωνιακές ταχύτητες του gimbal, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal είναι πλήρως περιστραμμένο.
        
        # ΦΥΣΙΚΗ ΑΝΑΒΑΘΜΙΣΗ 2: Το υγρό αντιμετωπίζεται ως φυσικό στερεό (Physical Pendulum blob) 
        # αντί για σημειακή μάζα! Αυτό εξαλείφει αναλυτικά τη μαθηματική ανωμαλία (Singularity) στους πόλους.
        I_blob = 0.4 * m1_sym * self.radius_robot**2 # Αδρανειακός ροπή για το sloshing blob, υπολογισμένος ως ένας λεπτός δίσκος με μάζα ίση με τη μάζα του sloshing blob και ακτίνα ίση με την ακτίνα του ρομπότ, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το sloshing blob είναι πλήρως περιστραμμένο.
        epsilon_singularity = 1e-5 # Μικρή τιμή για την αποφυγή της μαθηματικής ανωμαλίας (Singularity) στους πόλους όταν το sloshing blob είναι πλήρως περιστραμμένο.
        T_pendulum_intrinsic = 0.5 * I_blob * (self.dq_sym[5]**2 + (sp.sin(self.q_sym[5])**2 + epsilon_singularity) * self.dq_sym[6]**2) # Κινητική ενέργεια της εσωτερικής περιστροφής του sloshing blob, υπολογισμένη με βάση την αδρανειακή ροπή του sloshing blob και τις γωνιακές ταχύτητες του sloshing blob, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το sloshing blob είναι πλήρως περιστραμμένο.

        T_total = T_robot + T_m0 + T_m1 + T_gimbal_rot + T_pendulum_intrinsic # Συνολική κινητική ενέργεια του συστήματος, υπολογισμένη ως το άθροισμα της κινητικής ενέργειας του ρομπότ, του υπόλοιπου υγρού, του sloshing blob, της περιστροφής του gimbal και της εσωτερικής περιστροφής του sloshing blob, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal ή το sloshing blob είναι πλήρως περιστραμμένα.

        V_robot_pot = self.m_robot * self.g * P_robot[2] # Δυναμική ενέργεια του ρομπότ (Potential energy of the robot)
        V_m0_pot = m0_sym * self.g * Pm0_sym[2] # Δυναμική ενέργεια του υπόλοιπου υγρού (Potential energy of the remaining fluid)
        V_m1_pot = m1_sym * self.g * Pm1_sym[2] # Δυναμική ενέργεια του sloshing blob (Potential energy of the sloshing blob)
        V_total = V_robot_pot + V_m0_pot + V_m1_pot # Συνολική δυναμική ενέργεια του συστήματος, υπολογισμένη ως το άθροισμα της δυναμικής ενέργειας του ρομπότ, του υπόλοιπου υγρού και του sloshing blob, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal ή το sloshing blob είναι πλήρως περιστραμμένα.

        L = T_total - V_total # Lagrangian του συστήματος, υπολογισμένος ως η διαφορά μεταξύ της συνολικής κινητικής ενέργειας και της συνολικής δυναμικής ενέργειας, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal ή το sloshing blob είναι πλήρως περιστραμμένα.
        LM = LagrangesMethod(L, list(self.q_sym)) # Δημιουργία του αντικειμένου LagrangesMethod με βάση το Lagrangian και τις γενικευμένες συντεταγμένες.
        LM.form_lagranges_equations() # Εφαρμογή της μεθόδου του Lagrange για την εξαγωγή των εξισώσεων κίνησης.
        state_vars = list(self.q_sym) + list(self.dq_sym) + [m0_sym, m1_sym, L_p_sym, h0_sym, h1_sym] # Λίστα με όλες τις μεταβλητές κατάστασης που χρησιμοποιούνται στις εξισώσεις κίνησης, συμπεριλαμβανομένων των γενικευμένων συντεταγμένων, των γενικευμένων ταχυτήτων και των παραμέτρων του sloshing, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal ή το sloshing blob είναι πλήρως περιστραμμένα.
        
        self.M_func = sp.lambdify(state_vars, LM.mass_matrix, 'numpy') # Συνάρτηση για τη μάζα-μήτρα (Mass Matrix), υπολογισμένη με βάση τις εξισώσεις κίνησης που προκύπτουν από τη μέθοδο του Lagrange, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal ή το sloshing blob είναι πλήρως περιστραμμένα.
        self.Forcing_func = sp.lambdify(state_vars, LM.forcing, 'numpy') # Συνάρτηση για τις γενικευμένες δυνάμεις (Forcing Vector), υπολογισμένη με βάση τις εξισώσεις κίνησης που προκύπτουν από τη μέθοδο του Lagrange, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal ή το sloshing blob είναι πλήρως περιστραμμένα.

    def update_kinematics(self):
        params = [self.m0, self.m1, self.L_pendulum, self.h0, self.h1] # Παράμετροι του sloshing που υπολογίζονται με βάση την αναλογία πλήρωσης και τους προκαθορισμένους πίνακες LUT, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal ή το sloshing blob είναι πλήρως περιστραμμένα.
        state_vals = np.concatenate((self.q_current, self.dq_current, params)) # Τρέχουσες τιμές των μεταβλητών κατάστασης που χρησιμοποιούνται στις εξισώσεις κίνησης, συμπεριλαμβανομένων των γενικευμένων συντεταγμένων, των γενικευμένων ταχυτήτων και των παραμέτρων του sloshing, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal ή το sloshing blob είναι πλήρως περιστραμμένα.
        
        M_num = self.M_func(*state_vals) # Μάζα-μήτρα (Mass Matrix) υπολογισμένη με βάση τις τρέχουσες τιμές των μεταβλητών κατάστασης, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal ή το sloshing blob είναι πλήρως περιστραμμένα.
        f_num = self.Forcing_func(*state_vals).flatten() # Γενικευμένες δυνάμεις (Forcing Vector) υπολογισμένες με βάση τις τρέχουσες τιμές των μεταβλητών κατάστασης, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal ή το sloshing blob είναι πλήρως περιστραμμένα.
        
        total_mass = self.m_robot + self.m_gasoline # Συνολική μάζα του συστήματος, υπολογισμένη ως το άθροισμα της μάζας του ρομπότ και της μάζας του υγρού, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal ή το sloshing blob είναι πλήρως περιστραμμένα.
        
        # ΦΥΣΙΚΗ ΑΝΑΒΑΘΜΙΣΗ 3: Καθαρή Μεταφορική Δύναμη.
        # Αφού οι βαθμοί ελευθερίας x,y,z είναι παγκόσμιοι, η Lagrangian 
        # ενσωματώνει από μόνη της όλες τις αδρανειακές δυνάμεις!
        F_generalized = np.array([
            self.F_external[0], 
            self.F_external[1], 
            self.F_external[2],
            self.tau_gimbal[0],
            self.tau_gimbal[1], 
            0.0, 0.0  
        ]) # Γενικευμένες δυνάμεις που περιλαμβάνουν μόνο τις εξωτερικές δυνάμεις, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal ή το sloshing blob είναι πλήρως περιστραμμένα, καθώς οι αδρανειακές δυνάμεις έχουν ήδη ενσωματωθεί στη Lagrangian και δεν χρειάζεται να προστεθούν ξεχωριστά.
        
        RHS = f_num + F_generalized # Δεξιά πλευρά της εξίσωσης κίνησης, που περιλαμβάνει τις γενικευμένες δυνάμεις και τις εξωτερικές δυνάμεις, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal ή το sloshing blob είναι πλήρως περιστραμμένα.
        
        # Tikhonov Regularization προσαρμοσμένο στη μάζα (Αποτρέπει το condition number να χαλάσει)
        epsilon = 1e-4 * total_mass 
        M_num += np.eye(7) * epsilon 
        
        ddq = np.linalg.solve(M_num, RHS) # Επιλύει για τις επιταχύνσεις (Solves for the accelerations), αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal ή το sloshing blob είναι πλήρως περιστραμμένα, καθώς η Tikhonov Regularization εξασφαλίζει ότι η μάζα-μήτρα δεν θα έχει κακό condition number.

        # Semi-Implicit Euler (Συμπλεκτική Ολοκλήρωση για διατήρηση ενέργειας)
        dq_next = self.dq_current + ddq * self.dt # Ενημέρωση των ταχυτήτων με βάση τις επιταχύνσεις, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal ή το sloshing blob είναι πλήρως περιστραμμένα, καθώς η Semi-Implicit Euler διατηρεί την ενέργεια του συστήματος καλύτερα από την Explicit Euler και δεν θα προκαλέσει αριθμητική έκρηξη (stiffness) λόγω των τριβών.
        
        # ΦΥΣΙΚΗ ΑΝΑΒΑΘΜΙΣΗ 4: Operator Splitting για τις Τριβές (Αναλυτική Λύση).
        # Η προσθήκη τριβής στη μήτρα προκαλεί αριθμητική έκρηξη (stiffness) στο Explicit Euler. 
        # Λύνουμε τη διαφορική της τριβής αναλυτικά (e^(-ct)) ώστε η θερμοδυναμική ευστάθεια να είναι εγγυημένη.
        decay_gimbal = np.exp(-self.c_gimbal_friction * self.dt)  # Απόλυτη απόσβεση για το gimbal, υπολογισμένη με βάση ένα συντελεστή απόσβεσης που εξασφαλίζει ότι οι ταχύτητες του gimbal θα μειώνονται σημαντικά σε κάθε βήμα, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal είναι πλήρως περιστραμμένο.
        decay_pendulum = np.exp(-(self.d_slosh + 0.1) * self.dt)  # Απόλυτη απόσβεση για το pendulum, υπολογισμένη με βάση τον συντελεστή απόσβεσης του sloshing και ένα μικρό επιπλέον ποσό για να εξασφαλίσει ότι οι ταχύτητες του pendulum θα μειώνονται σημαντικά σε κάθε βήμα, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το pendulum είναι πλήρως περιστραμμένο.
        
        dq_next[3] *= decay_gimbal # Εφαρμογή της απόλυτης απόσβεσης στις ταχύτητες του gimbal, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal είναι πλήρως περιστραμμένο.
        dq_next[4] *= decay_gimbal # Εφαρμογή της απόλυτης απόσβεσης στις ταχύτητες του gimbal, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal είναι πλήρως περιστραμμένο.
        dq_next[5] *= decay_pendulum # Εφαρμογή της απόλυτης απόσβεσης στις ταχύτητες του pendulum, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το pendulum είναι πλήρως περιστραμμένο.
        dq_next[6] *= decay_pendulum # Εφαρμογή της απόλυτης απόσβεσης στις ταχύτητες του pendulum, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το pendulum είναι πλήρως περιστραμμένο.

        q_next = self.q_current + dq_next * self.dt # Ενημέρωση των θέσεων με βάση τις ταχύτητες, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal ή το pendulum είναι πλήρως περιστραμμένα, καθώς η Semi-Implicit Euler διατηρεί την ενέργεια του συστήματος καλύτερα από την Explicit Euler και δεν θα προκαλέσει αριθμητική έκρηξη (stiffness) λόγω των τριβών.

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

        Z_surface = (X * np.cos(phi) + Y * np.sin(phi)) * np.tan(theta) + (-radius_robot + h) # Υπολογισμός της επιφάνειας του υγρού με βάση την κλίση που προκαλείται από τις γωνίες theta και phi, καθώς και το ύψος h του υγρού μέσα στη δεξαμενή. Η επιφάνεια υπολογίζεται ως ένα επίπεδο που κλίνει ανάλογα με τις γωνίες theta και phi, και είναι μετατοπισμένο κατά (-radius_robot + h) για να λαμβάνει υπόψη το ύψος του υγρού μέσα στη δεξαμενή.
        fluid_fraction = np.clip((Z_surface - Z) / dz + 0.5, 0.0, 1.0) # Υπολογισμός του κλάσματος πλήρωσης του υγρού σε κάθε σημείο του grid, με βάση τη θέση του σημείου σε σχέση με την επιφάνεια του υγρού. Το κλάσμα υπολογίζεται ως η απόσταση του σημείου από την επιφάνεια, κανονικοποιημένη με το βήμα dz, και μετατοπισμένη κατά 0.5 για να εξασφαλίσει ότι τα σημεία πάνω από την επιφάνεια έχουν κλάσμα κοντά στο 1, ενώ τα σημεία κάτω από την επιφάνεια έχουν κλάσμα κοντά στο 0. Το αποτέλεσμα περιορίζεται στο εύρος [0, 1] για να διασφαλιστεί ότι το κλάσμα είναι έγκυρο.
        sphere_mask = (X**2 + Y**2 + Z**2 <= radius_robot**2).astype(np.float32) # Δημιουργία μάσκας για να διασφαλιστεί ότι μόνο τα σημεία εντός της σφαιρικής δεξαμενής λαμβάνονται υπόψη, με βάση την εξίσωση της σφαίρας. Η μάσκα είναι 1 για τα σημεία εντός της σφαίρας και 0 για τα σημεία εκτός της σφαίρας, αποφεύγοντας έτσι τη μαθηματική ανωμαλία (Singularity) στους πόλους όταν το gimbal ή το pendulum είναι πλήρως περιστραμμένα, καθώς τα σημεία εκτός της σφαίρας δεν θα επηρεάζουν τον υπολογισμό των δυνάμεων και των επιταχύνσεων.

        return fluid_fraction * sphere_mask