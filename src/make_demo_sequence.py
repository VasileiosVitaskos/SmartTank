import os
import sys
import time

import h5py
import numpy as np

from config import Config
from Equation_testing_v2 import SmartTankV2
from Data_GeneratorV2 import DataGeneratorV2


STEPS = 200
SAMPLE = 2000


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(Config.ROOT_DIR, "visuals", "demo_sequence.h5")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    generator = DataGeneratorV2(num_samples=1, seed=42)
    m_robot, radius, rho, r_cg = generator.app_profiles[Config.ACTIVE_PROFILE]

    tank = SmartTankV2()
    tank.m_robot = m_robot
    tank.radius_robot = radius
    tank.p = rho
    tank.r_tank_to_cg = np.array(r_cg)

    t0 = time.time()
    print("symbolic equations (sympy)...", flush=True)
    tank.generate_symbolic_equations()
    print(f"  done in {time.time() - t0:.0f} s", flush=True)

    tank.Fill_ratio = np.random.uniform(0.20, 0.90)
    tank.calculate_sloshing_masses_spherical_LUT()
    total_mass = tank.m_robot + tank.m_gasoline

    tank.F_external[2] = total_mass * 9.81
    tank.q_current[5:7] = np.random.uniform(np.radians(-15.0), np.radians(15.0), size=2)
    tank.dq_current[0] = 0.0
    tank.dq_current[1] = 0.0
    tank.dq_current[5:7] = np.random.normal(0, np.radians(11.0), size=2)
    tank.omega_car[2] = np.random.normal(0, 0.05)

    t1 = time.time()
    print(f"simulating {STEPS} steps ({STEPS * tank.dt:.1f} s), fill ratio {tank.Fill_ratio:.2f}...", flush=True)
    seq = generator.generate_single_sequence(tank, steps=STEPS, current_sample=SAMPLE)
    print(f"  done in {time.time() - t1:.0f} s", flush=True)

    with h5py.File(out_path, "w") as hf:
        hf.create_dataset("q", data=np.array(seq["q"]))
        hf.create_dataset("dq", data=np.array(seq["dq"]))
        hf.create_dataset("ddq", data=np.array(seq["ddq"]))
        hf.create_dataset("omega_car", data=np.array(seq["omega_car"]))
        hf.create_dataset("d_omega_car", data=np.array(seq["d_omega_car"]))
        hf.create_dataset("voxel_grids", data=np.array(seq["voxel_grids"]), compression="gzip")
        hf.create_dataset("tau", data=np.array(seq["tau"]))
        hf.attrs["fill_ratio"] = tank.Fill_ratio
        hf.attrs["damping_ratio"] = tank.damping_ratio
        hf.attrs["m1"] = tank.m1
        hf.attrs["omega_n"] = float(np.sqrt(tank.omega_sq))

    q = np.array(seq["q"])
    max_theta = np.degrees(np.abs(q[:, 5]).max())
    print(f"saved {out_path}")
    print(f"  max |theta| {max_theta:.1f} deg, "
          f"max |roll| {np.degrees(np.abs(q[:, 3]).max()):.1f} deg, "
          f"max |pitch| {np.degrees(np.abs(q[:, 4]).max()):.1f} deg, "
          f"finite: {bool(np.isfinite(q).all())}")
    print("  |theta| < 90 deg in every frame" if max_theta < 90 else "  >>> |theta| > 90 deg in some frames")


if __name__ == "__main__":
    main()
