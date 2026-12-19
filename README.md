# SmartTank

![sloshing](docs/sloshing.gif)

*two seconds of the physics engine: half-full spherical tank, passive
gimbal, the car swaying at about 0.5 g. rendered by `src/check_data.py`
from `src/make_demo_sequence.py`, slowed down 2.5 times.*

a race car carries its fuel in a spherical tank hung on a two-axis gimbal,
with a motor on each axis. when the car brakes or turns, the fuel sloshes
and pushes the tank around. the motors could cancel that push, but only if
they know where the fuel will be a moment before it gets there. this repo
is my attempt at that: a physics engine that simulates the tank, the gimbal
and the fuel, and a 3D Fourier neural operator (FNO), trained on the
engine's output, that predicts where the sloshing fuel will be 100 ms
ahead.


## the physics

### the liquid as a pendulum

solving Navier-Stokes is far too slow for a controller, so the liquid is
replaced by its classic mechanical equivalent from the NASA sloshing
handbook (Abramson, SP-106, 1966): a mass $m_0$ that moves rigidly with the
tank and a pendulum mass $m_1$ that sloshes. the first version
(`basic_version/Equation_testing.py`) took the parameters from the Bessel
function solution for a cylinder of the same free-surface radius. the
current one, `src/Equation_testing_v2.py`, reads them for a sphere from a
look-up table with values from SP-106, against the fill ratio, and
interpolates linearly:

| fill | $m_1 / m$ | $k$ | $h_1 / R$ | $\zeta$ | slosh frequency, R = 0.35 m |
|---|---|---|---|---|---|
| 0.05 | 0.02 | 1.10 | -0.90 | 0.050 | 0.88 Hz |
| 0.10 | 0.15 | 1.20 | -0.80 | 0.040 | 0.92 Hz |
| 0.20 | 0.35 | 1.30 | -0.60 | 0.025 | 0.96 Hz |
| 0.30 | 0.48 | 1.45 | -0.30 | 0.015 | 1.01 Hz |
| 0.40 | 0.55 | 1.60 | 0.00 | 0.010 | 1.07 Hz |
| 0.50 | 0.56 | 1.80 | 0.20 | 0.010 | 1.13 Hz |
| 0.60 | 0.52 | 2.10 | 0.40 | 0.012 | 1.22 Hz |
| 0.70 | 0.40 | 2.50 | 0.60 | 0.015 | 1.33 Hz |
| 0.80 | 0.25 | 3.20 | 0.80 | 0.020 | 1.51 Hz |
| 0.90 | 0.08 | 4.50 | 0.90 | 0.035 | 1.79 Hz |
| 0.95 | 0.02 | 6.00 | 0.95 | 0.050 | 2.06 Hz |

$m$ is the fuel mass, $h_1$ the height of the pendulum pivot above the
centre of the tank and $\zeta$ the damping ratio of the slosh. $k$ sets the
natural frequency and with it the pendulum length:

$$\omega^2 = k \, \frac{g}{R}, \qquad L_p = \frac{g}{\omega^2}$$

the height $h_0$ of the rigid mass is computed from the centre of mass of
the liquid and the position of the pendulum.

### the kinematic chain

the car turns with yaw angle $\theta_{car}(t)$, given as a function of time.
the tank sits off the car's centre of gravity, the gimbal adds pitch and
roll, and the pendulum hangs inside the tank at a polar angle $\theta_l$
and an azimuth $\phi_l$. the rotation the liquid feels is

$$R_{total} = R_{car}(\theta_{car}) \, R_y(\text{pitch}) \, R_x(\text{roll})$$

### equations of motion

the positions of all masses are written in SymPy, differentiated in time
and put into the Lagrangian $L = T - V$: the car, the rigid liquid, the
pendulum, the gimbal and the spin of the pendulum blob itself. the
velocities come from differentiating rotating positions, so the
centrifugal, Coriolis and Euler terms appear on their own. SymPy's
`LagrangesMethod` gives the mass matrix and the forcing vector,

$$M(q) \, \ddot q = f(q, \dot q, t) + Q$$

with $q = (x, y, z, \text{roll}, \text{pitch}, \theta_l, \phi_l)$ and $Q$
the external forces and the motor torques. `lambdify` turns both into
NumPy functions; the derivation takes about 15 s, once.

every 10 ms:

- a small multiple of the identity is added to $M$, so it stays invertible
  when the pendulum passes a pole;
- semi-implicit Euler: velocity first, then position with the new
  velocity, $\dot q_{k+1} = \dot q_k + \Delta t \, \ddot q_k$,
  $q_{k+1} = q_k + \Delta t \, \dot q_{k+1}$;
- bearing friction and slosh damping are applied exactly,
  $\dot q \leftarrow \dot q \, e^{-c \Delta t}$, outside the equations,
  where they made the step unstable;
- the motors are limited to 5 N·m and to 50 N·m/s of change.

each step also writes the liquid as a 32 x 32 x 32 grid of the tank: a
flat free surface set by the fill ratio and the pendulum angles,
fractional values on the surface cells, zero outside the sphere.


## what i tried with the FNO

### the data

`src/Data_GeneratorV2.py` writes 15,000 sequences of 1 s (100 steps) for a
0.35 m tank with 750 kg/m³ fuel and a 5 kg car, split in scenario groups:

| bin | sequences | scenario | fill |
|---|---|---|---|
| 1 | 0 - 999 | random initial slosh, constant forces up to 1 g | 20 - 90 % |
| 2 | 1000 - 3499 | swaying at about 0.5 g | 20 - 90 % |
| 3 | 3500 - 4999 | 4 g braking for 0.2 s | 20 - 90 % |
| 4 | 5000 - 5999 | gimbal spinning, then stopped dead | 20 - 90 % |
| 5 | 6000 - 6999 | 1 g longitudinal, almost empty tank | 5 - 15 % |
| 6 | 7000 - 7999 | swaying, almost empty tank | 5 - 15 % |
| 7 | 8000 - 10999 | mixed manoeuvres | 5 - 95 % |
| 8 | 11000 - 14999 | motors driven with random torques, up to 1.5 g | 5 - 40 % |

bins 7 and 8 also add noise to the gimbal angles and velocities, like a
real sensor.

### the network

`src/fno_model.py`, `src/fno_dataset.py`, `src/train.py`.

the pendulum angles are not given to the network as input. per time step
it gets the voxel grid of the liquid and 9 signals: acceleration (3), yaw
rate, gimbal roll and pitch, the two motor torques and the fill ratio, each
copied over the whole grid as its own channel. 25 steps (250 ms) are
stacked as channels, plus one mask of the sphere: 251 channels on a 32³
grid.

the network lifts them to 32 channels, applies 4 spectral layers (3D FFT,
8 modes per axis, learned complex weights, inverse FFT, plus a pointwise
path), averages over the grid and outputs 6 numbers: $\theta_l, \phi_l$
and their first and second derivatives, 100 ms after the window.

training: Huber loss on angles, velocities and accelerations with weights
1, 0.8 and 0.01; Adam, learning rate 1e-4 halved every 5 epochs, gradient
clipping at 1. each sensor frame is frozen to the previous one with
probability 0.2, to imitate packets lost on a CAN bus.

### how far it got

`src/eval.py` turns the predicted angles into the position of the sloshing
mass $m_1$ and compares it with the true one:

| bin | scenario | position error of $m_1$ |
|---|---|---|
| 1 | constant forces | 4.80 cm |
| 2 | swaying 0.5 g | 2.26 cm |
| 3 | 4 g braking | 3.46 cm |
| 4 | gimbal stopped dead | 4.33 cm |
| 5 | 1 g, almost empty | 2.52 cm |
| 6 | swaying, almost empty | 2.95 cm |
| 7 | mixed, noisy gimbal angles | 5.46 cm |
| 8 | random motor torques | 8.62 cm |

for a 35 cm tank, the network follows the smooth cases (swaying, nearly
empty tank) to 2 - 3 cm and gets lost in the violent ones, worst when the
motors themselves move the tank (bin 8). two things to keep in mind:

- the numbers come from the same 15,000 sequences the network was trained
  on, using the first window of each; there is no held-out test set yet.
- errors in the angles themselves are not shown: near the rest position the
  azimuth $\phi_l$ is undefined and the same state can be written as
  $(\theta_l, \phi_l)$ or $(-\theta_l, \phi_l + \pi)$, so the position of
  $m_1$ is the fair measure.


## run it

    python3 -m venv venv && . venv/bin/activate
    pip install -r requirements.txt

the animation above, in a couple of minutes:

    python src/make_demo_sequence.py
    python src/check_data.py visuals/demo_sequence.h5

the full pipeline is heavy: generating the 15,000 sequences takes hours and
training needs a GPU. the dataset and the trained weights are not in the
repository.

    cd src
    python Data_GeneratorV2.py        # writes F1/
    python compute_normalization.py   # statistics for config.py
    python train.py                   # fno_slosh_model.pth
    python eval.py


## files

    src/Equation_testing_v2.py     physics engine
    src/Data_GeneratorV2.py        scenarios and dataset
    src/make_demo_sequence.py      one short scenario, for the animation
    src/check_data.py              3D animation of a sequence
    src/fno_dataset.py             inputs and targets
    src/fno_model.py               3D FNO
    src/loss_func.py               weighted Huber loss
    src/train.py                   training
    src/eval.py                    error per scenario
    src/compute_normalization.py   normalization statistics
    src/config.py                  all settings
    basic_version/                 first version of the physics
    ProjectNotes/action_plan.ipynb design notes (Greek)


## reference

H. N. Abramson (ed.), *The Dynamic Behavior of Liquids in Moving
Containers, with Applications to Space Vehicle Technology*, NASA SP-106,
1966. [NTRS 19670006555](https://ntrs.nasa.gov/citations/19670006555)


## license

GPL-3.0, see `LICENSE`.
