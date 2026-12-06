# Experiments for Problems 2–6

The input settings and units are in [experiments.yaml](experiments.yaml). From the repository root, run `run('code/run_experiments.m')` in MATLAB. To reproduce an individual chapter, run its `code/problemXX/run.m`. The experiment requires MATLAB with Control System Toolbox and Ruby with the standard Psych and JSON libraries on the command path.

The three plant entry points share [FourTankSystem.m](common/FourTankSystem.m). Its methods contain the routing matrices, mass balance, output and sensor equations, equilibrium, and Jacobians. For example, `FourTankSystem.steadyState(u,d,p)` returns the equilibrium for a pair of pump and disturbance flows. [ExperimentReport.m](common/ExperimentReport.m) handles figures, LaTeX tables, and report exports. The channel-fitting routines live with Problem 4 in [identifiedModel.m](problem04/identifiedModel.m).

| Chapter | Source and reuse |
| --- | --- |
| 2 | The deterministic, held-flow and SDE MATLAB plants in `common/` advance one sample from absolute masses, pump flows and disturbance means. They return the next masses, noisy measurements, true lower levels and interval-average disturbances. |
| 3 | Calls the Problem 5 analytical builder, derives level setpoints from the Problem 2 pump schedule, and applies each measured-feedback controller to the held-flow plant. |
| 4 | Isolates one pump, scales its step and the noise, then fits the four normalized responses. `identifiedModel` reproduces the selected fit from YAML independently of figure generation. |
| 5 | Compares the analytical and identified gains, pole times and discrete impulse coefficients. |
| 6 | Compares static and dynamic filters using analytical and identified designs, with ordinary and disturbance-augmented estimates on paired linear and nonlinear records. |

`results/experiment.mat` in each problem directory contains the configuration and numerical records as `result`. The chapter entries also write the report PDFs, computed table and configuration stamp under `tex/chapters/results/problemXX/`.

## Python closed-loop plant

Install the MATLAB Engine matching your local MATLAB release into the Python environment. For MATLAB R2026a and this project's Python 3.12, from `code/` run `uv pip install 'matlabengine>=26.1,<26.2'`.

```python
import matlab.engine
from common.matlab2python import MatlabPlant

with matlab.engine.start_matlab() as engine:
    plant = MatlabPlant(engine, "held")  # also "deterministic" or "sde"
    y, z = plant.measure()              # physical levels in cm
    # In each closed-loop sample, supply the controller's applied pump flows.
    y, z = plant.step([300, 300])       # cm³/s
```

An engine session can serve several plant instances. Each instance starts from the YAML equilibrium and uses MATLAB's seeded draws for the configured duration. The Python controller receives the noisy measurement; `z` is available for evaluation. Run `.venv/bin/python checks/validateMatlabPlant.py` after the experiments to replay the open-loop records and the P controller's measured-feedback rollout.

<!-- # Model Predictive Control — 02619

MATLAB experiments for the modified four-tank system. The assignment is in
[../documents/MPCexam2026.pdf](../documents/MPCexam2026.pdf).

## Run the experiments

From the `code/` directory, run these commands in MATLAB:

```matlab
run('problem02/simulate.m')
run('problem03/simulate.m')
run('problem04/simulate.m')
run('problem05/problem5_4.m')
run('problem06/simulate.m')
run('problem08/run_mpc.m')
```

You can also change into a problem directory and run `simulate` for problems
2, 3, 4, and 6, `problem5_4` for problem 5, or `run_mpc` for problem 8. Each entry
script resolves its own paths, computes its dependencies, displays its figures,
and saves PNG (200 dpi), vector PDF, and MAT files in that problem's `results/`.
Figures use a light theme for readable report exports. Rerunning replaces files with the same names. Existing unrelated figures and
workspace variables are not cleared. Generated results are ignored by Git.

MATLAB with Control System Toolbox is required for problems 3–6 and 8 (`ss`, `tf`,
`pidtune`, `c2d`, `kalman`). Problems 7 and 8 also use `quadprog` from the
Optimization Toolbox through the Problem 7 solver interface. Problem 2 needs
only MATLAB. System Identification Toolbox is
optional: identification uses `tfest` when available and licensed, otherwise
continuous-time least-squares fitting with `fminsearch`.

To select the identification backend explicitly:

```matlab
addpath('common', 'problem04')
[identified, figures] = problem04Identification('least_squares'); % or 'toolbox'
[markov, markovFigures] = problem04Markov(identified);
```

## Shared code and interfaces

`common/` holds the physical parameters, routing, mass balance, observation and
output models, diffusion, equilibrium, linearization, integration, PI tuning,
identification, and Markov calculations. Problem functions hold experiment
configuration and plotting. Change physical defaults in `fourTankParameters`;
change operating points, solver settings, references, and noise in the relevant
experiment function. No class or positional parameter vector is required.

The parameter struct has fields `a` (four outlet areas), `A` (four tank areas),
`gamma` (two valve fractions), `g`, and `rho`. Units are centimetres, grams, and
seconds; pump and disturbance flows are cm³/s. States are the four tank masses.
Measured and controlled outputs are the levels of tanks 1 and 2; all four tank
levels are available separately.

- `fourTankDynamics(t, x, u, d, p)` is the shared drift for all three models.
- `fourTankOutput(x, p)` returns true controlled levels. `fourTankSensor(x, p, noise)`
  adds explicitly supplied measurement noise in centimetres.
- `fourTankSteadyState(u, d, p)` returns the operating point;
  `linearizeFourTank(op, p)` returns numeric Jacobians. Linear models use deviations
  around `op`, with both mass and level output matrices.
- `simulateFourTank(t, x0, u, d, p, options)` returns `t`, `x`, `h`, `y`, `z`, `u`,
  `d`, `p`, and `options`. Time is N×1; states/levels are 4×N; flows and lower-tank
  outputs are 2×N. Inputs and disturbances are held over each interval.
- Solver choices are `ode15s`, `ode45`, and `sde`. SDE options supply `sigma` (4×2)
  and Brownian increments `dW` (2×(N−1), already scaled by √Δt). Measurement noise
  is supplied as a 2×N array. Callers seed and draw randomness; the saved `seed`
  records that configuration. Constant diffusion makes the Milstein correction
  zero, so the update equals Euler–Maruyama with nonnegative mass projection.
- `markovParameters(G, Ts, count)` returns `H(:,:,1)=D` at k=0, then
  `H_k=C*A^(k−1)*B`. These are discrete impulse coefficients, without MATLAB's
  impulse-response 1/Ts scaling. Continuous models are ZOH-discretized;
  already-discrete systems keep their realization and must match `Ts`.
- `discretizeLinearModel(model, Ts, method)` accepts the numeric continuous
  model from `linearizeFourTank` and returns discrete `A`, `B`, and `E`, with
  unchanged output matrices and operating-point metadata. Choose `'zoh'` for
  `c2d` or `'expm'` for the augmented matrix exponential; the latter needs only
  base MATLAB. Both assume held pump and disturbance inputs.

For the Python MPC problems (8–11), `common/four_tank_models.py` exposes the
same design models as numpy matrices: `analytic_model` (Problem 5 Jacobian
linearization, 4 mass states) and `identified_model` (6-state realization of
the Problem 4 identified transfer matrix), each ZOH-discretized at `Ts=5` and
each available with `augmented=True` for the offset-free variant with
integrating `F3`/`F4` bias states from `problem06Model`. All signals are
deviations from the `[300;300]`/`[20;20]` operating point.

Problem 5.4 uses the Problem 4 operating point (`u=[300;300]`, `d=[20;20]`),
5 s sampling, and 60 Markov coefficients (`H_0` through `H_59`). Edit these
defaults in `problem05/problem5_4.m`. Its `problem05Results` workspace struct
contains `continuous`, `zoh.model`, `expm.model`, each method's `markov`, and
maximum absolute `differences` for `A`, `B`, `E`, and `H`. Discrete models use
mass deviations and lower-tank level outputs, with `Cz=C` and zero feedthrough.
The script overlays the four pump-to-level coefficient sequences and saves
`results/discretization.mat` plus PNG/PDF plots. It models piecewise-constant
stochastic disturbances; SDE process-noise covariance is outside this experiment.

Problem 6 implements the two estimation cases. `problem06Model` builds the
4-state mass-deviation model and the 6-state disturbance-augmented model;
`problem06Filter` designs the static filter with Control System Toolbox
`kalman` and runs both the static and dynamic filters through one recursion;
`problem06Simulate` generates the truth and measurement data, evaluates the
filters, and plots the estimates. Case 6.2 uses the 4-state model with zero-mean
stochastic disturbances, while case 6.3 uses the 6-state model with `F3`/`F4`
bias states and step changes. Results are saved as `results/problem06_2.mat`
and `results/problem06_3.mat`, with PNG/PDF figures. Defaults (5 s sampling,
noise levels, step times, and step sizes) are in `problem06Model` and
`problem06Simulate`.

Problem 8 implements unconstrained MPC on the same mass-deviation model around
the Problem 5 operating point (`u=[300;300]`, `d=[20;20]`), with `Ts=5` and a
20-step horizon. `mpc_constructors` precomputes the stacked prediction matrices
and cost; `mpc_predict` rolls out the horizon; `mpc_target` computes the
steady-state state and input target that removes the reference offset;
`mpc_estimators` and `mpc_estimate` adapt the Problem 6 static filters; and
`mpc_step` runs one estimate-predict-solve cycle. It assembles the QP in the
Problem 7 `qpsolver` form, `min 0.5*U'*H*U+g'*U` subject to `l<=U<=u` and
`bl<=A*U<=bu`, with infinite variable bounds and an empty constraint matrix
for Problem 8, and solves it with `quadprog`. Two estimators are compared: the
unbiased 4-state Kalman filter with zero-mean stochastic disturbances, and the
biased 6-state disturbance-augmented filter that estimates the `F3`/`F4` bias
states. `problem08Simulate` runs both estimators on the same linear plant, noise
realization, level reference step, and `F3`/`F4` disturbance steps. The 4-state
filter leaves a steady-state level offset, while the 6-state filter removes it.
The Problem 4 identified model is loaded as a 6-state design model only: it can
be passed to the same constructor, but no closed-loop identification experiment
is run. Results are saved as `results/unconstrained_mpc.mat`, with PNG (200 dpi)
and vector PDF figures; tuning and step settings are in `problem08Simulate` and
`run_mpc`.

MAT files store a variable named `result`, including configuration, trajectories,
and computed models/controllers where relevant. Experiment collections use cell
arrays. Problem 3's comparison additionally stores absolute and deviation mass
states and both independently computed input histories; its reference and noise
settings are in grams, while `y` and `z` remain levels.

## Problems 8-10 (Python): single predictive passes

The Python MPC problems use the framework in `common/MPC.py` (`NormalForm`,
`StationaryKalmanFilter`, `MPCRegulator`, `MPCController`, `LinearPlant`),
which is kept free of exam specifics. `design_systems()` in
`common/four_tank_models.py` returns the four design systems - analytic
(Problem 5) and identified (Problem 4), each standard and offset-free - as
`NormalForm` objects with the Problem 6 noise levels (sigma_F = 5,
sigma_y = 0.5, bias walk sigma_eta = 1) and the operating-point mapping to
physical units.

Each of `problem08/problemformulation.py`, `problem09/problemformulation.py`,
and `problem10/problemformulation.py` defines only its `RegulatorSpec` and
scenario constants, then runs ONE predictive pass per system: the Kalman
filter is initialized with the true state (the offset-free systems also get
the true F3 bias of +15 cm^3/s in their bias states), and a single
`regulate()` follows a setpoint stepping from h0 to h0 + [4;2] cm at
t = 25 s. Problem 8 is unconstrained (Cholesky regime); Problem 9 adds pump
deviation bounds +/-25 cm^3/s (tightened design bounds - the physical pump
limits never activate for feasible level references); Problem 10 adds soft
output bounds [-2,3] cm with slack weights 10 (L2) and 1 (L1). The scenario
is identical across the three problems so the figures are comparable. Each
run self-checks (dense-QP match, constraint activity, slack pattern) and
writes `results/<name>.{png,pdf,npz}` comparing the predicted outputs and
inputs of all four systems.

Run from `code/`:

```bash
.venv/bin/python problem08/problemformulation.py
.venv/bin/python problem09/problemformulation.py
.venv/bin/python problem10/problemformulation.py
```

`common/plotting.py` holds the single array-based `plot_predictions` helper.

## Problem 11 (Python): closed-loop Monte Carlo simulations

`problem11/problemformulation.py` closes the loop: each sample runs physical
measurement -> deviation -> static Kalman update -> MPC QP -> physical input
-> plant (the explicit `MPCController` correct/regulate/predict cycle, with
the applied input clipped to the physical pump range). The generic machinery
lives in `common/closed_loop.py`: `run_closed_loop` (one experiment against
any plant with the `LinearPlant` measure/step interface), `compute_metrics`
(per-output hit/settle time into a +-10% band around the stepped reference,
overshoot, total L2 tracking error, steady-state offset), and
`run_monte_carlo` (ProcessPoolExecutor across all cores; BLAS is pinned to one
thread per worker to avoid oversubscription). Plants: the analytic linear
model (`LinearPlant`, now with an optional constant disturbance `bias`) and
`NonlinearFourTankPlant` in `common/four_tank_models.py` (port of
`fourTankDynamics.m`, Euler-Maruyama with mass projection). Both carry the
Problem 6 noise levels and a +15 cm^3/s F3 bias; the scenario (Ts=5, 900 s,
reference step h0+[4;2] cm at t=25 s) matches Problems 8-10, with the Problem
10 regulator whose soft band is a +-2 cm dead zone around the reference
(`SoftOutputConstraint.deadzone`; `MPCRegulator` now honours
`relative_to_reference`). 32 seeds x 4 design systems x 2 plants run in ~10 s
on 16 cores; a `check()` verifies the metric definitions, seed determinism,
serial==parallel agreement, and the standard-vs-offset-free steady-state
offset contrast. Outputs: a printed statistics table,
`results/closed_loop_{linear,nonlinear}.{png,pdf}` (median-L2 trajectories),
`results/closed_loop_metrics.{png,pdf}` (statistic bars), and
`results/closed_loop_mpc.npz` (all metrics and representative runs).

```bash
.venv/bin/python problem11/problemformulation.py
```

### Animations (movies)

`problem11/animation.py` produces the movies: it simulates the same closed
loop against a staircase reference (steps at 200 s intervals of mixed up/down
amplitudes, +4/+2 to -10/-6 cm, over 1200 s) with reference preview over the
horizon (feedforward) and per-sample recording (`run_closed_loop(...,
preview=True, record=True)`): the filter's estimate, innovation, and one-step
predicted measurement, the regulator's planned input and predicted output
horizons, and the stationary filter's constant uncertainty measures (filtered
covariance, innovation covariance, and the prediction `tube` propagated over
the horizon). `simulate` runs the experiment, `write_csvs` exports
`*_{series,horizon,meta}.csv`, and `animate` renders those CSVs to mp4
(H.264 via the `imageio-ffmpeg` bundled ffmpeg, installed with uv; GIF via
Pillow if unavailable) - so re-rendering never re-simulates. The four panels
show both tank levels (reference, true level, measurements, KF estimate with
+-2 sigma band, prediction with its uncertainty tube, and the previewed
reference window), the applied/planned pump flows, and the true vs estimated
F3/F4 inflows (the offset-free bias states; flat for the standard systems).
Artifacts: `results/anim_<plant>_<system>_{series,horizon,meta}.csv`,
`results/anim_<plant>_<system>.mp4` for all four design systems on the
nonlinear plant (paired seed), plus two snapshot frames of the offset-free
run. A `check()` verifies determinism with recording, that preview is
bit-identical under a constant reference, the tube properties, and the CSV
round-trip.

```bash
.venv/bin/python problem11/animation.py
```

## Python Problem 12

From `code/`, run the experiments independently. The last command runs the
same Part 4 scenario with the parameters estimated in Part 3.

```sh
uv sync --locked
.venv/bin/python problem12/part2.py
.venv/bin/python problem12/part3.py
.venv/bin/python problem12/part4.py
.venv/bin/python problem12/part4.py --parameters problem12/results/part3.npz
```

Part 2 estimates four tank masses and two upper-tank inflows using the two
measured lower levels. In `common/CDEKF.py`, RK4 propagates the nonlinear
mean and continuous covariance together over four substeps per 5 s interval.
The simulator drives each inflow with an independent continuous random walk.
Problem 11 uses held disturbance samples. Both experiments share physical
constants, routing, and equilibrium calculations.

Part 3 fits four outlet areas, flow diffusion, and sensor standard deviation
to the Gaussian one-step innovations. It compares true and fitted parameter
predictions against the same held-out measurements. The NPZ stores parameters
in the order `[a1, a2, a3, a4, sigma_d, sigma_y]`.

Part 4 uses `common/NMPC.py` to solve one 20-step direct multiple-shooting
horizon from a corrected CD-EKF estimate. Each shooting interval calls the
shared CasADi mass transition with the estimated inflows held constant.
The objective uses Problem 11's tracking, pump, and move weights, centered
on the level reference, nominal pump flows, and previous move respectively.
Absolute pump bounds are 0–1000 cm³/s. Each run writes figures and trajectory
arrays to `problem12/results/`. To check the dynamics against the Problem 5
linearization, EKF timing and covariance, and shooting nodes against an
independent ODE rollout, run `.venv/bin/python checks/validateProblem12.py`.

## Migration mapping and deliberate corrections

Sources are from `../../MPC/four-tank-model`; the source directory is untouched.

| Previous script(s) | Migrated experiment |
| --- | --- |
| `problem2_4_1.m`, `problem2_4.m`, `problem2_4_3.m` | `problem02Experiments`: deterministic, held stochastic disturbances, SDE |
| `problem3.m` | `problem03Analysis`: transfer functions and mass-coordinate PI tuning |
| `problem3_1.m` | `problem03Comparison`: independent noisy linear/nonlinear mass-feedback loops |
| `problem3_2.m` | `problem03LevelControl`: level-coordinate PI tuning and nonlinear control |
| `problem4_1.m` | `problem04Deterministic`: separate 10%, 25%, 50% pump steps |
| `problem4_2.m` | `problem04Stochastic`: the same steps at 0.5×, 1×, 2× noise |
| `problem4_4.m` | `problem04Identification`: normalized noisy 25% steps and fitted channels |
| `problem4_6.m` | `problem04Markov`: coefficients computed from those fitted channels |

The deterministic problem 2 experiment now has zero measurement noise.
Stochastic runs use explicit seeds; problem 4 noise comparisons reuse the same
Brownian and measurement realizations. Problem 3's comparison uses separate
controller states and feedback for each plant, and recomputes gains for its own
operating point instead of importing rounded gains from another experiment.
Problem 4's Markov calculation requires identified models, with no example
coefficient fallback or hidden workspace dependency.

Operating points are preserved, rather than standardized:

| Experiment | Pump flows | Mean disturbance flows |
| --- | --- | --- |
| Problem 2 and problem 4 | [300; 300] | [20; 20] |
| Problem 3 analysis | [100; 300] | [100; 100] |
| Problem 3 comparison | [300; 300] | [0; 0] |
| Problem 3 level control | [300; 300] | [100; 100] |

The original grids, step sizes, reference levels, and actuator bounds are
preserved. The comparison uses forward Euler with 0.5 s steps and pump bounds
[0,1000]; level control uses Tustin-discretized PI controllers, 2 s sampling,
`ode45`, and a lower pump bound of zero. Neither experiment introduces anti-windup.

## Coverage and validation

This is a migration of existing experiments. Problem 3 currently implements PI
control; the P and PID experiments are still missing. Problem 4 additionally uses
`problem04Report` to plot normalized responses for every step/noise combination
and measure fitted-model accuracy against separate deterministic experiments.
Its `normalized_steps.mat` contains the gains, response RMSEs, and Markov-tail
fractions used in the report. Problem 5 implements ZOH discretization and Markov
coefficients; comparison with Problem 4's coefficients remains to be added.
Problem 6 implements the static and dynamic filters for cases 6.2 and 6.3;
evaluation on the nonlinear model (case 6.4) remains to be added. Problem 7
implements the QP solver interface (`qpsolver`, a thin `quadprog` wrapper).
Problem 8 implements unconstrained MPC with the framework above; input and
output constraints (Problems 9–10) are not implemented, and its demonstration
uses the linear plant. Problems 9 and later are outside this README's coverage.
Old Python scaffolding, environments, generated images,
and the malformed scratch `model.m` are not imported.

For numerical and artifact checks, run:

```matlab
addpath('checks')
validateMigration
validateMigration(true) % also run all three entry scripts from root and locally
validateDiscretization
validateDiscretization(true) % also run Problem 5 from root and locally
validateMPC
validateMPC(true) % also run Problem 8 from root and locally
```

`validateMPC` checks the Problem 8 prediction matrices against a recursive
rollout, the `qpsolver`/`quadprog` solution and its KKT residual, the
steady-state target equations, both MPC estimators against `problem06Filter`
sample-for-sample, and the deterministic offset contrast (biased final offset
below 0.1 cm, unbiased above 1 cm). The extended check additionally runs
`run_mpc.m` from the repository root and from `problem08/` and verifies the MAT,
PNG, and PDF artifacts.

The extended check writes the usual ignored results and temporarily hides and
closes only the figures created during validation. Optional reference comparisons
use the old scripts when `../../MPC/four-tank-model` is available. Expected changes
from corrected feedback, gains, and noise settings are not required to match
legacy trajectories. -->
