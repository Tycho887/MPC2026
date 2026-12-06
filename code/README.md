# Four-tank experiments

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

An engine session can serve several plant instances. Each instance starts from the YAML equilibrium and uses MATLAB's seeded draws for the configured duration. The Python controller receives the noisy measurement; `z` is available for evaluation. Run `.venv/bin/python checks/validateMatlabPlant.py` after running Problems 2, 3, and 6 to replay the open-loop records, the P feedback loop, and both Problem 6 SDE records.

## Linear MPC experiments for Problems 8–11

Problems 8–10 use the Python environment in `pyproject.toml` and Ruby. The supplied
`problem06/mpc_models.mat` contains the analytical and fitted discrete models,
ordinary and augmented SDE estimator matrices, equilibrium, and Problem 3
reference. Python reads the numeric arrays, estimates the states, builds the
horizon, and solves each QP. To regenerate the export after changing a model
builder or its YAML settings, run this once from the repository root in MATLAB.

```matlab
addpath('code/problem06')
exportMpcModels
```

From `code/`, run the chapter entry points. Problem 11 also requires the MATLAB
Engine described above.

```sh
.venv/bin/python problem08/problemformulation.py
.venv/bin/python problem09/problemformulation.py
.venv/bin/python problem10/problemformulation.py
.venv/bin/python problem11/problemformulation.py
```

Problems 8–10 preview the first Problem 3 level change five samples into a
20-sample horizon. The augmented predictors start with the first Problem 6
inflow change as an assumed bias estimate. Each chapter saves a PDF, PNG and
NPZ in its own `results/` directory. The arrays are deviations from equilibrium.
Problem 9 adds pump-flow bounds and Problem 10 adds a soft level band. The YAML
weights are diagonal factors in the squared norms of the cost.

Problem 11 starts every observer at equilibrium with zero estimated bias.
The three controllers track the Problem 3 reference for the full Problem 2
record. The two mean inflows change at the Problem 6 bias times. The MATLAB
linear and nonlinear plants use the same Brownian increments at every SDE
substep and the same noise at every measurement. The static filters use the
sampled diffusion covariance in their own model coordinates. The physical pump
limits apply to every controller, and the observer receives the applied flow.

`closed_loop_metrics.csv` has one row per controller, design, plant, seed,
reference change and tank. Settling time is measured through the end of that
plateau. A NaN denotes a channel that never settled within the specified band.
Tracking-error norms use the whole run. Final offsets average its last 10%.
The trajectory figures and `closed_loop_mpc.npz` use the first paired seed for all three
controllers. The `closed_loop_metrics` figure shows mean tracking error and its
standard deviation across all seeds. Pass `--seeds 1` for a shorter campaign.

Run `.venv/bin/python problem11/animation.py` to record and render the four
observer designs for the soft-constrained controller on the nonlinear SDE
plant. The animation uses reference preview to show how the planned trajectory
responds to an upcoming step. The benchmark supplies the current reference.
The CSV recordings can be rendered offline. Use `--help` to select another
controller, plant, or individual design.

## Problem 12 nonlinear MPC

From `code/`, run the full experiment with a local MATLAB Engine, or render the
saved records offline. The MP4 writer uses a system FFmpeg or the
`imageio-ffmpeg` Python package.

```sh
uv sync --locked
uv pip install 'matlabengine>=26.1,<26.2' imageio-ffmpeg  # MATLAB R2026a
.venv/bin/python problem12/run.py
.venv/bin/python problem12/run.py --render-only
```

The MATLAB plant advances the Problem 2 Euler–Maruyama mass balance. Only the
two noisy lower-tank heights enter the Python observers. Independent pump
excitations at known mean inflows produce training and validation records.
PEM minimizes the joint Gaussian negative log likelihood of one-step
innovations, including their covariance, with two initial parameter guesses.
It fits four outlet areas, two pump splits, the shared upper-tank diffusion
in cm³/√s, and the shared sensor standard deviation in cm. Each candidate
starts at its equilibrium for the known initial flows.

In feedback the CD-EKF estimates all four masses and both mean inflows.
The latter use Problem 6's bias random walk, converted from per-sample
standard deviation to continuous intensity. The CasADi/IPOPT multiple-shooting
controller uses the fitted hydraulics, current setpoint and estimated mean
inflows over the 20-stage horizon. Its pump limits, fixed soft height band,
slack penalties and tracking weights match the Problem 10 linear regulator.
The two controllers replay the first paired Problem 11 seed on separate
trajectories of the nonlinear MATLAB plant. The baseline uses the analytical
offset-free linear design.

Results are written to `problem12/results/` (override with `--out`).

- `open_loop_estimator.pdf` compares the CD-EKF with hidden MATLAB heights.
  `estimator.pdf` also shows the estimated mean inflows during feedback.
- `parameter_errors.csv` reports signed and percentage errors against the
  YAML values. The approximate standard errors use the Hessian in log
  coordinates. The weak-identification flag marks a near-optimal start
  differing by over 10% within 1.92 NLL units, an approximate 95% uncertainty
  factor above 1.5, or poorly conditioned curvature or a split at its limit.
  `validation.pdf` and `validation_metrics.csv` compare held-out priors,
  prediction RMSE, and mean joint NLL.
- `trajectories.pdf` and `nmpc.mp4` show the four heights and two pumps.
  `performance.csv` gives per-tank tracking RMSE, final offset (reference
  minus height over the last 10% of samples), realized band violations and
  the maximum predicted slack. Each figure also has a PNG version.
- `identification.npz` and `closed_loop.npz` contain the numeric records,
  seeds, fit diagnostics and horizons. Each closed-loop horizon starts from
  the posterior at sample `k`. Its input column 0 is the applied flow and its
  first predicted output corresponds to sample `k+1`.

Check the records and replay the MATLAB plant with the saved pump inputs:

```sh
.venv/bin/python checks/validateProblem12.py --results problem12/results --matlab
```

The earlier standalone `part2.py`, `part3.py`, and `part4.py` exercises use
a Python inflow-random-walk simulation and its own six-parameter archive.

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
Problem 11 uses the Problem 2 additive mass diffusion. Both experiments share physical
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
