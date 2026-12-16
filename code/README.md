# Experiment code

`experiments.yaml` is the shared source for physical parameters, references,
noise, controller weights, and experiment settings. Run MATLAB commands from
the repository root and Python commands from this directory. Generated local
results go in each chapter's `results/` directory; report-ready figures are
copied to `../tex/chapters/results/problemXX/`.

## Setup

The Python project requires Python 3.12 or 3.13 and uv. The full workflow also
requires MATLAB R2026a with Control System Toolbox and Optimization Toolbox,
and Ruby with its standard YAML and JSON libraries. Install everything with:

```sh
uv sync --locked --extra matlab
```

The `matlab` extra supplies the matching MATLAB Engine. Use `uv sync --locked`
instead when only running the offline validators or Problems 8–10. These do
not require MATLAB once `problem06/mpc_models.mat` has been generated. Repeat
the full setup command before MATLAB-backed experiments, since the basic sync
omits the engine. FFmpeg is supplied by `imageio-ffmpeg`; no separate
installation is needed.

## MATLAB experiments: Problems 2–6

From the repository root in MATLAB:

```matlab
run('code/run_experiments.m')   % all five chapters
run('code/problem03/run.m')     % or one chapter
addpath('code/problem06')
exportMpcModels                 % numeric models for Python Problems 8–13
```

`common/FourTankSystem.m` defines routing, equilibrium, mass balances,
measurements, and Jacobians. `common/` also contains the three plant variants,
shared noise generation, linear models, controller design, and report export.
`problem04/identifiedModel.m` reconstructs the selected channel fit directly
from the YAML settings. Each `problemXX/run.m` saves a `result` structure in
its `results/experiment.mat` and publishes its report figures and table.

Rerun `exportMpcModels` after changing model settings. The Python experiment
loader checks its configuration stamp and stops if it is stale.

## Linear MPC: Problems 8–11

Problems 8–10 share `common/MPC.py`, which implements the stationary Kalman
filter, condensed prediction, diagonal Hessian scaling, cached unconstrained
factorization, and DAQP solves. `common/mpc_experiment.py` loads the exported
MATLAB models and builds the chapter-specific regulator.

```sh
.venv/bin/python problem08/problemformulation.py
.venv/bin/python problem09/problemformulation.py
.venv/bin/python problem10/problemformulation.py
```

Each run produces a prediction PDF, PNG, and NPZ. The four designs combine the
analytical or identified model with an ordinary or disturbance-augmented
filter. Signals are deviations from equilibrium. Problem 9 adds pump bounds;
Problem 10 adds soft level constraints with linear and quadratic penalties.

Problem 11 requires the MATLAB Engine and drives paired linear and nonlinear
plants with the same process and measurement noise:

```sh
.venv/bin/python problem11/problemformulation.py
.venv/bin/python problem11/problemformulation.py --seeds 1  # shorter campaign
.venv/bin/python problem11/oscillations.py
.venv/bin/python problem11/animation.py
```

The campaign writes per-step and per-tank metrics to
`closed_loop_metrics.csv`, aggregate figures, and representative trajectories
in `closed_loop_mpc.npz`. A NaN settling time means that the channel never
settled within the specified band; final offsets use the last 10% of a run.
The sinusoidal runner uses the configured cycle period and amplitudes and
compares the same controllers on both plants. `oscillations.py --render-only`
recreates its figures from the saved archive.

The animation runs the soft-constrained controller with reference preview and
records a complete CSV history before rendering. By default it renders all
four observer designs and exports only the analytical offset-free MP4 and
horizon frames used in the report. Use `--system 'P5 analytic + offset-free'`
for that design alone; `--help` lists plant and controller choices. The
`animate` and `snapshot` functions can render the saved CSV triple offline.

`common/closed_loop.py` uses the order **correct, regulate, apply, predict**:
the observer receives the actuator-limited flow actually applied to the plant.
Step-tracking controllers hold the current reference; the movie receives the
known future reference window.

## Nonlinear MPC: Problem 12

```sh
.venv/bin/python problem12/run.py
.venv/bin/python problem12/run.py --render-only
```

The single runner performs identification, closed-loop simulation, and figure
generation. Independent MATLAB pump-excitation records are used for training
and validation. `identification.py` fits four outlet areas, two pump splits,
flow diffusion, and sensor standard deviation by Gaussian prediction-error
minimization. `common/CDEKF.py` propagates the nonlinear mean and covariance
between measurements. `common/NMPC.py` implements CasADi/IPOPT multiple
shooting with pump bounds and soft level constraints. `feedback.py` compares
the fitted nonlinear controller with the analytical offset-free linear MPC.

The default output directory is `problem12/results/`:

- `identification.npz`: fitted parameters, training diagnostics, and seeds.
- `parameter_errors.csv`, `validation_metrics.csv`, and `validation.pdf`:
  parameter errors, held-out prediction scores, and one-step predictions.
- `closed_loop.npz`: controller trajectories, measurements, estimates, inputs,
  horizons, and solver diagnostics.
- `performance.csv`, `trajectories.pdf`, and `nmpc.mp4`: closed-loop metrics,
  levels and pump flows, and the prediction animation.

Each saved horizon starts at the corrected state for sample `k`. Its first
input is the applied flow and its first predicted level is for sample `k+1`.
`--render-only` requires both saved NPZ files and needs no MATLAB. Use `--out`
for a separate result directory; custom directories are not published to the
report.

## Economic MPC: Problem 13

```sh
.venv/bin/python problem13/run.py
.venv/bin/python problem13/run.py --render-only
```

This experiment requires `problem12/results/identification.npz`, or an
alternative archive supplied with `--parameters`. `economics.py` defines the
market clock, tariff, hydraulic energy conversion, and realized settlement.
`controllers.py` implements the condensed linear economic QP and nonlinear
multiple-shooting regulator. `experiment.py` runs both controllers and the
constant-pump baseline on matched MATLAB SDE trajectories.

The runner sweeps the configured fee multipliers, selects the first qualifying
tariff, and writes `closed_loop.npz`, `tariff_sweep.csv`, `bills.csv`, and
`arbitrage.pdf`/`.png`. Purchases use the current price; outlet generation and
realized level excursions are settled at the successor sample. Final stored
water has no terminal cash value.

## Validation

From `code/`:

```sh
.venv/bin/python checks/validateMPC.py
.venv/bin/python checks/validateProblem11.py --results problem11/results
.venv/bin/python checks/validateProblem12.py --results problem12/results --matlab
.venv/bin/python checks/validateProblem13.py --results problem13/results
.venv/bin/python checks/validateMatlabPlant.py  # after MATLAB Problems 2, 3, and 6
```

The checks cover prediction matrices, filter timing, unconstrained and
constrained solves, paired plant trajectories, nonlinear Jacobians and
covariance propagation, shooting-node timing, economic constraints, and saved
result consistency. Drop `--matlab` to check the Problem 12 archives without
replaying the plant. `--results` accepts a custom output directory.

From the repository root in MATLAB:

```matlab
addpath('code/checks')
validateQP
validateMigration(true)       % numerical checks and all Chapter 2–6 entry points
validateDiscretization(true)  % also exercises Problem 5 from root and locally
```

## Report integration

From the repository root, regenerate the YAML macros and build with pdfLaTeX:

```sh
ruby code/common/experiment_config.rb experiment-values.tex
latexmk -pdf mainReport.tex
```

The Ruby generator checks the Chapter 2–6 result stamps. Python runners publish
only the figures referenced by the report, and only when using their default
result directories. The main document is `../mainReport.tex`.
