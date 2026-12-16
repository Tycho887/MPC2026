# MPC 2026 report and experiments

MATLAB and Python implementations for the four-tank exercises, with the
accompanying LaTeX report. Experiment settings are centralized in
[`code/experiments.yaml`](code/experiments.yaml). The report uses selected,
committed figure snapshots rather than reading local result directories.

| Path | Contents |
| --- | --- |
| `code/` | Python project, MATLAB experiments, shared models, and validation checks |
| `tex/chapters/` | Report chapters, including short implementation notes |
| `tex/chapters/results/` | Figures, tables, and configuration stamps used by the report |
| `preamble/`, `ref/` | Report layout and bibliography |
| `figures/`, `gfx/` | Other report illustrations and institutional graphics |
| `documents/` | Assignment and course material |
| `tex/drafts/pre-merge/` | Historical drafts, excluded from the report build |

## Requirements and setup

The full workflow requires MATLAB with Control System Toolbox, Optimization
Toolbox, Ruby, and Python 3.12 or 3.13 with [uv](https://docs.astral.sh/uv/).
The Python environment includes DAQP, CasADi/IPOPT, plotting tools, and an MP4
encoder. The `matlab` extra provides the MATLAB Engine for MATLAB R2026a.
Install the dependencies once:

```sh
cd code
uv sync --locked --extra matlab
```

See [`code/README.md`](code/README.md) for the Python-only setup, experiment
commands, output descriptions, and the complete validation workflow.

## Reproduce the experiments

From the repository root in MATLAB, run all Chapters 2–6 or an individual
chapter. Then export the model matrices used by the Python controllers:

```matlab
run('code/run_experiments.m')
run('code/problem03/run.m')
addpath('code/problem06')
exportMpcModels
```

Each MATLAB chapter saves its numerical record in its local `results/` folder
and publishes the figures, table, and configuration stamp used by the report.
Python Chapters 8–13 are run from `code/`; for example:

```sh
.venv/bin/python problem08/problemformulation.py
.venv/bin/python problem11/problemformulation.py
.venv/bin/python problem12/run.py
.venv/bin/python problem13/run.py
```

MATLAB-backed runs require a local MATLAB installation and license. Runs with a
custom `--out` directory do not replace the report snapshots.

## Build the report

After changing `experiments.yaml`, rerun the affected MATLAB chapters, export
the models, and regenerate the report's configuration macros. From the
repository root:

```sh
ruby code/common/experiment_config.rb experiment-values.tex
latexmk -pdf mainReport.tex
```

The generator checks the configuration stamps for Chapters 2–6 and identifies
any chapter whose results need to be refreshed. `latexmkrc_disabled` is an
inactive configuration; the explicit Ruby command above is the supported way
to refresh `experiment-values.tex`.

For Overleaf, select `mainReport.tex` as the main document and use pdfLaTeX.
Copy the current generated macros and committed report assets together with
the chapter sources. Historical drafts are not included in the build.
