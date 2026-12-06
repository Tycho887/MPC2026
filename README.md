# NOTE FOR AGENTS

Chapter-specific notes on writing and software structure are in the `% Chapter guide` comments at the top of the corresponding `tex/chapters/ProblemN.tex` files. The shared MATLAB guidance is in [code/common/guide.md](code/common/guide.md).

# MPC 2026 report monorepo

The repository is imported directly into Overleaf. The main LaTeX document is
[mainReport.tex](mainReport.tex) at the repository root. Select it as the main
document in Overleaf and use the pdfLaTeX compiler.

| Path | Contents |
| --- | --- |
| `mainReport.tex`, `mcode.sty` | Report entry point and MATLAB listing style |
| `tex/`, `preamble/`, `ref/` | Chapters, report setup, and bibliography |
| `figures/`, `gfx/` | Report illustrations and template graphics |
| `tex/chapters/results/` | Committed figure snapshots used by the report |
| `code/` | MATLAB shared functions, problem experiments, and validation checks |
| `documents/` | Exam assignment PDF |

## Reproduce Problems 2–6

Edit [code/experiments.yaml](code/experiments.yaml). From the repository root in MATLAB, run all five chapters or a single experiment.

```matlab
run('code/run_experiments.m')
run('code/problem03/run.m')
```

MATLAB with Control System Toolbox and Ruby with its standard YAML library are required. Each run saves trajectories in the chapter’s ignored `results/experiment.mat` and publishes its figures and computed table directly to `tex/chapters/results/`. The standalone entries compute their model dependencies from the current configuration. See [the experiment interfaces](code/README.md).

To check the numerical results and the full experiment chain:

```matlab
addpath('code/checks')
validateMigration(true)
validateDiscretization(true)
```

## Build the report

From the repository root, run `latexmk -pdf mainReport.tex`. The latexmk configuration reads the YAML before pdfLaTeX runs. In Chapters 2–6, use `\ExpValue{problem_2.sensor_sd}` (or another configuration path) for experiment settings and load computed numbers from the chapter’s generated table. A configuration mismatch identifies the chapter that needs a rerun. Sync the YAML, report PDFs, tables and configuration stamps together for Overleaf.

## Migration

The merged report remains the authoritative text. Earlier problem 2 and 3 TeX
drafts are preserved in `tex/drafts/pre-merge/` for reference and are not included
in the report build. MATLAB files, existing experiment results, and the assignment
were copied from `MPC-Exam-pre-merge` without importing its nested Git repository.
The current experiments and validation checks run entirely from this repository.
