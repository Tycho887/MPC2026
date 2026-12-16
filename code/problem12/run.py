"""Fit, control and render the Problem 12 MATLAB SDE experiment."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.report_export import publish

RESULTS = HERE / "results"


def simulate(out):
    import matlab.engine
    from common.mpc_experiment import Experiment
    from common.nonlinear_four_tank import FourTankModel
    from problem12.identification import identify, record

    exp = Experiment()
    physical = exp.settings["fourtank_constants"]
    settings = exp.settings["problem_2"]
    cfg = exp.settings["problem_12"]["pem_12_3"]
    truth = np.r_[physical["a"], physical["gamma"], settings["diffusion"], settings["sensor_sd"]]
    model = FourTankModel(exp.Ts, physical=physical)
    u0, d0 = exp.op["u"].astype(float), exp.op["d"].astype(float)
    with matlab.engine.start_matlab() as engine:
        engine.addpath(str(HERE), str(HERE.parent / "common"), nargout=0)
        records = [record(engine, cfg, u0, cfg[key+"_seed"], cfg[key+"_intervals"])
                   for key in ("train", "validation")]
        print(f"Fitting eight parameters from {records[0].y.shape[1]} MATLAB samples", flush=True)
        fit = identify(model, *records, truth, cfg["starting_points"], u0, d0)
        fit.update(train_seed=cfg["train_seed"], validation_seed=cfg["validation_seed"])
        np.savez_compressed(out / "identification.npz", **fit)
        from problem12.feedback import closed_loop
        loop = closed_loop(engine, exp, model, fit["fitted_parameters"])
        np.savez_compressed(out / "closed_loop.npz", **loop)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-only", action="store_true", help="render the two saved NPZ records offline")
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.render_only:
        simulate(args.out)
    from problem12.figures import render
    render(args.out)
    if args.out.resolve() == RESULTS.resolve():
        for name in ("validation.pdf", "trajectories.pdf"):
            publish(12, args.out/name)
    print(f"Results written to {args.out}")


if __name__ == "__main__":
    main()
