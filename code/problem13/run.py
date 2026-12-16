"""Run the Problem 13 MATLAB tariff sweep and compare the three weekly bills."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common.mpc_experiment import Experiment
from common.report_export import publish
from problem13.economics import Market


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def sweep(out, fit_path):
    import matlab.engine
    from problem13.experiment import simulate, summarize

    exp = Experiment()
    market = Market(exp)
    cfg = exp.settings["problem_13"]
    if not fit_path.is_file():
        raise FileNotFoundError(f"Missing Problem 12 fit at {fit_path}. Run code/problem12/run.py "
                                "or supply its identification.npz with --parameters.")
    with np.load(fit_path) as fit:
        params = fit["fitted_parameters"]
    candidates = sorted(cfg["fee_multipliers"])
    rows = []
    selected = None
    with matlab.engine.start_matlab() as engine:
        for multiplier in candidates:
            print(f"Simulating {market.T} hours at {multiplier:g}× the base fee", flush=True)
            data = simulate(engine, exp, market, params, multiplier)
            comparison = summarize(data)
            rows.extend(comparison)
            valid = all(r["bounds_ok"] and r["max_excursion_cm"] <= cfg["excursion_target_cm"]
                        and r["offpeak_L_per_hour"] > r["peak_L_per_hour"] for r in comparison[:2])
            print(f"Maximum excursions [cm]: {comparison[0]['max_excursion_cm']:.3f} linear, "
                  f"{comparison[1]['max_excursion_cm']:.3f} nonlinear", flush=True)
            if valid and selected is None:
                selected = data, comparison
    if selected is None:
        write_rows(out / "tariff_sweep.csv", rows)
        raise RuntimeError("No tested tariff qualified. Inspect tariff_sweep.csv before extending the sweep.")
    data, comparison = selected
    np.savez_compressed(out / "closed_loop.npz", **data)
    write_rows(out / "bills.csv", comparison)
    write_rows(out / "tariff_sweep.csv", rows)
    print(f"Selected {data['fee_multiplier']:g}× the base fee", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--parameters", type=Path,
                        default=HERE.parent / "problem12/results/identification.npz")
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.render_only:
        sweep(args.out, args.parameters)
    from problem13.figures import render
    render(args.out)
    if args.out.resolve() == (HERE/"results").resolve():
        for suffix in ("pdf", "png"):
            publish(13, args.out/f"arbitrage.{suffix}")


if __name__ == "__main__":
    main()
