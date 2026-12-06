"""Part 12.4 — solve a bound-constrained NMPC horizon from a CD-EKF estimate."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.CDEKF import CDEKF
from common.MPC import InputConstraints
from common.NMPC import NMPC
from common.four_tank_models import PUMP_LIMITS, U0, steady_state, tracking_spec
from common.nonlinear_four_tank import FourTankModel
from common.plotting import plot_predictions
from problem12.experiment import RESULTS, TRUE_PARAMETERS, estimate, simulate


def main(parameters_path=None):
    parameters = TRUE_PARAMETERS
    prefix = RESULTS / "part4"
    if parameters_path is not None:
        with np.load(parameters_path) as archive:
            parameters = archive["fitted_parameters"]
        if parameters.shape != (6,) or not np.all(np.isfinite(parameters) & (parameters > 0)):
            raise ValueError("Expected four positive outlet areas and two positive noise levels")
        prefix = RESULTS / "part4_fitted"
    model = FourTankModel()
    seed = 2026
    data = simulate(model, 40, seed)
    filtered = estimate(CDEKF(model), data, parameters)
    x_hat = filtered.posterior[:, -1]
    spec = tracking_spec(input_constraints=InputConstraints(
        u_min=PUMP_LIMITS[:, 0] - U0, u_max=PUMP_LIMITS[:, 1] - U0))
    controller = NMPC(model, spec)
    # First move now, tracking the new level reference at nodes 1..N.
    nominal_levels = steady_state().h[:2]
    ref = nominal_levels + [4.0, 2.0]
    sol = controller.solve(x_hat[:4], x_hat[4:], data.u[:, -1], ref, parameters[:4])
    t = np.arange(spec.N + 1) * model.Ts
    setpoint = np.column_stack((nominal_levels, np.tile(ref[:, None], (1, spec.N))))
    RESULTS.mkdir(exist_ok=True)
    fig = plot_predictions(t, {"NMPC": sol.levels}, {"NMPC": sol.u}, setpoint,
                           input_bounds=PUMP_LIMITS, z_labels=["h1 [cm]", "h2 [cm]"],
                           u_labels=["F1 [cm³/s]", "F2 [cm³/s]"], save=prefix)
    import matplotlib.pyplot as plt
    plt.close(fig)
    np.savez_compressed(prefix.with_suffix(".npz"), seed=seed, t=t, x_hat=x_hat,
                        u_prev=data.u[:, -1], parameters=parameters, reference=setpoint,
                        u=sol.u, first_move=sol.first_move, mass=sol.mass, levels=sol.levels,
                        status=sol.status, max_continuity_residual=sol.max_continuity_residual)
    print(f"{sol.status}; first move [cm³/s] {sol.first_move}; "
          f"max continuity residual {sol.max_continuity_residual:.3g} g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parameters", type=Path, help="Part 3 fitted parameter NPZ")
    main(parser.parse_args().parameters)
