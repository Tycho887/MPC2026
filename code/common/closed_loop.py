"""Closed-loop experiment driver, performance metrics, and parallel Monte Carlo.

Generic over the MPC framework in ``common/MPC.py``: works with any
``MPCController`` and any plant exposing the ``LinearPlant`` interface
(``measure() -> (y, z)``, ``step(u) -> (y, z)`` in physical units). Kept free
of exam specifics; scenario and system wiring live in the problem scripts.

The per-sample cycle follows Lecture 7, Slide 34, through the explicit
``MPCController`` interface so the *applied* (possibly saturated) input is
what both plant and observer see:

    y_k -> deviation -> static Kalman update -> regulate (QP) -> physical u_k
    -> clip to actuator limits -> plant.step(u_k) + controller.predict(u_k)

Optional extras for visualization: ``preview=True`` feeds the regulator the
future reference window over its horizon (feedforward), and ``record=True``
captures the filter internals, the planned input/predicted output horizons,
and the stationary filter's uncertainty measures per sample.
"""
from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np


@dataclass
class ClosedLoopResult:
    """Trajectories of one closed-loop experiment (physical units)."""
    t: np.ndarray               # (T+1,) time [s]
    z: np.ndarray               # (nz, T+1) true controlled outputs
    y: np.ndarray               # (ny, T+1) measurements
    u: np.ndarray               # (nu, T) applied inputs (held per sample)
    r: np.ndarray               # (nz, T+1) reference trajectory
    x_hat: np.ndarray           # (nx, T+1) filtered state estimates (deviation coords)
    meta: dict
    # Recorded per-sample detail (only with record=True):
    w_hat: Optional[np.ndarray] = None      # (nw, T) filter disturbance estimate
    innovation: Optional[np.ndarray] = None  # (ny, T) measurement innovation
    y_pred: Optional[np.ndarray] = None     # (ny, T) one-step predicted measurement
    z_pred: Optional[np.ndarray] = None     # (nz, N, T) predicted output horizon
    u_pred: Optional[np.ndarray] = None     # (nu, N, T) planned input horizon
    sig_x: Optional[np.ndarray] = None      # (nx,) 1-sigma filtered state uncertainty
    sig_y: Optional[np.ndarray] = None      # (ny,) 1-sigma output-estimate uncertainty
    sig_innov: Optional[np.ndarray] = None  # (ny,) 1-sigma innovation std
    tube: Optional[np.ndarray] = None       # (nz, N) 1-sigma prediction band per step

    @property
    def Ts(self) -> float:
        return float(self.t[1] - self.t[0])


def _filter_uncertainty(controller) -> dict:
    """Constant uncertainty measures of the stationary Kalman filter.

    The static KF has fixed covariances, so these are computed once per run:
    the filtered-state covariance P_f = P - K_fx Re K_fx' (P and Re are the
    stationary prediction and innovation covariances), the output-estimate and
    innovation standard deviations, and the open-loop prediction ``tube`` of
    1-sigma output bands per horizon step, propagating P_f through the model
    with process noise G Rww G'.
    """
    kf, model = controller.kf, controller.model
    P_filt = kf.P - kf.K_fx @ kf.Re @ kf.K_fx.T
    P_filt = 0.5 * (P_filt + P_filt.T)
    sig_x = np.sqrt(np.maximum(np.diag(P_filt), 0.0))
    sig_y = np.sqrt(np.maximum(np.diag(model.Cz @ P_filt @ model.Cz.T), 0.0))
    sig_innov = np.sqrt(np.maximum(np.diag(kf.Re), 0.0))

    N = controller.spec.N
    Q = model.G @ model.Rww @ model.G.T
    tube = np.zeros((model.nz, N))
    P_j = P_filt
    for j in range(N):
        P_j = model.A @ P_j @ model.A.T + Q
        tube[:, j] = np.sqrt(np.maximum(np.diag(model.Cz @ P_j @ model.Cz.T), 0.0))
    return {"sig_x": sig_x, "sig_y": sig_y, "sig_innov": sig_innov, "tube": tube}


def run_closed_loop(
    controller,
    plant,
    reference: np.ndarray,
    Ts: float,
    u_limits: Optional[np.ndarray] = None,
    meta: Optional[dict] = None,
    preview: bool = False,
    record: bool = False,
) -> ClosedLoopResult:
    """Run one closed-loop experiment.

    Parameters
    ----------
    controller : MPCController
        Closed-loop MPC (holds its own static Kalman filter and regulator).
    plant : object with measure() / step(u)
        External plant in physical units (LinearPlant or nonlinear equivalent).
    reference : (nz, T+1) array
        Physical reference trajectory. By default the per-sample value is tiled
        over the prediction horizon; with ``preview=True`` the regulator
        instead receives the window reference[:, k+1:k+N+1] (edge-padded at
        the end), i.e. reference feedforward over the horizon.
    Ts : float
        Sampling time [s]; length of each held-input interval.
    u_limits : (nu, 2) array, optional
        Physical actuator bounds [min, max] clipping the applied input; the
        controller's observer is advanced with the clipped input.
    meta : dict, optional
        Free-form description stored on the result (system/plant/seed).
    preview : bool
        Pass the future reference window to the regulator (feedforward).
    record : bool
        Additionally record per-sample filter internals (w_hat, innovation,
        one-step predicted measurement), the regulator's planned input and
        predicted output horizons (physical units), and the constant
        uncertainty measures of the stationary filter (_filter_uncertainty).
    """
    return run_closed_loops([controller], plant, reference, Ts, u_limits,
                            [meta or {}], preview, record)[0]


def _trajectory(controller, reference, Ts, meta, record):
    m, N = controller.model, controller.spec.N
    samples = reference.shape[1]
    T = samples - 1
    result = ClosedLoopResult(t=np.arange(samples)*Ts, r=reference, meta=dict(meta),
                              z=np.empty((m.nz, samples)), y=np.empty((m.ny, samples)),
                              u=np.empty((m.nu, T)), x_hat=np.empty((m.nx, samples)))
    if record:
        result.w_hat = np.empty((m.nw, T))
        result.innovation = np.empty((m.ny, T))
        result.y_pred = np.empty((m.ny, T))
        result.z_pred = np.empty((m.nz, N, T))
        result.u_pred = np.empty((m.nu, N, T))
        for key, value in _filter_uncertainty(controller).items():
            setattr(result, key, value)
    return result


def run_closed_loops(controllers, plant, reference, Ts, u_limits, metadata,
                     preview=False, record=False):
    """Advance independent controllers on paired plants, one input column per run.

    SDE plants share the initial measurement and random draws. Feedback, state
    estimates and pump flows are distinct for each controller. With one controller
    the plant receives a vector as in run_closed_loop.
    """
    reference = np.atleast_2d(np.asarray(reference, dtype=float))
    T = reference.shape[1] - 1
    results = [_trajectory(c, reference, Ts, m, record)
               for c, m in zip(controllers, metadata, strict=True)]
    y, z = plant.measure()
    for k in range(T + 1):
        measurements = np.asarray(y).reshape(controllers[0].model.ny, -1)
        levels = np.asarray(z).reshape(reference.shape[0], -1)
        for i, (controller, result) in enumerate(zip(controllers, results)):
            # The initial equilibrium and sensor draw are common to every run.
            col = 0 if measurements.shape[1] == 1 else i
            result.y[:, k], result.z[:, k] = measurements[:, col], levels[:, col]
            if k == T:
                result.x_hat[:, k] = controller.kf.x_pred
                continue
            controller.correct(result.y[:, k])
            result.x_hat[:, k] = controller.kf.x_hat
            target = reference[:, k]
            N = controller.spec.N
            if preview:
                indices = np.minimum(k + np.arange(1, N + 1), T)
                target = reference[:, indices].T.ravel()
            u = controller.regulate(target)
            if u_limits is not None:
                u = np.clip(u, u_limits[:, 0], u_limits[:, 1])
            result.u[:, k] = u
            if record:
                kf, m, sol = controller.kf, controller.model, controller.last_solution
                result.w_hat[:, k] = kf.w_hat
                result.innovation[:, k] = kf.innovation
                result.y_pred[:, k] = kf.y_pred + m.y_s
                result.u_pred[:, :, k] = sol.U.reshape(N, m.nu).T + m.u_s[:, None]
                result.z_pred[:, :, k] = sol.Z.reshape(N, m.nz).T + m.z_s[:, None]
            controller.predict(u)
        if k < T:
            inputs = np.column_stack([r.u[:, k] for r in results])
            y, z = plant.step(inputs[:, 0] if len(results) == 1 else inputs)
    return results


def compute_metrics(
    result: ClosedLoopResult,
    step_index: int,
    tol_rel: float = 0.05,
    tail_fraction: float = 0.1,
    stop_index: Optional[int] = None,
) -> dict:
    """Tracking-performance metrics of one closed-loop run.

    All transient metrics are relative to a reference step at ``step_index``;
    times are seconds after the step. stop_index excludes the next reference
    step from transient metrics. The L2 error and tail offset use the full run.
    For output i with step size |dr_i|:

    - ``t_hit``:    first time z_i enters the band r_i +/- tol_rel*|dr_i|;
    - ``t_settle``: first time z_i enters that band and never leaves it again
                    (NaN if it never settles within the simulation);
    - ``overshoot``: largest excursion beyond the post-step reference in the
                    step direction [cm], and ``overshoot_rel`` in % of |dr_i|;
    - ``l2`` / ``l2_per_output``: sqrt(Ts * sum ||r_k - z_k||^2) over the whole
                    simulation [cm*sqrt(s)];
    - ``ss_offset``: mean tracking error over the last ``tail_fraction`` of
                    the run (steady-state offset per output).
    """
    t, z, r = result.t, np.atleast_2d(result.z), np.atleast_2d(result.r)
    Ts = result.Ts
    nz, n_t = z.shape
    if not 1 <= step_index < n_t:
        raise ValueError(f"step_index must be in [1, {n_t - 1}], got {step_index}")

    e = r - z                                       # (nz, T+1) tracking error
    step = r[:, step_index] - r[:, step_index - 1]  # per-output step size
    post = slice(step_index, stop_index)
    t_step = t[step_index]

    t_hit = np.full(nz, np.nan)
    t_settle = np.zeros(nz)
    overshoot = np.zeros(nz)
    overshoot_rel = np.zeros(nz)
    for i in range(nz):
        band = tol_rel * abs(step[i])
        dev = np.sign(step[i]) * (z[i, post] - r[i, post])  # signed error past the reference
        overshoot[i] = max(0.0, float(np.max(dev))) if dev.size else 0.0
        overshoot_rel[i] = 100.0 * overshoot[i] / abs(step[i]) if step[i] != 0 else 0.0
        if band == 0.0:
            t_settle[i] = np.nan
            continue
        inside = np.abs(e[i, post]) <= band
        if inside.any():
            t_hit[i] = t[step_index + int(np.argmax(inside))] - t_step
        violations = np.flatnonzero(~inside)
        if violations.size == 0:
            t_settle[i] = 0.0
        elif violations[-1] == inside.size - 1:
            t_settle[i] = np.nan                    # still outside at the end
        else:
            t_settle[i] = t[step_index + violations[-1] + 1] - t_step

    l2_per_output = np.sqrt(Ts * np.sum(e**2, axis=1))
    n_tail = max(1, int(round(tail_fraction * n_t)))
    ss_offset = np.mean(e[:, -n_tail:], axis=1)

    return {
        "t_hit": t_hit,                             # (nz,) s after the step
        "t_settle": t_settle,                       # (nz,) s after the step, NaN if never
        "overshoot": overshoot,                     # (nz,) cm beyond the reference
        "overshoot_rel": overshoot_rel,             # (nz,) % of the step size
        "l2": float(np.sqrt(Ts * np.sum(e**2))),    # scalar, cm*sqrt(s)
        "l2_per_output": l2_per_output,             # (nz,)
        "ss_offset": ss_offset,                     # (nz,) cm
    }


def run_monte_carlo(
    worker: Callable,
    configs: Sequence,
    workers: Optional[int] = None,
) -> list:
    """Map ``worker(config)`` over configs, in parallel when workers > 1.

    ``worker`` must be a module-level function returning a picklable result;
    each config should carry its own seed so runs are reproducible regardless
    of scheduling. ``workers=None`` uses all cores; ``workers=1`` runs serially
    in-process (useful for debugging and for the serial==parallel check).
    """
    if workers is None:
        workers = os.cpu_count() or 1
    if workers <= 1:
        return [worker(c) for c in configs]
    start_methods = multiprocessing.get_all_start_methods()
    ctx = multiprocessing.get_context("fork" if "fork" in start_methods else "spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        return list(pool.map(worker, configs))
