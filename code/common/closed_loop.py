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
        tube[:, j] = np.sqrt(np.maximum(np.diag(model.Cz @ P_j @ model.Cz.T), 0.0))
        P_j = model.A @ P_j @ model.A.T + Q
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
    reference = np.atleast_2d(np.asarray(reference, dtype=float))
    nz, T = reference.shape[0], reference.shape[1] - 1
    nu, ny, nx = controller.model.nu, controller.model.ny, controller.model.nx
    N, nw = controller.spec.N, controller.model.nw

    z = np.zeros((nz, T + 1))
    y = np.zeros((ny, T + 1))
    u = np.zeros((nu, T))
    x_hat = np.zeros((nx, T + 1))
    if record:
        w_hat = np.zeros((nw, T))
        innovation = np.zeros((ny, T))
        y_pred = np.zeros((ny, T))
        z_pred = np.zeros((nz, N, T))
        u_pred = np.zeros((nu, N, T))

    y_k, z_k = plant.measure()
    for k in range(T):
        z[:, k] = z_k
        y[:, k] = y_k

        controller.correct(y_k)                     # deviation + static Kalman update
        x_hat[:, k] = controller.kf.x_hat           # filtered estimate x_{k|k}
        if preview:                                 # reference window k+1..k+N
            window = reference[:, k + 1:k + 1 + N]
            if window.shape[1] < N:
                window = np.pad(window, ((0, 0), (0, N - window.shape[1])),
                                mode="edge")
            R_k = window.T.reshape(-1)              # [r(k+1); r(k+2); ...; r(k+N)]
        else:
            R_k = reference[:, k]
        u_k = controller.regulate(R_k=R_k)          # QP solve, back in physical units
        if u_limits is not None:
            u_k = np.clip(u_k, u_limits[:, 0], u_limits[:, 1])
        u[:, k] = u_k
        if record:
            w_hat[:, k] = controller.kf.w_hat
            innovation[:, k] = controller.kf.innovation
            y_pred[:, k] = controller.kf.y_pred + controller.model.y_s
            sol = controller.last_solution
            u_pred[:, :, k] = sol.U.reshape(N, nu).T + controller.model.u_s[:, None]
            z_pred[:, :, k] = sol.Z.reshape(N, nz).T + controller.model.z_s[:, None]
        controller.predict(u_k)                     # observer prior with the applied input

        y_k, z_k = plant.step(u_k)
    z[:, T] = z_k
    y[:, T] = y_k
    x_hat[:, T] = controller.kf.x_pred              # final one-step prediction

    t = np.arange(T + 1) * Ts
    result = ClosedLoopResult(t=t, z=z, y=y, u=u, r=reference, x_hat=x_hat,
                              meta=dict(meta or {}))
    if record:
        result.w_hat = w_hat
        result.innovation = innovation
        result.y_pred = y_pred
        result.z_pred = z_pred
        result.u_pred = u_pred
        for key, val in _filter_uncertainty(controller).items():
            setattr(result, key, val)
    return result


def compute_metrics(
    result: ClosedLoopResult,
    step_index: int,
    tol_rel: float = 0.05,
    tail_fraction: float = 0.1,
) -> dict:
    """Tracking-performance metrics of one closed-loop run.

    All transient metrics are relative to a reference step at ``step_index``;
    times are seconds after the step. Per output i with step size |dr_i|:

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
    post = slice(step_index, n_t)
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
