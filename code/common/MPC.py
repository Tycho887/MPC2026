from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple
import time
import numpy as np
from scipy.linalg import (
    LinAlgError,
    cho_factor,
    cho_solve,
    lu_factor,
    lu_solve,
    solve_discrete_are,
)
import daqp


# ===========================================================================
# 1. Block & Matrix Constructors (Lecture 7, Slides 6, 12-18)
# ===========================================================================

def lower_triangular_block_matrix(blocks) -> np.ndarray:
    """
    Lower triangular block Toeplitz matrix for rectangular (nz, nu) blocks.
    Row i is [blocks[i], blocks[i-1], ..., blocks[0], 0, ..., 0].
    Used to build Gamma from [H_1, H_2, ..., H_N].
    """
    blocks = [np.atleast_2d(np.asarray(b, dtype=float)) for b in blocks]
    nz, nu = blocks[0].shape
    k = len(blocks)
    for i, b in enumerate(blocks):
        if b.shape != (nz, nu):
            raise ValueError(f"Block {i} has shape {b.shape}, expected ({nz}, {nu})")
    rows = [
        [blocks[i - j] if j <= i else np.zeros((nz, nu)) for j in range(k)]
        for i in range(k)
    ]
    return np.block(rows)


def block_diag_repeat(W: np.ndarray, N: int) -> np.ndarray:
    """Kronecker product I_N ⊗ W (Slides 13, 14, 15, 21, 23)."""
    return np.kron(np.eye(N), np.atleast_2d(np.asarray(W, dtype=float)))


def markov_parameters(A: np.ndarray, B: np.ndarray, C: np.ndarray, N: int):
    """H_i = C A^{i-1} B for i = 1, ..., N."""
    H, M = [], np.asarray(B, dtype=float).copy()
    for _ in range(N):
        H.append(C @ M)
        M = A @ M
    return H


def phi_x_matrix(A: np.ndarray, C: np.ndarray, N: int) -> np.ndarray:
    """Phi_x = [CA; CA^2; ...; CA^N] (Slides 6, 12)."""
    M = np.asarray(A, dtype=float).copy()
    blocks = []
    for _ in range(N):
        blocks.append(C @ M)
        M = A @ M
    return np.vstack(blocks)


def phi_w_matrix(A: np.ndarray, G: np.ndarray, C: np.ndarray, N: int) -> np.ndarray:
    """Phi_w = [CG; CAG; ...; CA^{N-1}G] (Slides 6, 12)."""
    return np.vstack(markov_parameters(A, G, C, N))


def gamma_matrix(H) -> np.ndarray:
    """Gamma: lower-triangular block Toeplitz of Markov parameters (Slide 6)."""
    return lower_triangular_block_matrix(H)


def build_prediction(
    A: np.ndarray, B: np.ndarray, G: np.ndarray, C: np.ndarray, N: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return Phi_x, Phi_w, Gamma such that Z_k = Phi_x x_hat + Phi_w w_hat + Gamma U_k."""
    H = markov_parameters(A, B, C, N)
    return phi_x_matrix(A, C, N), phi_w_matrix(A, G, C, N), gamma_matrix(H)


def lambda_matrix(nu: int, N: int) -> np.ndarray:
    """
    Lambda: N*nu x N*nu, block-bidiagonal with +I on diag and -I sub-diag.
    Delta U_k = Lambda U_k - I_0 u_{k-1|k} (Slide 18).
    """
    I = np.eye(nu)
    L = np.zeros((N * nu, N * nu), dtype=float)
    for i in range(N):
        L[i * nu : (i + 1) * nu, i * nu : (i + 1) * nu] = I
        if i > 0:
            L[i * nu : (i + 1) * nu, (i - 1) * nu : i * nu] = -I
    return L


def i0_matrix(nu: int, N: int) -> np.ndarray:
    """I_0 = [I; 0; ...; 0] : N*nu x nu (Slides 18, 32)."""
    I0 = np.zeros((N * nu, nu), dtype=float)
    I0[:nu, :] = np.eye(nu)
    return I0


def hz_matrix(Gamma: np.ndarray, Wz: np.ndarray, N: int) -> np.ndarray:
    """H_z = (Wz_bar Gamma)' (Wz_bar Gamma) (Slide 13)."""
    Wz_bar = block_diag_repeat(Wz, N)
    M = Wz_bar @ Gamma
    return M.T @ M


def mz_matrix(Gamma: np.ndarray, Wz: np.ndarray, N: int) -> np.ndarray:
    """M_z = -(Wz_bar Gamma)' Wz_bar, g_z = M_z c_k (Slide 13)."""
    Wz_bar = block_diag_repeat(Wz, N)
    return -(Wz_bar @ Gamma).T @ Wz_bar


def hu_matrix(Wu: np.ndarray, N: int) -> np.ndarray:
    """H_u = Wu_bar' Wu_bar (Slide 14)."""
    Wu_bar = block_diag_repeat(Wu, N)
    return Wu_bar.T @ Wu_bar


def mu_matrix(Wu: np.ndarray, N: int) -> np.ndarray:
    """M_u = -H_u (Slide 14)."""
    return -hu_matrix(Wu, N)


def hdu_matrix(Wdu: np.ndarray, Lambda: np.ndarray, N: int) -> np.ndarray:
    """H_du = (Wdu_bar Lambda)' (Wdu_bar Lambda) (Slide 15)."""
    Wdu_bar = block_diag_repeat(Wdu, N)
    M = Wdu_bar @ Lambda
    return M.T @ M


def mdu_matrix(
    Wdu: np.ndarray, Lambda: np.ndarray, I0: np.ndarray, N: int
) -> np.ndarray:
    """M_du = -(Wdu_bar Lambda)' Wdu_bar I_0 (Slide 15)."""
    Wdu_bar = block_diag_repeat(Wdu, N)
    return -(Wdu_bar @ Lambda).T @ (Wdu_bar @ I0)


def _tile_horizon(vec: np.ndarray, dim_per_step: int, N: int) -> np.ndarray:
    """Broadcast a single-step vector (dim,) to (N*dim,) or validate an existing (N*dim,) vector."""
    arr = np.asarray(vec, dtype=float).reshape(-1)
    if arr.size == dim_per_step:
        return np.tile(arr, N)
    if arr.size == N * dim_per_step:
        return arr
    raise ValueError(
        f"Expected vector of size {dim_per_step} or {N * dim_per_step}, got {arr.size}"
    )


# ===========================================================================
# 2. Model & Regulator Specification Dataclasses
# ===========================================================================

@dataclass
class NormalForm:
    """
    Linear stochastic state-space model in deviation variables (Lecture 7, Slide 2):
        x_{k+1} = A x_k + B u_k + G w_k
        y_k     = Cy x_k + v_k
        z_k     = Cz x_k
        [w_k; v_k] ~ N(0, [[Rww, Rwv], [Rwv', Rvv]])

    Optional steady-state operating points (x_s, u_s, y_s, z_s) define the
    mapping between physical and deviation variables (Slide 34).
    """
    A: np.ndarray
    B: np.ndarray
    Cy: np.ndarray
    Cz: np.ndarray
    G: np.ndarray
    Rww: Optional[np.ndarray] = None
    Rvv: Optional[np.ndarray] = None
    Rwv: Optional[np.ndarray] = None
    x_s: Optional[np.ndarray] = None
    u_s: Optional[np.ndarray] = None
    y_s: Optional[np.ndarray] = None
    z_s: Optional[np.ndarray] = None

    def __post_init__(self):
        self.A = np.atleast_2d(np.asarray(self.A, dtype=float))
        self.B = np.atleast_2d(np.asarray(self.B, dtype=float))
        self.Cy = np.atleast_2d(np.asarray(self.Cy, dtype=float))
        self.Cz = np.atleast_2d(np.asarray(self.Cz, dtype=float))
        self.G = np.atleast_2d(np.asarray(self.G, dtype=float))

        if self.A.shape != (self.nx, self.nx):
            raise ValueError(f"A must be square, got {self.A.shape}")
        if self.B.shape[0] != self.nx:
            raise ValueError(f"B must have {self.nx} rows, got {self.B.shape}")
        if self.Cy.shape[1] != self.nx:
            raise ValueError(f"Cy must have {self.nx} columns, got {self.Cy.shape}")
        if self.Cz.shape[1] != self.nx:
            raise ValueError(f"Cz must have {self.nx} columns, got {self.Cz.shape}")
        if self.G.shape[0] != self.nx:
            raise ValueError(f"G must have {self.nx} rows, got {self.G.shape}")

        if self.Rww is not None:
            self.Rww = np.atleast_2d(np.asarray(self.Rww, dtype=float))
            if self.Rww.shape != (self.nw, self.nw):
                raise ValueError(f"Rww must have shape ({self.nw}, {self.nw}), got {self.Rww.shape}")
        if self.Rvv is not None:
            self.Rvv = np.atleast_2d(np.asarray(self.Rvv, dtype=float))
            if self.Rvv.shape != (self.ny, self.ny):
                raise ValueError(f"Rvv must have shape ({self.ny}, {self.ny}), got {self.Rvv.shape}")
        if self.Rwv is not None:
            self.Rwv = np.atleast_2d(np.asarray(self.Rwv, dtype=float))
            if self.Rwv.shape != (self.nw, self.ny):
                raise ValueError(f"Rwv must have shape ({self.nw}, {self.ny}), got {self.Rwv.shape}")

        self.x_s = np.zeros(self.nx) if self.x_s is None else np.asarray(self.x_s, dtype=float).reshape(self.nx)
        self.u_s = np.zeros(self.nu) if self.u_s is None else np.asarray(self.u_s, dtype=float).reshape(self.nu)
        self.y_s = np.zeros(self.ny) if self.y_s is None else np.asarray(self.y_s, dtype=float).reshape(self.ny)
        self.z_s = np.zeros(self.nz) if self.z_s is None else np.asarray(self.z_s, dtype=float).reshape(self.nz)

    @property
    def nx(self) -> int:
        return self.A.shape[0]

    @property
    def nu(self) -> int:
        return self.B.shape[1]

    @property
    def ny(self) -> int:
        return self.Cy.shape[0]

    @property
    def nz(self) -> int:
        return self.Cz.shape[0]

    @property
    def nw(self) -> int:
        return self.G.shape[1]


@dataclass
class InputConstraints:
    u_min: np.ndarray                    # (nu,) or (N*nu,) in deviation coords
    u_max: np.ndarray                    # (nu,) or (N*nu,) in deviation coords
    du_min: Optional[np.ndarray] = None  # (nu,) or (N*nu,)
    du_max: Optional[np.ndarray] = None  # (nu,) or (N*nu,)


@dataclass
class SoftOutputConstraint:
    r_min: np.ndarray     # (nz,) or (N*nz,) deviation bound (or offset from R_k if relative)
    r_max: np.ndarray     # (nz,) or (N*nz,) deviation bound (or offset from R_k if relative)
    lower_l2: np.ndarray  # W_{s,2} : (nz, nz)
    lower_l1: np.ndarray  # W_{s,1} : (nz, nz)
    upper_l2: np.ndarray  # W_{t,2} : (nz, nz)
    upper_l1: np.ndarray  # W_{t,1} : (nz, nz)
    relative_to_reference: bool = False

    @classmethod
    def deadzone(
        cls,
        gamma: np.ndarray,
        weight_l2: np.ndarray,
        weight_l1: Optional[np.ndarray] = None,
    ) -> SoftOutputConstraint:
        """
        Symmetric dead zone around the reference trajectory R_k:
            R_k - gamma <= Z_k <= R_k + gamma
        Use weight_l2 = chol(S_e) (or sqrt(S_e) for diagonal S_e) and
        weight_l1 = None for the pure l2 dead zone in Soft MPC.
        """
        g = np.asarray(gamma, dtype=float).reshape(-1)
        if np.any(g < 0):
            raise ValueError("Dead-zone half-width gamma must be non-negative.")
        w2 = np.atleast_2d(np.asarray(weight_l2, dtype=float))
        w1 = (
            np.zeros_like(w2)
            if weight_l1 is None
            else np.atleast_2d(np.asarray(weight_l1, dtype=float))
        )
        return cls(
            r_min=-g,
            r_max=g,
            lower_l2=w2,
            lower_l1=w1,
            upper_l2=w2,
            upper_l1=w1,
            relative_to_reference=True,
        )

@dataclass
class RegulatorSpec:
    """Horizon, weighting matrices, and constraints for the MPC regulator (Slides 8-10)."""
    N: int
    Wz: np.ndarray
    Wu: np.ndarray
    Wdu: np.ndarray
    input_constraints: Optional[InputConstraints] = None
    soft_output_constraints: Optional[SoftOutputConstraint] = None

    def __post_init__(self):
        self.Wz = np.atleast_2d(np.asarray(self.Wz, dtype=float))
        self.Wu = np.atleast_2d(np.asarray(self.Wu, dtype=float))
        self.Wdu = np.atleast_2d(np.asarray(self.Wdu, dtype=float))


# ===========================================================================
# 3. Stationary Kalman Filter (Lecture 7, Slides 4-5)
# ===========================================================================

def _dare_residual(
    A: np.ndarray, Cy: np.ndarray, Q: np.ndarray, Rvv: np.ndarray, S: np.ndarray, P: np.ndarray
) -> float:
    Re = Cy @ P @ Cy.T + Rvv
    M = A @ P @ Cy.T + S
    P_rhs = A @ P @ A.T + Q - M @ np.linalg.solve(Re, M.T)
    return float(np.max(np.abs(P - P_rhs)))


def _solve_dare_iterative(
    A: np.ndarray,
    Cy: np.ndarray,
    Q: np.ndarray,
    Rvv: np.ndarray,
    S: np.ndarray,
    tol: float = 1e-12,
    max_iter: int = 10_000,
) -> np.ndarray:
    """
    Fixed-point Riccati iteration starting from P_0 = 0.
    Handles innovation-form models (where P = 0 is the exact stabilizing solution)
    that direct DARE solvers may fail to locate (Slide 4).
    """
    nx = A.shape[0]
    P = np.zeros((nx, nx), dtype=float)
    for _ in range(max_iter):
        Re = Cy @ P @ Cy.T + Rvv
        M = A @ P @ Cy.T + S
        P_next = A @ P @ A.T + Q - M @ np.linalg.solve(Re, M.T)
        P_next = 0.5 * (P_next + P_next.T)
        if np.max(np.abs(P_next - P)) < tol:
            return P_next
        P = P_next
    raise RuntimeError(f"Iterative DARE did not converge within {max_iter} iterations.")


class StationaryKalmanFilter:
    """
    Static (steady-state) Kalman Filter designed from a NormalForm model (Slides 4-5).

    Solves the DARE for the one-step prediction error covariance P:
        P = A P A' + G Rww G' - (A P Cy' + G Rwv)(Cy P Cy' + Rvv)^{-1}(A P Cy' + G Rwv)'
    and computes:
        Re  = Cy P Cy' + Rvv
        Kfx = P Cy' Re^{-1}
        Kfw = Rwv Re^{-1}
    """

    def __init__(
        self,
        model: NormalForm,
        method: str = "dare",
        x0: Optional[np.ndarray] = None,
        tol: float = 1e-12,
        max_iter: int = 10_000,
    ):
        if model.Rww is None or model.Rvv is None:
            raise ValueError(
                "NormalForm must define Rww and Rvv to construct a StationaryKalmanFilter."
            )

        self.model = model
        self.A = model.A
        self.B = model.B
        self.Cy = model.Cy
        self.G = model.G

        Rww = model.Rww
        Rvv = model.Rvv
        Rwv = np.zeros((model.nw, model.ny), dtype=float) if model.Rwv is None else model.Rwv

        Q = self.G @ Rww @ self.G.T
        Q = 0.5 * (Q + Q.T)
        S = self.G @ Rwv

        if method == "dare":
            try:
                P = solve_discrete_are(self.A.T, self.Cy.T, Q, Rvv, s=S)
                P = 0.5 * (P + P.T)
                min_eig = float(np.min(np.linalg.eigvalsh(P)))
                if min_eig < -1e-8 or _dare_residual(self.A, self.Cy, Q, Rvv, S, P) > 1e-6:
                    P = _solve_dare_iterative(self.A, self.Cy, Q, Rvv, S, tol=tol, max_iter=max_iter)
            except LinAlgError:
                P = _solve_dare_iterative(self.A, self.Cy, Q, Rvv, S, tol=tol, max_iter=max_iter)
        elif method == "iterate":
            P = _solve_dare_iterative(self.A, self.Cy, Q, Rvv, S, tol=tol, max_iter=max_iter)
        else:
            raise ValueError(f"Unknown DARE method '{method}'. Expected 'dare' or 'iterate'.")

        self.P = P
        Re = self.Cy @ self.P @ self.Cy.T + Rvv
        self.Re = 0.5 * (Re + Re.T)

        # Solve Re K' = (P Cy')' and Re Kfw' = Rwv' instead of inverting Re explicitly
        self.K_fx = np.linalg.solve(self.Re, self.Cy @ self.P.T).T
        self.K_fw = np.linalg.solve(self.Re, Rwv.T).T
        # One-step predictor gain L = A Kfx + G Kfw (observer poles = eig(A - L Cy))
        self.L = self.A @ self.K_fx + self.G @ self.K_fw

        self.reset(x0)

    def reset(self, x0: Optional[np.ndarray] = None):
        """Reset prior/posterior estimates to x0 (in deviation coordinates)."""
        x_init = (
            np.zeros(self.model.nx, dtype=float)
            if x0 is None
            else np.asarray(x0, dtype=float).reshape(self.model.nx).copy()
        )
        self.x_pred = x_init.copy()       # \hat{x}_{k|k-1}
        self.x_hat = x_init.copy()        # \hat{x}_{k|k}
        self.w_hat = np.zeros(self.model.nw, dtype=float)  # \hat{w}_{k|k}
        self.y_pred = self.Cy @ self.x_pred
        self.innovation = np.zeros(self.model.ny, dtype=float)

    def predict(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Time update (Slide 5, Steps 1-2):
            x_{k|k-1} = A x_{k-1|k-1} + B u_{k-1} + G w_{k-1|k-1}
            y_{k|k-1} = Cy x_{k|k-1}
        """
        u_vec = np.asarray(u, dtype=float).reshape(self.model.nu)
        self.x_pred = self.A @ self.x_hat + self.B @ u_vec + self.G @ self.w_hat
        self.y_pred = self.Cy @ self.x_pred
        return self.x_pred.copy(), self.y_pred.copy()

    def correct(self, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Measurement update (Slide 5, Steps 3-5):
            e_k     = y_k - Cy x_{k|k-1}
            x_{k|k} = x_{k|k-1} + K_fx e_k
            w_{k|k} = K_fw e_k
        """
        y_vec = np.asarray(y, dtype=float).reshape(self.model.ny)
        self.y_pred = self.Cy @ self.x_pred
        self.innovation = y_vec - self.y_pred
        self.x_hat = self.x_pred + self.K_fx @ self.innovation
        self.w_hat = self.K_fw @ self.innovation
        return self.x_hat.copy(), self.w_hat.copy(), self.innovation.copy()

    def filter(self, u_prev: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Single-step Slide 5 interface: time update with u_{k-1}, then measurement update with y_k."""
        self.predict(u_prev)
        x_hat, w_hat, _ = self.correct(y)
        return x_hat, w_hat


# ===========================================================================
# 4. Mutable Quadratic Program with Preconditioning & Fast RHS Updates
# ===========================================================================

@dataclass
class QuadraticProgram:
    """
    Mutable QP representation (Lecture 7, Slide 33):
        min_x  0.5 x' H x + g' x + rho
        s.t.   l <= x <= u
               bl <= A x <= bu
    """
    H: np.ndarray
    g: np.ndarray
    rho: float = 0.0
    l: Optional[np.ndarray] = None
    u: Optional[np.ndarray] = None
    A: Optional[np.ndarray] = None
    bl: Optional[np.ndarray] = None
    bu: Optional[np.ndarray] = None
    var_blocks: Dict[str, slice] = field(default_factory=dict)
    constraint_blocks: Dict[str, slice] = field(default_factory=dict)
    _cache: Dict[str, object] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.H = np.atleast_2d(np.asarray(self.H, dtype=float))
        self.g = np.asarray(self.g, dtype=float).reshape(-1)
        self.rho = float(np.squeeze(self.rho))
        n = self.H.shape[0]

        if self.H.shape != (n, n):
            raise ValueError(f"H must be square, got {self.H.shape}")
        if self.g.shape != (n,):
            raise ValueError(f"g has length {self.g.shape[0]}, expected {n}")

        self.l = np.full(n, -np.inf) if self.l is None else np.asarray(self.l, dtype=float).reshape(n)
        self.u = np.full(n, np.inf) if self.u is None else np.asarray(self.u, dtype=float).reshape(n)

        if self.A is None:
            self.A = np.zeros((0, n), dtype=float)
            self.bl = np.zeros(0, dtype=float)
            self.bu = np.zeros(0, dtype=float)
        else:
            self.A = np.atleast_2d(np.asarray(self.A, dtype=float))
            m = self.A.shape[0]
            if self.A.shape[1] != n:
                raise ValueError(f"A has {self.A.shape[1]} columns, expected {n}")
            self.bl = np.asarray(self.bl, dtype=float).reshape(m)
            self.bu = np.asarray(self.bu, dtype=float).reshape(m)

        if not self.var_blocks:
            self.var_blocks = {"U": slice(0, n)}

    @property
    def n_vars(self) -> int:
        return self.H.shape[0]

    @property
    def n_constraints(self) -> int:
        return self.A.shape[0]

    def invalidate_cache(self):
        self._cache.clear()

    def __add__(self, other: QuadraticProgram) -> QuadraticProgram:
        if self.n_vars != other.n_vars:
            raise ValueError(
                f"Cannot add QPs of different dimensions ({self.n_vars} vs {other.n_vars}). "
                "Use extend_variables() to append slack variables."
            )

        m_self = self.n_constraints
        merged_constraints = dict(self.constraint_blocks)
        for name, sl in other.constraint_blocks.items():
            key = name if name not in merged_constraints else f"{name}_2"
            merged_constraints[key] = slice(sl.start + m_self, sl.stop + m_self)

        return QuadraticProgram(
            H=self.H + other.H,
            g=self.g + other.g,
            rho=self.rho + other.rho,
            l=np.maximum(self.l, other.l),
            u=np.minimum(self.u, other.u),
            A=np.vstack([self.A, other.A]),
            bl=np.concatenate([self.bl, other.bl]),
            bu=np.concatenate([self.bu, other.bu]),
            var_blocks=dict(self.var_blocks),
            constraint_blocks=merged_constraints,
        )

    def add_objective(self, H_add: np.ndarray, g_add: np.ndarray, rho_add: float = 0.0):
        self.H = self.H + np.asarray(H_add, dtype=float)
        self.g = self.g + np.asarray(g_add, dtype=float).reshape(self.n_vars)
        self.rho += float(np.squeeze(rho_add))
        self.invalidate_cache()

    def extend_variables(
        self,
        name: str,
        H_block: np.ndarray,
        g_block: np.ndarray,
        l_block: Optional[np.ndarray] = None,
        u_block: Optional[np.ndarray] = None,
    ) -> slice:
        H_block = np.atleast_2d(np.asarray(H_block, dtype=float))
        n_old = self.n_vars
        n_new = H_block.shape[0]
        sl = slice(n_old, n_old + n_new)

        self.H = np.block([
            [self.H, np.zeros((n_old, n_new))],
            [np.zeros((n_new, n_old)), H_block],
        ])
        self.g = np.concatenate([self.g, np.asarray(g_block, dtype=float).reshape(n_new)])
        self.l = np.concatenate([
            self.l,
            np.full(n_new, -np.inf) if l_block is None else np.asarray(l_block, dtype=float).reshape(n_new),
        ])
        self.u = np.concatenate([
            self.u,
            np.full(n_new, np.inf) if u_block is None else np.asarray(u_block, dtype=float).reshape(n_new),
        ])
        self.A = np.hstack([self.A, np.zeros((self.n_constraints, n_new), dtype=float)])

        self.var_blocks[name] = sl
        self.invalidate_cache()
        return sl

    def set_bounds(self, var_name: str, l_new: np.ndarray, u_new: np.ndarray):
        sl = self.var_blocks[var_name]
        self.l[sl] = np.asarray(l_new, dtype=float).reshape(-1)
        self.u[sl] = np.asarray(u_new, dtype=float).reshape(-1)
        self.invalidate_cache()

    def clear_bounds(self, var_name: Optional[str] = None):
        if var_name is None:
            self.l[:] = -np.inf
            self.u[:] = np.inf
        else:
            sl = self.var_blocks[var_name]
            self.l[sl] = -np.inf
            self.u[sl] = np.inf
        self.invalidate_cache()

    def add_constraint(
        self,
        name: str,
        A_rows: np.ndarray,
        bl_rows: np.ndarray,
        bu_rows: Optional[np.ndarray] = None,
    ):
        if name in self.constraint_blocks:
            self.drop_constraint(name)

        A_rows = np.atleast_2d(np.asarray(A_rows, dtype=float))
        if A_rows.shape[1] != self.n_vars:
            raise ValueError(f"A_rows has {A_rows.shape[1]} columns, expected {self.n_vars}")

        m_add = A_rows.shape[0]
        bl_rows = np.asarray(bl_rows, dtype=float).reshape(m_add)
        bu_rows = bl_rows.copy() if bu_rows is None else np.asarray(bu_rows, dtype=float).reshape(m_add)

        m_old = self.n_constraints
        self.A = np.vstack([self.A, A_rows])
        self.bl = np.concatenate([self.bl, bl_rows])
        self.bu = np.concatenate([self.bu, bu_rows])
        self.constraint_blocks[name] = slice(m_old, m_old + m_add)
        self.invalidate_cache()

    def drop_constraint(self, name: str):
        if name not in self.constraint_blocks:
            raise KeyError(f"Constraint block '{name}' not found.")
        sl = self.constraint_blocks.pop(name)
        n_removed = sl.stop - sl.start

        keep = np.ones(self.n_constraints, dtype=bool)
        keep[sl] = False
        self.A = self.A[keep]
        self.bl = self.bl[keep]
        self.bu = self.bu[keep]

        for k, v in self.constraint_blocks.items():
            if v.start >= sl.stop:
                self.constraint_blocks[k] = slice(v.start - n_removed, v.stop - n_removed)
        self.invalidate_cache()

    def precondition(self, reg: float = 1e-9) -> QuadraticProgram:
        """
        Precondition the QP via diagonal equilibration (Jacobi scaling) and
        pre-factorize the Hessian or KKT system according to the constraint regime.
        """
        H_sym = 0.5 * (self.H + self.H.T)
        min_eig = float(np.min(np.linalg.eigvalsh(H_sym)))
        if min_eig < reg:
            H_sym = H_sym + (reg - min_eig) * np.eye(self.n_vars)
        self.H = H_sym

        diag_H = np.diag(self.H)
        d = 1.0 / np.sqrt(np.maximum(diag_H, 1e-8))

        H_tilde = (d[:, None] * self.H) * d[None, :]
        g_tilde = d * self.g
        l_tilde = self.l / d
        u_tilde = self.u / d

        if self.n_constraints > 0:
            A_tilde = self.A * d[None, :]
            row_norms = np.maximum(np.linalg.norm(A_tilde, ord=np.inf, axis=1), 1e-8)
            A_tilde = A_tilde / row_norms[:, None]
            bl_tilde = self.bl / row_norms
            bu_tilde = self.bu / row_norms
        else:
            A_tilde = self.A.copy()
            row_norms = np.ones(0, dtype=float)
            bl_tilde = self.bl.copy()
            bu_tilde = self.bu.copy()

        has_box = bool(np.any(np.isfinite(l_tilde)) or np.any(np.isfinite(u_tilde)))
        is_eq_only = (
            (not has_box)
            and (self.n_constraints > 0)
            and bool(np.allclose(bl_tilde, bu_tilde, atol=1e-12))
        )

        cache: Dict[str, object] = {
            "d": d,
            "row_norms": row_norms,
            "H_tilde": H_tilde,
            "g_tilde": g_tilde,
            "l_tilde": l_tilde,
            "u_tilde": u_tilde,
            "A_tilde": A_tilde,
            "bl_tilde": bl_tilde,
            "bu_tilde": bu_tilde,
        }

        if not has_box and self.n_constraints == 0:
            cache["regime"] = "unconstrained"
            cache["cho"] = cho_factor(H_tilde, lower=True)
        elif is_eq_only:
            cache["regime"] = "equality"
            m = self.n_constraints
            kkt = np.block([
                [H_tilde, A_tilde.T],
                [A_tilde, np.zeros((m, m))],
            ])
            cache["kkt_lu"] = lu_factor(kkt)
        else:
            cache["regime"] = "inequality"
            H_d = np.ascontiguousarray(H_tilde, dtype=np.float64)
            f_d = np.ascontiguousarray(g_tilde, dtype=np.float64)
            A_d = np.ascontiguousarray(A_tilde, dtype=np.float64)
            bupper = np.ascontiguousarray(np.concatenate([u_tilde, bu_tilde]), dtype=np.float64)
            blower = np.ascontiguousarray(np.concatenate([l_tilde, bl_tilde]), dtype=np.float64)
            cache["daqp_data"] = (H_d, f_d, A_d, bupper, blower)

        self._cache = cache
        return self

    def sync_cache_rhs(self):
        """
        Fast online update: refresh scaled g, l, u, bl, bu inside the preconditioned
        cache without re-factorizing H, A, Cholesky, or KKT matrices.
        Assumes the constraint structure/regime has not changed.
        """
        if not self._cache:
            self.precondition()
            return

        c = self._cache
        d = c["d"]
        row_norms = c["row_norms"]

        c["g_tilde"] = d * self.g
        c["l_tilde"] = self.l / d
        c["u_tilde"] = self.u / d

        if self.n_constraints > 0:
            c["bl_tilde"] = self.bl / row_norms
            c["bu_tilde"] = self.bu / row_norms

        if c["regime"] == "inequality":
            H_d, _, A_d, _, _ = c["daqp_data"]
            f_d = np.ascontiguousarray(c["g_tilde"], dtype=np.float64)
            bupper = np.ascontiguousarray(
                np.concatenate([c["u_tilde"], c["bu_tilde"]]), dtype=np.float64
            )
            blower = np.ascontiguousarray(
                np.concatenate([c["l_tilde"], c["bl_tilde"]]), dtype=np.float64
            )
            c["daqp_data"] = (H_d, f_d, A_d, bupper, blower)

    def solve(self) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Solve the QP using the preconditioned regime path and recover primal x."""
        if not self._cache:
            self.precondition()

        c = self._cache
        d = c["d"]
        regime = c["regime"]

        if regime == "unconstrained":
            x_tilde = cho_solve(c["cho"], -c["g_tilde"])

        elif regime == "equality":
            rhs = np.concatenate([-c["g_tilde"], c["bl_tilde"]])
            sol = lu_solve(c["kkt_lu"], rhs)
            x_tilde = sol[: self.n_vars]

        else:
            H_d, f_d, A_d, bupper, blower = c["daqp_data"]
            sense = np.zeros(bupper.shape[0], dtype=np.int32)
            x_tilde, _, exitflag, info = daqp.solve(H_d, f_d, A_d, bupper, blower, sense)
            if exitflag < 1:
                raise RuntimeError(f"DAQP solve failed (exitflag={exitflag}): {info}")

        x = d * x_tilde
        sol_blocks = {name: x[sl] for name, sl in self.var_blocks.items()}
        return x, sol_blocks

    def inspect(self, show_matrices: bool = True) -> str:
        cond = np.linalg.cond(self.H) if self.n_vars > 0 else 0.0
        cond_pre = (
            f", cond(H_tilde)={np.linalg.cond(self._cache['H_tilde']):.2e}, regime={self._cache['regime']}"
            if self._cache
            else ""
        )
        lines = [
            f"QuadraticProgram(n_vars={self.n_vars}, n_constraints={self.n_constraints}, "
            f"cond(H)={cond:.2e}{cond_pre})",
            f"  Variables:   {self.var_blocks}",
            f"  Constraints: {self.constraint_blocks}",
        ]
        if show_matrices:
            lines.extend([
                f"  H =\n{np.array2string(self.H, precision=4, suppress_small=True)}",
                f"  g = {np.array2string(self.g, precision=4, suppress_small=True)}",
                f"  rho = {self.rho:.4f}",
                f"  l = {np.array2string(self.l, precision=4, suppress_small=True)}",
                f"  u = {np.array2string(self.u, precision=4, suppress_small=True)}",
            ])
            if self.n_constraints > 0:
                lines.extend([
                    f"  A =\n{np.array2string(self.A, precision=4, suppress_small=True)}",
                    f"  bl = {np.array2string(self.bl, precision=4, suppress_small=True)}",
                    f"  bu = {np.array2string(self.bu, precision=4, suppress_small=True)}",
                ])
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.inspect(show_matrices=True)


# ===========================================================================
# 5. Precomputed Condensed MPC Regulator (Lecture 7, Slides 12-33)
# ===========================================================================

@dataclass
class RegulatorSolution:
    u0: np.ndarray                      # First control move (nu,) in deviation coords
    U: np.ndarray                       # Full control horizon (N*nu,)
    Z: np.ndarray                       # Predicted output horizon (N*nz,)
    blocks: Dict[str, np.ndarray]       # All QP primal blocks (U, and optionally S, T)


def build_qp(
    model: NormalForm,
    spec: RegulatorSpec,
    x_hat: Optional[np.ndarray] = None,
    w_hat: Optional[np.ndarray] = None,
    u_prev: Optional[np.ndarray] = None,
    R_k: Optional[np.ndarray] = None,
    U_bar: Optional[np.ndarray] = None,
) -> QuadraticProgram:
    """One-shot builder returning a QuadraticProgram for a given state/reference."""
    reg = MPCRegulator(model, spec, precondition=False)
    reg.update_qp(x_hat=x_hat, w_hat=w_hat, u_prev=u_prev, R_k=R_k, U_bar=U_bar)
    return reg.qp


class CondensedHorizon:
    """Shared output predictions, actuator bounds and soft-output rows."""
    def __init__(self, model: NormalForm, N: int):
        self.model = model
        self.N = N
        nu = model.nu
        # Prediction & difference matrices
        self.Phi_x, self.Phi_w, self.Gamma = build_prediction(
            model.A, model.B, model.G, model.Cz, N
        )
        self.Lambda = lambda_matrix(nu, N)
        self.I0 = i0_matrix(nu, N)

    def add_constraints(self, qp, ic: Optional[InputConstraints], sc: Optional[SoftOutputConstraint]):
        N, nu, nz = self.N, self.model.nu, self.model.nz
        # Input bounds & rate constraints
        self._du_min: Optional[np.ndarray] = None
        self._du_max: Optional[np.ndarray] = None
        if ic is not None:
            u_min = _tile_horizon(ic.u_min, nu, N)
            u_max = _tile_horizon(ic.u_max, nu, N)
            qp.set_bounds("U", u_min, u_max)

            if ic.du_min is not None and ic.du_max is not None:
                self._du_min = _tile_horizon(ic.du_min, nu, N)
                self._du_max = _tile_horizon(ic.du_max, nu, N)
                qp.add_constraint("input_rate", self.Lambda, self._du_min.copy(), self._du_max.copy())

        # Soft output constraints with slack vectors S_k, T_k >= 0
        self._r_min: Optional[np.ndarray] = None
        self._r_max: Optional[np.ndarray] = None
        self._soft_relative = False
        if sc is not None:
            self._r_min = _tile_horizon(sc.r_min, nz, N)
            self._r_max = _tile_horizon(sc.r_max, nz, N)
            self._soft_relative = sc.relative_to_reference
            e = np.ones(N * nz)

            Ws2_bar = block_diag_repeat(sc.lower_l2, N)
            Ws1_bar = block_diag_repeat(sc.lower_l1, N)
            qp.extend_variables(
                "S", Ws2_bar.T @ Ws2_bar, Ws1_bar.T @ e,
                l_block=np.zeros(N * nz), u_block=np.full(N * nz, np.inf),
            )

            Wt2_bar = block_diag_repeat(sc.upper_l2, N)
            Wt1_bar = block_diag_repeat(sc.upper_l1, N)
            qp.extend_variables(
                "T", Wt2_bar.T @ Wt2_bar, Wt1_bar.T @ e,
                l_block=np.zeros(N * nz), u_block=np.full(N * nz, np.inf),
            )

            n_tot = qp.n_vars
            A_low = np.zeros((N * nz, n_tot))
            A_low[:, qp.var_blocks["U"]] = self.Gamma
            A_low[:, qp.var_blocks["S"]] = np.eye(N * nz)
            qp.add_constraint("soft_output_lower", A_low, self._r_min.copy(), np.full(N * nz, np.inf))

            A_high = np.zeros((N * nz, n_tot))
            A_high[:, qp.var_blocks["U"]] = self.Gamma
            A_high[:, qp.var_blocks["T"]] = -np.eye(N * nz)
            qp.add_constraint("soft_output_upper", A_high, np.full(N * nz, -np.inf), self._r_max.copy())

    def update_bounds(self, qp, b_k, u_prev, reference=0.0):
        # Update rate-of-movement bounds
        if "input_rate" in qp.constraint_blocks:
            sl = qp.constraint_blocks["input_rate"]
            shift = self.I0 @ u_prev
            qp.bl[sl] = self._du_min + shift
            qp.bu[sl] = self._du_max + shift

        # Update soft output bounds (absolute bands, or offsets from R_k when relative)
        soft_base = reference if self._soft_relative else 0.0
        if "soft_output_lower" in qp.constraint_blocks:
            sl_low = qp.constraint_blocks["soft_output_lower"]
            qp.bl[sl_low] = self._r_min + soft_base - b_k
        if "soft_output_upper" in qp.constraint_blocks:
            sl_high = qp.constraint_blocks["soft_output_upper"]
            qp.bu[sl_high] = self._r_max + soft_base - b_k


class MPCRegulator(CondensedHorizon):
    """
    Condensed finite-horizon LQ/MPC regulator (Slides 12-33).
    Precomputes prediction matrices and preconditions the QP once at construction;
    each online solve updates only g, rho, bl, and bu.
    """

    def __init__(self, model: NormalForm, spec: RegulatorSpec, precondition: bool = True):
        super().__init__(model, spec.N)
        self.spec = spec
        N, nu = spec.N, model.nu

        # Objective weights & linear maps
        self.Wz_bar = block_diag_repeat(spec.Wz, N)
        self.Wu_bar = block_diag_repeat(spec.Wu, N)
        self.Wdu_bar = block_diag_repeat(spec.Wdu, N)

        Hz = hz_matrix(self.Gamma, spec.Wz, N)
        Hu = hu_matrix(spec.Wu, N)
        Hdu = hdu_matrix(spec.Wdu, self.Lambda, N)

        self.Mz = mz_matrix(self.Gamma, spec.Wz, N)
        self.Mu = mu_matrix(spec.Wu, N)
        self.Mdu = mdu_matrix(spec.Wdu, self.Lambda, self.I0, N)

        qp = QuadraticProgram(H=Hz + Hu + Hdu, g=np.zeros(N * nu), rho=0.0)

        self.add_constraints(qp, spec.input_constraints, spec.soft_output_constraints)
        self.qp = qp.precondition() if precondition else qp

    def update_qp(
        self,
        x_hat: Optional[np.ndarray] = None,
        w_hat: Optional[np.ndarray] = None,
        u_prev: Optional[np.ndarray] = None,
        R_k: Optional[np.ndarray] = None,
        U_bar: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Update time-varying linear cost and constraint bounds in place; return free response b_k."""
        N, nx, nu, nz, nw = self.N, self.model.nx, self.model.nu, self.model.nz, self.model.nw

        x_hat = np.zeros(nx) if x_hat is None else np.asarray(x_hat, dtype=float).reshape(nx)
        w_hat = np.zeros(nw) if w_hat is None else np.asarray(w_hat, dtype=float).reshape(nw)
        u_prev = np.zeros(nu) if u_prev is None else np.asarray(u_prev, dtype=float).reshape(nu)
        R_vec = np.zeros(N * nz) if R_k is None else _tile_horizon(R_k, nz, N)
        U_ref = np.zeros(N * nu) if U_bar is None else _tile_horizon(U_bar, nu, N)

        b_k = self.Phi_x @ x_hat + self.Phi_w @ w_hat
        c_k = R_vec - b_k

        # Update U gradient block (S and T gradients are constant)
        self.qp.g[self.qp.var_blocks["U"]] = (
            self.Mz @ c_k + self.Mu @ U_ref + self.Mdu @ u_prev
        )

        # Constant objective offset rho
        vz = self.Wz_bar @ c_k
        vu = self.Wu_bar @ U_ref
        vdu = self.Wdu_bar @ (self.I0 @ u_prev)
        self.qp.rho = 0.5 * float(vz @ vz + vu @ vu + vdu @ vdu)

        self.update_bounds(self.qp, b_k, u_prev, R_vec)
        if self.qp._cache:
            self.qp.sync_cache_rhs()
        return b_k

    def solve(
        self,
        x_hat: Optional[np.ndarray] = None,
        w_hat: Optional[np.ndarray] = None,
        u_prev: Optional[np.ndarray] = None,
        R_k: Optional[np.ndarray] = None,
        U_bar: Optional[np.ndarray] = None,
    ) -> RegulatorSolution:
        b_k = self.update_qp(x_hat=x_hat, w_hat=w_hat, u_prev=u_prev, R_k=R_k, U_bar=U_bar)
        _, blocks = self.qp.solve()
        U_opt = blocks["U"]
        Z_pred = b_k + self.Gamma @ U_opt
        return RegulatorSolution(
            u0=U_opt[: self.model.nu].copy(),
            U=U_opt.copy(),
            Z=Z_pred,
            blocks=blocks,
        )


# ===========================================================================
# 6. Closed-Loop MPC Controller (Lecture 7, Slide 34)
# ===========================================================================

class MPCController:
    """
    Closed-loop linear MPC combining StationaryKalmanFilter and MPCRegulator.
    Handles physical <-> deviation variable conversion around model.(x_s, u_s, y_s, z_s).

    Closed-loop usage (explicit, allows external actuator saturation/override):
        mpc.correct(y_k)
        u_k = mpc.regulate(R_k)
        # apply u_k (or clipped u_applied) to external plant
        mpc.predict(u_k)

    Or in one call:
        u_k = mpc.step(y_k, R_k)
    """

    def __init__(
        self,
        model: NormalForm,
        spec: RegulatorSpec,
        kf_method: str = "dare",
        x0: Optional[np.ndarray] = None,
        u_prev: Optional[np.ndarray] = None,
    ):
        self.model = model
        self.spec = spec
        x0_dev = None if x0 is None else np.asarray(x0, dtype=float).reshape(model.nx) - model.x_s
        self.kf = StationaryKalmanFilter(model, method=kf_method, x0=x0_dev)
        self.regulator = MPCRegulator(model, spec, precondition=True)
        self.last_solution: Optional[RegulatorSolution] = None
        self.reset(x0=x0, u_prev=u_prev)

    def reset(
        self,
        x0: Optional[np.ndarray] = None,
        u_prev: Optional[np.ndarray] = None,
    ):
        x0_dev = (
            np.zeros(self.model.nx)
            if x0 is None
            else np.asarray(x0, dtype=float).reshape(self.model.nx) - self.model.x_s
        )
        self.kf.reset(x0_dev)
        self._u_prev_dev = (
            np.zeros(self.model.nu)
            if u_prev is None
            else np.asarray(u_prev, dtype=float).reshape(self.model.nu) - self.model.u_s
        )
        self._last_u_dev = self._u_prev_dev.copy()
        self.last_solution = None

    @property
    def x_hat(self) -> np.ndarray:
        """Current filtered state estimate in physical coordinates."""
        return self.kf.x_hat + self.model.x_s

    @property
    def x_pred(self) -> np.ndarray:
        """Current one-step predicted state estimate in physical coordinates."""
        return self.kf.x_pred + self.model.x_s

    @property
    def w_hat(self) -> np.ndarray:
        """Current filtered process disturbance estimate."""
        return self.kf.w_hat.copy()

    def correct(self, y_k: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Measurement update given physical measurement y_k."""
        y_dev = np.asarray(y_k, dtype=float).reshape(self.model.ny) - self.model.y_s
        x_hat_dev, w_hat, _ = self.kf.correct(y_dev)
        return x_hat_dev + self.model.x_s, w_hat

    def regulate(
        self,
        R_k: Optional[np.ndarray] = None,
        U_bar: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute optimal control move u_k (in physical coordinates) from current state estimate."""
        N, nu, nz = self.spec.N, self.model.nu, self.model.nz
        R_dev = (
            None
            if R_k is None
            else _tile_horizon(R_k, nz, N) - np.tile(self.model.z_s, N)
        )
        U_dev = (
            None
            if U_bar is None
            else _tile_horizon(U_bar, nu, N) - np.tile(self.model.u_s, N)
        )

        sol = self.regulator.solve(
            x_hat=self.kf.x_hat,
            w_hat=self.kf.w_hat,
            u_prev=self._u_prev_dev,
            R_k=R_dev,
            U_bar=U_dev,
        )
        self.last_solution = sol
        self._last_u_dev = sol.u0.copy()
        return sol.u0 + self.model.u_s

    def predict(self, u_k: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Advance observer prior to x_{k+1|k} using applied physical input u_k
        (defaults to the last control move computed by regulate()).
        """
        if u_k is None:
            u_dev = self._last_u_dev.copy()
        else:
            u_dev = np.asarray(u_k, dtype=float).reshape(self.model.nu) - self.model.u_s

        self._u_prev_dev = u_dev.copy()
        x_pred_dev, y_pred_dev = self.kf.predict(u_dev)
        return x_pred_dev + self.model.x_s, y_pred_dev + self.model.y_s

    def step(
        self,
        y_k: np.ndarray,
        R_k: Optional[np.ndarray] = None,
        U_bar: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Execute a full closed-loop MPC iteration: correct -> regulate -> predict."""
        self.correct(y_k)
        u_k = self.regulate(R_k=R_k, U_bar=U_bar)
        self.predict(u_k)
        return u_k


# ===========================================================================
# 7. External Linear Plant Simulator (Lecture 7, Slide 2) & Self-Test
# ===========================================================================

class LinearPlant:
    """External stochastic linear system S for closed-loop testing.

    An optional constant disturbance offset ``bias`` (units of the w input)
    is added to the process noise at every step, letting the plant carry an
    unmeasured F3/F4 inflow bias that the controllers must reject.
    """

    def __init__(
        self,
        model: NormalForm,
        x0: Optional[np.ndarray] = None,
        seed: Optional[int] = 0,
        bias: Optional[np.ndarray] = None,
    ):
        self.model = model
        self.rng = np.random.default_rng(seed)
        self.x = (
            model.x_s.copy()
            if x0 is None
            else np.asarray(x0, dtype=float).reshape(model.nx).copy()
        )
        self.bias = (
            np.zeros(model.nw)
            if bias is None
            else np.asarray(bias, dtype=float).reshape(model.nw)
        )

        Rww = np.zeros((model.nw, model.nw)) if model.Rww is None else model.Rww
        Rvv = np.zeros((model.ny, model.ny)) if model.Rvv is None else model.Rvv
        Rwv = np.zeros((model.nw, model.ny)) if model.Rwv is None else model.Rwv
        self._cov = np.block([[Rww, Rwv], [Rwv.T, Rvv]])
        self._zero_noise = np.zeros(model.nw + model.ny)

    def _sample_noise(self) -> Tuple[np.ndarray, np.ndarray]:
        if np.all(self._cov == 0.0):
            return np.zeros(self.model.nw), np.zeros(self.model.ny)
        wv = self.rng.multivariate_normal(self._zero_noise, self._cov)
        return wv[: self.model.nw], wv[self.model.nw :]

    def measure(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return noisy measurement y_k and true controlled output z_k."""
        _, v_k = self._sample_noise()
        x_dev = self.x - self.model.x_s
        y_k = self.model.y_s + self.model.Cy @ x_dev + v_k
        z_k = self.model.z_s + self.model.Cz @ x_dev
        return y_k, z_k

    def step(self, u_k: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Advance plant state with physical input u_k and return (y_{k+1}, z_{k+1})."""
        w_k, v_next = self._sample_noise()
        u_dev = np.asarray(u_k, dtype=float).reshape(self.model.nu) - self.model.u_s
        x_dev = self.x - self.model.x_s
        x_next_dev = self.model.A @ x_dev + self.model.B @ u_dev + self.model.G @ (w_k + self.bias)
        self.x = self.model.x_s + x_next_dev
        y_next = self.model.y_s + self.model.Cy @ x_next_dev + v_next
        z_next = self.model.z_s + self.model.Cz @ x_next_dev
        return y_next, z_next


if __name__ == "__main__":
    # 1. Define stochastic NormalForm model and RegulatorSpec
    model = NormalForm(
        A=np.array([[0.9, 0.2], [0.0, 0.8]]),
        B=np.array([[0.0], [1.0]]),
        Cy=np.array([[1.0, 0.0]]),
        Cz=np.array([[1.0, 0.0]]),
        G=np.array([[0.1], [0.1]]),
        Rww=np.array([[0.05]]),
        Rvv=np.array([[0.02]]),
        Rwv=np.array([[0.0]]),
    )
    spec = RegulatorSpec(
        N=10,
        Wz=np.array([[10.0]]),
        Wu=np.array([[0.1]]),
        Wdu=np.array([[0.5]]),
        input_constraints=InputConstraints(
            u_min=np.array([-1.0]),
            u_max=np.array([1.0]),
            du_min=np.array([-0.25]),
            du_max=np.array([0.25]),
        ),
        soft_output_constraints=SoftOutputConstraint(
            r_min=np.array([-0.6]),
            r_max=np.array([0.6]),
            lower_l2=np.array([[1e3]]),
            lower_l1=np.array([[1e2]]),
            upper_l2=np.array([[1e3]]),
            upper_l1=np.array([[1e2]]),
        ),
    )

    # 2. Construct closed-loop MPC and external plant
    mpc = MPCController(model, spec, x0=np.array([0.0, 0.0]))
    plant = LinearPlant(model, x0=np.array([0.4, 0.0]), seed=42)

    print("Static KF gains:")
    print("  P   =\n", np.round(mpc.kf.P, 5))
    print("  Kfx =", np.round(mpc.kf.K_fx.ravel(), 5))
    print("  Kfw =", np.round(mpc.kf.K_fw.ravel(), 5))
    print("  Observer poles =", np.round(np.linalg.eigvals(model.A - mpc.kf.L @ model.Cy), 4))

    # 3. Closed-loop simulation (explicit correct -> regulate -> predict)
    T_sim = 30
    y_k, z_k = plant.measure()
    solve_times_us = []
    z_hist, u_hist, r_hist = [], [], []

    for k in range(T_sim):
        r_k = np.array([0.5 if k >= 10 else 0.0])

        t0 = time.perf_counter()
        mpc.correct(y_k)
        u_k = mpc.regulate(R_k=r_k)
        mpc.predict(u_k)
        t1 = time.perf_counter()

        solve_times_us.append(1e6 * (t1 - t0))
        z_hist.append(z_k[0])
        u_hist.append(u_k[0])
        r_hist.append(r_k[0])

        y_k, z_k = plant.step(u_k)

    print(f"\nClosed-loop ({T_sim} steps): median step time = {np.median(solve_times_us):.1f} us")
    print("  Final z_k =", round(z_hist[-1], 4), "target =", r_hist[-1])
    print("  Last 5 outputs z:", np.round(z_hist[-5:], 3))
    print("  Last 5 inputs  u:", np.round(u_hist[-5:], 3))

    # 4. Innovation-form sanity check (P = 0 exact solution)
    innov_model = NormalForm(
        A=np.array([[0.9, 0.2], [0.0, 0.8]]),
        B=np.array([[0.0], [1.0]]),
        Cy=np.array([[1.0, 0.0]]),
        Cz=np.array([[1.0, 0.0]]),
        G=np.array([[0.3], [0.1]]),
        Rww=np.array([[0.05]]),
        Rvv=np.array([[0.05]]),
        Rwv=np.array([[0.05]]),
    )
    kf_innov = StationaryKalmanFilter(innov_model, method="iterate")
    print("\nInnovation-form check: max|P| =", f"{np.max(np.abs(kf_innov.P)):.2e}",
          "Kfw =", np.round(kf_innov.K_fw.ravel(), 4))