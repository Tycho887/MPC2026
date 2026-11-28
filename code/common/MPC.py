from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve, lu_factor, lu_solve
from scipy.optimize import minimize
import daqp
from scipy import sparse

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


def build_input_cost(
    Gamma: np.ndarray, Wz: np.ndarray, Wu: np.ndarray, Wdu: np.ndarray, N: int
):
    """Return H, Mz, Mu, Mdu, Lambda, I0 for the input/output objective."""
    nu = np.atleast_2d(Wdu).shape[0]
    Lambda = lambda_matrix(nu, N)
    I0 = i0_matrix(nu, N)
    Hz, Mz = hz_matrix(Gamma, Wz, N), mz_matrix(Gamma, Wz, N)
    Hu, Mu = hu_matrix(Wu, N), mu_matrix(Wu, N)
    Hdu, Mdu = hdu_matrix(Wdu, Lambda, N), mdu_matrix(Wdu, Lambda, I0, N)
    return Hz + Hu + Hdu, Mz, Mu, Mdu, Lambda, I0


# ===========================================================================
# 2. Problem Specification Dataclasses
# ===========================================================================

@dataclass
class InputConstraints:
    u_min: np.ndarray                    # (nu,) or (N*nu,)
    u_max: np.ndarray                    # (nu,) or (N*nu,)
    du_min: Optional[np.ndarray] = None  # (nu,) or (N*nu,)
    du_max: Optional[np.ndarray] = None  # (nu,) or (N*nu,)


@dataclass
class SoftOutputConstraint:
    r_min: np.ndarray     # (nz,) or (N*nz,)
    r_max: np.ndarray     # (nz,) or (N*nz,)
    lower_l2: np.ndarray  # W_{s,2} : (nz, nz)
    lower_l1: np.ndarray  # W_{s,1} : (nz, nz)
    upper_l2: np.ndarray  # W_{t,2} : (nz, nz)
    upper_l1: np.ndarray  # W_{t,1} : (nz, nz)


@dataclass
class NormalForm:
    """
    Linear state-space model and regulator specification (Lecture 7, Slides 2 & 8):
        x_{k+1} = A x_k + B u_k + G w_k
        y_k     = Cy x_k + v_k
        z_k     = Cz x_k
    """
    A: np.ndarray
    B: np.ndarray
    Cy: np.ndarray
    Cz: np.ndarray
    G: np.ndarray
    N: int
    Wz: np.ndarray
    Wu: np.ndarray
    Wdu: np.ndarray
    input_constraints: Optional[InputConstraints] = None
    soft_output_constraints: Optional[SoftOutputConstraint] = None

    def __post_init__(self):
        self.A = np.atleast_2d(np.asarray(self.A, dtype=float))
        self.B = np.atleast_2d(np.asarray(self.B, dtype=float))
        self.Cy = np.atleast_2d(np.asarray(self.Cy, dtype=float))
        self.Cz = np.atleast_2d(np.asarray(self.Cz, dtype=float))
        self.G = np.atleast_2d(np.asarray(self.G, dtype=float))
        self.Wz = np.atleast_2d(np.asarray(self.Wz, dtype=float))
        self.Wu = np.atleast_2d(np.asarray(self.Wu, dtype=float))
        self.Wdu = np.atleast_2d(np.asarray(self.Wdu, dtype=float))

    @property
    def nx(self) -> int:
        return self.A.shape[0]

    @property
    def nu(self) -> int:
        return self.B.shape[1]

    @property
    def nz(self) -> int:
        return self.Cz.shape[0]


# ===========================================================================
# 3. Mutable Quadratic Program with Preconditioning & Regime Solvers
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
        """
        Combine two QPs defined over the same decision vector (e.g., qp_z + qp_u + qp_du):
          - Adds H, g, rho
          - Tightens box bounds (l, u)
          - Stacks linear constraints (A, bl, bu)
        """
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
        """Mutate objective in place by adding quadratic/linear/constant terms."""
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
        """
        Append a new variable block (e.g., slack variables S_k or T_k),
        expanding H, g, l, u, and zero-padding existing constraint columns in A.
        """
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
        # Always pad A columns, even when n_constraints == 0, so shape stays (m, n_old + n_new)
        self.A = np.hstack([self.A, np.zeros((self.n_constraints, n_new), dtype=float)])

        self.var_blocks[name] = sl
        self.invalidate_cache()
        return sl

    def set_bounds(self, var_name: str, l_new: np.ndarray, u_new: np.ndarray):
        """Set box bounds l <= x[var_name] <= u."""
        sl = self.var_blocks[var_name]
        self.l[sl] = np.asarray(l_new, dtype=float).reshape(-1)
        self.u[sl] = np.asarray(u_new, dtype=float).reshape(-1)
        self.invalidate_cache()

    def clear_bounds(self, var_name: Optional[str] = None):
        """Remove box bounds for a specific variable block or all variables."""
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
        """
        Stack general inequality (bl <= A x <= bu) or equality (bu is None -> bl == bu) rows.
        """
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
        """Remove a named constraint block and shift subsequent constraint slices."""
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
        # 1. Symmetrize and ensure strict positive definiteness
        H_sym = 0.5 * (self.H + self.H.T)
        min_eig = float(np.min(np.linalg.eigvalsh(H_sym)))
        if min_eig < reg:
            H_sym = H_sym + (reg - min_eig) * np.eye(self.n_vars)
        self.H = H_sym

        # 2. Elementwise diagonal equilibration: x = d * x_tilde (safe with +/-inf bounds)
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
            bl_tilde = self.bl.copy()
            bu_tilde = self.bu.copy()

        # 3. Detect regime and pre-factorize
        has_box = bool(np.any(np.isfinite(l_tilde)) or np.any(np.isfinite(u_tilde)))
        is_eq_only = (
            (not has_box)
            and (self.n_constraints > 0)
            and bool(np.allclose(bl_tilde, bu_tilde, atol=1e-12))
        )

        cache: Dict[str, object] = {
            "d": d,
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

        self._cache = cache
        return self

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
            if "daqp_data" not in c:
                H_d = np.ascontiguousarray(c["H_tilde"], dtype=np.float64)
                f_d = np.ascontiguousarray(c["g_tilde"], dtype=np.float64)
                A_d = np.ascontiguousarray(c["A_tilde"], dtype=np.float64)
                # First n entries are interpreted by DAQP as simple box bounds l <= x <= u
                bupper = np.ascontiguousarray(
                    np.concatenate([c["u_tilde"], c["bu_tilde"]]), dtype=np.float64
                )
                blower = np.ascontiguousarray(
                    np.concatenate([c["l_tilde"], c["bl_tilde"]]), dtype=np.float64
                )
                sense = np.zeros(bupper.shape[0], dtype=np.int32)
                c["daqp_data"] = (H_d, f_d, A_d, bupper, blower, sense)

            H_d, f_d, A_d, bupper, blower, sense = c["daqp_data"]
            x_tilde, _, exitflag, info = daqp.solve(H_d, f_d, A_d, bupper, blower, sense)
            if exitflag < 1:
                raise RuntimeError(
                    f"DAQP solve failed (exitflag={exitflag}): {info}"
                )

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
# 4. NormalForm -> QuadraticProgram Conversion (Slides 13-33)
# ===========================================================================

def _tile_horizon(vec: np.ndarray, dim_per_step: int, N: int) -> np.ndarray:
    """Broadcast a single-step vector (dim,) to (N*dim,) or validate an existing (N*dim,) vector."""
    arr = np.asarray(vec, dtype=float).reshape(-1)
    if arr.size == dim_per_step:
        return np.tile(arr, N)
    if arr.size == N * dim_per_step:
        return arr
    raise ValueError(f"Expected vector of size {dim_per_step} or {N * dim_per_step}, got {arr.size}")


def normal_form_to_qp(
    nf: NormalForm,
    x_hat: Optional[np.ndarray] = None,
    w_hat: Optional[np.ndarray] = None,
    u_prev: Optional[np.ndarray] = None,
    R_k: Optional[np.ndarray] = None,
    U_bar: Optional[np.ndarray] = None,
) -> QuadraticProgram:
    """Convert a NormalForm regulator problem into a mutable QuadraticProgram."""
    N, nx, nu, nz = nf.N, nf.nx, nf.nu, nf.nz
    x_hat = np.zeros(nx) if x_hat is None else np.asarray(x_hat, dtype=float).reshape(nx)
    w_hat = np.zeros(nf.G.shape[1]) if w_hat is None else np.asarray(w_hat, dtype=float).reshape(-1)
    u_prev = np.zeros(nu) if u_prev is None else np.asarray(u_prev, dtype=float).reshape(nu)
    R_vec = np.zeros(N * nz) if R_k is None else _tile_horizon(R_k, nz, N)
    U_ref = np.zeros(N * nu) if U_bar is None else _tile_horizon(U_bar, nu, N)

    # Prediction & difference matrices (Slides 12, 18)
    Phi_x, Phi_w, Gamma = build_prediction(nf.A, nf.B, nf.G, nf.Cz, N)
    Lambda = lambda_matrix(nu, N)
    I0 = i0_matrix(nu, N)
    b_k = Phi_x @ x_hat + Phi_w @ w_hat
    c_k = R_vec - b_k

    # 1. Output tracking term: phi_z (Slide 13)
    Wz_bar = block_diag_repeat(nf.Wz, N)
    Hz = hz_matrix(Gamma, nf.Wz, N)
    gz = mz_matrix(Gamma, nf.Wz, N) @ c_k
    rho_z = 0.5 * float(c_k.T @ Wz_bar.T @ Wz_bar @ c_k)
    qp_z = QuadraticProgram(H=Hz, g=gz, rho=rho_z)

    # 2. Input reference term: phi_u (Slide 14)
    Wu_bar = block_diag_repeat(nf.Wu, N)
    Hu = hu_matrix(nf.Wu, N)
    gu = mu_matrix(nf.Wu, N) @ U_ref
    rho_u = 0.5 * float(U_ref.T @ Wu_bar.T @ Wu_bar @ U_ref)
    qp_u = QuadraticProgram(H=Hu, g=gu, rho=rho_u)

    # 3. Input rate-of-movement term: phi_du (Slide 15)
    Wdu_bar = block_diag_repeat(nf.Wdu, N)
    Hdu = hdu_matrix(nf.Wdu, Lambda, N)
    gdu = mdu_matrix(nf.Wdu, Lambda, I0, N) @ u_prev
    v0 = Wdu_bar @ (I0 @ u_prev)
    rho_du = 0.5 * float(v0.T @ v0)
    qp_du = QuadraticProgram(H=Hdu, g=gdu, rho=rho_du)

    # Combine objective terms via overloaded '+' (Slide 16)
    qp = qp_z + qp_u + qp_du

    # 4. Input box & rate constraints (Slides 17, 19)
    if nf.input_constraints is not None:
        ic = nf.input_constraints
        u_min = _tile_horizon(ic.u_min, nu, N)
        u_max = _tile_horizon(ic.u_max, nu, N)
        qp.set_bounds("U", u_min, u_max)

        if ic.du_min is not None and ic.du_max is not None:
            du_min = _tile_horizon(ic.du_min, nu, N) + I0 @ u_prev
            du_max = _tile_horizon(ic.du_max, nu, N) + I0 @ u_prev
            qp.add_constraint("input_rate", Lambda, du_min, du_max)

    # 5. Soft output constraints with slack vectors S_k, T_k >= 0 (Slides 20-23, 33)
    if nf.soft_output_constraints is not None:
        sc = nf.soft_output_constraints
        r_min = _tile_horizon(sc.r_min, nz, N)
        r_max = _tile_horizon(sc.r_max, nz, N)
        e = np.ones(N * nz)

        # Lower slack S_k
        Ws2_bar = block_diag_repeat(sc.lower_l2, N)
        Ws1_bar = block_diag_repeat(sc.lower_l1, N)
        Hs = Ws2_bar.T @ Ws2_bar
        gs = Ws1_bar.T @ e
        qp.extend_variables("S", Hs, gs, l_block=np.zeros(N * nz), u_block=np.full(N * nz, np.inf))

        # Upper slack T_k
        Wt2_bar = block_diag_repeat(sc.upper_l2, N)
        Wt1_bar = block_diag_repeat(sc.upper_l1, N)
        Ht = Wt2_bar.T @ Wt2_bar
        gt = Wt1_bar.T @ e
        qp.extend_variables("T", Ht, gt, l_block=np.zeros(N * nz), u_block=np.full(N * nz, np.inf))

        # Build full rows [Gamma, I, 0] and [Gamma, 0, -I] (Slide 33)
        n_tot = qp.n_vars
        A_low = np.zeros((N * nz, n_tot))
        A_low[:, qp.var_blocks["U"]] = Gamma
        A_low[:, qp.var_blocks["S"]] = np.eye(N * nz)
        qp.add_constraint("soft_output_lower", A_low, r_min - b_k, np.full(N * nz, np.inf))

        A_high = np.zeros((N * nz, n_tot))
        A_high[:, qp.var_blocks["U"]] = Gamma
        A_high[:, qp.var_blocks["T"]] = -np.eye(N * nz)
        qp.add_constraint("soft_output_upper", A_high, np.full(N * nz, -np.inf), r_max - b_k)

    return qp


# ===========================================================================
# 5. Quick Self-Test Across All 3 Regimes
# ===========================================================================

if __name__ == "__main__":
    base_kwargs = dict(
        A=np.array([[0.9, 0.2], [0.0, 0.8]]),
        B=np.array([[0.0], [1.0]]),
        Cy=np.array([[1.0, 0.0]]),
        Cz=np.array([[1.0, 0.0]]),
        G=np.array([[0.1], [0.1]]),
        N=4,
        Wz=np.array([[10.0]]),
        Wu=np.array([[0.1]]),
        Wdu=np.array([[0.5]]),
    )
    x0 = np.array([0.8, 0.0])

    # Regime 1: Unconstrained
    qp_unc = normal_form_to_qp(NormalForm(**base_kwargs), x_hat=x0).precondition()
    t0 = time.time()
    _, b_unc = qp_unc.solve()
    t1 = time.time()
    print(f"Time taken: {1e6*(t1-t0):.3f} us")
    print("[Unconstrained]", qp_unc)
    print("  U* =", np.round(b_unc["U"], 4))

    # Regime 2: Equality-constrained (mutate unconstrained QP by adding U_{N-1} = 0)
    A_eq = np.zeros((1, qp_unc.n_vars))
    A_eq[0, -1] = 1.0
    qp_unc.add_constraint("terminal_u", A_eq, bl_rows=np.array([0.0]))
    qp_unc.precondition()
    t0 = time.time()
    _, b_eq = qp_unc.solve()
    t1 = time.time()
    print(f"Time taken: {1e6*(t1-t0):.3f} us")
    print("\n[Equality]", qp_unc)
    print("  U* =", np.round(b_eq["U"], 4))
    # Regime 3: Inequality-constrained + soft output constraints
    nf_full = NormalForm(
        **base_kwargs,
        input_constraints=InputConstraints(
            u_min=np.array([-1.0]),
            u_max=np.array([1.0]),
            du_min=np.array([-0.25]),
            du_max=np.array([0.25]),
        ),
        soft_output_constraints=SoftOutputConstraint(
            r_min=np.array([-0.5]),
            r_max=np.array([0.5]),
            lower_l2=np.array([[1e3]]),
            lower_l1=np.array([[1e2]]),
            upper_l2=np.array([[1e3]]),
            upper_l1=np.array([[1e2]]),
        ),
    )
    qp_full = normal_form_to_qp(nf_full, x_hat=x0).precondition()
    t0 = time.time()
    _, b_full = qp_full.solve()
    t1 = time.time()
    print(f"Time taken: {1e6*(t1-t0):.3f} us")
    print("\n[Inequality + Soft]", qp_full.inspect(show_matrices=False))
    print("  U* =", np.round(b_full["U"], 4))
    print("  S* =", np.round(b_full["S"], 4))
    print("  T* =", np.round(b_full["T"], 4))