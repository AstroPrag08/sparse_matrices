# solvers/iterative/bicgstab.py

from formats.conversions import to_csr
from operations.spmv import spmv_csr


# -----------------------------
# Vector utilities
# -----------------------------

def dot(u, v):
    return sum(u[i] * v[i] for i in range(len(u)))


def norm(v):
    return sum(vi * vi for vi in v) ** 0.5


def vec_add(u, v):
    return [u[i] + v[i] for i in range(len(u))]


def vec_sub(u, v):
    return [u[i] - v[i] for i in range(len(u))]


def scalar_mult(a, v):
    return [a * vi for vi in v]


# -----------------------------
# BiCGSTAB Solver
# -----------------------------

def bicgstab_solver(A, b, tol=1e-8, max_iter=1000, x0=None):
    """
    Solve Ax = b using BiCGSTAB

    Parameters:
        A        : sparse matrix (any format → CSR)
        b        : RHS vector
        tol      : convergence tolerance
        max_iter : maximum iterations
        x0       : initial guess

    Returns:
        x        : approximate solution
        iters    : iterations used
    """

    A = to_csr(A)
    n = A.rows

    if len(b) != n:
        raise ValueError("Dimension mismatch")

    # Initial guess
    if x0 is None:
        x = [0.0] * n
    else:
        x = x0.copy()

    # Initial residual
    Ax = spmv_csr(A, x)
    r = vec_sub(b, Ax)

    r_hat = r.copy()  # shadow residual

    rho_old = 1.0
    alpha = 1.0
    omega = 1.0

    v = [0.0] * n
    p = [0.0] * n

    for it in range(max_iter):

        rho_new = dot(r_hat, r)

        # Breakdown check
        if abs(rho_new) < 1e-15:
            raise ValueError("BiCGSTAB breakdown: rho ≈ 0")

        if it == 0:
            p = r.copy()
        else:
            beta = (rho_new / rho_old) * (alpha / omega)
            p = vec_add(r, scalar_mult(beta, vec_sub(p, scalar_mult(omega, v))))

        # v = A p
        v = spmv_csr(A, p)

        v_dot = dot(r_hat, v)
        if abs(v_dot) < 1e-15:
            return x, it + 1

        alpha = rho_new / v_dot

        # s = r - alpha v
        s = vec_sub(r, scalar_mult(alpha, v))

        # Early convergence check
        if norm(s) < tol:
            x = vec_add(x, scalar_mult(alpha, p))
            return x, it + 1

        # t = A s
        t = spmv_csr(A, s)

        t_dot_t = dot(t, t)
        if abs(t_dot_t) < 1e-15:
            # Treat as convergence
            x = vec_add(x, scalar_mult(alpha, p))
            return x, it + 1

        omega = dot(t, s) / t_dot_t

        # Another breakdown safeguard
        if abs(omega) < 1e-15:
            return x, it + 1

        # Update solution
        x = vec_add(x,
                    vec_add(
                        scalar_mult(alpha, p),
                        scalar_mult(omega, s)
                    ))

        # Update residual
        r = vec_sub(s, scalar_mult(omega, t))

        # Convergence check
        if norm(r) < tol:
            return x, it + 1

        rho_old = rho_new

    return x, max_iter