# solvers/iterative/conjugate_gradient.py

from formats.conversions import to_csr
from operations.spmv import spmv_csr


def dot(u, v):
    """
    Compute dot product of two vectors
    """
    if len(u) != len(v):
        raise ValueError("Vector size mismatch")

    result = 0.0
    for i in range(len(u)):
        result += u[i] * v[i]
    return result


def axpy(a, x, y):
    """
    Compute y = y + a*x
    """
    for i in range(len(y)):
        y[i] += a * x[i]


def conjugate_gradient_solver(A, b, tol=1e-8, max_iter=1000, x0=None):
    """
    Solve Ax = b using Conjugate Gradient method

    Parameters:
        A        : sparse matrix (any format, converted to CSR)
        b        : RHS vector
        tol      : convergence tolerance (on residual norm)
        max_iter : maximum iterations
        x0       : initial guess (default = zero vector)

    Returns:
        x        : approximate solution
        iters    : number of iterations used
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

    # r = b - A x
    Ax = spmv_csr(A, x)
    r = [b[i] - Ax[i] for i in range(n)]

    # p = r
    p = r.copy()

    rs_old = dot(r, r)

    if rs_old == 0:
        return x, 0

    for iteration in range(max_iter):

        # Ap = A * p
        Ap = spmv_csr(A, p)

        pAp = dot(p, Ap)
        if pAp == 0:
            raise ValueError("Breakdown in CG (p^T A p = 0)")

        alpha = rs_old / pAp

        # x = x + alpha * p
        for i in range(n):
            x[i] += alpha * p[i]

        # r = r - alpha * Ap
        for i in range(n):
            r[i] -= alpha * Ap[i]

        rs_new = dot(r, r)

        # Convergence check (residual norm)
        if rs_new ** 0.5 < tol:
            return x, iteration + 1

        beta = rs_new / rs_old

        # p = r + beta * p
        for i in range(n):
            p[i] = r[i] + beta * p[i]

        rs_old = rs_new

    return x, max_iter