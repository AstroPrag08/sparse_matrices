# solvers/iterative/gmres.py

import math
from formats.conversions import to_csr
from operations.spmv import spmv_csr

# -----------------------------
# Vector utilities
# -----------------------------

def dot(u, v):
    return sum(u[i] * v[i] for i in range(len(u)))

def norm(v):
    return math.sqrt(dot(v, v))

def scalar_mult(a, v):
    return [a * vi for vi in v]

def vec_add(u, v):
    return [u[i] + v[i] for i in range(len(u))]

def vec_sub(u, v):
    return [u[i] - v[i] for i in range(len(u))]

# -----------------------------
# Givens rotation helpers
# -----------------------------

def givens_rotation(a, b):
    if b == 0:
        return 1.0, 0.0
    if abs(b) > abs(a):
        t = a / b
        s = 1.0 / math.sqrt(1 + t * t)
        c = s * t
    else:
        t = b / a
        c = 1.0 / math.sqrt(1 + t * t)
        s = c * t
    return c, s

# -----------------------------
# GMRES Solver (with Givens QR)
# -----------------------------

def gmres_solver(A, b, tol=1e-8, max_iter=100, restart=None, x0=None):
    """
    Solve Ax = b using GMRES with Givens rotations

    Parameters:
        A         : sparse matrix (any format → CSR)
        b         : RHS vector
        tol       : tolerance on residual norm
        max_iter  : maximum outer iterations
        restart   : restart parameter (None = full GMRES)
        x0        : initial guess

    Returns:
        x         : approximate solution
        iters     : total iterations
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

    m = restart if restart is not None else 20

    total_iters = 0

    for outer in range(max_iter):

        # r = b - A x
        Ax = spmv_csr(A, x)
        r = [b[i] - Ax[i] for i in range(n)]

        beta = norm(r)

        if beta < tol:
            return x, total_iters

        # Arnoldi basis
        V = []
        V.append([ri / beta for ri in r])

        # Hessenberg matrix
        H = [[0.0 for _ in range(m)] for _ in range(m + 1)]

        # Givens rotations storage
        cs = [0.0] * m
        sn = [0.0] * m

        # g = beta * e1
        g = [0.0] * (m + 1)
        g[0] = beta

        for j in range(m):

            total_iters += 1

            # Arnoldi step
            w = spmv_csr(A, V[j])

            for i in range(j + 1):
                H[i][j] = dot(w, V[i])
                for k in range(n):
                    w[k] -= H[i][j] * V[i][k]

            H[j + 1][j] = norm(w)

            if abs(H[j + 1][j]) > 1e-12:
                V.append([w_i / H[j + 1][j] for w_i in w])
            else:
                # happy breakdown
                break

            # Apply previous Givens rotations
            for i in range(j):
                temp = cs[i] * H[i][j] + sn[i] * H[i + 1][j]
                H[i + 1][j] = -sn[i] * H[i][j] + cs[i] * H[i + 1][j]
                H[i][j] = temp

            # Compute new Givens rotation
            c, s = givens_rotation(H[j][j], H[j + 1][j])
            cs[j] = c
            sn[j] = s

            # Apply rotation
            temp = c * H[j][j] + s * H[j + 1][j]
            H[j + 1][j] = 0.0
            H[j][j] = temp

            # Update g
            temp = c * g[j] + s * g[j + 1]
            g[j + 1] = -s * g[j] + c * g[j + 1]
            g[j] = temp

            # Check convergence
            if abs(g[j + 1]) / beta < tol:
                y = back_substitution(H, g, j + 1)
                x = update_solution(x, V, y, j + 1)
                return x, total_iters

        # Restart step
        y = back_substitution(H, g, m)
        x = update_solution(x, V, y, m)

    return x, total_iters

# -----------------------------
# Back substitution for upper triangular system
# -----------------------------

def back_substitution(H, g, k):
    """
    Solve upper triangular system Hy = g
    """
    y = [0.0] * k

    for i in range(k - 1, -1, -1):
        sum_val = 0.0
        for j in range(i + 1, k):
            sum_val += H[i][j] * y[j]

        if H[i][i] == 0:
            raise ValueError("Zero diagonal in GMRES back substitution")
        y[i] = (g[i] - sum_val) / H[i][i]

    return y

# Update solution

def update_solution(x, V, y, k):
    """
    x = x + V_k * y
    """
    n = len(x)
    x_new = x.copy()

    for j in range(k):
        for i in range(n):
            x_new[i] += y[j] * V[j][i]

    return x_new