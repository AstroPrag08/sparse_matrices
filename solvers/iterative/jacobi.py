# solvers/iterative/jacobi.py

from formats.conversions import to_csr


def jacobi_solver(A, b, tol=1e-8, max_iter=1000, x0=None):
    """
    Solve Ax = b using Jacobi iterative method

    Parameters:
        A        : sparse matrix (any format, converted to CSR)
        b        : RHS vector
        tol      : convergence tolerance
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

    # Precompute diagonal elements
    diag = [0.0] * n

    for i in range(n):
        start = A.row_ptr[i]
        end = A.row_ptr[i + 1]

        for k in range(start, end):
            j = A.col_index[k]
            if j == i:
                diag[i] = A.values[k]
                break

        if diag[i] == 0:
            raise ValueError(f"Zero diagonal at row {i}, Jacobi cannot proceed")

    # Iteration
    for iteration in range(max_iter):

        x_new = [0.0] * n

        for i in range(n):
            start = A.row_ptr[i]
            end = A.row_ptr[i + 1]

            sum_val = 0.0

            for k in range(start, end):
                j = A.col_index[k]
                val = A.values[k]

                if j != i:
                    sum_val += val * x[j]

            x_new[i] = (b[i] - sum_val) / diag[i]

        # Convergence check (L-infinity norm)
        diff = 0.0
        for i in range(n):
            diff = max(diff, abs(x_new[i] - x[i]))

        if diff < tol:
            return x_new, iteration + 1

        x = x_new

    return x, max_iter