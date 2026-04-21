# solvers/iterative/gauss_seidel.py

from formats.conversions import to_csr


def gauss_seidel_solver(A, b, tol=1e-8, max_iter=1000, x0=None):
    """
    Solve Ax = b using Gauss-Seidel iterative method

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
            if A.col_index[k] == i:
                diag[i] = A.values[k]
                break

        if diag[i] == 0:
            raise ValueError(f"Zero diagonal at row {i}, Gauss-Seidel cannot proceed")

    # Iteration
    for iteration in range(max_iter):

        max_diff = 0.0

        for i in range(n):
            start = A.row_ptr[i]
            end = A.row_ptr[i + 1]

            sum_val = 0.0

            for k in range(start, end):
                j = A.col_index[k]
                val = A.values[k]

                if j != i:
                    # Uses updated x[j] if j < i, old x[j] if j > i (naturally happens)
                    sum_val += val * x[j]

            new_val = (b[i] - sum_val) / diag[i]

            max_diff = max(max_diff, abs(new_val - x[i]))

            # In-place update (core difference from Jacobi)
            x[i] = new_val

        # Convergence check
        if max_diff < tol:
            return x, iteration + 1

    return x, max_iter