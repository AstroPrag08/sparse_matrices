# graph/pagerank.py

from formats.conversions import to_csr, to_csc


def pagerank(A, alpha=0.85, tol=1e-8, max_iter=100, v=None):
    """
    Compute PageRank using sparse matrix methods

    Parameters:
        A        : adjacency matrix (any format → CSR/CSC)
        alpha    : damping factor (default 0.85)
        tol      : convergence tolerance
        max_iter : maximum iterations
        v        : teleportation vector (default uniform)

    Returns:
        x        : PageRank vector
        iters    : number of iterations used
    """

    # Convert formats
    A = to_csr(A)
    A_csc = to_csc(A)  # needed for column normalization

    n = A.rows

    # Initialize teleportation vector
    if v is None:
        v = [1.0 / n] * n
    else:
        if len(v) != n:
            raise ValueError("Teleportation vector size mismatch")

    # Initialize PageRank vector
    x = [1.0 / n] * n

    # Compute out-degree (column sums in CSC)
    out_degree = [0.0] * n

    for j in range(n):
        start = A_csc.col_ptr[j]
        end = A_csc.col_ptr[j + 1]

        for k in range(start, end):
            out_degree[j] += A_csc.values[k]

    for iteration in range(max_iter):

        # Compute P * x (column-normalized)
        Px = [0.0] * n

        for j in range(n):

            if out_degree[j] == 0:
                # Dangling node: distribute uniformly
                contribution = x[j] / n
                for i in range(n):
                    Px[i] += contribution
            else:
                start = A_csc.col_ptr[j]
                end = A_csc.col_ptr[j + 1]

                for k in range(start, end):
                    i = A_csc.row_index[k]
                    weight = A_csc.values[k]

                    Px[i] += (weight / out_degree[j]) * x[j]

        # Apply PageRank update
        x_new = [
            alpha * Px[i] + (1 - alpha) * v[i]
            for i in range(n)
        ]

        # Convergence check (L1 norm)
        diff = sum(abs(x_new[i] - x[i]) for i in range(n))

        if diff < tol:
            return x_new, iteration + 1

        x = x_new

    return x, max_iter