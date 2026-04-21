# graph/dfs.py

from formats.conversions import to_csr


def dfs(A, source):
    """
    Depth-First Search on graph represented as sparse matrix (CSR)

    Parameters:
        A       : adjacency matrix (any format → converted to CSR)
        source  : starting vertex

    Returns:
        order       : list of vertices in DFS traversal order
        parent      : parent of each vertex in DFS tree
    """

    A = to_csr(A)

    n = A.rows

    if source < 0 or source >= n:
        raise ValueError("Source vertex out of bounds")

    visited = [False] * n
    parent = [-1] * n
    order = []

    # Stack for DFS
    stack = [source]

    while stack:

        u = stack.pop()

        if visited[u]:
            continue

        visited[u] = True
        order.append(u)

        # Traverse neighbors (CSR row)
        start = A.row_ptr[u]
        end = A.row_ptr[u + 1]

        # Important: reverse order for consistent traversal
        # (so smaller indices are visited first, similar to recursion)
        for k in range(end - 1, start - 1, -1):
            v = A.col_index[k]

            if not visited[v]:
                parent[v] = u
                stack.append(v)

    return order, parent