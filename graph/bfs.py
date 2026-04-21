# graph/bfs.py

from collections import deque
from formats.conversions import to_csr


def bfs(A, source):
    """
    Breadth-First Search on graph represented as sparse matrix (CSR)

    Parameters:
        A       : adjacency matrix (any format → converted to CSR)
        source  : starting vertex

    Returns:
        order       : list of vertices in BFS traversal order
        distance    : shortest distance from source to each vertex
        parent      : parent of each vertex in BFS tree
    """

    A = to_csr(A)

    n = A.rows

    if source < 0 or source >= n:
        raise ValueError("Source vertex out of bounds")

    # Initialization
    visited = [False] * n
    distance = [-1] * n
    parent = [-1] * n

    order = []

    # Queue for BFS
    queue = deque()

    # Start from source
    visited[source] = True
    distance[source] = 0
    queue.append(source)

    # BFS traversal
    while queue:

        u = queue.popleft()
        order.append(u)

        # Traverse neighbors of u
        start = A.row_ptr[u]
        end = A.row_ptr[u + 1]

        for k in range(start, end):
            v = A.col_index[k]  # neighbor

            if not visited[v]:
                visited[v] = True
                distance[v] = distance[u] + 1
                parent[v] = u
                queue.append(v)

    return order, distance, parent