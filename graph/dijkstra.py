# graph/dijkstra.py

import heapq
from formats.conversions import to_csr


def dijkstra(A, source):
    """
    Dijkstra's algorithm on graph represented as sparse matrix (CSR)

    Parameters:
        A       : adjacency matrix (any format → converted to CSR)
        source  : starting vertex

    Returns:
        distance    : shortest distance from source to each vertex
        parent      : parent of each vertex in shortest path tree
    """

    A = to_csr(A)

    n = A.rows

    if source < 0 or source >= n:
        raise ValueError("Source vertex out of bounds")

    # Initialize distances
    INF = float('inf')
    distance = [INF] * n
    parent = [-1] * n

    distance[source] = 0

    # Min-priority queue: (distance, vertex)
    pq = [(0, source)]

    while pq:

        dist_u, u = heapq.heappop(pq)

        # Skip outdated entries
        if dist_u > distance[u]:
            continue

        # Traverse neighbors of u (CSR row)
        start = A.row_ptr[u]
        end = A.row_ptr[u + 1]

        for k in range(start, end):
            v = A.col_index[k]
            weight = A.values[k]  # edge weight

            if weight < 0:
                raise ValueError("Dijkstra requires non-negative weights")

            # Relaxation step
            new_dist = distance[u] + weight

            if new_dist < distance[v]:
                distance[v] = new_dist
                parent[v] = u
                heapq.heappush(pq, (new_dist, v))

    return distance, parent