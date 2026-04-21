# applications/satellite/communication_graph.py

from formats.coo import COO


# -----------------------------
# Geometry Helper
# -----------------------------

def euclidean_distance(p1, p2):
    """
    Compute Euclidean distance between two 3D points
    """
    return ((p1[0] - p2[0]) ** 2 +
            (p1[1] - p2[1]) ** 2 +
            (p1[2] - p2[2]) ** 2) ** 0.5


def can_communicate(p1, p2, max_distance=None):
    """
    Determine if two satellites can communicate

    Basic model:
    - communication if within distance threshold
    """

    dist = euclidean_distance(p1, p2)

    if max_distance is None:
        return True

    return dist <= max_distance


# -----------------------------
# Build Communication Graph
# -----------------------------

def build_communication_graph(sat_positions, max_distance=None, weighted=True):
    """
    Construct satellite communication graph

    Parameters:
        sat_positions : list of (x,y,z)
        max_distance  : communication range
        weighted      : if True → edge weight = distance

    Returns:
        CSR adjacency matrix (num_sats x num_sats)
    """

    num_sats = len(sat_positions)

    # COO for construction (as per report philosophy)
    coo = COO(num_sats, num_sats)

    for i in range(num_sats):
        for j in range(num_sats):

            if i == j:
                continue

            if can_communicate(sat_positions[i], sat_positions[j], max_distance):

                if weighted:
                    weight = euclidean_distance(sat_positions[i], sat_positions[j])
                else:
                    weight = 1.0

                coo.add_entry(i, j, weight)

    return coo.to_csr()


# -----------------------------
# Time-dependent Graph
# -----------------------------

def build_time_dependent_graph(sat_trajectories, time_steps, max_distance=None, weighted=True):
    """
    Build communication graphs over time

    Parameters:
        sat_trajectories[t][i] = position of satellite i at time t
    """

    graphs = []

    for t in range(time_steps):
        sat_positions = sat_trajectories[t]

        G = build_communication_graph(
            sat_positions,
            max_distance,
            weighted
        )

        graphs.append(G)

    return graphs


# -----------------------------
# Graph Metrics
# -----------------------------

def graph_density(G):
    """
    Compute density = nnz / (n^2)
    """
    n = G.rows
    nnz = len(G.values)

    return nnz / (n * n) if n > 0 else 0


def degree_distribution(G):
    """
    Compute degree (out-degree) of each node
    """

    n = G.rows
    degree = [0] * n

    for i in range(n):
        degree[i] = G.row_ptr[i + 1] - G.row_ptr[i]

    return degree


# -----------------------------
# Connectivity Check (BFS)
# -----------------------------

def is_connected(G, bfs_func):
    """
    Check if graph is connected using BFS

    Parameters:
        G         : adjacency matrix (CSR)
        bfs_func  : your BFS implementation

    Returns:
        True/False
    """

    order, _, _ = bfs_func(G, 0)

    return len(order) == G.rows


# -----------------------------
# Shortest Path Wrapper
# -----------------------------

def shortest_paths(G, source, dijkstra_func):
    """
    Wrapper to compute shortest paths

    Parameters:
        G               : adjacency matrix
        source          : source node
        dijkstra_func   : your Dijkstra implementation

    Returns:
        distance, parent
    """

    return dijkstra_func(G, source)