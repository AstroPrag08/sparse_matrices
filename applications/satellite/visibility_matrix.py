# applications/satellite/visibility_matrix.py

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


def is_visible(sat_pos, target_pos, max_distance=None):
    """
    Determine if a satellite can see a target

    Basic model:
    - visibility if within distance threshold
    - (can be extended with LOS / Earth occlusion later)
    """

    dist = euclidean_distance(sat_pos, target_pos)

    if max_distance is None:
        return True  # fully connected (for testing)

    return dist <= max_distance


# -----------------------------
# Visibility Matrix Construction
# -----------------------------

def build_visibility_matrix(sat_positions, target_positions, max_distance=None):
    """
    Construct visibility matrix

    Parameters:
        sat_positions     : list of satellite positions [(x,y,z), ...]
        target_positions  : list of target positions [(x,y,z), ...]
        max_distance      : visibility threshold

    Returns:
        CSR matrix (via COO → CSR conversion)
    """

    num_sats = len(sat_positions)
    num_targets = len(target_positions)

    # Use COO for incremental construction (as per report)
    coo = COO(num_sats, num_targets)

    # Build sparse visibility matrix
    for i in range(num_sats):
        sat = sat_positions[i]

        for j in range(num_targets):
            target = target_positions[j]

            if is_visible(sat, target, max_distance):
                coo.add_entry(i, j, 1)  # binary visibility

    # Convert to CSR for efficient computation
    return coo.to_csr()


# -----------------------------
# Time-dependent Visibility
# -----------------------------

def build_time_dependent_visibility(sat_trajectories, target_positions, time_steps, max_distance=None):
    """
    Build visibility matrices over time

    Parameters:
        sat_trajectories : list of lists
                           sat_trajectories[t][i] = position of satellite i at time t
        target_positions : list of target positions
        time_steps       : number of time steps
        max_distance     : visibility threshold

    Returns:
        list of CSR matrices (one per time step)
    """

    visibility_matrices = []

    for t in range(time_steps):
        sat_positions = sat_trajectories[t]

        V = build_visibility_matrix(
            sat_positions,
            target_positions,
            max_distance
        )

        visibility_matrices.append(V)

    return visibility_matrices


# -----------------------------
# Utility (for testing/debugging)
# -----------------------------

def visibility_density(V):
    """
    Compute density = nnz / (m * n)
    """
    total = V.rows * V.cols
    nnz = len(V.values)

    return nnz / total if total > 0 else 0