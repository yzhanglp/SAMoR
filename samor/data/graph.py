# Vendored from the AnyMotion working tree: dataset/dataset_amass.py (sha256 37b9acc76b70a34566d68501644c8e8a231109a30fa97b2b9809fb68017e2b94),
# functions compute_graph_structures and compute_same_chain_matrix, copied verbatim.
"""Skeleton graph structures (graph distance, edge types, same-chain matrix) used by S1 and S2."""
import numpy as np


def compute_graph_structures(parents, max_path_len=20, use_kinematic_chain=False):
    """
    Unified graph structure computation used by both AMASS and Objaverse datasets.

    Args:
        parents: list/array of parent indices (-1 for root)
        max_path_len: shortest-path distances are clamped to this value
        use_kinematic_chain: selects the edge-type encoding scheme.

          False (default) — 6 semantic types (same logic as 8-type minus chain types):
            0: self            (non-leaf joint, i == j)
            1: parent          (j is direct parent of i)
            2: child           (j is direct child of i)
            3: sibling         (i and j share the same direct parent, i != j)
            4: no_relation     (all other pairs, including non-direct ancestors/descendants)
            5: end_effector    (i == j, i is a leaf node)

          True — 8 semantic kinematic-chain types (adds finer-grained chain relations):
            0: self            (non-leaf joint, i == j)
            1: parent          (j is direct parent of i)
            2: child           (j is direct child of i)
            3: sibling         (i and j share the same direct parent, i != j)
            4: no_relation     (all other pairs)
            5: end_effector    (i == j, i is a leaf node)
            6: chain_ancestor  (j is non-direct ancestor of i within same kinematic chain)
            7: chain_descendant (j is non-direct descendant of i within same kinematic chain)

          Kinematic chain: a path between two branching/leaf nodes where every
          intermediate node has exactly one child.

    Returns:
        dist: (J, J) int64, shortest-path distance clamped to max_path_len
        edge: (J, J) int64, edge type (range depends on use_kinematic_chain)
    """
    n = len(parents)

    # --- children count ---
    n_children = [0] * n
    for i in range(n):
        p = parents[i]
        if 0 <= p < n:
            n_children[p] += 1

    # --- graph distance (Floyd-Warshall) ---
    dist = np.full((n, n), 999, dtype=np.int64)
    np.fill_diagonal(dist, 0)
    for i, p in enumerate(parents):
        if 0 <= p < n:
            dist[i, p] = dist[p, i] = 1
    for k in range(n):
        for i in range(n):
            for j in range(n):
                if dist[i, k] + dist[k, j] < dist[i, j]:
                    dist[i, j] = dist[i, k] + dist[k, j]
    dist = np.clip(dist, 0, max_path_len)

    # --- ancestor sets (for chain checks) ---
    # ancestor_set[i] = set of all proper ancestors of i
    ancestor_set = [set() for _ in range(n)]
    for i in range(n):
        curr = parents[i]
        while 0 <= curr < n:
            ancestor_set[i].add(curr)
            curr = parents[curr]

    def in_same_chain(i, j):
        """True if j is a proper ancestor of i AND no branching node lies strictly between them."""
        intermediates = []
        curr = parents[i]
        while 0 <= curr < n and curr != j:
            intermediates.append(curr)
            curr = parents[curr]
        if curr != j:
            return False  # j is not an ancestor of i
        return all(n_children[k] <= 1 for k in intermediates)

    # --- Shared semantic edge assignment ---
    # Both schemes use the same 6 base types (0-5); the 8-type scheme additionally
    # distinguishes chain_ancestor (6) and chain_descendant (7) from no_relation (4).
    edge = np.full((n, n), 4, dtype=np.int64)  # default: no_relation

    for i in range(n):
        is_leaf = (n_children[i] == 0)
        edge[i, i] = 5 if is_leaf else 0  # end_effector or self

        p_i = parents[i] if 0 <= parents[i] < n else -1

        for j in range(n):
            if i == j:
                continue
            p_j = parents[j] if 0 <= parents[j] < n else -1

            if j == p_i:
                edge[i, j] = 1  # direct parent
            elif p_j == i:
                edge[i, j] = 2  # direct child
            elif p_i >= 0 and p_j == p_i:
                edge[i, j] = 3  # sibling
            elif use_kinematic_chain:
                # Only assign chain types when the flag is enabled
                if j in ancestor_set[i] and dist[i, j] > 1:
                    if in_same_chain(i, j):
                        edge[i, j] = 6  # chain_ancestor
                elif i in ancestor_set[j] and dist[i, j] > 1:
                    if in_same_chain(j, i):
                        edge[i, j] = 7  # chain_descendant
            # else: distant pairs remain no_relation (4) in both schemes

    return dist, edge


def compute_same_chain_matrix(parents):
    """
    Compute same_chain[i,j] = 1 if joints i and j belong to the same linear
    kinematic chain (maximal path with no branching between them).

    Algorithm: DFS from root, assigning chain IDs. Branch points start a new
    chain for each child; single-child nodes continue the same chain.

    Returns:
        same_chain: (J, J) int8 array, 1 = same chain, 0 = different chain
    """
    n = len(parents)
    children = [[] for _ in range(n)]
    root = 0
    for i in range(n):
        p = parents[i]
        if 0 <= p < n:
            children[p].append(i)
        else:
            root = i

    chain_ids = np.full(n, -1, dtype=np.int64)
    chain_counter = 0
    stack = [(root, chain_counter)]
    while stack:
        node, cur_chain = stack.pop()
        chain_ids[node] = cur_chain
        child_list = children[node]
        if len(child_list) == 1:
            stack.append((child_list[0], cur_chain))
        elif len(child_list) > 1:
            for child in child_list:
                chain_counter += 1
                stack.append((child, chain_counter))

    same = (chain_ids[:, None] == chain_ids[None, :]).astype(np.int8)
    # Unassigned joints (isolated) should not match anything
    bad = (chain_ids == -1)
    same[bad, :] = 0
    same[:, bad] = 0
    return same
