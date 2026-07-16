import numpy as _np
from scipy.spatial.distance import cdist


def bcube_from_bbox(bbox):
    min_value, max_value = _np.min(bbox), _np.max(bbox)
    return _np.array([[min_value, max_value]] * 3)


def tuple2index(t):
    id_x, id_y, id_z = t
    return id_x + id_y * 2 + id_z * 4


def index2tuple(i):
    id_z = i // 4
    id_y = (i % 4) // 2
    id_x = (i % 4) % 2
    return (id_x, id_y, id_z)


def admissibility(bbox1, bbox2, max_element_diameter):
    # Diam:
    diam = _np.max(
        _np.linalg.norm([bbox1[:, 1] - bbox1[:, 0], bbox2[:, 1] - bbox2[:, 0]], axis=1)
    )
    # print(diam)

    # Dist: (min of distance between all vertices)
    vertex_bbox1 = []
    for x in bbox1[0, :]:
        for y in bbox1[1, :]:
            for z in bbox1[2, :]:
                vertex_bbox1.append([x, y, z])

    vertex_bbox2 = []
    for x in bbox2[0, :]:
        for y in bbox2[1, :]:
            for z in bbox2[2, :]:
                vertex_bbox2.append([x, y, z])
    dist = _np.min(cdist(vertex_bbox1, vertex_bbox2))
    # print(dist)

    return diam <= dist and 2 * max_element_diameter < dist


def imap_wrapper(arg):
    """Wrapper to apply multiple arguments to tree3d_construction_mp() in an imap function of multiprocessing"""
    return tree3d_construction_mp(*arg)


def tree3d_construction_mp(node, adm_fun, max_element_diameter, Node3D):
    """
    Builds Tree3D starting from a specific node.
    This function is called by imap_wrapper in Tree3D.generate_adm_tree_mp and Tree3D.DEBUG_generate_tree_and_compress.
    """

    # We start by the given node of the Tree:
    nodes_3d_to_add = [node]

    adm_leaves = []
    nadm_leaves = []
    nodes_count = 0
    deepest_level = 0

    while nodes_3d_to_add:
        node_3d = nodes_3d_to_add.pop()
        children1 = node_3d.node1.children.flatten()
        children2 = node_3d.node2.children.flatten()

        for i, child1 in enumerate(children1):
            if not child1:
                continue
            for j, child2 in enumerate(children2):
                if not child2:
                    continue
                adm = adm_fun(child1.bbox, child2.bbox, max_element_diameter)
                new_node_3d = Node3D(
                    node1=child1, node2=child2, level=child1.level, adm=adm, leaf=adm
                )

                # Check and update deepest level of Tree3D:
                if new_node_3d.level > deepest_level:
                    deepest_level = new_node_3d.level

                # If admissible, stop constructing the branch.
                if adm:
                    adm_leaves.append(new_node_3d)

                # If not admissible, add to the stack (only if both, node1 and node2, have children).
                # Else, declare the Node3D as not admissible and cut the branch.
                else:
                    if (
                        new_node_3d.node1.has_children
                        and new_node_3d.node2.has_children
                    ):
                        nodes_3d_to_add.append(new_node_3d)
                    else:
                        new_node_3d.leaf = True
                        nadm_leaves.append(new_node_3d)
                nodes_count += 1

    return adm_leaves, nadm_leaves, nodes_count, deepest_level


def load_tree3d(filename):
    """Loads Tree3D from file"""

    # Load pickle:
    import pickle

    with open(filename, "rb") as inp:
        tree = pickle.load(inp)

    # Compile NumbaNode3D jitclass:
    from MyHM.numba import wrapper_numba_node3d

    NumbaNode3D = wrapper_numba_node3d(
        tree.octree1.root.dof_indices.dtype,
        tree.octree2.root.dof_indices.dtype,
        tree.dtype,
    )
    tree.NumbaNode3D = NumbaNode3D

    # Create the corresponding NumbaNode3D of each leaf:
    from itertools import chain

    for leaf in chain(tree.adm_leaves, tree.nadm_leaves):
        # Fill NumbaNode3D:
        nb_node = NumbaNode3D(leaf.node1.dof_indices, leaf.node2.dof_indices)
        nb_node.matrix_block = leaf.matrix_block
        nb_node.u_vectors = leaf.u_vectors
        nb_node.v_vectors = leaf.v_vectors

        # Add references:
        leaf.nb_compression_node = nb_node
        if leaf.adm:
            tree.nb_adm_leaves.append(nb_node)
        else:
            tree.nb_nadm_leaves.append(nb_node)

    # python.list to numba.typed.List:
    from numba.typed import List

    tree.nb_adm_leaves = List(tree.nb_adm_leaves)
    tree.nb_nadm_leaves = List(tree.nb_nadm_leaves)

    return tree
