import numpy as _np
from time import time
from MyHM.structures.octree import Node, Octree
from MyHM.structures.utils import admissibility
from MyHM.structures.utils import tuple2index
from itertools import chain
from numba.typed import List

from tqdm import tqdm

tqdm.monitor_interval = (
    0  # Turn off the tqdm monitor (Thread that checks for progress bar updates).
)


# Tree 3D:
class Node3D:
    pass


class Node3D:
    def __init__(self, node1: Node, node2: Node, level: int, adm: bool, leaf: bool):
        """
        Parameters:
        -
        """
        self.node1 = node1
        self.node2 = node2
        self.level = level
        self.adm = adm
        self.leaf = leaf

        self.matrix_block = None  # Type: _np.array
        self.u_vectors = None  # Type: _np.array
        self.v_vectors = None  # Type: _np.array
        self.nb_compression_node = None  # Type: NumbaNode3D
        self.stats = {"compression_storage": 0, "full_storage": 0}


class Tree3D:
    def __init__(self, octree1: Octree, octree2: Octree, dtype=_np.complex128):
        self.octree1 = octree1
        self.octree2 = octree2

        self.max_element_diameter = max(
            octree1.max_element_diameter, octree2.max_element_diameter
        )
        self.adm_leaves = []  # Quick access to admissible leaves of the tree
        self.nadm_leaves = []  # Quick access to not admissible leaves of the tree
        self.nb_adm_leaves = (
            []
        )  # Quick access to admissible leaves of the tree (numba nodes)
        self.nb_nadm_leaves = (
            []
        )  # Quick access to not admissible leaves of the tree (numba nodes)
        self.deepest_level = 0  # Deepest level reached in construction
        self.dtype = dtype  # Data type of values in tree (matrix.dtype)
        self.shape = self.shape()  # Shape of tree (same as complete matrix)
        self.stats = {
            "number_of_nodes": 0,
            "number_of_leaves": 0,
            "number_of_adm_leaves": 0,
            "number_of_not_adm_leaves": 0,
        }

        # Compile NumbaNode3D jitclass:
        from MyHM.numba import wrapper_numba_node3d

        self.NumbaNode3D = wrapper_numba_node3d(
            self.octree1.root.dof_indices.dtype,
            self.octree2.root.dof_indices.dtype,
            self.dtype,
        )

    def reset_tree(self):
        """Resets all information in the tree (leaves and compression)."""
        self.adm_leaves = []
        self.nadm_leaves = []
        self.nb_adm_leaves = []
        self.nb_nadm_leaves = []
        self.deepest_level = 0
        self.stats = {
            "number_of_nodes": 0,
            "number_of_leaves": 0,
            "number_of_adm_leaves": 0,
            "number_of_not_adm_leaves": 0,
        }

    def save_tree(self, filename):
        """Saves Tree3D with pickle."""

        # Remove unpickleable objects:
        aux_NumbaNode3D = self.NumbaNode3D
        self.NumbaNode3D = None
        aux_nb_adm_leaves = self.nb_adm_leaves
        aux_nb_nadm_leaves = self.nb_nadm_leaves
        for leaf in chain(self.adm_leaves, self.nadm_leaves):
            leaf.nb_compression_node = None
        self.nb_adm_leaves = []
        self.nb_nadm_leaves = []

        # Save tree with pickle:
        import pickle

        with open(filename, "wb") as outp:
            pickle.dump(self, outp)

        # Add again unpickleable objects:
        self.NumbaNode3D = aux_NumbaNode3D
        self.nb_adm_leaves = aux_nb_adm_leaves
        self.nb_nadm_leaves = aux_nb_nadm_leaves
        for i in range(len(self.adm_leaves)):
            self.adm_leaves[i].nb_compression_node = self.nb_adm_leaves[i]
        for i in range(len(self.nadm_leaves)):
            self.nadm_leaves[i].nb_compression_node = self.nb_nadm_leaves[i]

    def generate_adm_tree(
        self, adm_fun=admissibility, show_progress=False, update_rate=0.01
    ):
        # Reset tree data:
        self.reset_tree()

        # We start by the root of the Tree:
        nodes_3d_to_add = [
            Node3D(
                node1=self.octree1.root,
                node2=self.octree2.root,
                level=0,
                adm=False,
                leaf=False,
            )
        ]
        self.stats["number_of_nodes"] += 1

        # Progress bar:
        if show_progress:
            print("Progress (Generation of Admissibility Tree):")
            maxmin_deep = min(self.octree1.deepest_level, self.octree2.deepest_level)
            pbar_total = sum((64**i for i in range(maxmin_deep + 1))) - 1
            pbar = tqdm(
                total=pbar_total, miniters=pbar_total * update_rate
            )  # Not maxinterval because we turned off the tqdm.monitor
            # bar_format='{percentage:3.0f}%|{bar}| [{elapsed}]'
            # bar_format='{percentage:3.0f}%|{bar}| [{elapsed}<{remaining}, {rate_fmt}{postfix}]'

        while nodes_3d_to_add:
            node_3d = nodes_3d_to_add.pop()
            children1 = node_3d.node1.children.flatten()
            children2 = node_3d.node2.children.flatten()

            for i, child1 in enumerate(children1):
                if not child1:
                    # Progress bar:
                    if show_progress:
                        # pbar.update(8*sum((64**i for i in range(maxmin_deep-node_3d.level))))
                        pbar.update(
                            8 * sum((64**i for i in range(maxmin_deep - node_3d.level)))
                        )
                    continue
                for j, child2 in enumerate(children2):
                    if not child2:
                        # Progress bar:
                        if show_progress:
                            # pbar.update(sum((64**i for i in range(maxmin_deep-node_3d.level))))
                            pbar.update(
                                sum((64**i for i in range(maxmin_deep - node_3d.level)))
                            )
                        continue
                    adm = adm_fun(child1.bbox, child2.bbox, self.max_element_diameter)
                    new_node_3d = Node3D(
                        node1=child1,
                        node2=child2,
                        level=child1.level,
                        adm=adm,
                        leaf=adm,
                    )

                    # Progress bar:
                    if show_progress:
                        # pbar.update(1)
                        pbar.update(1)

                    # Check and update deepest level of Tree3D:
                    if new_node_3d.level > self.deepest_level:
                        self.deepest_level = new_node_3d.level

                    # If admissible, stop constructing the branch.
                    if adm:
                        self.adm_leaves.append(new_node_3d)
                        nb_node = self.NumbaNode3D(
                            new_node_3d.node1.dof_indices, new_node_3d.node2.dof_indices
                        )
                        self.nb_adm_leaves.append(nb_node)
                        new_node_3d.nb_compression_node = nb_node
                        self.stats["number_of_leaves"] += 1
                        self.stats["number_of_adm_leaves"] += 1

                        # Progress bar:
                        if show_progress:
                            # pbar.update(sum((64**i for i in range(1, maxmin_deep-node_3d.level))))
                            pbar.update(
                                sum(
                                    (
                                        64**i
                                        for i in range(1, maxmin_deep - node_3d.level)
                                    )
                                )
                            )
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
                            self.nadm_leaves.append(new_node_3d)
                            nb_node = self.NumbaNode3D(
                                new_node_3d.node1.dof_indices,
                                new_node_3d.node2.dof_indices,
                            )
                            self.nb_nadm_leaves.append(nb_node)
                            new_node_3d.nb_compression_node = nb_node
                            self.stats["number_of_leaves"] += 1
                            self.stats["number_of_not_adm_leaves"] += 1

                            # Progress bar:
                            if show_progress:
                                # pbar.update(sum((64**i for i in range(1, maxmin_deep-node_3d.level))))
                                pbar.update(
                                    sum(
                                        (
                                            64**i
                                            for i in range(
                                                1, maxmin_deep - node_3d.level
                                            )
                                        )
                                    )
                                )
                    self.stats["number_of_nodes"] += 1

        # Progress bar:
        if show_progress:
            pbar.close()

        self.nb_adm_leaves = List(self.nb_adm_leaves)
        self.nb_nadm_leaves = List(self.nb_nadm_leaves)

    def generate_adm_tree_mp(self, n_processes=None, adm_fun=admissibility):
        """Constructs Tree3D in parallel using multiprocessing."""

        # Reset tree data:
        self.reset_tree()

        if n_processes is None:
            from multiprocessing import cpu_count

            # One worker will process the results of the others as they come in:
            n_processes = cpu_count() - 1

        # We explore the tree (BFS) until we get enough tasks to perform or we finish traversing it:
        from collections import deque

        children_3d = deque(
            [
                Node3D(
                    node1=self.octree1.root,
                    node2=self.octree2.root,
                    level=0,
                    adm=False,
                    leaf=False,
                )
            ]
        )
        self.stats["number_of_nodes"] += 1
        while len(children_3d) < n_processes and len(children_3d) > 0:
            node_3d = children_3d.popleft()
            children1 = node_3d.node1.children.flatten()
            children2 = node_3d.node2.children.flatten()
            for i, child1 in enumerate(children1):
                if not child1:
                    continue
                for j, child2 in enumerate(children2):
                    if not child2:
                        continue
                    adm = adm_fun(child1.bbox, child2.bbox, self.max_element_diameter)
                    new_node_3d = Node3D(
                        node1=child1,
                        node2=child2,
                        level=child1.level,
                        adm=adm,
                        leaf=adm,
                    )

                    # Check and update deepest level of Tree3D:
                    if new_node_3d.level > self.deepest_level:
                        self.deepest_level = new_node_3d.level

                    # If admissible, stop constructing the branch.
                    if adm:
                        self.adm_leaves.append(new_node_3d)
                        nb_node = self.NumbaNode3D(
                            new_node_3d.node1.dof_indices, new_node_3d.node2.dof_indices
                        )
                        self.nb_adm_leaves.append(nb_node)
                        new_node_3d.nb_compression_node = nb_node

                    # If not admissible, add to the stack (only if both, node1 and node2, have children).
                    # Else, declare the Node3D as not admissible and cut the branch.
                    else:
                        if (
                            new_node_3d.node1.has_children
                            and new_node_3d.node2.has_children
                        ):
                            children_3d.append(new_node_3d)
                        else:
                            new_node_3d.leaf = True
                            self.nadm_leaves.append(new_node_3d)
                            nb_node = self.NumbaNode3D(
                                new_node_3d.node1.dof_indices,
                                new_node_3d.node2.dof_indices,
                            )
                            self.nb_nadm_leaves.append(nb_node)
                            new_node_3d.nb_compression_node = nb_node
                    self.stats["number_of_nodes"] += 1

        # Multiprocessing:
        from multiprocessing import Pool
        from itertools import repeat
        from MyHM.structures.utils import imap_wrapper

        # Initiate the pool of workers:
        if len(children_3d) > 0:
            print("Progress (Generation of Admissibility Tree):")
            with Pool(n_processes) as pool:
                # Call pool of workers and receive unordered results:
                for result in tqdm(
                    pool.imap_unordered(
                        imap_wrapper,
                        zip(
                            children_3d,
                            repeat(adm_fun),
                            repeat(self.max_element_diameter),
                            repeat(Node3D),
                        ),
                    ),
                    total=len(children_3d),
                ):
                    # Process results:
                    self.adm_leaves += result[0]
                    self.nadm_leaves += result[1]
                    self.stats["number_of_nodes"] += result[2]
                    if result[3] > self.deepest_level:
                        self.deepest_level = result[3]

                    # Construct Numba Nodes: (can't be pickled, so we have to do it outside)
                    for leaf in result[0]:
                        nb_node = self.NumbaNode3D(
                            leaf.node1.dof_indices, leaf.node2.dof_indices
                        )
                        self.nb_adm_leaves.append(nb_node)
                        leaf.nb_compression_node = nb_node
                    for leaf in result[1]:
                        nb_node = self.NumbaNode3D(
                            leaf.node1.dof_indices, leaf.node2.dof_indices
                        )
                        self.nb_nadm_leaves.append(nb_node)
                        leaf.nb_compression_node = nb_node

        # Get final stats:
        self.stats["number_of_adm_leaves"] = len(self.adm_leaves)
        self.stats["number_of_not_adm_leaves"] = len(self.nadm_leaves)
        self.stats["number_of_leaves"] = len(self.adm_leaves) + len(self.nadm_leaves)

        self.nb_adm_leaves = List(self.nb_adm_leaves)
        self.nb_nadm_leaves = List(self.nb_nadm_leaves)

        assert len(self.adm_leaves) == len(
            self.nb_adm_leaves
        ), "Error: Must have same size."
        assert len(self.nadm_leaves) == len(
            self.nb_nadm_leaves
        ), "Error: Must have same size."

    def DEBUG_generate_tree_and_compress(
        self,
        n_chunks,
        info,
        numba_assembler,
        numba_compressor,
        epsilon,
        n_processes=None,
        adm_fun=admissibility,
        show_compression_progress=False,
        update_interval=3600,
    ):
        """
        DEBUG VERSION: Builds and compresses the Tree3D in parallel and in chunks using multiprocessing.
        The compression results are not saved, only the dimensions.
        This version is used to study the complexity of hierarchical
        matrices without needing to store the compressed matrix itself.
        """

        # Reset tree data:
        self.reset_tree()

        if n_processes is None:
            from multiprocessing import cpu_count

            # One worker will process the results of the others as they come in:
            n_processes = cpu_count() - 1

        # We explore the tree (BFS) until we get enough tasks to perform or we finish traversing it:
        from collections import deque

        children_3d = deque(
            [
                Node3D(
                    node1=self.octree1.root,
                    node2=self.octree2.root,
                    level=0,
                    adm=False,
                    leaf=False,
                )
            ]
        )
        self.stats["number_of_nodes"] += 1
        while len(children_3d) < n_processes and len(children_3d) > 0:
            node_3d = children_3d.popleft()
            children1 = node_3d.node1.children.flatten()
            children2 = node_3d.node2.children.flatten()
            for i, child1 in enumerate(children1):
                if not child1:
                    continue
                for j, child2 in enumerate(children2):
                    if not child2:
                        continue
                    adm = adm_fun(child1.bbox, child2.bbox, self.max_element_diameter)
                    new_node_3d = Node3D(
                        node1=child1,
                        node2=child2,
                        level=child1.level,
                        adm=adm,
                        leaf=adm,
                    )

                    # Check and update deepest level of Tree3D:
                    if new_node_3d.level > self.deepest_level:
                        self.deepest_level = new_node_3d.level

                    # If admissible, stop constructing the branch.
                    if adm:
                        self.adm_leaves.append(new_node_3d)
                        self.stats["number_of_leaves"] += 1
                        self.stats["number_of_adm_leaves"] += 1

                    # If not admissible, add to the stack (only if both, node1 and node2, have children).
                    # Else, declare the Node3D as not admissible and cut the branch.
                    else:
                        if (
                            new_node_3d.node1.has_children
                            and new_node_3d.node2.has_children
                        ):
                            children_3d.append(new_node_3d)
                        else:
                            new_node_3d.leaf = True
                            self.nadm_leaves.append(new_node_3d)
                            self.stats["number_of_leaves"] += 1
                            self.stats["number_of_not_adm_leaves"] += 1
                    self.stats["number_of_nodes"] += 1

        # Compression:
        from time import time

        print("\nChunk: 0 (Leaves before parallelisation)")
        if len(self.nadm_leaves) + len(self.adm_leaves) > 0:
            print("Compression: (chunk 0)")
            t0 = time()
            self.add_compressed_matrix_numba_debug(
                info,
                numba_assembler,
                numba_compressor,
                epsilon,
                show_progress=show_compression_progress,
                update_interval=update_interval,
            )
            tf = time()
            print(f"Time of compression (numba assembly): {tf-t0} s")
        used_storage = self.calculate_compressed_matrix_storage()
        print(f"Chunk 0 used storage: {used_storage}")
        biggest_value = 0
        for leaf in self.adm_leaves:
            if leaf.stats["compression_storage"] > biggest_value:
                biggest_value = leaf.stats["compression_storage"]
        print()

        # Multiprocessing:
        from multiprocessing import Pool
        from itertools import repeat
        from MyHM.structures.utils import imap_wrapper

        if len(children_3d) > 0:
            print("Progress (Generation of Admissibility Tree by chunks):\n")
            n_tasks = len(children_3d)
            for i in range(n_chunks):
                print("Chunk:", i + 1)

                # Reset Tree:
                self.adm_leaves = []
                self.nadm_leaves = []

                # Chunks:
                if i < n_tasks % n_chunks:
                    size = n_tasks // n_chunks + 1
                    first = i * size
                else:
                    size = n_tasks // n_chunks
                    first = i * size + n_tasks % n_chunks

                # Generation of chunk of tree (Parallel):
                from itertools import islice

                print("Generation of tree:")
                chunk = islice(
                    children_3d, first, first + size
                )  # children_3d[first : first + size]
                # Initiate the pool of workers:
                with Pool(n_processes) as pool:
                    for result in tqdm(
                        pool.imap_unordered(
                            imap_wrapper,
                            zip(
                                chunk,
                                repeat(adm_fun),
                                repeat(self.max_element_diameter),
                                repeat(Node3D),
                            ),
                        ),
                        total=size,
                    ):
                        # Process results:
                        self.adm_leaves += result[0]
                        self.nadm_leaves += result[1]
                        if result[3] > self.deepest_level:
                            self.deepest_level = result[3]

                        # Update stats:
                        self.stats["number_of_nodes"] += result[2]
                        self.stats["number_of_adm_leaves"] += len(result[0])
                        self.stats["number_of_not_adm_leaves"] += len(result[1])
                        self.stats["number_of_leaves"] += len(result[0]) + len(
                            result[1]
                        )

                # Compression:
                print(f"Compression: (chunk {i+1})")
                from time import time

                t0 = time()
                self.add_compressed_matrix_numba_debug(
                    info,
                    numba_assembler,
                    numba_compressor,
                    epsilon,
                    show_progress=show_compression_progress,
                    update_interval=update_interval,
                )
                tf = time()
                print(f"Time of compression (numba assembly): {tf-t0} s")
                used_storage += self.calculate_compressed_matrix_storage()
                print(
                    f"Chunk used storage: {self.calculate_compressed_matrix_storage()}"
                )
                print("Calculated storage so far:", used_storage)

                # Biggest value:
                for leaf in self.adm_leaves:
                    if leaf.stats["compression_storage"] > biggest_value:
                        biggest_value = leaf.stats["compression_storage"]

                print()
        return used_storage, biggest_value

    def add_compressed_matrix_numba_debug(
        self,
        info,
        numba_assembler,
        numba_compressor,
        epsilon,
        show_progress=False,
        update_interval=3600,
    ):
        """
        DEBUG VERSION: It makes the same calculations as normal compression but only saves the
        dimensions of the results. This version is used to study the complexity of hierarchical
        matrices without needing to store the compressed matrix itself.
        """

        # Clear compression:
        self.clear_compression()
        self.clear_compression_nb()

        # Get arguments:
        nodes_rows = []
        nodes_cols = []
        # for leaf in self.nadm_leaves:
        #     nodes_rows.append(leaf.node1.dof_indices)
        #     nodes_cols.append(leaf.node2.dof_indices)
        n_adm = len(self.adm_leaves)
        for leaf in self.adm_leaves:
            nodes_rows.append(leaf.node1.dof_indices)
            nodes_cols.append(leaf.node2.dof_indices)
        nodes_rows = List(nodes_rows)
        nodes_cols = List(nodes_cols)

        if n_adm > 0:
            # == COMPILATION  ==
            # ===================================================
            from MyHM.numba import parallel_compression_numba_debug

            print("Compiling...")
            t0 = time()
            # Create simple List to compile function.:
            basic_rows = List([self.octree1.root.dof_indices[:1]])
            basic_cols = List([self.octree2.root.dof_indices[:1]])
            # Compiling the function:
            if show_progress:
                from numba_progress import ProgressBar

                with ProgressBar(
                    total=1, disable=True, update_interval=update_interval
                ) as pbar:  # disabled pbar to avoid unwanted prints.
                    _, _ = parallel_compression_numba_debug(
                        basic_rows,
                        basic_cols,
                        info,
                        numba_assembler,
                        numba_compressor,
                        epsilon,
                        self.dtype,
                        pbar,
                    )
            else:
                _, _ = parallel_compression_numba_debug(
                    basic_rows,
                    basic_cols,
                    info,
                    numba_assembler,
                    numba_compressor,
                    epsilon,
                    self.dtype,
                )
            tf = time()
            print("Compilation time:", tf - t0, "s")
            # print("Signature:", numba_assembler.signatures)
            # ===================================================

            # Call to njit function:
            if show_progress:
                with ProgressBar(total=n_adm, update_interval=update_interval) as pbar:
                    _, results_adm = parallel_compression_numba_debug(
                        nodes_rows,
                        nodes_cols,
                        info,
                        numba_assembler,
                        numba_compressor,
                        epsilon,
                        self.dtype,
                        pbar,
                    )
            else:
                _, results_adm = parallel_compression_numba_debug(
                    nodes_rows,
                    nodes_cols,
                    info,
                    numba_assembler,
                    numba_compressor,
                    epsilon,
                    self.dtype,
                )
            # print("Signature:", numba_assembler.signatures)

            # Save results in tree (adm):
            for i in range(len(self.adm_leaves)):
                leaf = self.adm_leaves[i]
                leaf.stats["compression_storage"] = results_adm[i]
                leaf.stats["full_storage"] = len(leaf.node1.dof_indices) * len(
                    leaf.node2.dof_indices
                )

        # Save results in tree (nadm):
        for i in range(len(self.nadm_leaves)):
            leaf = self.nadm_leaves[i]
            leaf.stats["full_storage"] = len(leaf.node1.dof_indices) * len(
                leaf.node2.dof_indices
            )

    def add_compressed_matrix_numba(
        self,
        info,
        numba_assembler,
        numba_compressor,
        epsilon,
        show_progress=False,
        update_interval=3600,
        pbar_notebook=None,
    ):
        """
        Adds the compressed matrix using a custom assembler (does not require the full matrix).
        Parallel implementation with Numba.

        Parameters
        ----------
        info : Info_VSIE, Info_BEM
            Jitclass contains all the necessary information for the VSIE and BEM kernels, respectively.
        numba_assembler : callable (@njit)
            Operator to calculate the corresponding block of the dense matrix.
        numba_compressor : callable (@njit)
            ACA function to compress the matrix.
        epsilon : float
            Error tolerance for the ACA algorithm.
        show_progress : bool, optional
            Show progress bar during compression, by default False.
        update_interval : int, optional
            Time interval for updating the progress bar, by default 3600.
        pbar_notebook : bool, optional
            Enforce a notebook-style progress bar in python notebooks; by default, select the one that matches the environment.
        """

        assert (
            len(self.nb_adm_leaves) + len(self.nb_nadm_leaves) > 0
        ), "There are no leaves in Tree to compress."

        # Clear compression:
        self.clear_compression()
        self.clear_compression_nb()

        # == COMPILATION  ==
        # ===================================================
        from MyHM.numba import parallel_compression_numba

        print("Compiling...")
        t0 = time()
        # Create simple NumbaNode3D to compile function.:
        basic_node = self.NumbaNode3D(
            self.octree1.root.dof_indices[:1], self.octree2.root.dof_indices[:1]
        )
        basic_leaves = List([basic_node])
        # Compiling the function:
        if show_progress:
            from numba_progress import ProgressBar

            with ProgressBar(
                total=2,
                disable=True,
                update_interval=update_interval,
                notebook=pbar_notebook,
            ) as pbar:  # disabled pbar to avoid unwanted prints.
                parallel_compression_numba(
                    basic_leaves,
                    basic_leaves,
                    info,
                    numba_assembler,
                    numba_compressor,
                    epsilon,
                    self.dtype,
                    pbar,
                )
        else:
            parallel_compression_numba(
                basic_leaves,
                basic_leaves,
                info,
                numba_assembler,
                numba_compressor,
                epsilon,
                self.dtype,
            )
        tf = time()
        print("Compilation time:", tf - t0, "s")
        # print("Signature:", numba_assembler.signatures)
        # ===================================================

        # Call to njit function:
        if show_progress:
            with ProgressBar(
                total=len(self.nb_adm_leaves) + len(self.nb_nadm_leaves),
                update_interval=update_interval,
                notebook=pbar_notebook,
            ) as pbar:
                parallel_compression_numba(
                    self.nb_adm_leaves,
                    self.nb_nadm_leaves,
                    info,
                    numba_assembler,
                    numba_compressor,
                    epsilon,
                    self.dtype,
                    pbar,
                )
        else:
            parallel_compression_numba(
                self.nb_adm_leaves,
                self.nb_nadm_leaves,
                info,
                numba_assembler,
                numba_compressor,
                epsilon,
                self.dtype,
            )
        # print("Signature:", numba_assembler.signatures)

        # Transfer compression information to the Node3D for compatibility reasons:
        for leaf in self.adm_leaves:
            if leaf.nb_compression_node.matrix_block is None:
                leaf.u_vectors = leaf.nb_compression_node.u_vectors
                leaf.v_vectors = leaf.nb_compression_node.v_vectors
                leaf.stats["compression_storage"] = _np.prod(
                    leaf.u_vectors.shape
                ) + _np.prod(leaf.v_vectors.shape)
            else:
                leaf.matrix_block = leaf.nb_compression_node.matrix_block
                leaf.stats["compression_storage"] = _np.prod(leaf.matrix_block.shape)
            leaf.stats["full_storage"] = len(leaf.node1.dof_indices) * len(
                leaf.node2.dof_indices
            )
        for leaf in self.nadm_leaves:
            leaf.matrix_block = leaf.nb_compression_node.matrix_block
            # leaf.stats["compression_storage"] = _np.prod(leaf.matrix_block.shape)
            leaf.stats["full_storage"] = len(leaf.node1.dof_indices) * len(
                leaf.node2.dof_indices
            )

    def clear_compression(self):
        """
        Removes all data associated to the matrix compression
        """
        for leaf in chain(self.adm_leaves, self.nadm_leaves):
            leaf.u_vectors = None
            leaf.v_vectors = None
            leaf.matrix_block = None
            leaf.stats["full_storage"] = 0
            leaf.stats["compression_storage"] = 0

    def clear_compression_nb(self):
        """
        Removes all data associated to the matrix compression in the numba nodes
        """
        for leaf in chain(self.nb_adm_leaves, self.nb_nadm_leaves):
            leaf.matrix_block = None
            leaf.u_vectors = None
            leaf.v_vectors = None

    def get_matrix_from_compression(self):
        """Builds dense matrix from compression."""
        m = len(self.octree1.root.points)
        n = len(self.octree2.root.points)
        A = _np.zeros((m, n), dtype=self.dtype)

        for leaf in chain(self.adm_leaves, self.nadm_leaves):
            rows = leaf.node1.dof_indices
            cols = leaf.node2.dof_indices
            mesh = _np.meshgrid(rows, cols, indexing="ij")
            if leaf.v_vectors is None:
                A[mesh[0], mesh[1]] = leaf.matrix_block
            else:
                A[mesh[0], mesh[1]] = _np.asarray(leaf.u_vectors).T @ _np.asarray(
                    leaf.v_vectors
                )
        return A

    def dot_python(self, b):
        """Matvec operation of tree with vector b (Python version)"""
        m = len(self.octree1.root.points)
        result_vector = _np.zeros(m, dtype=self.dtype)

        for leaf in self.nadm_leaves:
            rows = leaf.node1.dof_indices
            cols = leaf.node2.dof_indices
            result_vector[rows] += leaf.matrix_block @ b[cols]
        for leaf in self.adm_leaves:
            rows = leaf.node1.dof_indices
            cols = leaf.node2.dof_indices
            if leaf.v_vectors is None:
                result_vector[rows] += leaf.matrix_block @ b[cols]
            else:
                result_vector[rows] += leaf.u_vectors.T @ (leaf.v_vectors @ b[cols])
        return result_vector

    def dot_numba(self, b):
        """Matvec operation of tree with vector b (Parallel version with Numba)"""
        from MyHM.numba import numba_dot

        # Length result:
        m = len(self.octree1.root.points)
        return numba_dot(
            self.nb_adm_leaves, self.nb_nadm_leaves, self.dtype(b), m, self.dtype
        )

    def dot(self, b, dot_type="numba"):
        if dot_type == "numba":
            return self.dot_numba(b)
        elif dot_type == "python":
            return self.dot_python(b)
        else:
            raise NotImplementedError

    def check_valid_tree(self):
        """Checks if all the coordinates of the matrix are being considered in the leaves of the tree"""
        m = len(self.octree1.root.dof_indices)
        n = len(self.octree2.root.dof_indices)
        total = m * n
        count = 0

        for leaf in chain(self.adm_leaves, self.nadm_leaves):
            m_rows = len(leaf.node1.dof_indices)
            n_cols = len(leaf.node2.dof_indices)
            count += m_rows * n_cols

        if count != total:
            return False
        else:
            return True

    def calculate_compressed_matrix_storage(self, verbose=False):
        total_storage_in_use = _np.int64(0)

        for leaf in self.adm_leaves:
            total_storage_in_use += leaf.stats["compression_storage"]

        for leaf in self.nadm_leaves:
            total_storage_in_use += leaf.stats["full_storage"]

        if verbose:
            total_storage_without_compression = (
                self.calculate_matrix_storage_without_compression()
            )
            print(
                f"Total storage in use: \t\t\t{total_storage_in_use:>10} [floating point units]"
            )
            print(
                f"Total storage without compression: \t{total_storage_without_compression:>10} [floating point units]"
            )
            print(
                f"Percentage: \t\t\t\t{_np.round(total_storage_in_use / total_storage_without_compression * 100, decimals=2):>10} %"
            )

        return total_storage_in_use

    def calculate_matrix_storage_without_compression(self):
        total_storage_without_compression = len(self.octree1.root.dof_indices) * len(
            self.octree2.root.dof_indices
        )
        return total_storage_without_compression

    def print_leaves(self, file=None):
        for leaf in chain(self.adm_leaves, self.nadm_leaves):
            print(
                "|\t" * leaf.level
                + f"({leaf.node1.id}, {leaf.node2.id}) - Adm: {leaf.adm}",
                file=file,
            )

    def shape(self):
        return (len(self.octree1.root.dof_indices), len(self.octree2.root.dof_indices))

    def plot_storage_per_level(
        self, save=False, name="Storage_per_level.png", extra_title=""
    ):
        import matplotlib.pyplot as plt
        import seaborn as sns
        import pandas as pd

        compression_storages = [0.0] * (self.deepest_level + 1)
        full_storages = [0.0] * (self.deepest_level + 1)
        levels = list(range(self.deepest_level + 1))

        for leaf in self.adm_leaves:
            compression_storages[leaf.level] += leaf.stats["compression_storage"]
            full_storages[leaf.level] += leaf.stats["full_storage"]

        df = pd.DataFrame(
            {
                "Floating point units": compression_storages + full_storages,
                "Level": levels + levels,
                "Type": ["Compression"] * (self.deepest_level + 1)
                + ["Full"] * (self.deepest_level + 1),
            }
        )
        # Save df:
        if save:
            from os.path import splitext

            filename, _ = splitext(name)
            df.to_pickle(f"{filename}.pkl")

        ax = sns.barplot(
            df, x="Level", y="Floating point units", hue="Type", errorbar=None, gap=0
        )
        bar_labels = (
            _np.divide(
                compression_storages,
                full_storages,
                where=_np.asarray(full_storages) != 0,
                out=_np.zeros_like(compression_storages),
            )
            * 100
        )
        bar_labels = _np.round(bar_labels, decimals=2)
        ax.bar_label(
            ax.containers[0], fontsize=10, labels=map(lambda x: f"{x}%", bar_labels)
        )
        title = "Compression storage comparison (only adm leaves)"
        if extra_title:
            title += f"\n{extra_title}"
        plt.title(title)
        sns.move_legend(ax, "upper left")
        plt.tight_layout()
        if save:
            plt.savefig(name, bbox_inches="tight", dpi=600)
            plt.close()
        else:
            plt.show()

    def pairplot(self, save=False, name="Pairplot.png", extra_title=""):
        import matplotlib.pyplot as plt
        import seaborn as sns
        import pandas as pd

        block_sizes = []
        block_ranks = []
        block_levels = []

        for leaf in self.adm_leaves:
            block_sizes.append(
                min(len(leaf.node1.dof_indices), len(leaf.node2.dof_indices))
            )
            if leaf.v_vectors is None:
                block_ranks.append(block_sizes[-1])
            else:
                block_ranks.append(leaf.u_vectors.shape[0])
            block_levels.append(leaf.level)

        df = pd.DataFrame(
            {
                "Size": block_sizes,
                "Rank": block_ranks,
                "Ratio": _np.asarray(block_ranks) / _np.asarray(block_sizes),
                "Level": block_levels,
            }
        )
        # Save df:
        if save:
            from os.path import splitext

            filename, _ = splitext(name)
            df.to_pickle(f"{filename}.pkl")

        fig, axes = plt.subplots(3, 3, figsize=(10, 8))
        title = "Admissible leaves information"
        if extra_title:
            title += f"\n{extra_title}"
        fig.suptitle(title)
        sns.histplot(df["Size"], ax=axes[0, 0], stat="count")
        sns.histplot(df["Rank"], ax=axes[1, 1], stat="count")
        sns.histplot(df["Ratio"], ax=axes[2, 2], stat="count")
        sns.scatterplot(x=df["Size"], y=df["Rank"], hue=df["Level"], ax=axes[1, 0])
        sns.scatterplot(x=df["Size"], y=df["Ratio"], hue=df["Level"], ax=axes[2, 0])
        sns.scatterplot(x=df["Rank"], y=df["Ratio"], hue=df["Level"], ax=axes[2, 1])

        # Add new label (Size) to axis[0,0]
        ax2 = axes[0, 0].twinx()
        ax2.yaxis.tick_left()
        ax2.yaxis.set_label_position("left")
        ax2.set_ylabel(axes[2, 0].get_xlabel())
        ax2.tick_params(axis="y", length=0)
        ax2.set_yticklabels([])

        # Move y-axis of the plots in the diagonal to the right
        for i in range(3):
            axes[i, i].yaxis.tick_right()
            axes[i, i].yaxis.set_label_position("right")

        # Remove shared tick labels:
        axes[1, 0].set_xticklabels([])
        axes[0, 0].set_xticklabels([])
        axes[1, 1].set_xticklabels([])
        axes[2, 1].set_yticklabels([])

        # Remove shared axes labels:
        axes[0, 0].set_xlabel("")
        axes[1, 0].set_xlabel("")
        axes[1, 1].set_xlabel("")
        axes[2, 1].set_ylabel("")

        # Legends:
        fig.legend(
            *axes[1, 0].get_legend_handles_labels(),
            title="Level",
            bbox_to_anchor=axes[0, 2].get_position(),
        )  # loc='upper right'
        axes[1, 0].get_legend().remove()
        axes[2, 0].get_legend().remove()
        axes[2, 1].get_legend().remove()

        # Remove upper diagonal plots:
        hide_indices = _np.triu_indices_from(axes, 1)
        for i, j in zip(*hide_indices):
            axes[i, j].remove()
            axes[i, j] = None
            # axes[i, j].set_visible(False)

        plt.tight_layout(w_pad=-4)
        if save:
            plt.savefig(name, bbox_inches="tight", dpi=600)
            plt.close()
        else:
            plt.show()

    def compression_imshow(
        self,
        save=False,
        name="Imshow.png",
        extra_title="",
        sort=False,
        show_title=False,
    ):
        import matplotlib.pyplot as plt
        import matplotlib

        plt.rc("font", family="serif", size=16)
        plt.rc("text", usetex=True)

        m = len(self.octree1.root.points)
        n = len(self.octree2.root.points)
        A = _np.zeros((m, n), dtype=_np.float16)

        if sort:
            sorted_rows = []
            sorted_cols = []

            nodes_to_check = [self.octree1.root]
            while nodes_to_check:
                node = nodes_to_check.pop()
                if not node.has_children:
                    sorted_rows.extend(node.dof_indices)
                for child in node.children[::-1]:
                    if child:
                        nodes_to_check.append(child)

            if self.octree1 == self.octree2:
                sorted_cols = sorted_rows
            else:
                nodes_to_check = [self.octree2.root]
                while nodes_to_check:
                    node = nodes_to_check.pop()
                    if not node.has_children:
                        sorted_cols.extend(node.dof_indices)
                    for child in node.children[::-1]:
                        if child:
                            nodes_to_check.append(child)

        for leaf in chain(self.adm_leaves, self.nadm_leaves):
            rows = leaf.node1.dof_indices
            cols = leaf.node2.dof_indices
            mesh = _np.meshgrid(rows, cols, indexing="ij")

            size = min(len(leaf.node1.dof_indices), len(leaf.node2.dof_indices))
            if leaf.adm == False:
                rank = -size  # Different color for not admissible leaves
            elif leaf.v_vectors is None:
                rank = size
            else:
                rank = leaf.u_vectors.shape[0]
            A[mesh[0], mesh[1]] = rank / size

        # New colormap:
        color_n = 512
        cmap = plt.get_cmap("PRGn", color_n)
        # cmap = plt.get_cmap('RdBu', color_n)
        newcolors = cmap(_np.linspace(0, 1, color_n))
        red = _np.array([252 / 256, 3 / 256, 3 / 256, 1])
        newcolors[: color_n // 2] = red
        newcmp = matplotlib.colors.ListedColormap(newcolors)

        # Half colormap:
        halfcmp = matplotlib.colors.ListedColormap(newcolors[color_n // 2 :])
        halfvmin = 0.0
        halfvmax = 1.0
        halfnorm = matplotlib.colors.Normalize(vmin=halfvmin, vmax=halfvmax)

        for i in range(2):
            if i == 1 and not sort:
                continue

            plt.figure(figsize=(8, 6))
            if i == 0:
                im = plt.imshow(A, cmap=newcmp, vmin=-1.0, vmax=1.0)
                title = "Image of compression"
            else:
                im = plt.imshow(
                    A[_np.ix_(sorted_rows, sorted_cols)],
                    cmap=newcmp,
                    vmin=-1.0,
                    vmax=1.0,
                )
                title = "Image of compression (reordered)"

                from os.path import splitext

                split = splitext(name)
                name = split[0] + "_sorted" + split[1]

            if show_title:
                if extra_title:
                    title += f"\n{extra_title}"
                plt.title(title)

            ticks_n = 8
            plt.xticks(
                [i * n // ticks_n - 0.5 for i in range(ticks_n + 1)],
                [i * n // ticks_n for i in range(ticks_n + 1)],
                rotation=45,
            )
            plt.yticks(
                [i * m // ticks_n - 0.5 for i in range(ticks_n + 1)],
                [i * m // ticks_n for i in range(ticks_n + 1)],
            )
            plt.gca().tick_params(
                right=True, top=True, labelright=False, labeltop=False
            )

            # # Original colorbar:
            # plt.colorbar(im, orientation='vertical').set_label(label='compression rate',size=20)

            plt.tight_layout()

            # Create new colorbar from half colormap:
            cax, _ = matplotlib.colorbar.make_axes(plt.gca())
            matplotlib.colorbar.ColorbarBase(
                cax,
                cmap=halfcmp,
                norm=halfnorm,
            ).set_label(label="compression rate", size=20)

            if save:
                plt.savefig(name, bbox_inches="tight", dpi=600)
                plt.close()
            else:
                plt.show()

        plt.rcdefaults()

    def plot_node_adm(self, target_node, points):
        assert target_node != None, "Node is Null"

        import plotly.graph_objects as go

        nodes_to_plot = []
        for leaf in self.adm_leaves:
            length_id = leaf.level + 1
            target_node_id = target_node.id[:length_id]
            node1_id = leaf.node1.id[:length_id]
            node2_id = leaf.node2.id[:length_id]
            if target_node_id == node1_id and leaf.node2 not in nodes_to_plot:
                nodes_to_plot.append(leaf.node2)
            elif target_node_id == node2_id and leaf.node1 not in nodes_to_plot:
                nodes_to_plot.append(leaf.node1)

        # Now, we plot the admissibility of our node:
        all_vertices = _np.asarray(points).T
        bbox = target_node.bbox
        plots_data = [
            go.Scatter3d(
                x=all_vertices[0, :],
                y=all_vertices[1, :],
                z=all_vertices[2, :],
                mode="markers",
                marker=dict(size=1),
            ),
            go.Mesh3d(
                x=[
                    bbox[0, 0],
                    bbox[0, 0],
                    bbox[0, 1],
                    bbox[0, 1],
                    bbox[0, 0],
                    bbox[0, 0],
                    bbox[0, 1],
                    bbox[0, 1],
                ],
                y=[
                    bbox[1, 0],
                    bbox[1, 1],
                    bbox[1, 1],
                    bbox[1, 0],
                    bbox[1, 0],
                    bbox[1, 1],
                    bbox[1, 1],
                    bbox[1, 0],
                ],
                z=[
                    bbox[2, 0],
                    bbox[2, 0],
                    bbox[2, 0],
                    bbox[2, 0],
                    bbox[2, 1],
                    bbox[2, 1],
                    bbox[2, 1],
                    bbox[2, 1],
                ],
                i=[7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2],
                j=[3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3],
                k=[0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6],
                opacity=0.2,
                flatshading=True,
                color="#EF553B",
            ),
        ]
        for node in nodes_to_plot:
            bbox = node.bbox
            plots_data.append(
                go.Mesh3d(
                    x=[
                        bbox[0, 0],
                        bbox[0, 0],
                        bbox[0, 1],
                        bbox[0, 1],
                        bbox[0, 0],
                        bbox[0, 0],
                        bbox[0, 1],
                        bbox[0, 1],
                    ],
                    y=[
                        bbox[1, 0],
                        bbox[1, 1],
                        bbox[1, 1],
                        bbox[1, 0],
                        bbox[1, 0],
                        bbox[1, 1],
                        bbox[1, 1],
                        bbox[1, 0],
                    ],
                    z=[
                        bbox[2, 0],
                        bbox[2, 0],
                        bbox[2, 0],
                        bbox[2, 0],
                        bbox[2, 1],
                        bbox[2, 1],
                        bbox[2, 1],
                        bbox[2, 1],
                    ],
                    i=[7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2],
                    j=[3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3],
                    k=[0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6],
                    opacity=0.2,
                    flatshading=True,
                    color="#00CC96",
                )
            )

        fig = go.Figure(data=plots_data)
        fig.update_layout(autosize=False, width=800, height=800, showlegend=False)
        camera = dict(
            # eye=dict(x=1.5, y=0.0, z=0.8)
            eye=dict(x=1.5, y=1.5, z=0.5)
        )
        fig.update_layout(scene_camera=camera, title=None)
        fig.show()
