import numpy as _np
from MyHM.structures.utils import tuple2index, index2tuple


# Node and Octree:
class Node:
    pass


class Node:
    def __init__(self, parent: Node, id: str, level: int, bbox: _np.ndarray):
        """
        Parameters:
        -
        """
        self.parent = parent
        self.id = id
        self.level = level
        self.bbox = bbox
        self.has_children = False  # Type: bool
        self.children = _np.empty((8), dtype=Node)  # Type: numpy.ndarray
        self.points = []  # Type: list (n x 3)

        self.dof_indices = []  # Type: list (n)

    def add_child(self, child: Node):
        self.children[int(child.id[-1])] = child


class Octree:
    def __init__(
        self,
        points: _np.ndarray,
        dof_indices: list,
        bbox: _np.ndarray,
        max_element_diameter: _np.float64,
        max_depth=None,
        stop_size=None,
    ):
        self.root = Node(parent=None, id="0", level=0, bbox=bbox)
        self.root.points = list(points)
        self.root.dof_indices = _np.array(dof_indices)
        self.max_element_diameter = max_element_diameter

        assert (
            max_depth is not None or stop_size is not None
        ), "max_depth or stop_size must be defined"
        if stop_size is not None:
            self.stop_size = int(stop_size)
            assert self.stop_size > 0, "stop_size value must be positive"
        else:
            self.stop_size = None
        if max_depth is not None:
            self.max_depth = int(max_depth)
            assert self.max_depth >= 0, "max_depth value must be non-negative"
            if self.max_depth < 2:
                import warnings

                warnings.warn(
                    "The maximum depth is less than 2, so the nodes will not be able to be compressed"
                )
        else:
            self.max_depth = None

        self.deepest_level = 0

    def generate_tree(self):
        nodes_to_add = [self.root]

        while nodes_to_add:
            node = nodes_to_add.pop()

            # Update deepest level of tree:
            if node.level > self.deepest_level:
                self.deepest_level = node.level

            # Stop octree construction if the node size is <= stop_size:
            if self.stop_size is not None and len(node.points) <= self.stop_size:
                continue

            # Stop octree construction if max_depth is reached:
            if self.max_depth is not None and node.level >= self.max_depth:
                continue

            # Get values of bounding box:
            x_min = node.bbox[0, 0]
            x_max = node.bbox[0, 1]
            y_min = node.bbox[1, 0]
            y_max = node.bbox[1, 1]
            z_min = node.bbox[2, 0]
            z_max = node.bbox[2, 1]
            delta_x = (x_max - x_min) / 2
            delta_y = (y_max - y_min) / 2
            delta_z = (z_max - z_min) / 2

            assert delta_x > 0, "Wrong x-dimension for bbox"
            assert delta_y > 0, "Wrong y-dimension for bbox"
            assert delta_z > 0, "Wrong z-dimension for bbox"

            # From each node, eight possible children can be created.
            # Assign each point to a child and create the child if it does not exist.
            for i in range(len(node.points)):
                point = node.points[i]
                dof_index = node.dof_indices[i]
                id_x = int((point[0] - x_min) >= delta_x)
                id_y = int((point[1] - y_min) >= delta_y)
                id_z = int((point[2] - z_min) >= delta_z)
                index = tuple2index((id_x, id_y, id_z))
                if not node.children[index]:
                    sub_bbox_x = [x_min + delta_x * id_x, x_max + delta_x * (id_x - 1)]
                    sub_bbox_y = [y_min + delta_y * id_y, y_max + delta_y * (id_y - 1)]
                    sub_bbox_z = [z_min + delta_z * id_z, z_max + delta_z * (id_z - 1)]
                    sub_bbox = _np.array([sub_bbox_x, sub_bbox_y, sub_bbox_z])
                    node.add_child(
                        Node(
                            parent=node,
                            id=node.id + str(index),
                            level=node.level + 1,
                            bbox=sub_bbox,
                        )
                    )
                    node.has_children = True
                node.children[index].points.append(point)
                node.children[index].dof_indices.append(dof_index)

            # Repeat process with existing children:
            for child in node.children:
                if child:
                    child.dof_indices = _np.array(child.dof_indices)
                    nodes_to_add.append(child)

    def check_valid_tree(self, node=None):
        if node is None:
            node = self.root

        total = len(node.points)
        sum = 0
        for child in node.children:
            if child:
                sum += len(child.points)
        if sum != total:
            return False
        for child in node.children:
            if child and child.has_children and not self.check_valid_tree(child):
                return False
        return True

    def print_tree(self, node, file=None):
        if node is None:
            print("Node is None")
            return
        if node.points:
            print(
                "|\t" * node.level
                + node.id
                + f": (Level {node.level}, {len(node.points)} Points)",
                file=file,
            )
        else:
            print(
                "|\t" * node.level + node.id + f": (Level {node.level}, 0 Points)",
                file=file,
            )
        for child in node.children:
            if child:
                self.print_tree(child, file)

    def search_node(self, id):
        assert type(id) == str, "id must be a string starting with 0"

        if id[0] != "0":
            print("The id must start with a 0 to indicate the root node.")
            return

        node = self.root
        for s in id[1:]:
            node = node.children[int(s)]
            if not node:
                return
        return node

    def plot_node(self, node, plot_all_points=True):
        assert node != None, "Node is Null"

        import plotly.graph_objects as go

        all_vertices = _np.asarray(self.root.points).T
        node_vertices = _np.asarray(node.points).T
        bbox = node.bbox

        data = []

        if plot_all_points:
            data.append(
                go.Scatter3d(
                    x=all_vertices[0, :],
                    y=all_vertices[1, :],
                    z=all_vertices[2, :],
                    mode="markers",
                    marker=dict(size=1),
                ),
            )

        data += [
            go.Scatter3d(
                x=node_vertices[0, :],
                y=node_vertices[1, :],
                z=node_vertices[2, :],
                mode="markers",
                marker=dict(size=2),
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
                # color='#DC143C',
                flatshading=True,
            ),
        ]

        fig = go.Figure(data=data)
        fig.update_layout(autosize=False, width=800, height=800, showlegend=False)
        camera = dict(eye=dict(x=1.5, y=1.5, z=0.5))
        fig.update_layout(scene_camera=camera, title=None)
        fig.show()
        # fig.write_image("../Imágenes presentación/6bbox.png")

    def plot_children(self, node, plot_all_points=True, plot_children_points=True):
        assert node != None, "Node is Null"

        import plotly.graph_objects as go

        all_vertices = _np.asarray(self.root.points).T
        plots_data = []

        if plot_all_points:
            plots_data.append(
                go.Scatter3d(
                    x=all_vertices[0, :],
                    y=all_vertices[1, :],
                    z=all_vertices[2, :],
                    mode="markers",
                    marker=dict(size=1),
                )
            )

        for child in node.children:
            if child:
                bbox = child.bbox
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
                    )
                )

                if plot_children_points:
                    node_vertices = _np.asarray(child.points).T
                    plots_data.append(
                        go.Scatter3d(
                            x=node_vertices[0, :],
                            y=node_vertices[1, :],
                            z=node_vertices[2, :],
                            mode="markers",
                            marker=dict(size=2),
                        )
                    )

        fig = go.Figure(data=plots_data)
        fig.update_layout(autosize=False, width=800, height=800, showlegend=False)
        camera = dict(eye=dict(x=1.5, y=1.5, z=0.5))
        fig.update_layout(scene_camera=camera, title=None)
        fig.show()
        # fig.write_image("../Imágenes presentación/10bbox.png")

    def octree_barplot(self, save=False, filename=None):
        counts = _np.zeros((self.deepest_level + 1), dtype=_np.int64)
        nodes_to_check = [self.root]
        while nodes_to_check:
            node = nodes_to_check.pop()
            counts[node.level] += 1
            for child in node.children:
                if child:
                    nodes_to_check.append(child)

        import seaborn as sns
        from pandas import DataFrame
        import matplotlib.pyplot as plt

        full = _np.zeros_like(counts)
        for i in range(len(counts)):
            full[i] = 8**i

        data = {
            "Level": list(range(len(counts))) * 2,
            "N° of nodes": _np.concatenate([counts, full]),
            "Type": ["octree"] * len(counts) + ["full"] * len(full),
        }
        df = DataFrame(data=data)

        def text(bar_labels):
            yield ""
            for i in bar_labels[1:]:
                yield f"{i}%"

        ax = sns.barplot(data=df, x="Level", y="N° of nodes", hue="Type")
        bar_labels = _np.round(counts / full * 100, decimals=1)
        ax.bar_label(
            ax.containers[0],
            labels=text(bar_labels),
            fontsize=9,
            label_type="center",
            rotation=90,
            color="white",
        )
        ax.bar_label(
            ax.containers[1],
            labels=[f"$8^{i}$" for i in range(len(counts))],
            fontsize=9,
            label_type="center",
            rotation=90,
            color="white",
        )
        plt.yscale("log")
        plt.title("Number of nodes per level in the octree")

        if save:
            plt.savefig(filename, bbox_inches="tight", dpi=600)
            plt.close()
        else:
            plt.show()

    def levels_histplot(self, figsize, save=False, filename=None):

        data = {}
        for i in range(self.deepest_level + 1):
            data[f"{i}"] = []

        nodes_to_check = [self.root]
        while nodes_to_check:
            node = nodes_to_check.pop()
            data[str(node.level)].append(len(node.points))
            for child in node.children:
                if child:
                    nodes_to_check.append(child)

        import seaborn as sns
        from pandas import DataFrame
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(self.deepest_level, 1, figsize=figsize)
        for i in range(self.deepest_level):
            sns.histplot(data[f"{i+1}"], ax=axes[i], discrete=True)
            axes[i].set(ylabel=None)
            axes[i].set(xlabel=f"Level {i+1}")

        fig.suptitle("Sizes by level of Octree")

        fig.text(0, 0.5, "Count", ha="center", va="center", rotation=90)

        plt.tight_layout()

        if save:
            plt.savefig(filename, bbox_inches="tight", dpi=600)
            plt.close()
        else:
            plt.show()
