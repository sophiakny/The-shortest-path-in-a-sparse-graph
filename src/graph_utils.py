"""Допоміжні функції для роботи з графами та шляхами."""

import csv
import itertools
import math


def load_graph(path: str) -> tuple[list[list[tuple[int, float]]], dict[str, int], list[str], bool]:
    r"""Зчитує орієнтований зважений граф із CSV-файлу у список суміжності.

    Пропускає початкові порожні або неповні рядки та ігнорує рядок заголовка
    (перший непорожній рядок з 3 і більше стовпцями вважається заголовком,
    якщо його третій стовпець (вага ребра) не зберігає float).

    Параметри:
        - path (str): шлях до CSV-файлу зі стовпцями source, target, weight.

    Повертає:
        tuple[list[list[tuple[int, float]]], dict[str, int], list[str], bool]:
            - adj: 0-індексований список суміжності з парами (суміжна вершина, вага ребра).
            - name_to_id: словник відповідності назви вершини до її індексу.
            - id_to_name: список назв вершин за їх індексами.
            - has_negative_weights: True, якщо в графі є ребро з від'ємною вагою.

    Приклади:
        >>> import os, tempfile
        >>> with tempfile.TemporaryDirectory() as td:
        ...     p = os.path.join(td, "g.csv")
        ...     with open(p, "w", encoding="utf-8") as f:
        ...         _ = f.write("A,B,2.0\nB,C,-1.0\n")
        ...     load_graph(p)
        ([[(1, 2.0)], [(2, -1.0)], []], {'A': 0, 'B': 1, 'C': 2}, ['A', 'B', 'C'], True)
        >>> with tempfile.TemporaryDirectory() as td:
        ...     p = os.path.join(td, "h.csv")
        ...     with open(p, "w", encoding="utf-8") as f:
        ...         _ = f.write("\nsrc,dst,w\nX,Y,3.5\n")
        ...     load_graph(p)
        ([[(1, 3.5)], []], {'X': 0, 'Y': 1}, ['X', 'Y'], False)
    """
    adj = []
    name_to_id = {}
    id_to_name = []
    has_negative_weights = False

    def get_id(name: str) -> int:
        if name not in name_to_id:
            # Number of discovered vertices becomes next vertex index
            name_to_id[name] = len(id_to_name)

            id_to_name.append(name)
            adj.append([])

        return name_to_id[name]

    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        # Skip any empty rows in the beginning
        for first_row in reader:
            if len(first_row) >= 3:
                break
        else:
            return adj, name_to_id, id_to_name, has_negative_weights # Empty collections

        # Check if the first non-empty row is a header
        try:
            float(first_row[2]) # item 2 should be a float weight
        except ValueError: # First non-empty row is a header
            rows = reader
        else: # There's no header row, include first non-empty row
            rows = itertools.chain([first_row], reader)

        for row in rows:
            if len(row) < 3:
                continue

            edge_weight = float(row[2])
            if edge_weight < 0:
                has_negative_weights = True

            vertex_src_index = get_id(row[0].strip())
            vertex_dest_index = get_id(row[1].strip())

            adj[vertex_src_index].append((vertex_dest_index, edge_weight))

    return adj, name_to_id, id_to_name, has_negative_weights


def reconstruct_path(
    result: list[tuple[float, int | None]], start: int, destination: int
) -> tuple[list[tuple[int, int]], float]:
    """Відновлює ребра та довжину найкоротшого шляху від start до destination.

    Параметри:
        - result (list[tuple[float, int | None]]): результат алгоритму SSSP,
            де result[v] містить (відстань, попередник).
        - start (int): індекс початкової вершини.
        - destination (int): індекс цільової вершини.

    Повертає:
        tuple[list[tuple[int, int]], float]: список ребер (u, v) уздовж шляху
            та його сумарна довжина, або ([], math.inf), якщо шлях не існує.

    Приклади:
        >>> reconstruct_path([(0.0, None), (3.0, 2), (1.0, 0)], 0, 1)
        ([(0, 2), (2, 1)], 3.0)
        >>> reconstruct_path([(0.0, None), (3.0, 0)], 0, 0)
        ([], 0.0)
        >>> reconstruct_path([(0.0, None), (math.inf, None)], 0, 1)
        ([], inf)
    """
    total_dist, _ = result[destination]
    if math.isinf(total_dist):
        return [], math.inf

    nodes = [destination]
    while nodes[-1] != start:
        pred = result[nodes[-1]][1]
        if pred is None:
            return [], math.inf
        nodes.append(pred)
    nodes.reverse()
    return [(nodes[i], nodes[i + 1]) for i in range(len(nodes) - 1)], total_dist
