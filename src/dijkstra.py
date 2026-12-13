"""Реалізація алгоритму Дейкстри."""

import heapq


def dijkstra(adj: list[list[tuple[int, float]]], start: int) -> list[tuple[float, int | None]]:
    """Знаходить найкоротші відстані та попередників від start алгоритмом Дейкстри.

    Параметри:
        - adj (list[list[tuple[int, float]]]): список суміжності, де adj[u]
            містить пари (v, weight) для вихідних ребер u -> v.
        - start (int): індекс початкової вершини в діапазоні 0..len(adj)-1.

    Повертає:
        list[tuple[float, int | None]]: список пар (відстань, попередник)
            для кожної вершини, де для start значення (0.0, None), а для
            недосяжних вершин (inf, None).

    Винятки:
        ValueError: якщо хоча б одне ребро має від'ємну вагу.

    Приклади:
        >>> dijkstra([[(1, 4.0), (2, 1.0)], [], [(1, 2.0)], []], 0)
        [(0.0, None), (3.0, 2), (1.0, 0), (inf, None)]
        >>> dijkstra([[(0, 1.0)]], 0)
        [(0.0, None)]
    """
    if any(w < 0 for edges in adj for _, w in edges):
        raise ValueError("Edge weights must be non-negative")

    num_vertices = len(adj)

    distances = [float('inf')] * num_vertices
    distances[start] = 0.0

    predecessors = [None] * num_vertices
    visited = set()
    heap = [(0.0, start)]

    while heap:
        dist, vertex_index = heapq.heappop(heap) # Gets closest vertex info

        if vertex_index in visited:
            continue
        visited.add(vertex_index)

        for adjacent_vertex, edge_weight in adj[vertex_index]:
            new_dist = dist + edge_weight

            if new_dist < distances[adjacent_vertex]:
                distances[adjacent_vertex] = new_dist
                predecessors[adjacent_vertex] = vertex_index
                heapq.heappush(heap, (new_dist, adjacent_vertex))

    return list(zip(distances, predecessors))
