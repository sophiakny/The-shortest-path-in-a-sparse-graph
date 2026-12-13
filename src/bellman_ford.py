"""Реалізація алгоритму Беллмана-Форда."""

def bellman_ford(
    adj: list[list[tuple[int, float]]], start: int
) -> list[tuple[float, int | None]]:
    """
    Алгоритм Беллмана-Форда: найкоротші відстані від однієї вершини
    до всіх інших у зваженому орієнтованому графі. Працює з від'ємними вагами
    та вміє виявляти від'ємні цикли.

    Параметри:
        - adj (list[list[tuple[int, float]]]): список суміжності для вершин 0..n-1,
            де adj[u] містить пари (v, w) для ребер u -> v вагою w.
        - start (int): вершина, від якої рахуємо відстані.

    Повертає:
        list[tuple[float, int | None]]:
            - список пар (dist, pred) довжини n, де dist — довжина
              найкоротшого шляху від start до v, а pred — попередня вершина
              (None для start та недосяжних вершин).
            - Для недосяжних вершин dist дорівнює float("inf").

    Винятки:
        ValueError: якщо зі start досяжний від'ємний цикл.

    Складність:
        Час: O(n * m), де m — кількість ребер. Пам'ять: O(n).
        Є ранній вихід, якщо за прохід жодна відстань не покращилась.

    Приклади:
        >>> bellman_ford([[(1, 4.0), (2, 1.0)], [], [(1, -2.0)], []], 0)
        [(0.0, None), (-1.0, 2), (1.0, 0), (inf, None)]
        >>> bellman_ford([[(1, 1.0)], [(0, -2.0)]], 0)
        Traceback (most recent call last):
            ...
        ValueError: Negative cycle reachable from start found.
    """
    num_vertices = len(adj)
    INF = float("inf")

    distances = [INF] * num_vertices
    distances[start] = 0.0

    predecessors = [None] * num_vertices

    for _ in range(num_vertices - 1):
        changed = False
        for current_vert in range(num_vertices):
            if distances[current_vert] == INF:
                continue

            for adjacent_vert, edge_weight in adj[current_vert]:
                new_dist = distances[current_vert] + edge_weight
                if new_dist < distances[adjacent_vert]:
                    distances[adjacent_vert] = new_dist
                    predecessors[adjacent_vert] = current_vert
                    changed = True

        if not changed:
            break # Nothing improves, exit early

    # Check if anything improves after the loop finishes.
    # If so, then negative cycles are present.
    for current_vert in range(num_vertices):
        if distances[current_vert] == INF:
            continue

        for adjacent_vert, edge_weight in adj[current_vert]:
            if distances[current_vert] + edge_weight < distances[adjacent_vert]:
                raise ValueError("Negative cycle reachable from start found.")

    return list(zip(distances, predecessors))
