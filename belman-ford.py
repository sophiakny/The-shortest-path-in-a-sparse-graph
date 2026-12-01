def bellman_ford(n, edges, start): # edges = [(w, u, v), ...], ребро u -> v
    INF = 10**18
    dist = [INF] * (n + 1)
    dist[start] = 0
    for _ in range(n - 1):
        changed = False
        for w, u, v in edges:
            if dist[u] != INF and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                changed = True
        if not changed:
            break # уже нічого не покращується
    for w, u, v in edges: # ще одне покращення — від'ємний цикл
        if dist[u] != INF and dist[u] + w < dist[v]:
            return None
    return dist # INF — недосяжно
