"""realisation of dijkstra algorithm"""

import csv
import heapq
import networkx as nx


def load_graph(path):
    """reading graph from csv file"""
    G = nx.DiGraph()
    with open(path, newline='', encoding='utf-8-sig') as f:
        for row in csv.reader(f):
            if len(row) < 3:
                continue
            try:
                w = float(row[2])
            except ValueError:
                continue
            if w < 0:
                raise ValueError(f"Negative weight {w} on edge {row[0]}-{row[1]}")
            G.add_edge(row[0].strip(), row[1].strip(), weight=w)
    return G


def dijkstra(G, start, destination=None):
    """Return distances to reachable nodes, or a path and cost for one destination."""
    dist = {start: 0}
    prev = {}
    visited = set()
    heap = [(0, start)]

    while heap:
        d, u = heapq.heappop(heap)  # дістає пару з найменшою відстанню
        if u in visited:
            continue
        visited.add(u)
        if u == destination:
            break

        for v, attrs in G[u].items():
            new_d = d + attrs['weight']
            if new_d < dist.get(v, float('inf')):
                dist[v] = new_d
                prev[v] = u
                heapq.heappush(heap, (new_d, v))

    if destination is None:
        return dist

    if destination not in visited:
        return [], float('inf')
    nodes = [destination]
    while nodes[-1] != start:
        nodes.append(prev[nodes[-1]])
    nodes.reverse()
    return [(nodes[i], nodes[i + 1]) for i in range(len(nodes) - 1)], dist[destination]
