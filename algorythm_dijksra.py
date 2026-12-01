"""realisation of dijkstra algorythm"""

import networkx as nx
import csv

def load_graph(path):
    """reading graph from csv file"""
    G = nx.Graph()
    with open(path, newline='', encoding='utf-8-sig') as f:
        for row in csv.reader(f):
            if len(row) < 3:
                continue
            try:
                w = float(row[2])
            except ValueError:
                continue
            G.add_edge(row[0].strip(), row[1].strip(), weight = w)
    return G

def dijkstra(G, start, destination):
    """find the best way between start and destination"""
    dist = {start: 0}
    prev = {}
    visited = set()

    while True:
        candidates = [v for v in dist if v not in visited]
        if not candidates:
            break
        u = min(candidates, key=dist.get)
        visited.add(u)

        if u == destination:
            break

        for v, attrs in G[u].items():
            new_d = dist[u] + attrs['weight']
            if new_d < dist.get(v, float("inf")):
                dist[v] = new_d
                prev[v] = u
    if destination not in visited:
        return [], float('inf')
    nodes = [destination]
    while nodes[-1] != start:
        nodes.append(prev[nodes[-1]])
    nodes.reverse()
    return [(nodes[i], nodes[i + 1]) for i in range(len(nodes) - 1)], dist[destination]

G = load_graph('graph.csv')
print(dijkstra(G, '1', '100'))
