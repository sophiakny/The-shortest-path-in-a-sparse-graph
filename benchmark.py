"""Comparison algorithms"""

import csv
import random
import time
import networkx as nx
import matplotlib.pyplot as plt

from algorythm_dijksra import dijkstra
from belman_ford import bellman_ford
from BMSSP import sssp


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

def benchmark():
    """calculates the time taken for each algorithm to execute 
    and returns a comparison graph"""
    sizes = [50, 100, 200, 400, 800]
    t1, t2, t3 = [], [], []

    rng = random.Random(42)
    for n in sizes:
        g = nx.cycle_graph(n, create_using=nx.DiGraph)
        nx.set_edge_attributes(g, 1, 'weight')

        for _ in range(3 * n):
            a = rng.randrange(n)
            b = rng.randrange(n)
            g.add_edge(a, b, weight=rng.randint(1, 100))

        # Bellman-Ford numbers vertices from 1. The others start at 0.
        edges = []
        adj = [[] for _ in range(n)]
        for u, v, w in g.edges(data="weight"):
            edges.append((w, u + 1, v + 1))
            adj[u].append((v, w))

        start = time.perf_counter()
        dj = dijkstra(g, 0)
        t1.append(time.perf_counter() - start)

        start = time.perf_counter()
        bf = bellman_ford(n, edges, 1)
        t2.append(time.perf_counter() - start)

        start = time.perf_counter()
        bm = sssp(adj, 0)
        t3.append(time.perf_counter() - start)

        expected = [dj[i] for i in range(n)]
        if bf is None or bf[1:] != expected or bm != expected:
            raise ValueError(f"Distances disagree for n={n}")

    plt.plot(sizes, t1, 'o-', label='dijkstra')
    plt.plot(sizes, t2, 'o-', label='bellman_ford')
    plt.plot(sizes, t3, 'o-', label='BMSSP')
    plt.yscale('log')
    plt.xlabel('Кількість вершин')
    plt.ylabel('Час, с')
    plt.legend()
    plt.show()


if __name__ == "__main__":
    benchmark()
