"""Comparison of shortest path algorithms."""

import csv
import time
from pathlib import Path
from statistics import median
import networkx as nx
import matplotlib.pyplot as plt

from algorythm_dijksra import dijkstra
from belman_ford import bellman_ford
from BMSSP import sssp


def load_graph(filename):
    graph = nx.DiGraph()
    path = Path(__file__).parent / 'graphs' / filename
    with open(path, encoding='utf-8') as file:
        rows = csv.reader(file)
        next(rows)
        for u, v, w in rows:
            graph.add_edge(int(u) - 1, int(v) - 1, weight=int(w))
    return graph


def benchmark(group, sizes):
    t1, t2, t3 = [], [], []

    for size in sizes:
        if group == 'size':
            n = size
            m = 2 * n
        else:
            n = 10000
            m = size * n

        filename = f'{group}_n{n}_m{m}.csv'
        print(filename)
        g = load_graph(filename)

        edges = []
        adj = [[] for _ in range(n)]
        for u, v, w in g.edges(data='weight'):
            edges.append((w, u + 1, v + 1))
            adj[u].append((v, w))

        times1, times2, times3 = [], [], []
        for _ in range(3):
            start = time.perf_counter()
            dj = dijkstra(g, 0)
            times1.append(time.perf_counter() - start)

            start = time.perf_counter()
            bf = bellman_ford(n, edges, 1)
            times2.append(time.perf_counter() - start)

            start = time.perf_counter()
            bm = sssp(adj, 0, constant_degree=False)
            times3.append(time.perf_counter() - start)

        expected = [dj[i] for i in range(n)]
        if bf[1:] != expected or bm != expected:
            raise ValueError(f'Distances disagree for {filename}')

        t1.append(median(times1))
        t2.append(median(times2))
        t3.append(median(times3))

    plt.plot(sizes, t1, 'o-', label='Dijkstra')
    plt.plot(sizes, t2, 'o-', label='Bellman-Ford')
    plt.plot(sizes, t3, 'o-', label='BMSSP')
    plt.xscale('log')
    plt.yscale('log')
    plt.xticks(sizes, sizes, rotation=25)
    plt.ylabel('Час, с')
    plt.legend()


if __name__ == '__main__':
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    benchmark('size', [1000, 10000, 100000, 500000, 1000000])
    plt.xlabel('Кількість вершин (m/n = 2)')

    plt.subplot(1, 2, 2)
    benchmark('sparsity', [1, 2, 4, 16, 64])
    plt.xlabel('Ребер на вершину m/n (n = 10 000)')
    plt.tight_layout()
    plt.show()
