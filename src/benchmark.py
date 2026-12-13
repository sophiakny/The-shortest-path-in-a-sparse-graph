"""Порівняння швидкодії алгоритмів пошуку найкоротшого шляху."""

import time
from pathlib import Path
from statistics import median
import matplotlib.pyplot as plt

from src.dijkstra import dijkstra
from src.bellman_ford import bellman_ford
from src.bmssp import sssp
from src.graph_utils import load_graph

BENCHMARKS_DIR = Path(__file__).resolve().parent.parent / 'data' / 'graphs' / 'benchmarks'


def benchmark(group: str, sizes: list[int]) -> None:
    """Порівнює час роботи Дейкстри, Беллмана-Форда та BMSSP на наборі тестових графів.

    Завантажує графи з BENCHMARKS_DIR, запускає кожен алгоритм тричі з вершини '1',
    перевіряє узгодженість відстаней і відображає результати.

    Параметри:
        - group (str): вид набору даних ('size' або 'sparsity'). Для 'size'
            бере кількість вершин n = size і m = 2 * n ребер; для 'sparsity'
            фіксує n = 10000 вершин і бере m = size * n ребер.
        - sizes (list[int]): кількість вершин для набору 'size' або середній
            вихідний степінь m // n для серії 'sparsity'.
    """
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
        adj, name_to_id, _, _ = load_graph(BENCHMARKS_DIR / filename)
        start_node = name_to_id['1']

        times1, times2, times3 = [], [], []
        for _ in range(3):
            start = time.perf_counter()
            dj = dijkstra(adj, start_node)
            times1.append(time.perf_counter() - start)

            start = time.perf_counter()
            bf = bellman_ford(adj, start_node)
            times2.append(time.perf_counter() - start)

            start = time.perf_counter()
            bm = sssp(adj, start_node, constant_degree=False)
            times3.append(time.perf_counter() - start)

        expected = [d for d, _ in dj]
        if [d for d, _ in bf] != expected or [d for d, _ in bm] != expected:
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
