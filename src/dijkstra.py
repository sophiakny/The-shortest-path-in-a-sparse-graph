"""Implementation of dijkstra algorithm"""

import heapq

def dijkstra(adj, start):
    """Find shortest distances and predecessors from start"""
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
