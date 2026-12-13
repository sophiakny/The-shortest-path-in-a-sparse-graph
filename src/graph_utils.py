"""Helpers for working with graphs and paths."""

import csv
import itertools
import math


def load_graph(path):
    """Read a directed weighted graph from CSV into an adjacency list."""
    adj = []
    name_to_id = {}
    id_to_name = []
    has_negative_weights = False

    def get_id(name):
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


def reconstruct_path(result, start, destination):
    """Return (edges, distance) along the shortest path from start to destination."""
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
