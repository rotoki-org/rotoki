"""Generates a Mermaid graph of active node connections."""

from rotoki.topology import graph_nodes

print(graph_nodes(mermaid_path="graph.md"))
