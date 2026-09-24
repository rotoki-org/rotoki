"""Generates a Mermaid graph of active node connections."""

from rotoki.node import Node

node = Node("node_graph")
node.graph(mermaid_path="graph.md")
