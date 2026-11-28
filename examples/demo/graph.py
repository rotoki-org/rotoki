"""Waits for the other programs to start, then writes a Mermaid graph of their connections to graph.md."""

import time
from pathlib import Path

from rotoki.topology import graph_nodes

time.sleep(20)
graph_nodes(mermaid_path=str(Path(__file__).parent / "graph.md"))
