from pathlib import Path

import zenoh


def graph_nodes(mermaid_path: str | None = None) -> list[tuple[str, str, str]]:
    """Returns a graph of node connections in the Zenoh network. Optionally output a Mermaid diagram."""
    session = zenoh.open(zenoh.Config())
    edges = __get_edges(session)
    session.close()

    if mermaid_path is not None:
        __write_mermaid(edges, mermaid_path)

    return edges


def __get_edges(session: zenoh.Session) -> list[tuple[str, str, str]]:
    edges: list[tuple[str, str, str]] = []
    for reply in session.liveliness().get("**"):
        sample = reply.ok
        if not sample:
            continue

        parts = str(sample.key_expr).split("/")
        if len(parts) == 3:
            node, direction, channel = parts
            edges.append((node, direction, channel))

    return sorted(edges)


def __write_mermaid(edges: list[tuple[str, str, str]], mermaid_path: str) -> None:
    publishers: dict[str, list[str]] = {}
    subscribers: dict[str, list[str]] = {}

    for node, direction, channel in edges:
        if direction == "sends to":
            publishers.setdefault(channel, []).append(node)
        elif direction == "receives from":
            subscribers.setdefault(channel, []).append(node)

    lines = ["```mermaid", "graph TD"]

    # Define channels as hexagonal nodes.
    channels = publishers.keys() | subscribers.keys()
    for channel in channels:
        lines.append(f"    {channel}{{{{{channel}}}}}")

    # Connect publishers -> channels.
    for channel, publisher_nodes in publishers.items():
        for publisher in publisher_nodes:
            lines.append(f"    {publisher} --> {channel}")

    # Connect channels -> subscribers.
    for channel, subscriber_nodes in subscribers.items():
        for subscriber in subscriber_nodes:
            lines.append(f"    {channel} --> {subscriber}")

    lines.append("```")

    path = Path(mermaid_path)
    path.write_text("\n".join(lines))
    print(f"Mermaid diagram written to {path.absolute()}")
