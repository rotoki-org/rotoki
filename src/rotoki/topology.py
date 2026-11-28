import html
import pathlib
import time

import zenoh

DIRECTIONS = ("sends to", "receives from")


def graph_nodes(
    mermaid_path: str | None = None, discovery_time: float = 1.0
) -> list[tuple[str, str, str]]:
    """Returns a graph of node connections in the Zenoh network. Optionally output a Mermaid diagram.

    Waits discovery_time seconds for peers to be discovered first, or nodes can be missed.
    """
    session = zenoh.open(zenoh.Config())
    time.sleep(discovery_time)
    edges = get_edges(session)
    session.close()

    if mermaid_path is not None:
        write_mermaid(edges, mermaid_path)

    return edges


def get_edges(session: zenoh.Session) -> list[tuple[str, str, str]]:
    """Returns the sorted (node, direction, channel) connections visible to an open session."""
    edges = []
    for reply in session.liveliness().get("**"):
        if reply.ok:
            edge = parse_edge(str(reply.ok.key_expr))
            if edge is not None:
                edges.append(edge)
    return sorted(set(edges))


def parse_edge(token: str) -> tuple[str, str, str] | None:
    """Splits a "<node>/<direction>/<channel>" liveliness token, where the channel may contain slashes."""
    for direction in DIRECTIONS:
        node, separator, channel = token.partition(f"/{direction}/")
        if separator and node and channel:
            return node, direction, channel
    return None


def write_mermaid(edges: list[tuple[str, str, str]], mermaid_path: str) -> None:
    """Writes nodes as boxes and channels as hexagons, with ids separate from labels so any name is valid Mermaid."""
    node_ids: dict[str, str] = {}
    channel_ids: dict[str, str] = {}
    links: list[str] = []

    for node, direction, channel in edges:
        node_id = node_ids.setdefault(node, f"n{len(node_ids)}")
        channel_id = channel_ids.setdefault(channel, f"c{len(channel_ids)}")
        if direction == "sends to":
            links.append(f"    {node_id} --> {channel_id}")
        else:
            links.append(f"    {channel_id} --> {node_id}")

    lines = ["```mermaid", "graph TD"]
    lines += [f'    {i}["{_label(name)}"]' for name, i in node_ids.items()]
    lines += [f'    {i}{{{{"{_label(name)}"}}}}' for name, i in channel_ids.items()]
    lines += links
    lines.append("```")

    path = pathlib.Path(mermaid_path)
    path.write_text("\n".join(lines))
    print(f"Mermaid diagram written to {path.absolute()}")


def _label(name: str) -> str:
    """Escapes a name for a quoted Mermaid label."""
    return name.replace('"', "#quot;")


def graph_svg(edges: list[tuple[str, str, str]], width: int = 300) -> str:
    """Draws senders, channels, and receivers as left to right columns of an SVG that follows the page's text color."""
    senders = sorted({node for node, direction, _ in edges if direction == "sends to"})
    receivers = sorted({n for n, direction, _ in edges if direction == "receives from"})
    channels = sorted({channel for _, _, channel in edges})
    row, box_height, box_width = 28, 20, width * 0.28
    height = max(len(senders), len(channels), len(receivers), 1) * row
    columns = [
        (senders, box_width / 2),
        (channels, width / 2),
        (receivers, width - box_width / 2),
    ]
    centers: list[dict[str, tuple[float, float]]] = []
    shapes = []
    for column, (names, x) in enumerate(columns):
        top = (height - len(names) * row) / 2 + row / 2
        centers.append({name: (x, top + i * row) for i, name in enumerate(names)})
        for name, (cx, cy) in centers[-1].items():
            shapes.append(_svg_shape(name, cx, cy, box_width, box_height, column == 1))

    def arrow(start: tuple[float, float], end: tuple[float, float]) -> str:
        x1, x2 = start[0] + box_width / 2, end[0] - box_width / 2 - 2
        return f'<line x1="{x1}" y1="{start[1]}" x2="{x2}" y2="{end[1]}" marker-end="url(#rotoki-arrow)"/>'

    arrows = [
        arrow(centers[0][node], centers[1][channel])
        if direction == "sends to"
        else arrow(centers[1][channel], centers[2][node])
        for node, direction, channel in edges
    ]
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" font-family="sans-serif" '
        'font-size="10" stroke="currentColor" fill="none">'
        '<defs><marker id="rotoki-arrow" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="6" '
        'markerHeight="6" orient="auto"><path d="M0,0 L6,3 L0,6 z" fill="currentColor" '
        f'stroke="none"/></marker></defs><g opacity="0.6">{"".join(arrows)}</g>'
        f"{''.join(shapes)}</svg>"
    )


def _svg_shape(
    name: str, x: float, y: float, width: float, height: float, channel: bool
) -> str:
    """A labeled box for a node, or hexagon for a channel, with the full name as a tooltip."""
    left, right, top, bottom = (
        x - width / 2,
        x + width / 2,
        y - height / 2,
        y + height / 2,
    )
    if channel:
        inset = height / 3
        points = f"{left},{y} {left + inset},{top} {right - inset},{top} {right},{y} {right - inset},{bottom} {left + inset},{bottom}"
        outline = f'<polygon points="{points}"/>'
    else:
        outline = (
            f'<rect x="{left}" y="{top}" width="{width}" height="{height}" rx="4"/>'
        )
    label = name if len(name) <= 14 else name[:13] + "\u2026"
    return (
        f"<g><title>{html.escape(name)}</title>{outline}"
        f'<text x="{x}" y="{y}" text-anchor="middle" dominant-baseline="central" '
        f'fill="currentColor" stroke="none">{html.escape(label)}</text></g>'
    )
