import pytest

from rotoki.topology import graph_svg, parse_edge, write_mermaid


@pytest.mark.parametrize(
    "token, edge",
    [
        ("sender/sends to/channel_0", ("sender", "sends to", "channel_0")),
        ("arm/sends to/arm/joint_states", ("arm", "sends to", "arm/joint_states")),
        ("recorder/receives from/arm/**", ("recorder", "receives from", "arm/**")),
        ("robots/arm/sends to/goal", ("robots/arm", "sends to", "goal")),
        ("sender", None),
        ("sender/sends to/", None),
        ("@ros2_lv/0/zid/0/0/NN/%/%/node", None),
    ],
)
def test_parse_edge(token, edge):
    assert parse_edge(token) == edge


def test_write_mermaid(tmp_path):
    path = tmp_path / "graph.md"
    edges = [
        ("goal", "sends to", "goal"),
        ("recorder", "receives from", "arm/**"),
    ]
    write_mermaid(edges, str(path))
    assert path.read_text().splitlines() == [
        "```mermaid",
        "graph TD",
        '    n0["goal"]',
        '    n1["recorder"]',
        '    c0{{"goal"}}',
        '    c1{{"arm/**"}}',
        "    n0 --> c0",
        "    c1 --> n1",
        "```",
    ]


def test_graph_svg():
    svg = graph_svg(
        [
            ("commander", "sends to", "goal"),
            ("arm", "receives from", "goal"),
            ("<script>", "sends to", "a_very_long_channel_name"),
        ]
    )
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert svg.count("<rect") == 3  # commander and <script> send, arm receives
    assert svg.count("<polygon") == 2
    assert svg.count("<line") == 3
    assert "<script>" not in svg and "&lt;script&gt;" in svg
    assert "a_very_long_c…" in svg  # Truncated label
    assert "<title>a_very_long_channel_name</title>" in svg


def test_graph_svg_empty():
    assert graph_svg([]).startswith("<svg")
