from rotoki import Node, Position

node_sender = Node("sender")
node_sender.send("channel_0", Position(x=1, y=2, z=3))
node_sender.send("channel_1", Position(x=4, y=5, z=6))

node_receiver = Node("receiver")
node_receiver.receive("channel_0", lambda message: print(Position.decode(message)))
node_receiver.receive("channel_1", lambda message: print(Position.decode(message)))


def topology_mermaid(nodes) -> str:
    lines = ["graph LR"]

    for node in nodes:
        node_id = node.name.replace("-", "_")

        for channel in node.channels["publish"]:
            channel_id = f"channel_{channel}".replace("-", "_")
            lines.append(f"    {node_id}[{node.name}] --> {channel_id}(({channel}))")

        for channel in node.channels["subscribe"]:
            channel_id = f"channel_{channel}".replace("-", "_")
            lines.append(f"    {channel_id}(({channel})) --> {node_id}[{node.name}]")

    return "\n".join(lines)


print(topology_mermaid([node_sender, node_receiver]))
