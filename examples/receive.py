from rotoki import Node, Position


def print_info(message):
    position = Position.decode(message)
    timestamp = Position.timestamp(message)
    channel = Position.channel(message)
    print(f"Position: {position}, Timestamp: {timestamp}, Channel: {channel}")


node = Node()
node.receive("channel_0", lambda message: print_info(message))
node.receive("channel_1", lambda message: print_info(message))
node.wait()  # Wait for the user to interrupt with Ctrl+C
