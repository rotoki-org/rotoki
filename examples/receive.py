from rotoki import Node, Position

node = Node()
node.receive("channel_0", lambda message: print(Position.decode(message)))
node.receive("channel_1", lambda message: print(Position.decode(message)))
node.wait()  # Wait for the user to interrupt with Ctrl+C
