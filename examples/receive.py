from rotoki import Node

node = Node()
node.receive("channel_0", lambda message: print(message.payload))
node.receive("channel_1", lambda message: print(message.payload))
node.wait()  # Wait for the user to interrupt with Ctrl+C
