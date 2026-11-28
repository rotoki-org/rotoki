"""Views a URDF Panda at http://localhost:8081 that mirrors the joint states it receives, with a live graph of the network."""

import numpy as np

from rotoki import (
    JointState,
    Node,
    add_node_graph,
    add_robot,
    load_urdf,
    open_viewer,
    run_viewer,
)

server = open_viewer(port=8081)
urdf = load_urdf("panda_description")
twin = add_robot(server, urdf, name="twin", joint_control=False)
joint_count = len(twin.get_actuated_joint_names())


def mirror(sample):
    twin.update_cfg(np.array(JointState.decode(sample).positions[:joint_count]))


with Node("twin") as node:
    node.receive("joint_states", mirror)
    add_node_graph(server, node)
    run_viewer(server)
