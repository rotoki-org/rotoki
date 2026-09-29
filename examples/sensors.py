"""Sends and receives a blank camera Image and lidar PointCloud until interrupted with Ctrl+C."""

from rotoki import Image, Node, PointCloud

image = Image(640, 480, "rgb8", bytes(640 * 480 * 3))
cloud = PointCloud(["x", "y", "z"], 1000, bytes(1000 * 3 * 4))

with Node("sensors") as node:
    node.receive("camera", lambda s: print(Image.decode(s).to_array().shape))
    node.receive("lidar", lambda s: print(PointCloud.decode(s).to_array().shape))
    node.schedule(0.01, node.send, "camera", image)
    node.schedule(0.05, node.send, "lidar", cloud)
    node.spin()
