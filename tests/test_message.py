import msgspec
import numpy as np
import pytest

from rotoki.message import Image, Orientation, PointCloud


@pytest.mark.parametrize(
    ("encoding", "shape", "dtype"),
    [("rgb8", (4, 6, 3), np.uint8), ("mono16", (4, 6), np.uint16)],
)
def test_image_array_round_trip(encoding, shape, dtype):
    pixels = np.arange(np.prod(shape)).reshape(shape).astype(dtype)

    image = Image.from_array(pixels, encoding)
    decoded = msgspec.msgpack.decode(image.encode(), type=Image)

    assert (image.width, image.height) == (6, 4)
    np.testing.assert_array_equal(decoded.to_array(), pixels)


def test_image_rejects_wrong_shape():
    with pytest.raises(ValueError):
        Image.from_array(np.zeros((4, 6)), "rgb8")


def test_point_cloud_array_round_trip():
    points = np.random.rand(10, 4)

    cloud = PointCloud.from_array(points, ["x", "y", "z", "intensity"])

    assert cloud.count == 10
    np.testing.assert_allclose(cloud.to_array(), points.astype(np.float32))


def test_point_cloud_rejects_wrong_shape():
    with pytest.raises(ValueError):
        PointCloud.from_array(np.zeros((10, 4)))


@pytest.mark.parametrize(
    ("rpy", "wxyz"),
    [
        ((0, 0, 0), (1, 0, 0, 0)),
        ((np.pi, 0, 0), (0, 1, 0, 0)),
        ((0, np.pi, 0), (0, 0, 1, 0)),
        ((0, 0, np.pi), (0, 0, 0, 1)),
        # Roll then yaw about fixed axes: a quarter turn about x, then about z
        ((np.pi / 2, 0, np.pi / 2), (0.5, 0.5, 0.5, 0.5)),
    ],
)
def test_orientation_from_rpy(rpy, wxyz):
    np.testing.assert_allclose(Orientation.from_rpy(*rpy).to_array(), wxyz, atol=1e-9)
