import itertools
from unittest.mock import MagicMock

import mujoco
import numpy as np
import pytest

from rotoki import drive_route, get_base_pose, get_wheeled_base
from rotoki.camera import FollowCamera
from rotoki.drone import Flight, inspection_lap, take_off
from rotoki.examples.splat_environment.gait import Trot, base_pose, leg_angles
from rotoki.examples.splat_environment.stretch import Stretch, add_basket, with_basket
from rotoki.lighting import ContactShadows, measure_light
from rotoki.route import FloorMap, route_through
from rotoki.simulator import add_sim_box, add_sim_robot, build_sim, open_sim
from rotoki.splat import (
    SH_C0,
    Splat,
    add_sim_ground,
    add_sim_terrain,
    fit_floor,
    ground_height,
    height_map,
    level_splat,
    load_ply,
    remove_floor,
)

FIELDS = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity"]
FIELDS += ["scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]


def write_ply(path, rows):
    """Write a binary 3D Gaussian splatting .ply of rows with the FIELDS columns."""
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(rows)}"]
    header += [f"property float {field}" for field in FIELDS] + ["end_header", ""]
    with open(path, "wb") as file:
        file.write("\n".join(header).encode())
        file.write(np.asarray(rows, dtype="<f4").tobytes())


def scene(rng, tilt=0.3):
    """A splat of a 4 x 4 floor of flat discs with a box on it, tilted about x and moved off the origin, as captures come.

    Returns the rows for a .ply and the rotation and offset applied.
    """
    floor = np.c_[rng.uniform(-2, 2, (3000, 2)), np.zeros(3000)]
    box = rng.uniform([-0.3, -0.3, 0.0], [0.3, 0.3, 0.6], (1500, 3))
    points = np.r_[floor, box]
    rotation = np.array(
        [[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]]
    )
    offset = np.array([5.0, -3.0, 2.0])
    points = points @ rotation.T + offset
    count = len(points)
    flat_disc = np.log([0.02, 0.02, 0.002])
    rows = np.c_[
        points,
        np.zeros((count, 3)),  # Gray
        np.full(count, 4.0),  # Opaque
        np.tile(flat_disc, (count, 1)),
        np.tile([1.0, 0.0, 0.0, 0.0], (count, 1)),
    ]
    return rows, rotation, offset


def test_load_ply_converts_fields(tmp_path):
    rows = [
        [
            1,
            2,
            3,
            0.0,
            1.0,
            -1.0,
            0.0,
            np.log(0.1),
            np.log(0.2),
            np.log(0.3),
            2,
            0,
            0,
            0,
        ],
        [0, 0, 0, 0, 0, 0, -10.0, 0, 0, 0, 1, 0, 0, 0],  # Nearly transparent
    ]
    write_ply(tmp_path / "s.ply", rows)
    splat = load_ply(tmp_path / "s.ply")
    assert len(splat) == 1
    np.testing.assert_allclose(splat.centers[0], [1, 2, 3])
    np.testing.assert_allclose(
        splat.rgbs[0], [0.5, 0.5 + SH_C0, 0.5 - SH_C0], atol=1e-6
    )
    np.testing.assert_allclose(splat.opacities[0], [0.5])
    # An unnormalized identity quaternion leaves the scales on the diagonal
    np.testing.assert_allclose(
        splat.covariances[0], np.diag([0.01, 0.04, 0.09]), atol=1e-7
    )


def test_load_ply_keeps_most_opaque(tmp_path):
    rows = [[i, 0, 0, 0, 0, 0, float(i), 0, 0, 0, 1, 0, 0, 0] for i in range(5)]
    write_ply(tmp_path / "s.ply", rows)
    splat = load_ply(tmp_path / "s.ply", max_count=2)
    np.testing.assert_allclose(sorted(splat.centers[:, 0]), [3, 4])


def test_load_ply_rejects_ascii(tmp_path):
    (tmp_path / "a.ply").write_text("ply\nformat ascii 1.0\nend_header\n")
    with pytest.raises(ValueError, match="binary little-endian"):
        load_ply(tmp_path / "a.ply")


def test_fit_floor_finds_tilted_floor(tmp_path):
    rows, rotation, offset = scene(np.random.default_rng(0))
    write_ply(tmp_path / "s.ply", rows)
    normal, distance = fit_floor(load_ply(tmp_path / "s.ply"))
    up = rotation @ [0, 0, 1]
    np.testing.assert_allclose(normal, up, atol=0.01)
    assert distance == pytest.approx(up @ offset, abs=0.01)


def test_level_splat_puts_floor_at_zero_and_scales(tmp_path):
    rows, _, _ = scene(np.random.default_rng(1))
    write_ply(tmp_path / "s.ply", rows)
    splat = level_splat(load_ply(tmp_path / "s.ply"), scale=2.0)
    heights = splat.centers[:, 2]
    assert np.median(np.abs(heights[:3000])) < 0.01  # The floor
    assert heights.max() == pytest.approx(1.2, abs=0.05)  # The 0.6 tall box, doubled
    # Covariances scale by the square of the scale
    np.testing.assert_allclose(
        np.linalg.eigvalsh(splat.covariances[0]),
        4 * np.array([0.002, 0.02, 0.02]) ** 2,
        rtol=1e-4,
    )


def test_height_map_stands_box_up_and_fills_enclosed():
    rng = np.random.default_rng(2)
    floor = np.c_[rng.uniform(-2, 2, (20000, 2)), rng.normal(0, 0.01, 20000)]
    box = np.c_[rng.uniform(0.5, 1.0, (4000, 2)), rng.uniform(0, 0.8, 4000)]
    # A ring of 0.5 m walls around (-1, -1) with nothing inside it
    angle = rng.uniform(0, 2 * np.pi, 6000)
    ring = np.c_[
        -1 + 0.5 * np.cos(angle), -1 + 0.5 * np.sin(angle), rng.uniform(0, 0.5, 6000)
    ]
    centers = np.r_[floor, box, ring].astype(np.float32)
    count = len(centers)
    splat = Splat(
        centers,
        np.tile(np.eye(3, dtype=np.float32) * 1e-4, (count, 1, 1)),
        np.zeros((count, 3), np.float32),
        np.ones((count, 1), np.float32),
    )
    heights = height_map(splat, half_size=2.0, resolution=0.1)
    assert ground_height(heights, 2.0, -1.5, 1.5) == 0.0  # Noise flattened
    assert ground_height(heights, 2.0, 0.75, 0.75) > 0.6
    assert ground_height(heights, 2.0, -1.0, -1.0) > 0.3  # Walled in, so filled


def test_sim_terrain_rows_run_along_y():
    heights = np.zeros((40, 40))
    heights[5:15, 25:35] = (
        0.5  # Rows 5 to 15 are y -1.5 to -0.5, columns 25 to 35 x 0.5 to 1.5
    )
    assert ground_height(heights, 2.0, 1.0, -1.0) == 0.5
    sim = open_sim()
    remove_floor(sim)
    add_sim_terrain(sim, heights, 2.0)
    add_sim_box(sim, "probe", (1.0, -1.0, 1.0), (0.05, 0.05, 0.05), mass=0.1)
    model, data = build_sim(sim)
    for _ in range(1000):
        mujoco.mj_step(model, data)
    assert data.body("probe").xpos[2] == pytest.approx(0.55, abs=0.01)


def test_remove_floor_and_flat_ground():
    sim = open_sim()
    remove_floor(sim)
    remove_floor(sim)  # Fine when it's already gone
    add_sim_ground(sim)
    model, _ = build_sim(sim)
    names = [model.geom(i).name for i in range(model.ngeom)]
    assert names == ["ground"]


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_leg_angles_reach_the_foot(side):
    # The Go2's keyframe stance puts the feet 0.265 m under the hips
    np.testing.assert_allclose(
        leg_angles(0, 0, -0.2654, side), [0, 0.898, -1.796], atol=1e-3
    )
    for x, y, z in [(0.05, 0.0, -0.25), (-0.06, 0.03, -0.28), (0.0, -0.04, -0.3)]:
        hip, thigh, calf = leg_angles(x, y, z, side)
        # Forward kinematics of the thigh offset and the two 0.213 m links
        sagittal_x = -0.213 * np.sin(thigh) - 0.213 * np.sin(thigh + calf)
        sagittal_z = -0.213 * np.cos(thigh) - 0.213 * np.cos(thigh + calf)
        offset = side * 0.0955
        lateral = offset * np.cos(hip) - sagittal_z * np.sin(hip)
        down = offset * np.sin(hip) + sagittal_z * np.cos(hip)
        np.testing.assert_allclose(
            [sagittal_x, lateral, down], [x, offset + y, z], atol=1e-6
        )


def go2_world():
    sim = open_sim()
    add_sim_robot(sim, "unitree_go2", "go2")
    return build_sim(sim)


def walk(model, data, trot, seconds):
    for _ in range(int(seconds / model.opt.timestep)):
        trot(data)
        mujoco.mj_step(model, data)


def test_trot_stands_then_walks_forward():
    model, data = go2_world()
    trot = Trot(model)
    walk(model, data, trot, 1.0)
    assert data.xpos[trot.base, 2] == pytest.approx(trot.height, abs=0.02)
    trot.forward = 0.5
    walk(model, data, trot, 3.0)
    x, _, heading = base_pose(data, trot)
    assert x > 0.8
    assert abs(heading) < 0.2
    assert data.xmat[trot.base][8] > 0.95  # Upright


def test_measure_light_reads_floor_and_sky():
    rng = np.random.default_rng(3)
    floor = np.c_[rng.uniform(-3, 3, (5000, 2)), np.zeros(5000)]
    # Overhead: dim leaves and a few bright, bluish patches of sky
    overhead = np.c_[rng.uniform(-3, 3, (2000, 2)), np.full(2000, 6.0)]
    centers = np.r_[floor, overhead].astype(np.float32)
    rgbs = np.r_[
        np.tile([0.4, 0.4, 0.5], (5000, 1)),
        np.tile([0.1, 0.3, 0.1], (1800, 1)),
        np.tile([0.6, 0.7, 0.8], (200, 1)),
    ].astype(np.float32)
    count = len(centers)
    splat = Splat(
        centers,
        np.tile(np.eye(3, dtype=np.float32) * 1e-4, (count, 1, 1)),
        rgbs,
        np.ones((count, 1), np.float32),
    )
    light = measure_light(splat)
    np.testing.assert_allclose(light.ground, [0.4, 0.4, 0.5], atol=1e-5)
    np.testing.assert_allclose(light.sky, np.array([0.6, 0.7, 0.8]) / 0.8, atol=1e-5)
    assert light.brightness == pytest.approx(0.4 + 0.0722 * 0.1, abs=1e-5)


def test_contact_shadows_follow_the_robot():
    model, data = go2_world()
    server = MagicMock()
    server.scene.add_gaussian_splats.side_effect = lambda *args, **kwargs: MagicMock()
    shadows = ContactShadows(
        server,
        model,
        "go2/base",
        lambda x, y: 0.5,
        ["go2/FL", "go2/FR", "go2/RL", "go2/RR"],
        rate=10.0,
    )
    assert server.scene.add_gaussian_splats.call_count == 5  # The body and 4 feet
    # Each blob is dark and fades out from its middle
    first = server.scene.add_gaussian_splats.call_args_list[0].kwargs
    assert not first["rgbs"].any()
    middle = np.argmin(np.linalg.norm(first["centers"], axis=1))
    assert first["opacities"].max() == first["opacities"][middle]
    data.qpos[:2] = 1.0, -2.0
    mujoco.mj_forward(model, data)
    shadows(data)
    np.testing.assert_allclose(shadows.body.position, (1.0, -2.0, 0.5 + shadows.lift))
    data.qpos[0] = 3.0
    mujoco.mj_forward(model, data)
    shadows(data)  # Too soon after the last move
    assert shadows.body.position[0] == 1.0
    data.time += 0.1
    shadows(data)
    assert shadows.body.position[0] == 3.0


def sent_camera(server: MagicMock) -> tuple[np.ndarray, np.ndarray]:
    """The camera position and look-at point last sent to every viewer."""
    sent = [
        call.args[0] for call in server._websock_server.queue_message.call_args_list
    ]
    position = next(m.position for m in reversed(sent) if hasattr(m, "position"))
    look_at = next(m.look_at for m in reversed(sent) if hasattr(m, "look_at"))
    return np.array(position), np.array(look_at)


def test_follow_camera_stays_behind_the_robot():
    model, data = go2_world()
    server = MagicMock()
    camera = FollowCamera(server, model, "go2/base", distance=2.0, height=1.0, side=0.0)
    camera(data)
    assert not server._websock_server.queue_message.called  # Off until enabled
    camera.enabled = True
    # The robot at (1, 2) facing +y
    data.qpos[:2] = 1.0, 2.0
    data.qpos[3:7] = np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)
    mujoco.mj_forward(model, data)
    camera(data)
    base = data.xpos[camera.base]
    position, look_at = sent_camera(server)
    np.testing.assert_allclose(position, base + [0, -2.0, 1.0], atol=1e-9)
    np.testing.assert_allclose(look_at, base + [0, 0.3, 0], atol=1e-9)
    # Turned to face -x, the camera swings around behind it over time
    data.qpos[3:7] = 0, 0, 0, 1
    mujoco.mj_forward(model, data)
    for _ in range(120):  # 4 s, ten times its easing
        data.time += 1 / 30
        camera(data)
    np.testing.assert_allclose(sent_camera(server)[0], base + [2.0, 0, 1.0], atol=1e-3)
    # Off to its right side: facing -x, its right is +y
    camera.side = 90.0
    data.time += 1 / 30
    camera(data)
    np.testing.assert_allclose(sent_camera(server)[0], base + [0, 2.0, 1.0], atol=1e-3)


def test_floor_map_routes_around_a_wall():
    heights = np.zeros((40, 40))  # 4 m across in 0.1 m cells
    heights[0:30, 19:21] = 1.0  # A wall along y at x = 0, open past y = 1
    floor = FloorMap(heights, 2.0, 0.2, (-1.0, -1.0))
    assert floor.free[floor.to_cell(1.0, -1.0)]  # Reachable round the end of the wall
    assert not floor.free[floor.to_cell(0.0, 0.0)]  # In the wall
    assert not floor.free[floor.to_cell(-0.15, 0.0)]  # Too close to it
    points = floor.find_path((-1.0, -1.0), (1.0, -1.0))
    assert points is not None
    np.testing.assert_allclose(points[[0, -1]], [(-1.0, -1.0), (1.0, -1.0)])
    # Every straight leg of it stays clear, so it goes round past the wall's end
    for start, end in itertools.pairwise(points):
        for point in np.linspace(start, end, 50):
            assert floor.free[floor.to_cell(*point)]
    assert points[:, 1].max() > 1.0
    assert floor.find_path((-1.0, -1.0), (0.0, 0.0)) is None  # Into the wall
    # The free point nearest the wall, on one side of it or the other
    nearest = floor.nearest_free(0.0, -1.0)
    assert floor.free[floor.to_cell(*nearest)]
    assert np.hypot(nearest[0], nearest[1] + 1.0) < 0.4


def test_route_through_drives_a_stretch_to_the_goal():
    sim = open_sim()
    add_sim_robot(sim, "hello_robot_stretch_3", "stretch")
    model, data = build_sim(sim)
    base = get_wheeled_base(model, data, "stretch")
    route = route_through(base, data, np.array([(0.0, 0.0), (0.4, 0.0), (0.4, 0.3)]))
    # It turns in place to face each leg, then drives it
    yaws = [state.positions[2] for state in route.states]
    assert yaws[-1] == pytest.approx(np.pi / 2)
    while data.time < route.times[-1] + 1.0:
        drive_route(base, data, route)
        mujoco.mj_step(model, data)
    np.testing.assert_allclose(get_base_pose(base, data)[:2], (0.4, 0.3), atol=0.03)


def test_flight_flies_an_inspection_lap():
    sim = open_sim()
    add_sim_robot(sim, "skydio_x2", "drone")
    model, data = build_sim(sim)
    lap = inspection_lap((1.0, 2.0, 0.0), 0.0, (4.0, 2.0), (1.5, 3.0), speed=1.0)
    start, heading = lap(0.0)
    np.testing.assert_allclose(start, (1.0, 0.0, 1.5), atol=1e-9)  # On a long side, low
    assert heading == pytest.approx(np.pi / 2)  # Facing the middle
    mujoco.mj_forward(model, data)
    pad = data.body("drone/x2").xpos.copy()
    flight = Flight(model, "drone/x2", take_off(lap, pad, duration=6.0))
    errors = []
    while data.time < 20.0:
        flight(data)
        mujoco.mj_step(model, data)
        target, _ = flight.path(data.time)
        errors.append(np.linalg.norm(target - data.body("drone/x2").xpos))
    assert max(errors) < 0.3
    assert np.mean(errors) < 0.05
    # It faces the middle as it goes
    _, heading = flight.path(data.time)
    xmat = data.body("drone/x2").xmat
    assert np.arctan2(xmat[3], xmat[0]) == pytest.approx(heading, abs=0.1)


def test_follow_camera_comes_in_front_of_a_wall():
    model, data = go2_world()
    server = MagicMock()
    # A 2 m wall 1 m behind the robot, which faces +x
    camera = FollowCamera(
        server,
        model,
        "go2/base",
        distance=2.0,
        height=1.0,
        side=0.0,
        ground=lambda x, y: 2.0 if x < -1.0 else 0.0,
    )
    camera.enabled = True
    mujoco.mj_forward(model, data)
    camera(data)
    assert -1.0 < sent_camera(server)[0][0] < data.xpos[camera.base][0]


def test_stretch_puts_the_cube_in_the_basket():
    half_size = 1.5
    basket = (-0.9, -0.5, 0.0)
    sim = open_sim()
    add_sim_robot(sim, "hello_robot_stretch_3", "stretch")
    add_basket(sim, basket)
    add_sim_box(sim, "cube", (0.2, 0.6, 0.026), (0.025,) * 3, mass=0.05)
    model, data = build_sim(sim)
    heights = with_basket(np.zeros((60, 60)), half_size, basket)
    floor = FloorMap(heights, half_size, 0.25, (0.0, 0.0))
    said = []
    stretch = Stretch(
        model, data, "stretch", "cube", basket, floor, lambda x, y: 0.0, said.append
    )
    done = "The cube is in the basket, till a child takes it out again"
    while data.time < 70.0 and said[-1:] != [done]:
        stretch(data)
        mujoco.mj_step(model, data)
    assert said[:3] == [
        "Going to pick up the cube",
        "Taking the cube to the basket",
        done,
    ]
    cube = data.body("cube").xpos
    assert np.abs(cube[:2] - basket[:2]).max() < 0.12
    assert cube[2] < 0.1
