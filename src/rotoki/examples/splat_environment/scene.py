"""What the splat examples share: their command line, loading a scene, its collision terrain, and showing it."""

import argparse
from dataclasses import dataclass
from typing import Literal

import mujoco
import numpy as np
import numpy.typing as npt
import viser

from rotoki.examples.splat_environment.camera import FollowCamera
from rotoki.examples.splat_environment.lighting import (
    ContactShadows,
    light_like_splat,
    measure_light,
)
from rotoki.examples.splat_environment.splat import (
    Splat,
    add_sim_ground,
    add_sim_terrain,
    add_splat,
    crop,
    download,
    ground_height,
    height_map,
    level_splat,
    load_ply,
)

SPLATS = (
    "https://huggingface.co/datasets/Voxel51/gaussian_splatting/resolve/main/FO_dataset"
)
"""Where the scenes come from: Tanks and Temples and Deep Blending captures, trained with 3D Gaussian splatting."""


def scene_arguments(description: str, scene: str) -> argparse.ArgumentParser:
    """The command line every splat example takes, for a scene named in its help."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--ply", help=f"a 3D Gaussian splatting .ply, by default the {scene}"
    )
    parser.add_argument("--scale", type=float, help="meters per splat unit")
    parser.add_argument(
        "--flat",
        action="store_true",
        help="collide with flat ground instead of terrain from the splat",
    )
    parser.add_argument(
        "--max-splats",
        type=int,
        help="show at most this many of the most opaque Gaussians",
    )
    parser.add_argument(
        "--follow",
        action="store_true",
        help="start with the camera following the robot",
    )
    parser.add_argument("--port", type=int, default=8080)
    return parser


def load_scene(
    args: argparse.Namespace, scene: str, scale: float, crop_radius: float = 60.0
) -> Splat:
    """Download a scene from SPLATS once, or read --ply, then level it, scale it to meters, and crop far floaters."""
    path = args.ply or download(
        f"{SPLATS}/{scene}/point_cloud/iteration_30000/point_cloud.ply",
        f"{scene}/{scene}.ply",
    )
    print(f"Loading {path}")
    splat = level_splat(load_ply(path, max_count=args.max_splats), args.scale or scale)
    return crop(splat, radius=crop_radius)


@dataclass
class Terrain:
    """A height map of the ground, from height_map, half_size wide each way from the origin."""

    heights: npt.NDArray[np.float64]
    half_size: float

    def ground(self, x: float, y: float) -> float:
        return ground_height(self.heights, self.half_size, x, y)


def add_scene_terrain(
    sim: mujoco.MjSpec, splat: Splat, half_size: float, flat: bool = False, **options
) -> Terrain:
    """Give the sim collision terrain from the splat, with height_map's options, or flat ground if flat."""
    if flat:
        add_sim_ground(sim)
        return Terrain(np.zeros((1, 1)), half_size)
    heights = height_map(splat, half_size, **options)
    add_sim_terrain(sim, heights, half_size)
    return Terrain(heights, half_size)


@dataclass
class SceneView:
    """The splat in the viewer, lit like the place, with a robot's shadows and a camera to follow it.

    Call it with the simulation's data each step to move the shadows and the camera.
    """

    splat: viser.GaussianSplatHandle
    camera: FollowCamera
    shadows: ContactShadows | None = None

    def __call__(self, data: mujoco.MjData) -> None:
        if self.shadows is not None:
            self.shadows(data)
        self.camera(data)


def show_scene(
    server: viser.ViserServer,
    splat: Splat,
    camera: FollowCamera,
    shadows: ContactShadows | None = None,
    follow: bool = False,
    environment: Literal["apartment", "city", "park"] = "city",
) -> SceneView:
    """Show the splat lit like the place, and add a Scene folder to hide it and turn the follow camera on and off."""
    handle = add_splat(server, splat)
    light_like_splat(server, measure_light(splat), environment=environment)
    camera.enabled = follow
    view = SceneView(handle, camera, shadows)
    ratio = camera.height / camera.distance
    with server.gui.add_folder("Scene"):
        show_splat = server.gui.add_checkbox("Show splat", True)
        follow_camera = server.gui.add_checkbox(
            "Follow camera", follow, hint="Keep the camera behind the robot"
        )
        follow_distance = server.gui.add_slider(
            "Follow distance", 0.6, 8.0, 0.1, camera.distance, visible=follow
        )

    @show_splat.on_update
    def _(_) -> None:
        handle.visible = show_splat.value
        if shadows is not None:
            shadows.visible = show_splat.value

    @follow_camera.on_update
    def _(_) -> None:
        camera.enabled = follow_distance.visible = follow_camera.value

    @follow_distance.on_update
    def _(_) -> None:
        camera.distance = follow_distance.value
        camera.height = ratio * follow_distance.value

    return view
