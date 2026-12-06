"""Light the robots like the place a Gaussian splat captured, so they don't look lit by a studio in front of a photo."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import mujoco
import numpy as np
import viser

from rotoki.examples.splat_environment.splat import Splat

LUMINANCE = np.array([0.2126, 0.7152, 0.0722])


@dataclass
class Light:
    """The light in a captured place, as colours in 0 to 1."""

    sky: np.ndarray  # What a surface facing up sees
    ground: np.ndarray  # What a surface facing down sees, the floor around
    brightness: float  # Luminance of the floor, how bright the place was exposed


def _mean_color(splat: Splat, mask: np.ndarray) -> np.ndarray | None:
    if mask.sum() < 100:
        return None
    weights = splat.opacities[mask, 0].astype(np.float64)
    rgbs = np.clip(splat.rgbs[mask], 0, 1).astype(np.float64)
    return (rgbs * weights[:, None]).sum(0) / weights.sum()


def measure_light(splat: Splat, radius: float = 6.0) -> Light:
    """Measure the light of a leveled splat around the origin from the colours it baked in.

    The floor within `radius` gives the ground bounce and the exposure. What is overhead gives the sky: the brightest
    tenth of the Gaussians more than 20 degrees up from a point 1 m above the origin, which are the sky or what the sun
    or clouds lit, like the tops of trees.
    """
    centers = splat.centers
    across = np.hypot(centers[:, 0], centers[:, 1])
    floor = (across < radius) & (np.abs(centers[:, 2]) < 0.1)
    ground = _mean_color(splat, floor)
    if ground is None:
        ground = np.full(3, 0.5)
    up = np.arctan2(centers[:, 2] - 1.0, across) > np.radians(20)
    luminance = np.clip(splat.rgbs, 0, 1) @ LUMINANCE
    if up.sum() >= 100:
        bright = up & (luminance >= np.percentile(luminance[up], 90))
        sky = _mean_color(splat, bright)
    else:
        sky = None
    if sky is None:
        sky = np.ones(3)
    # Keep the sky's tint but not how dark it was exposed: it is the brightest light there is
    sky = sky / sky.max()
    return Light(sky=sky, ground=ground, brightness=float(ground @ LUMINANCE))


def _rgb(color: np.ndarray) -> tuple[int, int, int]:
    red, green, blue = np.clip(np.round(np.asarray(color) * 255), 0, 255).astype(int)
    return int(red), int(green), int(blue)


def light_like_splat(
    server: viser.ViserServer,
    light: Light,
    sun: tuple[float, float, float] = (0.3, -0.5, 1.0),
    environment: Literal["apartment", "city", "park"] = "city",
) -> None:
    """Replace viser's studio lighting with soft light in the colours of the captured place.

    A hemisphere light gives the sky's, or ceiling's, colour from above and the floor's from below, a weaker directional
    light from `sun`, the direction toward it, shades the robots' sides, and one of viser's environment maps, turned
    down, gives the shiny parts something to reflect. Shadows come from `ContactShadows`, since the splat can't receive
    a mesh's.
    """
    server.scene.configure_default_lights(enabled=False)
    exposure = float(np.clip(light.brightness / 0.45, 0.4, 1.5))
    server.scene.configure_environment_map(
        environment, environment_intensity=0.35 * exposure
    )
    # Three.js hemisphere lights face +y, so turn it to face +z
    server.scene.add_light_hemisphere(
        "/lights/sky",
        sky_color=_rgb(light.sky),
        ground_color=_rgb(light.ground),
        intensity=2.2 * exposure,
        wxyz=(np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0),
    )
    direction = np.asarray(sun, float) / np.linalg.norm(sun)
    server.scene.add_light_directional(
        "/lights/sun",
        color=_rgb(0.5 * (light.sky + 1)),
        intensity=1.2 * exposure,
        position=tuple(10 * direction),
    )


def _blob(
    server: viser.ViserServer,
    name: str,
    radii: tuple[float, float],
    darkness: float,
    piece: float = 0.03,
) -> viser.GaussianSplatHandle:
    """A soft, dark, flat Gaussian blob at the origin of a node, with standard deviations `radii` / 2 along x and y.

    It's made of a grid of small Gaussians, `piece` apart: the viewer sorts Gaussians by their centers' depth, so one big
    one would sort behind the splat's floor Gaussians nearer the camera, and they would cover it.
    """
    sigma = np.asarray(radii) / 2
    x, y = np.meshgrid(
        *(np.arange(-2 * size, 2 * size + piece / 2, piece) for size in sigma),
        indexing="ij",
    )
    target = darkness * np.exp(-0.5 * ((x / sigma[0]) ** 2 + (y / sigma[1]) ** 2))
    # Each point is covered by about 2 pi of its neighbours' pieces, so split the darkness between them
    alpha = 1 - (1 - target.ravel()) ** (1 / (2 * np.pi))
    count = alpha.size
    return server.scene.add_gaussian_splats(
        name,
        centers=np.c_[x.ravel(), y.ravel(), np.zeros(count)].astype(np.float32),
        covariances=np.tile(np.diag([piece**2, piece**2, 1e-6]), (count, 1, 1)).astype(
            np.float32
        ),
        rgbs=np.zeros((count, 3), np.float32),
        opacities=alpha[:, None].astype(np.float32),
    )


class ContactShadows:
    """Soft shadows on the floor under a robot's body and feet, like an overcast sky or a room's lights cast.

    A mesh can't show a shadow on a splat: under the splat's floor the splat covers it, and over the floor it hides the
    Gaussians behind it. So the shadows are dark Gaussians themselves, which blend into the splat, moved under the
    robot's `body`, turned with it, and under each of its `feet`, geoms, as it moves. They float `lift` over `ground`,
    as the Gaussians of a splat's floor spread a few cm above the floor fit to them. Call it with the simulation's data
    each step; it moves them `rate` times a second.
    """

    def __init__(
        self,
        server: viser.ViserServer,
        model: mujoco.MjModel,
        body: str,
        ground: Callable[[float, float], float],
        feet: Sequence[str] = (),
        footprint: tuple[float, float] = (0.5, 0.3),
        darkness: float = 0.9,
        lift: float = 0.06,
        rate: float = 30.0,
    ) -> None:
        self.server, self.ground, self.lift, self.rate = server, ground, lift, rate
        self.base = model.body(body).id
        self.feet = [model.geom(foot).id for foot in feet]
        # Under the world's fixed bodies like the splat, so they stay on it when the camera tracks the robot
        name = f"/fixed_bodies/shadow_{body.replace('/', '_')}"
        self.body = _blob(server, name, footprint, darkness)
        self.foot_blobs = [
            _blob(server, f"{name}_foot{index}", (0.12, 0.12), darkness)
            for index in range(len(self.feet))
        ]
        self._time = -np.inf

    @property
    def visible(self) -> bool:
        return self.body.visible

    @visible.setter
    def visible(self, visible: bool) -> None:
        for blob in [self.body, *self.foot_blobs]:
            blob.visible = visible

    def __call__(self, data: mujoco.MjData) -> None:
        if 0 <= data.time - self._time < 1 / self.rate:
            return
        self._time = data.time
        x, y, _ = data.xpos[self.base]
        heading = np.arctan2(data.xmat[self.base][3], data.xmat[self.base][0])
        with self.server.atomic():
            self.body.position = (x, y, self.ground(x, y) + self.lift)
            self.body.wxyz = (np.cos(heading / 2), 0.0, 0.0, np.sin(heading / 2))
            for blob, foot in zip(self.foot_blobs, self.feet, strict=True):
                x, y, _ = data.geom_xpos[foot]
                # Just over the body's shadow, so it sorts in front
                blob.position = (x, y, self.ground(x, y) + self.lift + 0.005)
