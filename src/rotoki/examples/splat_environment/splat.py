"""Load a Gaussian splat .ply, level it onto the ground, show it in the viewer, and give the sim matching collision ground."""

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import numpy.typing as npt
import viser

SH_C0 = 0.28209479177387814  # Turns a splat's zeroth spherical harmonic into a color
CACHE = Path.home() / ".cache" / "rotoki" / "splats"
GROUND_GROUP = 3  # A geom group the viewer hides until it's ticked in its Groups tab


@dataclass
class Splat:
    """Gaussians with centers (N, 3), covariances (N, 3, 3), colors (N, 3) from 0 to 1, and opacities (N, 1)."""

    centers: npt.NDArray[np.float32]
    covariances: npt.NDArray[np.float32]
    rgbs: npt.NDArray[np.float32]
    opacities: npt.NDArray[np.float32]

    def __len__(self) -> int:
        return len(self.centers)

    def select(self, mask: npt.NDArray[np.bool_]) -> "Splat":
        """Keep only the Gaussians where mask is true."""
        return Splat(
            self.centers[mask],
            self.covariances[mask],
            self.rgbs[mask],
            self.opacities[mask],
        )

    def transform(
        self, rotation: npt.ArrayLike, translation: npt.ArrayLike, scale: float = 1.0
    ) -> "Splat":
        """Return the splat scaled, then rotated by a 3x3 matrix, then moved by a translation."""
        rotation = np.asarray(rotation, dtype=np.float32)
        translation = np.asarray(translation, dtype=np.float32)
        centers = scale * self.centers @ rotation.T + translation
        covariances = scale**2 * rotation @ self.covariances @ rotation.T
        return Splat(
            centers.astype(np.float32),
            covariances.astype(np.float32),
            self.rgbs,
            self.opacities,
        )


def download(url: str, name: str) -> Path:
    """Download a file once into ~/.cache/rotoki/splats/name, returning its path."""
    path = CACHE / name
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    print(f"Downloading {url} to {path}")
    urllib.request.urlretrieve(url, partial)
    partial.rename(path)
    return path


def _read_vertices(path: Path) -> npt.NDArray[np.void]:
    """Read the vertex element of a binary little-endian .ply as a structured array."""
    types = {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4"}
    with open(path, "rb") as file:
        if file.readline().strip() != b"ply":
            raise ValueError(f"{path} isn't a .ply file")
        count, fields = 0, []
        while (line := file.readline().strip()) != b"end_header":
            words = line.decode().split()
            if words[:2] == ["format", "ascii"] or words[:2] == [
                "format",
                "binary_big_endian",
            ]:
                raise ValueError(f"{path} isn't a binary little-endian .ply")
            if words[:2] == ["element", "vertex"]:
                count = int(words[2])
            elif words and words[0] == "property":
                fields.append((words[2], types[words[1]]))
        return np.fromfile(file, dtype=fields, count=count)


def load_ply(
    path: str | Path, min_opacity: float = 0.05, max_count: int | None = None
) -> Splat:
    """Load a 3D Gaussian splatting .ply, dropping Gaussians fainter than min_opacity and keeping at most max_count of the most opaque."""
    vertices = _read_vertices(Path(path))

    def stack(*names: str) -> npt.NDArray[np.float32]:
        return np.stack([vertices[n] for n in names], axis=1).astype(np.float32)

    opacities = 1.0 / (1.0 + np.exp(-stack("opacity")))
    keep = opacities[:, 0] >= min_opacity
    if max_count is not None and keep.sum() > max_count:
        threshold = np.sort(opacities[keep, 0])[-max_count]
        keep &= opacities[:, 0] >= threshold
    vertices, opacities = vertices[keep], opacities[keep]

    quats = stack("rot_0", "rot_1", "rot_2", "rot_3")  # w, x, y, z
    w, x, y, z = (quats / np.linalg.norm(quats, axis=1, keepdims=True)).T
    rotations = np.stack(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    ).transpose(2, 0, 1)
    scales = np.exp(stack("scale_0", "scale_1", "scale_2"))
    covariances = np.einsum("nij,nj,nkj->nik", rotations, scales**2, rotations)
    rgbs = np.clip(0.5 + SH_C0 * stack("f_dc_0", "f_dc_1", "f_dc_2"), 0.0, 1.0)
    return Splat(stack("x", "y", "z"), covariances.astype(np.float32), rgbs, opacities)


def fit_floor(
    splat: Splat,
    iterations: int = 2000,
    tolerance: float = 0.005,
    max_below: float = 0.1,
    seed: int = 0,
) -> tuple[npt.NDArray[np.float64], float]:
    """Find a splat's floor, returned as a unit normal n pointing up into the scene and an offset d, so the plane is n . p = d.

    The floor is the flat surface with the most Gaussians on it that has at most max_below of the scene under it, so
    walls and the sides of things, which have as much on either side, aren't taken for it. Only the middle of the
    scene is looked at, and tolerance is a fraction of its radius, as a splat's units are arbitrary.
    """
    rng = np.random.default_rng(seed)
    points = splat.centers[splat.opacities[:, 0] > 0.5].astype(np.float64)
    middle = np.median(points, axis=0)
    distances = np.linalg.norm(points - middle, axis=1)
    radius = float(np.median(distances))
    points = points[distances < radius]
    points = points[rng.choice(len(points), min(len(points), 100_000), replace=False)]
    tolerance *= radius
    best, best_count = None, 0
    for _ in range(iterations):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        if (length := np.linalg.norm(normal)) < 1e-9:
            continue
        normal /= length
        heights = points @ normal - normal @ a
        count = int((np.abs(heights) < tolerance).sum())
        if count <= best_count:
            continue
        below = (heights < -tolerance).mean()
        if below > 0.5:  # Facing down: flip it so the scene is above
            normal, below = -normal, 1.0 - below - count / len(points)
        if below <= max_below:
            best, best_count = (normal, float(normal @ a)), count
    if best is None:
        raise ValueError("No floor found: nothing flat has most of the scene above it")
    # Refine with a least squares fit of the inliers, keeping the normal's side
    normal, offset = best
    inliers = points[np.abs(points @ normal - offset) < tolerance]
    center = inliers.mean(axis=0)
    refined = np.linalg.eigh(np.cov((inliers - center).T))[1][:, 0]
    refined *= np.sign(refined @ normal)
    return refined, float(refined @ center)


def level_splat(
    splat: Splat,
    scale: float = 1.0,
    center: npt.ArrayLike | None = None,
    yaw: float = 0.0,
) -> Splat:
    """Turn and move a splat so its floor lies on z = 0 with up along +z, scaled by meters per splat unit, and centered at center, a point in the splat's own units, or the middle of the floor."""
    normal, offset = fit_floor(splat)
    # Rotate the floor normal onto +z, then turn about z by yaw
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(normal, z)
    sin, cos = np.linalg.norm(axis), float(normal @ z)
    if sin < 1e-9:
        rotation = np.eye(3) if cos > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        k = axis / sin
        skew = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        rotation = np.eye(3) + sin * skew + (1 - cos) * skew @ skew
    turn = np.array(
        [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
    )
    rotation = turn @ rotation
    if center is None:
        opaque = splat.centers[splat.opacities[:, 0] > 0.5]
        near = np.abs(opaque @ normal - offset) < 0.05 * np.ptp(opaque @ normal)
        center = np.median(opaque[near], axis=0)
    center = np.asarray(center, dtype=np.float64)
    # Put the center's foot on the floor at the origin
    foot = center - (center @ normal - offset) * normal
    return splat.transform(rotation, -scale * rotation @ foot, scale)


def crop(splat: Splat, radius: float, height: float | None = None) -> Splat:
    """Keep the Gaussians within radius of the z axis, and below height if given, to drop distant background."""
    keep = np.linalg.norm(splat.centers[:, :2], axis=1) < radius
    if height is not None:
        keep &= splat.centers[:, 2] < height
    return splat.select(keep)


def add_splat(
    server: viser.ViserServer, splat: Splat, name: str = "splat"
) -> viser.GaussianSplatHandle:
    """Show a splat in the viewer, under the world's fixed bodies so it stays put when the camera tracks a robot."""
    return server.scene.add_gaussian_splats(
        f"/fixed_bodies/{name}",
        centers=splat.centers,
        covariances=splat.covariances,
        rgbs=splat.rgbs,
        opacities=splat.opacities,
    )


def remove_floor(sim: mujoco.MjSpec) -> None:
    """Remove the floor open_sim adds, which the viewer draws as a grid over the splat."""
    if (floor := sim.geom("floor")) is not None:
        sim.delete(floor)


def add_sim_ground(
    sim: mujoco.MjSpec, half_size: float = 50.0, thickness: float = 0.1
) -> None:
    """Add flat ground at z = 0, hidden in the viewer unless its geom group is ticked."""
    sim.worldbody.add_geom(
        name="ground",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, -thickness],
        size=[half_size, half_size, thickness],
        rgba=[0.3, 0.8, 0.4, 0.5],
        group=GROUND_GROUP,
    )


def _filter(
    grid: npt.NDArray[np.float64], reduce, size: int = 3
) -> npt.NDArray[np.float64]:
    """Apply reduce, like np.median or np.max, over each size x size window of a grid."""
    pad = size // 2
    padded = np.pad(grid, pad, mode="edge")
    rows, columns = grid.shape
    windows = np.stack(
        [
            padded[i : i + rows, j : j + columns]
            for i in range(size)
            for j in range(size)
        ]
    )
    return reduce(windows, axis=0)


def _fill_enclosed(
    grid: npt.NDArray[np.float64], step: float
) -> npt.NDArray[np.float64]:
    """Raise low cells walled in by cells over step high, which nothing could reach, to the height of the walls around them."""
    low = grid <= step
    outside = np.zeros_like(low)
    outside[[0, -1], :] = low[[0, -1], :]
    outside[:, [0, -1]] |= low[:, [0, -1]]
    while True:  # Spread in from the edges through low cells, not diagonally, as a corner isn't a gap
        grown = outside.copy()
        grown[1:] |= outside[:-1]
        grown[:-1] |= outside[1:]
        grown[:, 1:] |= outside[:, :-1]
        grown[:, :-1] |= outside[:, 1:]
        grown &= low
        if (grown == outside).all():
            break
        outside = grown
    enclosed = low & ~outside
    grid = grid.copy()
    while enclosed.any():  # Fill from the walls inward
        grown = _filter(grid, np.max)
        filling = enclosed & (grown > step)
        if not filling.any():
            break
        grid[filling] = grown[filling]
        enclosed &= ~filling
    return grid


def height_map(
    splat: Splat,
    half_size: float,
    resolution: float = 0.1,
    max_height: float = 2.0,
    min_count: int = 4,
    percentile: float = 90.0,
    step: float = 0.15,
    flat: float = 0.06,
) -> npt.NDArray[np.float64]:
    """Return the height of the splat's surfaces over a square grid from -half_size to half_size, rows along y and columns along x.

    Each cell takes a high percentile of the heights of the opaque, small Gaussians over it below max_height, so the
    ground reads near zero and anything solid over it, like a truck's bed over its wheels, stands up as a block. Then
    lone raised cells, from floaters, are dropped, a closing seals small gaps in walls, and low spots walled in
    by cells over step high, like inside a truck's bed, are filled. Cells with fewer than min_count Gaussians are ground,
    and so are cells under flat high, as that's the splat's noise, which would leave lips that catch a robot's feet.
    """
    cells = round(2 * half_size / resolution)
    small = np.linalg.eigvalsh(splat.covariances)[:, -1] < (2 * resolution) ** 2
    keep = (splat.opacities[:, 0] > 0.5) & small
    keep &= np.all(np.abs(splat.centers[:, :2]) < half_size, axis=1)
    keep &= (splat.centers[:, 2] > -0.5) & (splat.centers[:, 2] < max_height)
    points = splat.centers[keep]
    columns = ((points[:, 0] + half_size) / resolution).astype(int).clip(0, cells - 1)
    rows = ((points[:, 1] + half_size) / resolution).astype(int).clip(0, cells - 1)
    order = np.lexsort((points[:, 2], rows * cells + columns))
    cell = (rows * cells + columns)[order]
    heights = points[order, 2]
    starts = np.flatnonzero(np.r_[True, cell[1:] != cell[:-1]])
    counts = np.diff(np.r_[starts, len(cell)])
    dense = counts >= min_count
    grid = np.zeros(cells * cells)
    ranks = starts[dense] + ((counts[dense] - 1) * percentile / 100).astype(int)
    grid[cell[starts[dense]]] = heights[ranks]
    grid = grid.reshape(cells, cells)
    # Drop lone raised cells, which are floaters, but not thin walls or posts, which have raised neighbors
    raised = grid >= flat
    neighbors = _filter(raised.astype(np.float64), np.sum) - raised
    grid[raised & (neighbors < 2)] = 0.0
    grid = _filter(_filter(grid, np.max), np.min)  # Closing
    grid[grid < flat] = 0.0
    return np.clip(_fill_enclosed(grid, step), 0.0, max_height)


def add_sim_terrain(
    sim: mujoco.MjSpec, heights: npt.NDArray[np.float64], half_size: float
) -> None:
    """Add a heightfield of heights from height_map, hidden in the viewer unless its geom group is ticked."""
    top = max(float(heights.max()), 1e-3)
    rows, columns = heights.shape
    sim.add_hfield(
        name="terrain",
        size=[half_size, half_size, top, 0.1],
        nrow=rows,
        ncol=columns,
        userdata=(heights / top).ravel().tolist(),
    )
    sim.worldbody.add_geom(
        name="terrain",
        type=mujoco.mjtGeom.mjGEOM_HFIELD,
        hfieldname="terrain",
        rgba=[0.3, 0.8, 0.4, 0.5],
        group=GROUND_GROUP,
    )


def ground_height(
    heights: npt.NDArray[np.float64], half_size: float, x: float, y: float
) -> float:
    """Return a height map's height at a world x, y."""
    cells = heights.shape[0]
    column = int(np.clip((x + half_size) / (2 * half_size) * cells, 0, cells - 1))
    row = int(np.clip((y + half_size) / (2 * half_size) * cells, 0, cells - 1))
    return float(heights[row, column])
