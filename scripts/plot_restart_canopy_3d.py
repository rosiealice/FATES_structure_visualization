"""Animate FATES restarts as a 3D forest diorama.

The grid cell is drawn as a square floor, split along x into land-use strips whose widths
are proportional to each category's share of the grid cell. Each strip is split along y
into sub-areas for the no-competition PFT labels of its patches, with depths proportional
to their patch area, and tinted by that PFT. The canopy-layer-1 plants of every cohort are
placed at random positions within their land-use and no-comp PFT sub-area and drawn as 3D
trees: lumpy crowns for broadleaf trees and shrubs, tiered cones for needleleaf trees, and
tufts for grasses. As in ``plot_restart_canopy_trees.py``, each cohort is shown as
``max(1, round(nplant / n_scale))`` plants that share the cohort crown area. Writes a
looping GIF and a PNG of the last restart for each run directory.

The log pile on a pallet beside the floor represents the grid-cell 100-year wood
product carbon pool. Its volume is proportional
to the pool across the animation; its scale is chosen separately for each site.
"""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import matplotlib.colors as mcolors
from matplotlib import font_manager
import netCDF4
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pyvista as pv

from site_locations import DEFAULT_LOCATIONS, read_site_locations
from plot_niwot_cohort_crowns import LAND_USE, OTHER_LAND_USE, TOP_LAYER_COLORS
from plot_restart_canopy_gif import (
    MIN_FRAME_MS, OUTPUT, find_restarts, read_frame, site_for_case,
)


NEEDLELEAF = {2, 3}
GRASS = {12, 13, 14, 15}
CATEGORIES = {**LAND_USE, **OTHER_LAND_USE}
# Floor strips run from cropland on the left to primary land on the right.
STRIP_ORDER = tuple(reversed(CATEGORIES))
SHRUB = {7, 8, 9, 10, 11}
GROUND = {"Primary": "#7F9F62", "Secondary": "#A9C08A", "Rangeland": "#D6C79B",
          "Pasture": "#BFD79A", "Cropland": "#E3D3A2"}
PFT_COLORS = (*TOP_LAYER_COLORS[:1], "#174C32", *TOP_LAYER_COLORS[2:])
TRUNK = "#6B4226"
# Pallet height under the wood-product pile, as a fraction of the floor width.
PALLET_HEIGHT = 0.012
FRAME_MS = 200
# Crown base as a fraction of plant height, as in the 2D tree plot, and the largest crown
# depth relative to crown radius, so exaggerated heights stretch trunks, not crowns.
CROWN_BASE = {"broadleaf": 0.45, "needleleaf": 0.2}
MAX_DEPTH = {"broadleaf": 1.9, "needleleaf": 4.0}
# Smallest illustrated crown radius (m) and most plants drawn per cohort.
MIN_RADIUS = {"tree": 0.6, "grass": 0.8}
MAX_PER_COHORT = 400
# Height of the tallest plant as a fraction of the floor width, and the allowed range of
# vertical exaggeration.
TALLEST = 0.45
EXAGGERATION = (1.0, 4.0)
WINDOW = (1600, 1000)


def read_pft_names(parameters):
    with parameters.open() as file:
        names = json.load(file)["parameters"]["fates_pftname"]["data"]
    abbreviations = {"evergreen": "evergr.", "colddecid": "cold-dec.",
                     "hydrodecid": "drought-dec.", "tropical": "trop.",
                     "extratrop": "extratrop.", "generic": "generic",
                     "c3": "C3", "c4": "C4"}
    return {index: " ".join(abbreviations.get(word, word) for word in name.split("_"))
            for index, name in enumerate(names, 1)}


def _arrays(mesh):
    mesh = mesh.triangulate().clean()
    return np.asarray(mesh.points, dtype=float), np.asarray(mesh.faces).reshape(-1, 4)[:, 1:]


def _normalise(points, centre_z=False):
    points = points - [0, 0, points[:, 2].min()]
    points = points / [np.abs(points[:, :2]).max(), np.abs(points[:, :2]).max(),
                       points[:, 2].max()]
    if centre_z:
        points[:, 2] = 2 * points[:, 2] - 1
    return points


def blob_template():
    """Unit lumpy sphere (x, y, z in [-1, 1]) for broadleaf crowns."""
    points, faces = _arrays(pv.Icosphere(radius=1, nsub=3))
    directions = points / np.linalg.norm(points, axis=1, keepdims=True)
    rng = np.random.default_rng(3)
    centres = rng.normal(size=(14, 3))
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    bumps = np.exp(-((directions[:, None] - centres[None]) ** 2).sum(-1) / 0.12).max(1)
    radius = 0.70 + 0.30 * bumps
    return _normalise(directions * radius[:, None], centre_z=True), faces


def conifer_template():
    """Unit three-tier conifer crown (radius <= 1, z in [0, 1])."""
    tiers = [(0.00, 0.50, 1.00), (0.28, 0.78, 0.72), (0.55, 1.00, 0.46)]
    meshes = [pv.Cone(center=(0, 0, (z0 + z1) / 2), direction=(0, 0, 1), height=z1 - z0,
                      radius=r, resolution=20) for z0, z1, r in tiers]
    return _arrays(pv.merge(meshes))


def trunk_template():
    return _arrays(pv.Cylinder(center=(0, 0, 0.5), direction=(0, 0, 1), radius=1,
                               height=1, resolution=10))


def grass_template():
    """Unit tuft of five leaning blades (radius <= 1, z in [0, 1])."""
    blades = []
    for angle in np.linspace(0, 2 * np.pi, 5, endpoint=False):
        lean = np.array([np.cos(angle), np.sin(angle), 0])
        blades.append(pv.Cone(center=0.35 * lean + [0, 0, 0.5],
                              direction=0.45 * lean + [0, 0, 1], height=1, radius=0.22,
                              resolution=6))
    points, faces = _arrays(pv.merge(blades))
    return _normalise(points), faces


TEMPLATES = {}


def template(name):
    if name not in TEMPLATES:
        TEMPLATES[name] = {"blob": blob_template, "conifer": conifer_template,
                           "trunk": trunk_template, "grass": grass_template}[name]()
    return TEMPLATES[name]


def instances(name, positions, radii, base, depth, angles, colors):
    """One mesh with a scaled, rotated copy of a template per plant."""
    points, faces = template(name)
    cos, sin = np.cos(angles)[:, None], np.sin(angles)[:, None]
    x = (points[None, :, 0] * cos - points[None, :, 1] * sin) * radii[:, None]
    y = (points[None, :, 0] * sin + points[None, :, 1] * cos) * radii[:, None]
    z = points[None, :, 2] * depth[:, None] + base[:, None]
    xyz = np.stack((x + positions[:, :1], y + positions[:, 1:], z), axis=-1).reshape(-1, 3)
    offsets = len(points) * np.arange(len(positions))
    tri = (faces[None] + offsets[:, None, None]).reshape(-1, 3)
    mesh = pv.PolyData(xyz, np.hstack((np.full((len(tri), 1), 3), tri)).ravel())
    mesh.point_data["rgb"] = np.repeat(colors, len(points), axis=0)
    return mesh


def regions(patches, labels, pft_labels, side):
    """Floor rectangles: land-use strips along x, split along y by no-comp PFT.

    Returns ``{land_use: (x0, x1)}`` and ``{(land_use, pft): (x0, x1, y0, y1)}``.
    """
    grid_area = sum(patch[2] for patch in patches)
    strips, cells, left = {}, {}, 0.0
    for code in STRIP_ORDER:
        name = CATEGORIES[code]
        group = [patch for patch in patches if labels[patch[0]] == code]
        area = sum(patch[2] for patch in group)
        if area <= 0:
            continue
        right = left + side * area / grid_area
        strips[name] = (left, right)
        bottom = 0.0
        # Grass and shrub patches go at the front (low y), in front of taller trees.
        front = GRASS | SHRUB
        for pft in sorted({pft_labels[patch[0]] for patch in group},
                          key=lambda pft: (pft not in front, pft)):
            pft_area = sum(patch[2] for patch in group if pft_labels[patch[0]] == pft)
            top = bottom + side * pft_area / area
            cells[name, pft] = (left, right, bottom, top)
            bottom = top
        left = right
    return strips, cells


def plants(points, patches, labels, pft_labels, cells, side, n_scale):
    """Illustrated layer-1 plants per floor cell, in a stable placement order."""
    ages = {patch[0]: patch[1] for patch in patches}
    grid_area = sum(patch[2] for patch in patches)
    by_cell = {cell: [] for cell in cells}
    for point in points:
        patch, cohort, _, pft, height, nplant, crown_area, layer = point
        if layer != 1 or height <= 0 or crown_area <= 0:
            continue
        kind = "grass" if pft in GRASS else "tree"
        area = crown_area * side ** 2 / grid_area
        count = max(1, int(round(nplant / n_scale)))
        count = max(1, min(count, MAX_PER_COHORT,
                           int(area / (np.pi * MIN_RADIUS[kind] ** 2))))
        radius = np.sqrt(area / count / np.pi)
        key = (-ages[patch], -height, patch, cohort)
        by_cell[CATEGORIES[labels[patch]], pft_labels[patch]].extend(
            (key + (index,), pft, height, radius) for index in range(count))
    return {cell: sorted(items) for cell, items in by_cell.items()}


def place(cell_plants, cells):
    """Fixed random sequence per floor cell, so plants keep their places between frames."""
    codes = {name: code for code, name in CATEGORIES.items()}
    placed = []
    for (name, nocomp), items in cell_plants.items():
        x0, x1, y0, y1 = cells[name, nocomp]
        rng = np.random.default_rng(1000 * codes[name] + nocomp)
        uv = rng.random((max(len(items), 1), 2))
        for (key, pft, height, radius), (u, v) in zip(items, uv):
            mx, my = min(radius, (x1 - x0) / 2), min(radius, (y1 - y0) / 2)
            placed.append((pft, height, radius,
                           x0 + mx + u * (x1 - x0 - 2 * mx), y0 + my + v * (y1 - y0 - 2 * my),
                           rng.uniform(0, 2 * np.pi), rng.uniform(0.88, 1.08)))
    return placed


def floor_color(name, nocomp):
    """Land-use ground colour tinted by the no-comp PFT (grey for bare ground)."""
    tint = mcolors.to_rgb(PFT_COLORS[nocomp - 1] if nocomp else "#9A9A9A")
    return tuple(0.62 * np.array(mcolors.to_rgb(GROUND[name])) + 0.38 * np.array(tint))


def plant_meshes(placed, exaggeration):
    groups = {}
    for pft, height, radius, x, y, angle, shade in placed:
        rgb = np.clip(np.array(mcolors.to_rgb(PFT_COLORS[pft - 1])) * shade, 0, 1)
        h = height * exaggeration
        if pft in GRASS:
            groups.setdefault("grass", []).append(((x, y), radius, 0.0, h, angle, rgb))
            continue
        shape = "needleleaf" if pft in NEEDLELEAF else "broadleaf"
        depth = min((1 - CROWN_BASE[shape]) * h, MAX_DEPTH[shape] * radius)
        base = h - depth
        if shape == "needleleaf":
            groups.setdefault("conifer", []).append(((x, y), radius, base, depth, angle, rgb))
        else:
            groups.setdefault("blob", []).append(
                ((x, y), radius, base + depth / 2, depth / 2, angle, rgb))
        trunk_top = base + (0.2 if shape == "needleleaf" else 0.35) * depth
        trunk_radius = np.clip(0.1 * radius, 0.12, 0.6)
        groups.setdefault("trunk", []).append(
            ((x, y), trunk_radius, 0.0, trunk_top, 0.0, mcolors.to_rgb(TRUNK)))
    meshes = {}
    for name, items in groups.items():
        positions, radii, base, depth, angles, colors = map(np.array, zip(*items))
        meshes[name] = instances(name, positions, radii, base, depth, angles, colors)
    return meshes


def nice_step(top):
    raw = top / 4
    magnitude = 10 ** np.floor(np.log10(raw))
    return min((s * magnitude for s in (1, 2, 2.5, 5, 10) if s * magnitude >= raw))


def read_wood_product(path, *, dataset=None):
    """Read the grid-cell 100-year wood-product carbon pool in g C/m2."""
    with netCDF4.Dataset(path) if dataset is None else nullcontext(dataset) as ds:
        if "prod100c_g" not in ds.variables:
            raise ValueError(f"{path}: missing prod100c_g wood-product pool")
        values = ds.variables["prod100c_g"][:]
        if values.size != 1 or np.ma.is_masked(values):
            raise ValueError(f"{path}: expected one valid prod100c_g grid-cell value")
        value = float(np.asarray(values).reshape(-1)[0])
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{path}: invalid prod100c_g value {value}")
        return value


def log_pile_geometry(pool, maximum, side):
    """Six logs with combined volume proportional to the product carbon pool."""
    if pool == 0 or maximum == 0:
        return []
    radius = side * 0.015 * (pool / maximum) ** (1 / 3)
    return [(x * radius, z * radius, radius, 4 * radius)
            for x, z in ((1, 1), (3, 1), (5, 1),
                         (2, 1 + np.sqrt(3)), (4, 1 + np.sqrt(3)),
                         (3, 1 + 2 * np.sqrt(3)))]


def pallet_geometry(x, y, side):
    """Box bounds for a pallet centred on (x, y): three runners under five deck boards."""
    half_x, half_y = 0.06 * side, 0.045 * side
    runner = 0.6 * PALLET_HEIGHT * side
    deck = PALLET_HEIGHT * side
    boxes = [(x - half_x, x + half_x, y + dy - 0.006 * side, y + dy + 0.006 * side, 0, runner)
             for dy in (-0.035 * side, 0, 0.035 * side)]
    width = 2 * half_x / 5
    boxes += [(x - half_x + i * width + 0.1 * width, x - half_x + (i + 1) * width - 0.1 * width,
               y - half_y, y + half_y, runner, deck) for i in range(5)]
    return boxes


def render(frame, scene, window, scale=1):
    points, patches, labels, pft_labels = frame["data"]
    side, top, exaggeration = scene["side"], scene["top"], scene["exaggeration"]
    strips, cells = regions(patches, labels, pft_labels, side)
    placed = place(plants(points, patches, labels, pft_labels, cells, side,
                          scene["n_scale"]), cells)
    plotter = pv.Plotter(off_screen=True, window_size=window)
    def font_size(size):
        return max(1, round(size * window[0] / WINDOW[0]))

    plotter.set_background("white", top="#DCEBF7")
    for (name, nocomp), (x0, x1, y0, y1) in cells.items():
        plotter.add_mesh(pv.Box(bounds=(x0, x1, y0, y1, -1.5, 0)),
                         color=floor_color(name, nocomp), ambient=0.25, diffuse=0.8,
                         specular=0.0)
        plotter.add_mesh(pv.Line((x0, y1, 0.05), (x1, y1, 0.05)), color="#FFFFFF",
                         line_width=1.5)
    for x0, x1 in strips.values():
        plotter.add_mesh(pv.Line((x1, -0.2, 0.06), (x1, side, 0.06)), color="#3A3A3A",
                         line_width=2.5)
    wall = dict(color="#EEF3F8", opacity=0.6, lighting=False)
    plotter.add_mesh(pv.Plane(center=(side, side / 2, top / 2), direction=(1, 0, 0),
                              i_size=top, j_size=side), **wall)
    plotter.add_mesh(pv.Plane(center=(side / 2, side, top / 2), direction=(0, 1, 0),
                              i_size=side, j_size=top), **wall)
    # Outline only the back walls and floor, not the edges reaching towards the viewer.
    for start, end in [((0, 0, 0), (side, 0, 0)), ((0, 0, 0), (0, side, 0)),
                       ((side, 0, 0), (side, side, 0)), ((0, side, 0), (side, side, 0)),
                       ((side, 0, 0), (side, 0, top)), ((0, side, 0), (0, side, top)),
                       ((side, side, 0), (side, side, top)),
                       ((side, 0, top), (side, side, top)), ((0, side, top), (side, side, top))]:
        plotter.add_mesh(pv.Line(start, end), color="#7A7A7A", line_width=1.5)
    for name, mesh in plant_meshes(placed, exaggeration).items():
        smooth = name in ("blob", "trunk")
        plotter.add_mesh(mesh, scalars="rgb", rgb=True, smooth_shading=smooth,
                         ambient=0.30, diffuse=0.75, specular=0.15 if smooth else 0.05,
                         specular_power=12)
    # The wood-product pile sits at a fixed place beside the left edge of the floor.
    pile_x, pile_y = -0.14 * side, 0.8 * side
    for bounds in pallet_geometry(pile_x, pile_y, side):
        plotter.add_mesh(pv.Box(bounds=bounds), color="#C9A46E", ambient=0.35, diffuse=0.75)
    deck = PALLET_HEIGHT * side
    for x, z, radius, length in log_pile_geometry(
            frame["wood_product"], scene["max_wood_product"], side):
        log = pv.Cylinder(center=(pile_x - 3 * radius + x, pile_y, deck + z),
                          direction=(0, 1, 0),
                          radius=radius, height=length, resolution=16)
        plotter.add_mesh(log, color="#805333", smooth_shading=True,
                         ambient=0.35, diffuse=0.75)
    plotter.add_point_labels(
        [(pile_x, pile_y - 0.05 * side, 0)],
        [f"100-year wood products\n{frame['wood_product']:.0f} g C/m²"],
        font_size=font_size(18), text_color="#63452E", shape=None, show_points=False,
        always_visible=True, justification_horizontal="center", justification_vertical="top")
    step = nice_step(scene["max_height"])
    ticks = np.arange(step, scene["max_height"] + 1e-9, step)
    for tick in ticks:
        z = tick * exaggeration
        plotter.add_mesh(pv.Line((0, side, z), (side, side, z)), color="#B8C2CC",
                         line_width=1)
    plotter.add_point_labels(
        np.column_stack((np.zeros(len(ticks)), np.full(len(ticks), side), ticks * exaggeration)),
        [f"{tick:g} m " for tick in ticks], font_size=font_size(22), text_color="#333333",
        shape=None, show_points=False, always_visible=True, justification_horizontal="right")
    # Label strips from the right. Crowded labels on narrow strips step left along the
    # front edge, then back along the left edge of the floor.
    step, offset, t = 0.17 * side, 0.06 * side, None
    for name, (x0, x1) in reversed(strips.items()):
        x = (x0 + x1) / 2
        t = x if t is None else min(x, t - step)
        front = t >= 0
        point = (t, -offset, 0) if front else (-offset, -t, 0)
        plotter.add_mesh(pv.Line((x, 0, 0), point), color=GROUND[name], line_width=3)
        plotter.add_point_labels([point], [name if front else f"{name} "],
                                 font_size=font_size(26), bold=True, text_color="#222222",
                                 shape=None, show_points=False, always_visible=True,
                                 justification_horizontal="center" if front else "right",
                                 justification_vertical="top" if front else "center")
    country, lat, lon = scene["location"]
    coordinates = (f"{abs(lat):.4g}°{'N' if lat >= 0 else 'S'}, "
                   f"{abs(lon):.4g}°{'E' if lon >= 0 else 'W'}")
    plotter.add_text(scene["site"].replace("_", " "), position=(0.02, 0.93), viewport=True,
                     font_size=font_size(34), color="#111111", font="arial")
    plotter.add_text(f"{country} · {coordinates}", position=(0.02, 0.885), viewport=True,
                     font_size=font_size(16), color="#333333", font="arial")
    plotter.add_text(frame["date"][:10], position=(0.75, 0.93), viewport=True,
                     font_size=font_size(28), color="#111111", font="courier")
    note = (f"1 plant = {scene['n_scale']:g} individuals · "
            f"{side:.0f} m × {side:.0f} m grid cell")
    if exaggeration > 1.01:
        note += f" · heights ×{exaggeration:.1f}"
    plotter.add_text(note, position=(0.02, 0.02), viewport=True, font_size=font_size(13),
                     color="#444444", font="arial")
    plotter.camera.position = (-0.75 * side, -1.45 * side, 1.05 * side)
    plotter.camera.focal_point = (0.47 * side, 0.42 * side, 0.08 * side)
    plotter.camera.up = (0, 0, 1)
    plotter.camera.view_angle = 30
    plotter.enable_anti_aliasing("ssaa")
    image = plotter.screenshot(return_img=True, scale=scale)
    plotter.close()
    image = add_credit(Image.fromarray(image).convert("RGB"), scene.get("credit"))
    return add_legend(image, scene["pfts"], scene["pft_names"])


def cc_by_badge(size, color=(60, 60, 60)):
    """Creative Commons "cc" and "BY" (person) circles, drawn at 4x and downsampled."""
    s = 4 * size
    badge = Image.new("RGBA", (2 * s + s // 6, s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(badge)
    width = max(1, s // 12)
    draw.ellipse((0, 0, s - 1, s - 1), outline=color, width=width)
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), round(0.5 * s))
    draw.text((s / 2, s / 2), "cc", fill=color, font=font, anchor="mm")
    x0 = s + s // 6
    draw.ellipse((x0, 0, x0 + s - 1, s - 1), outline=color, width=width)
    cx = x0 + s / 2
    head = 0.09 * s
    draw.ellipse((cx - head, 0.17 * s, cx + head, 0.17 * s + 2 * head), fill=color)
    draw.rounded_rectangle((cx - 0.17 * s, 0.39 * s, cx + 0.17 * s, 0.62 * s),
                           radius=0.06 * s, fill=color)
    draw.rectangle((cx - 0.09 * s, 0.6 * s, cx + 0.09 * s, 0.82 * s), fill=color)
    return badge.resize((badge.width // 4, size), Image.LANCZOS)


def add_credit(image, credit):
    """Write the credit and a CC BY mark in the lower-left corner."""
    if not credit:
        return image
    size = round(0.024 * image.height)
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)
    draw = ImageDraw.Draw(image)
    x, y = round(0.02 * image.width), round(0.93 * image.height) - size
    color = (60, 60, 60)
    draw.text((x, y), credit, fill=color, font=font)
    badge = cc_by_badge(round(1.15 * size), color)
    left = x + round(draw.textlength(credit, font=font) + 0.5 * size)
    image.paste(badge, (left, y + round(0.55 * size) - badge.height // 2), badge)
    return image


def legend_icon(kind, color, size):
    """Small plant or log-pile icon, drawn at 4x and downsampled."""
    s = 4 * size
    icon = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(icon)
    fill = tuple(round(255 * c) for c in mcolors.to_rgb(color))
    trunk = tuple(round(255 * c) for c in mcolors.to_rgb(TRUNK))
    if kind == "needleleaf":
        draw.rectangle((0.45 * s, 0.75 * s, 0.55 * s, s), fill=trunk)
        for top, bottom, half in ((0.0, 0.42, 0.24), (0.18, 0.62, 0.32), (0.38, 0.82, 0.40)):
            draw.polygon([(0.5 * s, top * s), (0.5 * s - half * s, bottom * s),
                          (0.5 * s + half * s, bottom * s)], fill=fill)
    elif kind in ("broadleaf", "shrub"):
        low = 0.62 if kind == "broadleaf" else 0.85
        draw.rectangle((0.44 * s, 0.5 * s, 0.56 * s, s), fill=trunk)
        for cx, cy, r in ((0.32, low - 0.2, 0.2), (0.68, low - 0.2, 0.2), (0.5, low - 0.36, 0.24),
                          (0.5, low - 0.16, 0.22)):
            cy = max(cy, r)
            draw.ellipse(((cx - r) * s, (cy - r) * s, (cx + r) * s, (cy + r) * s), fill=fill)
    elif kind == "grass":
        for x, h in ((0.15, 0.55), (0.32, 0.85), (0.5, 1.0), (0.68, 0.8), (0.85, 0.5)):
            draw.polygon([((x - 0.12) * s, s), (x * s, (1 - h) * s), ((x + 0.12) * s, s)],
                         fill=fill)
    return icon.resize((size, size), Image.LANCZOS)


def legend_kind(pft):
    if pft in GRASS:
        return "grass"
    if pft in NEEDLELEAF:
        return "needleleaf"
    return "shrub" if pft in SHRUB else "broadleaf"


def add_legend(image, pfts, pft_names):
    """Draw a key with a mini icon for each PFT, lower right."""
    entries = [(legend_kind(pft), PFT_COLORS[pft - 1], pft_names[pft]) for pft in pfts]
    if not entries:
        return image
    size = round(0.022 * image.height)
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)
    draw = ImageDraw.Draw(image, "RGBA")
    icon = round(1.4 * size)
    row = round(1.55 * size)
    pad = round(0.5 * size)
    width = icon + pad + max(draw.textlength(text, font=font) for *_, text in entries)
    height = len(entries) * row
    right, bottom = image.width - round(0.02 * image.width), image.height - round(0.03 * image.height)
    left, top = round(right - width), bottom - height
    draw.rounded_rectangle((left - pad, top - pad, right + pad, bottom + pad // 2),
                           radius=pad, fill=(255, 255, 255, 200))
    for index, (kind, color, text) in enumerate(entries):
        y = top + index * row
        image.paste(legend_icon(kind, color, icon), (left, y + (row - icon) // 2 - 1),
                    legend_icon(kind, color, icon))
        draw.text((left + icon + pad, y + row / 2), text, fill=(40, 40, 40), font=font,
                  anchor="lm")
    return image


def make_gif(rundir, member, locations, frame_ms, n_scale, outdir, png_scale,
             pft_names, archive_root=None, window=WINDOW, png_outdir=None,
             credit=None):
    case, restarts = find_restarts(rundir, member, archive_root)
    if not restarts:
        print(f"Skipping {rundir}: no settled member {member:04d} restarts", flush=True)
        return None
    site = site_for_case(case, locations)
    frames = []
    for date, path in restarts:
        try:
            data, wood_product = read_frame(path, extra_reader=read_wood_product)
            frames.append({"date": date, "data": data, "wood_product": wood_product})
        except (OSError, RuntimeError, ValueError) as error:
            print(f"Skipping {path.name}: {error}", flush=True)
    if not frames:
        return None
    side = np.sqrt(sum(patch[2] for patch in frames[0]["data"][1]))
    max_height = max(point[4] for frame in frames for point in frame["data"][0]
                     if point[7] == 1)
    exaggeration = float(np.clip(TALLEST * side / max_height, *EXAGGERATION))
    pfts = sorted({point[3] for frame in frames for point in frame["data"][0]
                   if point[7] == 1 and point[4] > 0 and point[6] > 0}
                  | {pft for frame in frames for pft in frame["data"][3].values() if pft})
    scene = {"site": site, "location": locations[site], "side": side, "n_scale": n_scale,
             "max_height": max_height, "exaggeration": exaggeration, "pfts": pfts,
             "pft_names": pft_names, "credit": credit,
             "max_wood_product": max(frame["wood_product"] for frame in frames),
             "top": max(max_height * exaggeration * 1.15, 0.35 * side)}
    images = [render(frame, scene, window) for frame in frames]
    path = outdir / f"{case}_member{member:04d}_canopy_3d.gif"
    images[0].save(path, save_all=True, append_images=images[1:], duration=frame_ms,
                   loop=0, optimize=True)
    print(f"Saved {path} ({len(images)} frames, {frames[0]['date'][:10]} to "
          f"{frames[-1]['date'][:10]}, {frame_ms} ms/frame)", flush=True)
    png = (png_outdir if png_outdir is not None else outdir) / (
        f"{case}_member{member:04d}_canopy_3d_{frames[-1]['date'][:10]}.png")
    render(frames[-1], scene, window, scale=png_scale).save(png)
    print(f"Saved {png}", flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rundirs", nargs="+", type=Path, help="Run directories")
    parser.add_argument("--archive-root", type=Path, help="Archive root containing <case>/rest/<date>/")
    parser.add_argument("--locations", type=Path, default=DEFAULT_LOCATIONS,
                        help="Site locations CSV (default: bundled canopy_site_locations.csv)")
    parser.add_argument("--pft-parameters", type=Path, required=True,
                        help="FATES parameter JSON containing fates_pftname")
    parser.add_argument("--member", type=int, default=1, help="Ensemble member (default: 1)")
    parser.add_argument("--n-scale", type=float, default=10.0,
                        help="Individuals per illustrated plant (default: 10)")
    parser.add_argument("--frame-ms", type=int, default=FRAME_MS,
                        help=f"Display time per restart in ms (default: {FRAME_MS})")
    parser.add_argument("--png-scale", type=int, default=2,
                        help="Resolution multiplier for the last-restart PNG (default: 2)")
    parser.add_argument("--width", type=int, default=WINDOW[0],
                        help=f"GIF width in pixels (default: {WINDOW[0]}; height preserves aspect ratio)")
    parser.add_argument("--outdir", type=Path, default=OUTPUT.parent / "restart_canopy_3d_gif")
    parser.add_argument("--png-outdir", type=Path,
                        help="Directory for PNGs (default: same as --outdir)")
    parser.add_argument("--credit", default="Rosie Fisher",
                        help='Name shown with a CC BY mark in the lower left; "" for none '
                             '(default: Rosie Fisher)')
    args = parser.parse_args()
    if args.n_scale <= 0:
        parser.error("--n-scale must be positive")
    if args.frame_ms < MIN_FRAME_MS:
        parser.error(f"--frame-ms must be at least {MIN_FRAME_MS}")
    if args.width < 2 or args.png_scale < 1:
        parser.error("--width must be at least 2 and --png-scale must be positive")
    pv.OFF_SCREEN = True
    locations = read_site_locations(args.locations)
    pft_names = read_pft_names(args.pft_parameters)
    args.outdir.mkdir(parents=True, exist_ok=True)
    if args.png_outdir is not None:
        args.png_outdir.mkdir(parents=True, exist_ok=True)
    for rundir in args.rundirs:
        make_gif(rundir, args.member, locations, args.frame_ms, args.n_scale, args.outdir,
                 args.png_scale, pft_names, archive_root=args.archive_root,
                 window=(args.width, round(args.width * WINDOW[1] / WINDOW[0])),
                 png_outdir=args.png_outdir, credit=args.credit)


if __name__ == "__main__":
    main()
