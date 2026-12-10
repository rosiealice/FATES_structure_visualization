"""Animate the layer-1 canopy plot with tree-like cohorts instead of boxes.

Each cohort's crown box is divided among ``max(1, round(nplant / n_scale))`` illustrated
plants. Every crown is the cohort crown area divided by that count, so together the
crowns fill the original box. Broadleaf trees and shrubs get cloud-shaped crowns,
needleleaf trees get tiered conifer crowns (both on brown trunks), and grasses are drawn
as a tufted sward from the ground. Crown depth varies by shape. Writes a looping GIF that
shows every restart for ``--frame-ms`` and a PNG of the last restart for each run.
"""

import argparse
from pathlib import Path

import matplotlib.colors as mcolors
from matplotlib.collections import PolyCollection
import numpy as np

from site_locations import DEFAULT_LOCATIONS, read_site_locations
from plot_restart_canopy_gif import MIN_FRAME_MS, OUTPUT, make_gif


NEEDLELEAF = {2, 3}
GRASS = {12, 13, 14, 15}
TRUNK = "#6B4226"
CROWN_ALPHA = 0.85
# Upper trunk width and lower crown width, as fractions of the x-axis range.
MAX_TRUNK = 0.0035
MIN_CROWN = 0.01
CLOUD_LOBES = 7
# Default display time per restart (ms); override with --frame-ms.
FRAME_MS = 200
# Crown base as a fraction of plant height; crowns extend to the plant top.
CROWN_BASE = {"broadleaf": 0.45, "needleleaf": 0.2}


def cloud(x0, y0, width, height, phase):
    theta = np.linspace(0, 2 * np.pi, CLOUD_LOBES * 16, endpoint=False)
    radius = 0.80 + 0.20 * np.abs(np.sin(CLOUD_LOBES * (theta + phase) / 2))
    return np.column_stack((x0 + width / 2 * (1 + radius * np.cos(theta)),
                            y0 + height / 2 * (1 + radius * np.sin(theta))))


def conifer(x0, y0, width, height):
    center = x0 + width / 2
    right = [(0.50, 0.00), (0.20, 0.34), (0.38, 0.34), (0.14, 0.66), (0.28, 0.66), (0.0, 1.0)]
    side = [(center + dx * width, y0 + dy * height) for dx, dy in right]
    return np.array(side + [(2 * center - x, y) for x, y in reversed(side[:-1])])


def grass(x0, y0, width, height, blade):
    count = max(3, int(round(width / blade)))
    step = width / count
    tips = 0.72 + 0.28 * np.abs(np.sin(np.arange(count) * 2.39996))
    points = [(x0, y0)]
    for index, tip in enumerate(tips):
        points += [(x0 + (index + 0.5) * step, y0 + tip * height),
                   (x0 + (index + 1) * step, y0 + 0.35 * height)]
    points[-1] = (x0 + width, y0 + 0.35 * height)
    return np.array(points + [(x0 + width, y0)])


def tree_drawer(n_scale):
    def draw(ax, x, width, point, color):
        _, _, _, pft, height, nplant, _, _ = point
        if width <= 0 or height <= 0:
            return
        x_range = np.diff(ax.get_xlim())[0]
        face = mcolors.to_rgba(color, CROWN_ALPHA)
        style = dict(facecolors=[face], edgecolors=[color], linewidths=1.0)
        if pft in GRASS:
            ax.add_collection(PolyCollection(
                [grass(x, 0, width, height, 0.006 * x_range)], zorder=3, **style))
            return
        count = max(1, int(round(nplant / n_scale)))
        count = max(1, min(count, int(width / (MIN_CROWN * x_range))))
        crown = width / count
        trunk = min(0.16 * crown, MAX_TRUNK * x_range)
        base = CROWN_BASE["needleleaf" if pft in NEEDLELEAF else "broadleaf"] * height
        depth = height - base
        lefts = x + crown * np.arange(count)
        trunks = [[(left + (crown - trunk) / 2, 0), (left + (crown + trunk) / 2, 0),
                   (left + (crown + trunk) / 2, base + 0.2 * depth),
                   (left + (crown - trunk) / 2, base + 0.2 * depth)] for left in lefts]
        if pft in NEEDLELEAF:
            crowns = [conifer(left, base, crown, depth) for left in lefts]
        else:
            crowns = [cloud(left, base, crown, depth, 0.9 * index)
                      for index, left in enumerate(lefts)]
        ax.add_collection(PolyCollection(trunks, facecolors=TRUNK, edgecolors="none",
                                         zorder=2))
        ax.add_collection(PolyCollection(crowns, zorder=3, **style))
    return draw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rundirs", nargs="+", type=Path, help="Run directories")
    parser.add_argument("--archive-root", type=Path, help="Archive root containing <case>/rest/<date>/")
    parser.add_argument("--locations", type=Path, default=DEFAULT_LOCATIONS,
                        help="Site locations CSV (default: bundled canopy_site_locations.csv)")
    parser.add_argument("--member", type=int, default=1, help="Ensemble member (default: 1)")
    parser.add_argument("--n-scale", type=float, default=10.0,
                        help="Plants per illustrated tree (default: 10)")
    parser.add_argument("--frame-ms", type=int, default=FRAME_MS,
                        help="Display time per restart in ms, so loop length scales with "
                             f"the number of restarts (default: {FRAME_MS})")
    parser.add_argument("--dpi", type=int, default=80,
                        help="GIF frame resolution; the figure is 24x15 inches (default: 80)")
    parser.add_argument("--png-dpi", type=int, default=150,
                        help="Resolution of the last-restart PNG (default: 150)")
    parser.add_argument("--outdir", type=Path, default=OUTPUT.parent / "restart_canopy_trees_gif")
    parser.add_argument("--png-outdir", type=Path,
                        help="Directory for PNGs (default: same as --outdir)")
    args = parser.parse_args()
    if args.n_scale <= 0:
        parser.error("--n-scale must be positive")
    if args.frame_ms < MIN_FRAME_MS:
        parser.error(f"--frame-ms must be at least {MIN_FRAME_MS}")
    locations = read_site_locations(args.locations)
    args.outdir.mkdir(parents=True, exist_ok=True)
    if args.png_outdir is not None:
        args.png_outdir.mkdir(parents=True, exist_ok=True)
    for rundir in args.rundirs:
        make_gif(rundir, args.member, locations, None, args.dpi,
                 args.outdir, draw_cohort=tree_drawer(args.n_scale), name="canopy_trees",
                 png_dpi=args.png_dpi, frame_ms=args.frame_ms, archive_root=args.archive_root,
                 png_outdir=args.png_outdir)


if __name__ == "__main__":
    main()
