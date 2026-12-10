"""Animate the all-land-use layer-1 canopy plot through the restarts in run directories.

An optional archive root includes archived restarts alongside the run directory.
Each run directory gives one looping GIF of one ensemble member. Axis limits and the
legend are fixed across frames, and frames are subsampled if needed so the loop lasts
about ``--duration`` seconds without frame delays below the 20 ms that viewers honour.
"""

import argparse
from pathlib import Path
import re
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netCDF4
import numpy as np
from PIL import Image

from site_locations import DEFAULT_LOCATIONS, read_site_locations
from plot_niwot_cohort_crowns import (
    LAND_USE, OTHER_LAND_USE, patch_positions, plot_area_proportional,
    read_land_use, read_nocomp_pft,
)
from restart_crown_data import read_cohorts


OUTPUT = Path(__file__).resolve().parent.parent / "figures" / "restart_canopy_plain"
MIN_FRAME_MS = 20
# Skip restarts modified this recently: they may still be being written.
SETTLE_SECONDS = 120


def find_restarts(rundir, member, archive_root=None):
    if not rundir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {rundir}")
    if archive_root is not None and not archive_root.is_dir():
        raise FileNotFoundError(f"Archive root not found: {archive_root}")
    if archive_root is not None and rundir.name != "run":
        raise ValueError(f"{rundir}: archive lookup requires a <case>/run directory")
    pattern = re.compile(rf"(.+)\.clm2_{member:04d}\.r\.(\d{{4}}-\d{{2}}-\d{{2}}-\d{{5}})\.nc")
    found = {}
    file_pattern = f"*.clm2_{member:04d}.r.*.nc"
    sources = []
    if archive_root is not None:
        sources.append((archive_root / rundir.parent.name / "rest").glob(f"*/{file_pattern}"))
    sources.append(rundir.glob(file_pattern))
    for paths in sources:
        for path in paths:
            match = pattern.fullmatch(path.name)
            if match and time.time() - path.stat().st_mtime > SETTLE_SECONDS:
                # Settled run-directory files take precedence over archived duplicates.
                found.setdefault(match[1], {})[match[2]] = path
    if len(found) > 1:
        raise ValueError(f"{rundir}: restarts from several cases: {', '.join(sorted(found))}")
    if not found:
        return None, []
    (case, restarts), = found.items()
    return case, sorted(restarts.items())


def site_for_case(case, locations):
    matches = [site for site in locations if case.startswith(f"{site}_")]
    if not matches:
        raise ValueError(f"{case}: no matching site in location metadata")
    return max(matches, key=len)


def select_frames(restarts, duration_ms):
    max_frames = max(1, duration_ms // MIN_FRAME_MS)
    if len(restarts) <= max_frames:
        return restarts
    indices = np.unique(np.linspace(0, len(restarts) - 1, max_frames).round().astype(int))
    return [restarts[i] for i in indices]


def read_frame(path, *, extra_reader=None):
    before = path.stat()
    with netCDF4.Dataset(path) as dataset:
        points, patches = read_cohorts(path, include_crown=True, include_non_trees=True,
                                       dataset=dataset)
        if not patches or not points:
            raise ValueError(f"{path}: no patches or cohorts")
        patches.sort(key=lambda patch: (patch[1], patch[0]))
        frame = (points, patches, read_land_use(path, len(patches), dataset=dataset),
                 read_nocomp_pft(path, len(patches), dataset=dataset))
        extra = extra_reader(path, dataset=dataset) if extra_reader else None
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"{path}: restart changed during read")
    return (frame, extra) if extra_reader else frame


def fixed_limits(frames):
    categories = {**LAND_USE, **OTHER_LAND_USE}
    height = max(point[4] for points, *_ in frames.values() for point in points) * 1.08
    x_limit = 0.0
    pfts = set()
    for points, patches, labels, pft_labels in frames.values():
        groups = patch_positions(patches, labels, categories)
        grid_area = sum(patch[2] for patch in patches)
        x_limit = max(x_limit, max(sum(p[2] for p, _ in g) for g in groups.values()) / grid_area)
        pfts.update(point[3] for point in points if point[7] == 1)
        pfts.update(pft_labels.values())
    return height, x_limit, pfts


def render(fig, dpi):
    fig.set_dpi(dpi)
    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
    plt.close(fig)
    return image


def make_gif(rundir, member, locations, duration_ms, dpi, outdir, draw_cohort=None,
             name="canopy", png_dpi=None, frame_ms=None, archive_root=None, png_outdir=None):
    """Write a GIF lasting ``duration_ms``, or showing every restart for ``frame_ms``."""
    case, restarts = find_restarts(rundir, member, archive_root)
    if not restarts:
        print(f"Skipping {rundir}: no settled member {member:04d} restarts", flush=True)
        return None
    site = site_for_case(case, locations)
    frames = {}
    for date, path in (restarts if frame_ms else select_frames(restarts, duration_ms)):
        try:
            frames[date] = read_frame(path)
        except (OSError, RuntimeError, ValueError) as error:
            print(f"Skipping {path.name}: {error}", flush=True)
    if not frames:
        return None
    height, x_limit, pfts = fixed_limits(frames)

    def figure(date):
        points, patches, labels, pft_labels = frames[date]
        return plot_area_proportional(
            site, date, case, "", patches, labels, points, outdir, pft_labels,
            True, True, False, True, True, group_pft=True, location=locations[site],
            height_limit=height, x_limit=x_limit, legend_pfts=pfts,
            date_label=True, return_figure=True, draw_cohort=draw_cohort,
            shortest_first=True)

    images = [render(figure(date), dpi) for date in frames]
    if not frame_ms:
        frame_ms = max(MIN_FRAME_MS, round(duration_ms / len(images) / 10) * 10)
    path = outdir / f"{case}_member{member:04d}_{name}.gif"
    images[0].save(path, save_all=True, append_images=images[1:], duration=frame_ms,
                   loop=0, optimize=True)
    print(f"Saved {path} ({len(images)} frames, {list(frames)[0][:10]} to "
          f"{list(frames)[-1][:10]}, {frame_ms} ms/frame)", flush=True)
    if png_dpi:
        last = list(frames)[-1]
        png = (png_outdir if png_outdir is not None else outdir) / (
            f"{case}_member{member:04d}_{name}_{last[:10]}.png")
        fig = figure(last)
        fig.savefig(png, dpi=png_dpi)
        plt.close(fig)
        print(f"Saved {png}", flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rundirs", nargs="+", type=Path, help="Run directories")
    parser.add_argument("--archive-root", type=Path, help="Archive root containing <case>/rest/<date>/")
    parser.add_argument("--locations", type=Path, default=DEFAULT_LOCATIONS,
                        help="Site locations CSV (default: bundled canopy_site_locations.csv)")
    parser.add_argument("--member", type=int, default=1, help="Ensemble member (default: 1)")
    parser.add_argument("--duration", type=float, default=8.0,
                        help="Loop length in seconds (default: 8)")
    parser.add_argument("--frame-ms", type=int,
                        help="Show every restart for this many ms instead of fitting --duration")
    parser.add_argument("--dpi", type=int, default=50,
                        help="Frame resolution; the figure is 24x15 inches (default: 50)")
    parser.add_argument("--outdir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    locations = read_site_locations(args.locations)
    args.outdir.mkdir(parents=True, exist_ok=True)
    for rundir in args.rundirs:
        make_gif(rundir, args.member, locations, int(args.duration * 1000), args.dpi,
                 args.outdir, frame_ms=args.frame_ms, archive_root=args.archive_root)


if __name__ == "__main__":
    main()
