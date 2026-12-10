"""Plot restart cohort crown areas and heights for individual patches."""

import argparse
from contextlib import nullcontext
import csv
import os
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.textpath import TextPath
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import netCDF4
import numpy as np

from restart_crown_data import (
    ALL_PFT_COLORS, MEMBER, PFT_COLORS, read_cohorts,
)


LAND_USE = {1: "Primary", 2: "Secondary"}
OTHER_LAND_USE = {3: "Rangeland", 4: "Pasture", 5: "Cropland"}
PATCH_PFT_COLORS = PFT_COLORS + ALL_PFT_COLORS[6:]
ALL_COHORT_COLORS = (PATCH_PFT_COLORS[:11] + ("#009E73", "#0072B2")
                     + PATCH_PFT_COLORS[13:14] + ("#CC3311",))
TOP_LAYER_COLORS = (
    "#A8C23A", "#174C32", "#55AA88", "#009988", "#332288",
    "#A9BCA4", "#44BB99", "#EE6677", "#999933", "#66CCEE",
    "#BBBBBB", "#44AA33", "#0077BB", "#CC79A7", "#D55E00",
)


def top_layer_mean(cohorts):
    top = [cohort for cohort in cohorts if cohort[7] == 1]
    area = sum(cohort[6] for cohort in top)
    if area == 0:
        return None
    return sum(cohort[4] * cohort[6] for cohort in top) / area


def read_land_use(path, patch_count, *, dataset=None):
    with netCDF4.Dataset(path) if dataset is None else nullcontext(dataset) as ds:
        counts = np.ma.filled(ds["fates_CohortsPerPatch"][:], -1)
        positions = np.flatnonzero(counts >= 0)
        labels = np.ma.filled(ds["fates_patchdistturbcat"][:], -1)[positions]
    if len(positions) != patch_count or np.any((labels < 0) | (labels > 5)):
        raise ValueError(f"{path}: invalid patch land-use labels")
    return {index + 1: int(label) for index, label in enumerate(labels)}


def read_nocomp_pft(path, patch_count, *, dataset=None):
    with netCDF4.Dataset(path) if dataset is None else nullcontext(dataset) as ds:
        counts = np.ma.filled(ds["fates_CohortsPerPatch"][:], -1)
        positions = np.flatnonzero(counts >= 0)
        labels = np.ma.filled(ds["fates_nocomp_pft_label"][:], -1)[positions]
    if len(positions) != patch_count or np.any((labels < 0) | (labels > len(PATCH_PFT_COLORS))):
        raise ValueError(f"{path}: invalid no-competition PFT labels")
    return {index + 1: int(label) for index, label in enumerate(labels)}


def land_use_panels(patches, labels, columns):
    panels = []
    for code, name in LAND_USE.items():
        group = [patch for patch in patches if labels[patch[0]] == code]
        panels.extend((patch, name) for patch in group)
        panels.extend([None] * (-len(group) % columns))
    return panels


def patch_positions(patches, labels, categories=LAND_USE, pft_labels=None):
    groups = {}
    if pft_labels is not None:
        patches = sorted(patches, key=lambda patch: (pft_labels[patch[0]], patch[1], patch[0]))
    for code, name in categories.items():
        left = 0.0
        groups[name] = []
        for patch in patches:
            if labels[patch[0]] == code:
                groups[name].append((patch, left))
                left += patch[2]
    return groups


def slide_age_positions(ax, group, max_area, fontsize):
    data_per_point = max_area / (ax.figure.get_figwidth() * ax.get_position().width * 72)
    gap = 8 * data_per_point
    widths = [(TextPath((0, 0), f"{patch[1]:.1f}", size=fontsize).get_extents().width + 6)
              * data_per_point for patch, _ in group]
    centers = []
    right = 0.0
    for (patch, left), width in zip(group, widths):
        center = max(left + patch[2] / 2, right + width / 2)
        centers.append(center)
        right = center + width / 2 + gap
    right = max_area
    for index in range(len(centers) - 1, -1, -1):
        centers[index] = min(centers[index], right - widths[index] / 2)
        right = centers[index] - widths[index] / 2 - gap
    if centers and centers[0] - widths[0] / 2 < -1e-8:
        raise ValueError("Patch age labels cannot fit within the plot width")
    return centers


def plot_area_proportional(site, date, case, restart_suffix, patches, labels, points, outdir,
                           nocomp_pfts=None, include_non_trees=False, slide=False,
                           other_land_use=False, all_land_use=False, top_layer_only=False,
                           output_stem=None, group_pft=False, location=None,
                           height_limit=None, x_limit=None, legend_pfts=None,
                           date_label=False, return_figure=False, draw_cohort=None,
                           shortest_first=False):
    """Draw the area-proportional patch plot.

    ``height_limit``, ``x_limit`` and ``legend_pfts`` fix the axes and legend (e.g. for
    animation frames); ``return_figure`` skips writing the PNG and patch table.
    ``draw_cohort(ax, x, width, point, color)`` replaces the default cohort box.
    ``shortest_first`` stacks cohorts within a patch from shortest to tallest.
    """
    categories = ({**LAND_USE, **OTHER_LAND_USE} if all_land_use
                  else OTHER_LAND_USE if other_land_use else LAND_USE)
    if group_pft and nocomp_pfts is None:
        raise ValueError("PFT grouping requires no-competition PFT labels")
    groups = patch_positions(patches, labels, categories, nocomp_pfts if group_pft else None)
    if not any(groups.values()):
        raise ValueError(f"{site}: no patches in selected land-use categories in restart {date}")
    if top_layer_only:
        for name in ("Pasture", "Cropland"):
            selected_patches = {patch[0] for patch, _ in groups[name]}
            if any(point[4] > 2 for point in points
                   if point[0] in selected_patches and point[7] == 1):
                raise ValueError(f"{site}: {name} has a layer-1 cohort taller than 2 m")
    scale_groups = patch_positions(patches, labels, {**LAND_USE, **OTHER_LAND_USE}) if other_land_use else groups
    max_area = max(sum(patch[2] for patch, _ in group) for group in scale_groups.values())
    grid_area = sum(patch[2] for patch in patches)
    if not np.isfinite(grid_area) or grid_area <= 0:
        raise ValueError(f"{site}: invalid grid-cell patch area")
    area_scale = 1 / grid_area if all_land_use else 1
    if height_limit is None:
        height_limit = max(point[4] for point in points) * 1.08
    if x_limit is None:
        x_limit = max_area * area_scale
    styles = ("solid", "dashed", "dotted", "dashdot")
    layers = sorted({point[7] for point in points})
    layer_styles = {layer: styles[index % len(styles)] for index, layer in enumerate(layers)}
    colors = (TOP_LAYER_COLORS if top_layer_only else
              ALL_COHORT_COLORS if include_non_trees else PATCH_PFT_COLORS)
    figsize = ((24, 15) if all_land_use else (24, 13.5) if slide
               else (30, 12 if include_non_trees or nocomp_pfts is None else 8))
    fig, axes = plt.subplots(len(groups), 1, figsize=figsize,
                             sharex=True, sharey=not top_layer_only)
    if all_land_use:
        fig.subplots_adjust(left=0.105, right=0.98, top=0.92, bottom=0.20, hspace=0.14)
    elif slide:
        fig.subplots_adjust(left=0.105, right=0.98, top=0.81, bottom=0.25, hspace=0.58)
    elif include_non_trees:
        fig.subplots_adjust(left=0.045, right=0.99, top=0.90, bottom=0.12, hspace=0.30)
    elif nocomp_pfts is not None:
        fig.subplots_adjust(left=0.045, right=0.99, top=0.80, bottom=0.18, hspace=0.65)
    else:
        fig.subplots_adjust(left=0.045, right=0.99, top=0.88, bottom=0.40, hspace=0.38)
    category_name = ("all_land_use" if all_land_use else
                     "rangeland_pasture_cropland" if other_land_use else "primary_secondary")
    path_prefix = (f"{site}_mortality_0001_patch_cohort_crowns_stacked_mean"
                   f"_{category_name}_area_proportional"
                   f"{'_pft_background' if nocomp_pfts is not None else ''}"
                   f"{'_all_cohorts' if include_non_trees else ''}"
                   f"{'_slide_vertical_labels' if slide else ''}"
                   f"{'_grid_fraction_no_age' if all_land_use else ''}"
                   f"{'_layer1' if top_layer_only else ''}{restart_suffix}")
    if output_stem is not None:
        path_prefix = output_stem
    table_path = outdir / f"{path_prefix}_patches.csv"
    with (open(os.devnull, "w") if return_figure
          else table_path.open("w", newline="")) as fh:
        writer = csv.writer(fh, lineterminator="\n")
        header = ("site", "restart_date", "member", "land_use", "patch_index",
                  "patch_age_years", "patch_area_m2", "left_m2", "right_m2",
                  "tree_cohort_count", "top_layer_crown_weighted_mean_height_m")
        writer.writerow(header + (("nocomp_pft_label",) if nocomp_pfts is not None else ())
                        + (("total_cohort_count",) if include_non_trees else ())
                        + (("grid_area_m2", "left_grid_fraction", "right_grid_fraction")
                           if all_land_use else ())
                        + (("plotted_layer1_cohort_count",) if top_layer_only else ()))
        for ax, (name, group) in zip(axes, groups.items()):
            ax.set_xlim(0, x_limit)
            if top_layer_only and name in ("Pasture", "Cropland"):
                ax.set_ylim(0, 2)
            else:
                ax.set_ylim(0, height_limit)
            if slide:
                ax.set_ylabel("Height (m)", fontsize=23 if all_land_use else 27, labelpad=12)
                ax.tick_params(axis="both", labelsize=24 if all_land_use else 26, length=7, width=1.5)
                position = ax.get_position()
                fig.text(0.025, (position.y0 + position.y1) / 2, name,
                         fontsize=22 if top_layer_only else 24 if all_land_use else 30 if other_land_use else 40,
                         fontweight="bold", ha="center", va="center", rotation=90)
                age_positions = ([None] * len(group) if all_land_use
                                 else slide_age_positions(ax, group, max_area, 28))
            else:
                ax.set_ylabel(f"{name}\nHeight (m)")
                age_positions = [None] * len(group)
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=0.2)
            if nocomp_pfts is None:
                ax.set_title(f"{name}: {sum(patch[2] for patch, _ in group):.1f} m²",
                             loc="left", fontsize=11)
            for ((patch, age, area), patch_left), age_position in zip(group, age_positions):
                cohorts = [point for point in points if point[0] == patch]
                shown_cohorts = ([point for point in cohorts if point[7] == 1]
                                 if top_layer_only else cohorts)
                tree_cohorts = [point for point in cohorts if point[3] <= 6]
                mean = top_layer_mean(tree_cohorts)
                row = (site, date, MEMBER, name, patch, age, area, patch_left,
                       patch_left + area, len(tree_cohorts), mean)
                writer.writerow(row + ((nocomp_pfts[patch],) if nocomp_pfts is not None else ())
                                + ((len(cohorts),) if include_non_trees else ())
                                + ((grid_area, patch_left / grid_area, (patch_left + area) / grid_area)
                                   if all_land_use else ())
                                + ((len(shown_cohorts),) if top_layer_only else ()))
                if nocomp_pfts is not None:
                    pft = nocomp_pfts[patch]
                    background = (matplotlib.colors.to_rgba(colors[pft - 1], 0.10)
                                  if pft else "0.95")
                else:
                    background = "0.94" if not cohorts else "none"
                ax.add_patch(Rectangle((patch_left * area_scale, 0), area * area_scale, height_limit,
                                       facecolor=background,
                                       edgecolor="0.25", linewidth=1.2 if slide else 0.65, zorder=1))
                offsets = {}
                for point in sorted(shown_cohorts, key=lambda p: (
                        p[7], p[4] if shortest_first else -p[4], p[1])):
                    _, _, _, pft, height, _, crown_area, layer = point
                    left = offsets.get(layer, 0.0)
                    offsets[layer] = left + crown_area
                    color = colors[pft - 1]
                    if draw_cohort is not None:
                        draw_cohort(ax, (patch_left + left) * area_scale,
                                    crown_area * area_scale, point, color)
                        continue
                    ax.add_patch(Rectangle(((patch_left + left) * area_scale, 0.75 * height),
                                           crown_area * area_scale, 0.25 * height,
                                           facecolor=matplotlib.colors.to_rgba(
                                               color, 0.48 if nocomp_pfts is not None else 0.20),
                                           edgecolor=color, linewidth=1.6 if slide else 1.0,
                                           linestyle=layer_styles[layer], zorder=2))
                if max(offsets.values(), default=0) > area * (1 + 1e-6):
                    raise ValueError(f"{site}: layer crown area exceeds patch {patch} area")
                if mean is not None:
                    ax.hlines(mean, patch_left * area_scale, (patch_left + area) * area_scale,
                              color="#0072B2", linewidth=3 if slide else 1.5, zorder=5)
                if all_land_use:
                    continue
                if slide:
                    ax.annotate(f"{age:.1f}", xy=(patch_left + area / 2, 1),
                                xycoords=("data", "axes fraction"),
                                xytext=(age_position, 1.08), textcoords=("data", "axes fraction"),
                                ha="center", va="bottom", fontsize=28, annotation_clip=False,
                                arrowprops=dict(arrowstyle="-", color="0.35", linewidth=1.1))
                elif nocomp_pfts is not None:
                    ax.text(patch_left + area / 2, 1.02, f"{age:.1f}",
                            transform=ax.get_xaxis_transform(), rotation=90,
                            ha="center", va="bottom", fontsize=7, clip_on=False)
                elif area / max_area >= 0.025:
                    ax.text(patch_left + area / 2, height_limit * 0.97, f"P{patch}",
                            ha="center", va="top", fontsize=8, zorder=6)
            for spine in ax.spines.values():
                spine.set_visible(False)
    xlabel = ("Cumulative patch area / grid-cell area"
              if all_land_use else "Cumulative patch area within land-use category (m²)")
    axes[-1].set_xlabel(xlabel, fontsize=27 if all_land_use else 29 if slide else None,
                        labelpad=12 if slide else None)
    if all_land_use:
        axes[-1].xaxis.set_major_locator(MaxNLocator(nbins=6))
        axes[-1].xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    pfts = {point[3] for point in points if labels[point[0]] in categories
            and (not top_layer_only or point[7] == 1)}
    if nocomp_pfts is not None:
        pfts.update(nocomp_pfts[patch[0]] for group in groups.values() for patch, _ in group)
    if legend_pfts is not None:
        pfts = set(legend_pfts)
    # Illustrated trees (draw_cohort) are nearly opaque; boxes are translucent.
    legend_alpha = 0.85 if draw_cohort is not None else 0.48
    handles = [Patch(facecolor=matplotlib.colors.to_rgba(colors[pft - 1], legend_alpha),
                     edgecolor=colors[pft - 1], label=f"PFT {pft}")
               for pft in sorted(pfts) if pft]
    if not top_layer_only:
        handles.extend(Line2D([], [], color="0.25", linestyle=layer_styles[layer],
                              linewidth=1.5, label=f"Layer {layer}") for layer in layers)
    handles.append(Line2D([], [], color="#0072B2", linewidth=1.5,
                          label="Layer 1 tree crown-area mean" if include_non_trees
                          else "Layer 1 crown-area mean"))
    if nocomp_pfts is None:
        handles.append(Patch(facecolor="0.94", edgecolor="0.25", label="No tree cohorts"))
    elif 0 in pfts:
        handles.append(Patch(facecolor="0.95", edgecolor="0.25", label="Bare-ground PFT label"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.015 if slide else 0.025),
               ncol=5 if slide else 8, fontsize=23 if all_land_use else 26 if slide else None)
    if nocomp_pfts is None:
        fig.text(0.045, 0.34, "Patch key (left to right within each row): patch, age, area",
                 fontsize=10, weight="bold")
        for row, (name, group) in enumerate(groups.items()):
            fig.text(0.045, 0.31 - 0.125 * row, name, fontsize=10, weight="bold")
            for index, ((patch, age, area), _) in enumerate(group):
                column, line = index % 7, index // 7
                fig.text(0.045 + column * 0.135, 0.285 - 0.125 * row - line * 0.032,
                         f"P{patch}: {age:.1f} y, {area:.3g} m²", fontsize=9)
    subtitle = ("Labels: patch age (years); backgrounds: no-comp PFT; bars: cohort PFT"
                if nocomp_pfts is not None else
                "Patch widths use a common area scale; within-layer crown positions are schematic")
    if slide:
        if location is None:
            fig.suptitle(site.replace("_", " "), fontsize=50 if top_layer_only else 56,
                         fontweight="bold", y=0.99)
        else:
            country, lat, lon = location
            coordinates = (f"{abs(lat):.8g}°{'N' if lat >= 0 else 'S'}, "
                           f"{abs(lon):.8g}°{'E' if lon >= 0 else 'W'}")
            fig.text(0.49, 0.97, site.replace("_", " "), ha="right", va="center",
                     fontsize=50 if top_layer_only else 56, fontweight="bold")
            fig.text(0.505, 0.97, f"{country} · {coordinates}", ha="left", va="center",
                     fontsize=27)
        if date_label:
            fig.text(0.98, 0.97, date[:10], ha="right", va="center", fontsize=34,
                     fontweight="bold", family="monospace")
        if not all_land_use:
            detail = ("Patches: no-comp PFT then age; bars: cohort PFT" if group_pft else
                      "Patch age (years); backgrounds: no-comp PFT; bars: cohort PFT")
            fig.text(0.5, 0.90, f"Mortality member {MEMBER:04d} · {date[:10]} · {detail}",
                     ha="center", fontsize=26)
    else:
        fig.suptitle(f"{site.replace('_', ' ')} — mortality member {MEMBER:04d}, {case}, "
                     f"restart {date[:10]}\n{subtitle}",
                     fontsize=14)
    if return_figure:
        return fig
    path = outdir / f"{path_prefix}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}\nSaved {table_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", required=True, help="Site name")
    parser.add_argument("--stacked", action="store_true",
                        help="Stack cohorts horizontally within each canopy layer")
    parser.add_argument("--layer-mean", action="store_true",
                        help="Show crown-area-weighted mean tree height in the top layer")
    parser.add_argument("--land-use", action="store_true",
                        help="Group primary and secondary patches into separate rows")
    parser.add_argument("--area-proportional", action="store_true",
                        help="Join patch plots with widths proportional to patch area")
    parser.add_argument("--pft-background", action="store_true",
                        help="Shade proportional patch plots by no-competition PFT and label ages")
    parser.add_argument("--all-cohorts", action="store_true",
                        help="Include non-tree cohorts in the PFT-shaded proportional plot")
    parser.add_argument("--slide", action="store_true",
                        help="Use a presentation-sized layout and larger text")
    parser.add_argument("--other-land-use", action="store_true",
                        help="Plot rangeland, pasture and cropland instead of primary and secondary")
    parser.add_argument("--all-land-use", action="store_true",
                        help="Plot all five land-use categories as grid-cell fractions without age labels")
    parser.add_argument("--top-layer-only", action="store_true",
                        help="Show layer-1 cohorts only, with pasture and cropland at 0–2 m")
    parser.add_argument("--group-pft", action="store_true",
                        help="Order patches by no-comp PFT, then age")
    parser.add_argument("--restart", type=Path, required=True,
                        help="Site member 0001 restart file")
    parser.add_argument("--outdir", type=Path,
                        default=Path(__file__).resolve().parent.parent / "figures",
                        help="Output directory (default: repository figures/)")
    args = parser.parse_args()
    if args.layer_mean and not args.stacked:
        parser.error("--layer-mean requires --stacked")
    if args.land_use and not args.layer_mean:
        parser.error("--land-use requires --stacked --layer-mean")
    if args.area_proportional and not args.land_use:
        parser.error("--area-proportional requires --stacked --layer-mean --land-use")
    if args.pft_background and not args.area_proportional:
        parser.error("--pft-background requires --area-proportional")
    if args.all_cohorts and not args.pft_background:
        parser.error("--all-cohorts requires --pft-background")
    if args.slide and not args.all_cohorts:
        parser.error("--slide requires --all-cohorts")
    if args.other_land_use and not args.slide:
        parser.error("--other-land-use requires --slide")
    if args.all_land_use and not args.slide:
        parser.error("--all-land-use requires --slide")
    if args.other_land_use and args.all_land_use:
        parser.error("--other-land-use and --all-land-use cannot be combined")
    if args.top_layer_only and not args.all_land_use:
        parser.error("--top-layer-only requires --all-land-use")
    if args.group_pft and not args.pft_background:
        parser.error("--group-pft requires --pft-background")
    restart = args.restart
    match = re.fullmatch(
        rf"({re.escape(args.site)}_[A-Za-z0-9_]+)\.clm2_{MEMBER:04d}\.r\."
        r"(\d{4}-\d{2}-\d{2}-\d{5})\.nc", restart.name)
    if not match:
        parser.error("--restart must be a member 0001 restart file for the selected site")
    case, date = match.groups()
    restart_suffix = f"_{case}_{date}"
    args.outdir.mkdir(parents=True, exist_ok=True)
    before = restart.stat()
    points, patches = read_cohorts(restart, include_crown=True, include_non_trees=args.all_cohorts)
    labels = read_land_use(restart, len(patches)) if args.land_use else None
    nocomp_pfts = read_nocomp_pft(restart, len(patches)) if args.pft_background else None
    after = restart.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"{restart}: restart changed during read")
    if not patches or not points:
        raise ValueError(f"{args.site}: no patches or tree cohorts in restart {date}")

    patches.sort(key=lambda patch: (patch[1], patch[0]))
    if args.area_proportional:
        plot_area_proportional(args.site, date, case, restart_suffix, patches, labels, points,
                               args.outdir, nocomp_pfts, args.all_cohorts, args.slide,
                               args.other_land_use, args.all_land_use, args.top_layer_only,
                               group_pft=args.group_pft)
        return
    columns = 5
    panels = (land_use_panels(patches, labels, columns) if args.land_use
              else [(patch, None) for patch in patches])
    if not panels:
        raise ValueError(f"{args.site}: no primary or secondary patches in restart {date}")
    rows = (len(panels) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(18, 3 * rows),
                             squeeze=False, sharey=True)
    outdir = args.outdir
    suffix = "_stacked_mean" if args.layer_mean else "_stacked" if args.stacked else ""
    if args.land_use:
        suffix += "_primary_secondary"
    suffix += restart_suffix
    table = outdir / f"{args.site}_mortality_0001_patch_cohort_crowns{suffix}.csv"
    means = []
    all_layers = sorted({point[7] for point in points})
    styles = ("solid", "dashed", "dotted", "dashdot")
    layer_styles = {layer: styles[index % len(styles)] for index, layer in enumerate(all_layers)}
    with table.open("w", newline="") as fh:
        writer = csv.writer(fh)
        header = ("site", "restart_date", "member", "patch_index", "patch_age_years",
                  "patch_area_m2", "cohort_index_in_patch", "pft", "canopy_layer",
                  "cohort_height_m", "cohort_crown_area_m2", "bar_bottom_m", "bar_height_m")
        writer.writerow(header + (("bar_left_m2",) if args.stacked else ())
                        + (("land_use",) if args.land_use else ()))
        for ax, panel in zip(axes.flat, panels):
            if panel is None:
                ax.set_visible(False)
                continue
            (patch, age, area), land_use = panel
            cohorts = [point for point in points if point[0] == patch]
            ordered = (sorted(cohorts, key=lambda p: (p[7], -p[4], p[1])) if args.stacked
                       else sorted(cohorts, key=lambda p: p[6], reverse=True))
            offsets = {}
            for point in ordered:
                _, cohort, _, pft, height, _, crown_area, layer = point
                bottom, bar_height = 0.75 * height, 0.25 * height
                left = offsets.get(layer, 0.0) if args.stacked else 0.0
                offsets[layer] = left + crown_area
                row = (args.site, date, MEMBER, patch, age, area, cohort, pft, layer,
                       height, crown_area, bottom, bar_height)
                writer.writerow(row + ((left,) if args.stacked else ())
                                + ((land_use,) if args.land_use else ()))
                color = PFT_COLORS[pft - 1]
                ax.add_patch(Rectangle((left, bottom), crown_area, bar_height,
                                       facecolor=matplotlib.colors.to_rgba(color, 0.20),
                                       edgecolor=color, linewidth=1.0,
                                       linestyle=layer_styles[layer] if args.stacked else "solid"))
            right_edge = max(offsets.values(), default=0) if args.stacked else max(
                (p[6] for p in cohorts), default=0)
            ax.set_xlim(0, max(area, right_edge) * 1.05)
            if args.land_use:
                ax.set_title(f"{land_use} — patch {patch}: {age:.1f} years\n"
                             f"{len(cohorts)} tree cohorts", fontsize=9)
                ax.text(0.03, 0.97, f"Patch area: {area:.3g} m²",
                        transform=ax.transAxes, ha="left", va="top", fontsize=8, zorder=10,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=1))
            else:
                ax.set_title(f"Patch {patch}: {age:.1f} years, {area:.3g} m²\n"
                             f"{len(cohorts)} tree cohorts", fontsize=9)
            if args.layer_mean:
                mean = top_layer_mean(cohorts)
                means.append((patch, age, area, mean, land_use) if args.land_use
                             else (patch, age, area, mean))
                if mean is not None:
                    ax.axhline(mean, color="#0072B2", linewidth=1.5, zorder=5)
            if not cohorts:
                ax.text(0.5, 0.5, "No tree cohorts", transform=ax.transAxes,
                        ha="center", color="0.4")
            ax.grid(alpha=0.2)
            ax.set_axisbelow(True)
        for ax in list(axes.flat)[len(panels):]:
            ax.set_visible(False)
    if args.layer_mean:
        mean_suffix = ("_primary_secondary" if args.land_use else "") + restart_suffix
        mean_table = outdir / f"{args.site}_mortality_0001_patch_top_layer_mean_height{mean_suffix}.csv"
        with mean_table.open("w", newline="") as fh:
            writer = csv.writer(fh)
            header = ("site", "restart_date", "member", "patch_index", "patch_age_years",
                      "patch_area_m2", "top_layer_crown_weighted_mean_height_m")
            writer.writerow(header + (("land_use",) if args.land_use else ()))
            for mean in means:
                writer.writerow((args.site, date, MEMBER, *mean))
        print(f"Saved {mean_table}", flush=True)
    axes.flat[0].set_ylim(0, max(p[4] for p in points) * 1.05)
    pfts = sorted({point[3] for point in points})
    handles = [Line2D([], [], color=PFT_COLORS[pft - 1], linewidth=3, label=f"PFT {pft}")
               for pft in pfts]
    if args.stacked:
        handles.extend(Line2D([], [], color="0.25", linestyle=layer_styles[layer],
                              linewidth=1.5, label=f"Layer {layer}") for layer in all_layers)
    if args.layer_mean:
        handles.append(Line2D([], [], color="#0072B2", linewidth=1.5,
                              label="Layer 1 crown-area mean"))
    fig.legend(handles=handles, loc="lower center", ncol=6)
    if args.stacked:
        xlabel = "Cumulative crown area within each layer (m²); horizontal scales vary by patch"
        subtitle = ("Tree cohorts (PFTs 1–6); each layer starts at zero, "
                    "ordered by height; positions are schematic")
    else:
        xlabel = "Cohort crown area (m²); horizontal scales vary by patch"
        subtitle = "Tree cohorts (PFTs 1–6); rectangles overlap at x=0, not mapped crown positions"
    fig.supxlabel(xlabel, y=0.035)
    fig.supylabel("Height (m)")
    case_label = f", {case}" if args.restart else ""
    fig.suptitle(f"{args.site.replace('_', ' ')} — mortality member {MEMBER:04d}{case_label}, "
                 f"restart {date[:10]}\n{subtitle}",
                 fontsize=14)
    fig.tight_layout(rect=(0.03, 0.06, 1, 0.94))
    path = outdir / f"{args.site}_mortality_0001_patch_cohort_crowns{suffix}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}\nSaved {table}", flush=True)


if __name__ == "__main__":
    main()
