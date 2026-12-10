"""Read mortality restarts for patch and cohort crown analysis."""

from contextlib import nullcontext

import netCDF4
import numpy as np

MEMBER = 1
PFT_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC3311", "#AA7700", "#8833CC")
ALL_PFT_COLORS = (
    "#0072B2", "#D55E00", "#6F4E7C", "#009E73", "#E69F00",
    "#7B3294", "#469990", "#F58231", "#B39D00", "#008080",
    "#911EB4", "#B58900", "#00A7B3", "#C2185B", "#704214",
)


def read_cohorts(path, include_crown=False, include_non_trees=False, *, dataset=None):
    before = path.stat()
    with netCDF4.Dataset(path) if dataset is None else nullcontext(dataset) as ds:
        counts = np.ma.filled(ds["fates_CohortsPerPatch"][:], -1)
        positions = np.flatnonzero(counts >= 0)
        if len(positions) != int(ds["fates_PatchesPerSite"][0]):
            raise ValueError(f"{path}: inconsistent patch count")
        ages = np.ma.filled(ds["fates_age"][:], np.nan)
        pfts = np.ma.filled(ds["fates_pft"][:], -1)
        heights = np.ma.filled(ds["fates_height"][:], np.nan)
        plants = np.ma.filled(ds["fates_nplant"][:], np.nan)
        if include_crown:
            patch_areas = np.ma.filled(ds["fates_area"][:], np.nan)
            crown_areas = np.ma.filled(ds["fates_cohort_area"][:], np.nan)
            layers = np.ma.filled(ds["fates_canopy_layer"][:], -1)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"{path}: restart changed during read")
    points = []
    patch_info = []
    for patch, pos in enumerate(positions):
        count = int(counts[pos])
        end = pos + count
        if (not np.isfinite(ages[pos]) or ages[pos] < 0 or end > len(pfts)
                or (patch + 1 < len(positions) and end > positions[patch + 1])):
            raise ValueError(f"{path}: invalid patch at {pos}")
        if include_crown and (not np.isfinite(patch_areas[pos]) or patch_areas[pos] <= 0):
            raise ValueError(f"{path}: invalid patch area at {pos}")
        if include_crown:
            patch_info.append((patch + 1, float(ages[pos]), float(patch_areas[pos])))
        for index in range(pos, end):
            pft = int(pfts[index])
            if (pft < 1 or pft > 15 or not np.isfinite(heights[index]) or heights[index] < 0
                    or not np.isfinite(plants[index]) or plants[index] < 0):
                raise ValueError(f"{path}: invalid cohort at {index}")
            if include_crown and (not np.isfinite(crown_areas[index]) or crown_areas[index] < 0
                                  or layers[index] < 1):
                raise ValueError(f"{path}: invalid cohort crown area or layer at {index}")
            if pft <= 6 or include_non_trees:
                point = (patch + 1, index - pos + 1, float(ages[pos]), pft,
                         float(heights[index]), float(plants[index]))
                if include_crown:
                    point += (float(crown_areas[index]), int(layers[index]))
                points.append(point)
    return points, patch_info
