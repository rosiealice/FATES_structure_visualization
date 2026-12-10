# FATES structure visualization

Visualize FATES restart data as animated 2D canopy boxes, 2D trees, or 3D
trees, and as static cohort plots. These scripts were extracted from Meristem;
they do not require a Meristem checkout. Scripts live in `scripts/`, the bundled
site locations in `data/`, tests in `tests/`, and generated plots in `figures/`.
See [examples/](examples/) for commands using the NGC simulations.

## Setup

Use Python 3.10 or later and install the dependencies in `requirements.txt`:

```sh
python -m pip install -r requirements.txt
```

PyVista and VTK are required for 3D rendering; headless systems need a VTK
installation capable of off-screen rendering.

## Animations

Supply one or more run directories explicitly. Each must contain settled files
named `<case>.clm2_<member>.r.<date>.nc`.

```sh
python scripts/plot_restart_canopy_trees.py /path/to/case/run --outdir /path/to/output
python scripts/plot_restart_canopy_gif.py /path/to/case/run --outdir /path/to/output
python scripts/plot_restart_canopy_3d.py /path/to/case/run \
    --pft-parameters /path/to/default_fates_param.json --outdir /path/to/output
```

For archive files, pass `--archive-root /path/to/archive`: the scripts also
search `/path/to/archive/<case>/rest/*/` where `<case>` is the parent of the
specified `run` directory. Run-directory files take precedence for duplicate
dates; files modified in the last two minutes are skipped. The archive is not
searched unless explicitly requested.

`--locations /path/to/sites.csv` overrides the bundled site locations. The CSV
must have `site,country,lat,lon` columns; case names must begin with a site name
followed by `_`. 3D rendering additionally requires a FATES parameter JSON with
`parameters.fates_pftname.data`; supply the parameter file corresponding to the
simulation. Run any script with `--help` for further options. Without `--outdir`,
outputs are written under the repository's `figures/` directory.
The 3D `--width` option changes image resolution; text scales with the width.
Use `--png-outdir` with the 3D or 2D tree script to save PNGs separately from GIFs.
The 3D figures show a credit with a CC BY mark in the lower left; set it with
`--credit "Your Name"`, or hide it with `--credit ""`.

The tree and 3D scripts create a GIF and a PNG for the last restart. The 3D
log pile represents the grid-cell `prod100c_g` wood-product pool, not just
secondary land. No pile is drawn for a zero pool or without secondary land;
the pile may extend beyond a narrow secondary strip. It is scaled separately
for each site.

## Static 2D plot

```sh
python scripts/plot_niwot_cohort_crowns.py --site Site \
    --restart /path/to/Site_case.clm2_0001.r.1851-01-01-00000.nc \
    --outdir /path/to/output
```

Use `--help` for the plot layout options. The static plot currently accepts
member 0001 files.

## Tests

Install `pytest` in the same environment, then run `python -m pytest`.
