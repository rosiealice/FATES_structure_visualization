# Example commands

Run these commands from the root of this repository, with the dependencies
installed. These paths are examples for the NGC simulations on Betzy; replace
them with your own paths on another system. Outputs with matching names in
`figures/` are overwritten.

## One site: 2D trees

```bash
python scripts/plot_restart_canopy_trees.py \
  /cluster/work/users/rosief/noresm/Changbaishan_ngc_lh_1850extremes_retry1/run \
  --archive-root /cluster/work/users/rosief/archive \
  --outdir figures/restart_canopy_trees_gif --png-outdir figures/restart_canopy_trees_png
```

This writes a GIF with one frame per settled restart and a PNG of the latest
restart. Set `--frame-ms` to change the time per frame.

## One site: 2D cohort boxes

```bash
python scripts/plot_restart_canopy_gif.py \
  /cluster/work/users/rosief/noresm/Changbaishan_ngc_lh_1850extremes_retry1/run \
  --archive-root /cluster/work/users/rosief/archive \
  --duration 8 \
  --outdir figures/restart_canopy_plain
```

## One site: 3D

```bash
python scripts/plot_restart_canopy_3d.py \
  /cluster/work/users/rosief/noresm/Changbaishan_ngc_lh_1850extremes_retry1/run \
  --archive-root /cluster/work/users/rosief/archive \
  --pft-parameters /cluster/work/users/rosief/git/meristem/experiments/NGC_calibration/params/default_fates_param.json \
  --outdir figures/restart_canopy_3d_gif --png-outdir figures/restart_canopy_3d_png
```

The parameter JSON supplies PFT names. Use the parameter file associated with
your simulation. This command produces a GIF and a latest-restart PNG; it does
not produce an MP4 or enforce a 40 MB size limit.

## All 16 NGC sites: 3D

In Bash, construct the input list and pass it to the same script:

```bash
sites=(Ailaoshan Bawangling Changbaishan Dinghushan Duke Harvard Hurdal
       Hyltemossa Hyytiala JonesCenter Kennedy Niwot_Ridge Norunda Ordway
       Sodankyla Talladega)
runs=()
for site in "${sites[@]}"; do
  runs+=("/cluster/work/users/rosief/noresm/${site}_ngc_lh_1850extremes_retry1/run")
done
python scripts/plot_restart_canopy_3d.py "${runs[@]}" \
  --archive-root /cluster/work/users/rosief/archive \
  --pft-parameters /cluster/work/users/rosief/git/meristem/experiments/NGC_calibration/params/default_fates_param.json \
  --outdir figures/restart_canopy_3d_gif --png-outdir figures/restart_canopy_3d_png
```

To render the same runs in 2D, reuse the `runs` array:

```bash
python scripts/plot_restart_canopy_trees.py "${runs[@]}" \
  --archive-root /cluster/work/users/rosief/archive \
  --outdir figures/restart_canopy_trees_gif --png-outdir figures/restart_canopy_trees_png
```

## Static 2D cohort plot

```bash
python scripts/plot_niwot_cohort_crowns.py \
  --site Changbaishan \
  --restart /cluster/work/users/rosief/noresm/Changbaishan_ngc_lh_1850extremes_retry1/run/Changbaishan_ngc_lh_1850extremes.clm2_0001.r.1883-01-01-00000.nc \
  --stacked --layer-mean --land-use --area-proportional --pft-background \
  --all-cohorts --slide --all-land-use --top-layer-only --group-pft \
  --outdir figures/static
```

To supply different site names and coordinates to the animated plots, use
`--locations /path/to/locations.csv`; see `data/canopy_site_locations.csv`
for the expected columns.

## All figure types on Betzy with Slurm

The array example renders the 16 sites in parallel (up to three at a time):
3D GIF/PNG, 2D tree GIF/PNG, 2D boxes GIF, and latest-restart static plot/CSV.
It uses reduced resolution and, if necessary, downscales GIFs until each is
under 40 MB, checking frame count and duration after downscaling. It requires
the Betzy Python and FFmpeg modules and the account specified in the script;
adjust the Slurm settings for your account and system. Submit from the
repository root:

3D GIFs are written to `figures/restart_canopy_3d_gif/` and PNGs to
`figures/restart_canopy_3d_png/`. Tree GIFs and PNGs are similarly separated
into `figures/restart_canopy_trees_gif/` and `figures/restart_canopy_trees_png/`.
Plain cohort GIFs are in `figures/restart_canopy_plain/`.

```bash
mkdir -p logs
sbatch --nodelist=b5203 --output=logs/fates-%A_%a.log \
  examples/render_ngc_slurm.sh \
  /cluster/work/users/rosief/noresm \
  /cluster/work/users/rosief/archive \
  /cluster/work/users/rosief/git/meristem/experiments/NGC_calibration/params/default_fates_param.json \
  "$PWD/figures"
```

Outputs for matching cases are replaced. Temporary files under
`figures/.work/` are excluded from Git.
