#!/bin/bash -l
# Example: submit from the repository root with the four paths below.
#SBATCH --job-name=fates-figures
#SBATCH --partition=preproc
#SBATCH --account=nn2345k
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=10:00:00
#SBATCH --array=0-15%3

set -euo pipefail
if [[ $# != 4 ]]; then
    echo "Usage: sbatch examples/render_ngc_slurm.sh RUN_ROOT ARCHIVE_ROOT PFT_PARAMETERS OUTPUT_ROOT" >&2
    exit 2
fi
run_root=$1
archive=$2
parameters=$3
output=$4
repo=${SLURM_SUBMIT_DIR:?Submit from the repository root}
module load Python/3.10.4-GCCcore-11.3.0
module load FFmpeg/4.4.2-GCCcore-11.3.0
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2

sites=(Ailaoshan Bawangling Changbaishan Dinghushan Duke Harvard Hurdal
       Hyltemossa Hyytiala JonesCenter Kennedy Niwot_Ridge Norunda Ordway
       Sodankyla Talladega)
site=${sites[${SLURM_ARRAY_TASK_ID:?}]}
run="$run_root/${site}_ngc_lh_1850extremes_retry1/run"
mkdir -p "$output/.work" "$output/restart_canopy_3d_gif" "$output/restart_canopy_3d_png" "$output/restart_canopy_trees_gif" "$output/restart_canopy_trees_png" \
    "$output/restart_canopy_plain" "$output/static"
work=$(mktemp -d "$output/.work/${site}-${SLURM_JOB_ID}.XXXXXX")
echo "Rendering $site; work directory: $work"

restart=$(PYTHONPATH="$repo/scripts" python - "$run" "$archive" <<'PY'
import sys
from pathlib import Path
from plot_restart_canopy_gif import find_restarts

case, restarts = find_restarts(Path(sys.argv[1]), 1, Path(sys.argv[2]))
if not restarts:
    raise SystemExit(f"No settled restarts for {sys.argv[1]}")
print(restarts[-1][1])
PY
)

cd "$repo"
python -u scripts/plot_restart_canopy_3d.py "$run" --archive-root "$archive" \
    --pft-parameters "$parameters" --width 960 --png-scale 1 --outdir "$work/3d"
python -u scripts/plot_restart_canopy_trees.py "$run" --archive-root "$archive" \
    --dpi 40 --png-dpi 80 --outdir "$work/trees"
python -u scripts/plot_restart_canopy_gif.py "$run" --archive-root "$archive" \
    --dpi 40 --outdir "$work/boxes"
python -u scripts/plot_niwot_cohort_crowns.py --site "$site" --restart "$restart" \
    --stacked --layer-mean --land-use --area-proportional --pft-background \
    --all-cohorts --slide --all-land-use --top-layer-only --group-pft --outdir "$work/static"

shopt -s nullglob
for pair in "3d:restart_canopy_3d_gif" "trees:restart_canopy_trees_gif" "boxes:restart_canopy_plain"; do
    source_dir=${pair%%:*}
    destination=${pair#*:}
    gifs=("$work/$source_dir"/*.gif)
    if (( ${#gifs[@]} != 1 )); then
        echo "Expected one GIF in $work/$source_dir, found ${#gifs[@]}" >&2
        exit 1
    fi
    gif=${gifs[0]}
    if (( $(stat -c %s "$gif") >= 40000000 )); then
        for width in 720 540 400 320; do
            ffmpeg -hide_banner -loglevel error -y -filter_complex_threads 2 -i "$gif" \
                -filter_complex "[0:v]scale=${width}:-2:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle" \
                -threads 2 "$work/resized.gif"
            if (( $(stat -c %s "$work/resized.gif") < 40000000 )); then
                python - "$gif" "$work/resized.gif" <<'PY'
import json
import subprocess
import sys

def inspect(path):
    output = subprocess.check_output([
        "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=nb_read_frames,duration", "-of", "json", path,
    ], text=True)
    stream, = json.loads(output)["streams"]
    return int(stream["nb_read_frames"]), float(stream["duration"])

before, after = inspect(sys.argv[1]), inspect(sys.argv[2])
if before[0] != after[0] or abs(before[1] - after[1]) > 0.05:
    raise SystemExit(f"GIF frame count or duration changed: {before} -> {after}")
PY
                mv -f "$work/resized.gif" "$gif"
                break
            fi
        done
    fi
    if (( $(stat -c %s "$gif") >= 40000000 )); then
        echo "Could not reduce $gif below 40 MB; files remain in $work" >&2
        exit 1
    fi
    mv -f "$gif" "$output/$destination/"
    for png in "$work/$source_dir"/*.png; do
        if [[ $source_dir == 3d ]]; then
            mv -f "$png" "$output/restart_canopy_3d_png/"
        elif [[ $source_dir == trees ]]; then
            mv -f "$png" "$output/restart_canopy_trees_png/"
        else
            mv -f "$png" "$output/$destination/"
        fi
    done
done
for file in "$work/static"/*; do mv -f "$file" "$output/static/"; done
echo "Finished $site"
