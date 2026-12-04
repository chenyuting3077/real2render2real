#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
driver=visualization_output/coupled_ik_study
out=${1:?specify a fresh output directory}
mkdir "$out"
for spec in A:0:original:0 B:0:bounded:0 C0:0:collision:0 C3:0:collision:3 C5:0:collision:5 C10:0:collision:10 D:18:original:0 E0:18:collision:0 E3:18:collision:3 E5:18:collision:5 E10:18:collision:10
do
 IFS=: read -r group grasp mode margin <<< "$spec"
 "$driver/run" "visualization_output/trajectory_selection_68_verified/$grasp" "$out/$group" --mode "$mode" --mm "$margin"
done
/home/csl/miniforge3/envs/r2r2r/bin/python "$driver/summarize.py" "$out"
