#!/bin/bash

train_dir=$1
target_dir=$2
runs_dir_abs=$(realpath "$train_dir/work/runs")

mkdir -p "$target_dir"
find "$runs_dir_abs" -name "*events.out.tfevents*" -exec ln -s {} "$target_dir" \;