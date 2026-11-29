#!/usr/bin/env bash
# Linux Mint: trim, resize and remove sound from your phone videos.
# Usage: bash scripts/trim_videos.sh VID_raw_main.mp4 VID_raw_hard.mp4
# Edit the start times (-ss) and lengths (-t) to keep the part you want.
set -e
RAW_MAIN="${1:-VID_raw_main.mp4}"
RAW_HARD="${2:-VID_raw_hard.mp4}"
mkdir -p data

# main clip: 10 minutes starting at 1:00
ffmpeg -y -ss 00:01:00 -i "$RAW_MAIN" -t 00:10:00 -vf scale=1920:1080 -r 30 -c:v libx264 -crf 23 -an data/main.mp4
# hard clip: 4 minutes starting at 0:30
ffmpeg -y -ss 00:00:30 -i "$RAW_HARD" -t 00:04:00 -vf scale=1920:1080 -r 30 -c:v libx264 -crf 23 -an data/hard.mp4
# 45 s inside the TEST minutes, for the tracking ground truth in CVAT (8:00 -> 8:45 of main.mp4)
ffmpeg -y -ss 00:08:00 -i data/main.mp4 -t 45 -c:v libx264 -crf 18 -r 30 data/track_gt.mp4
# 30 s demo clip for the live run at the defense
ffmpeg -y -ss 00:07:30 -i data/main.mp4 -t 30 -c:v libx264 -crf 23 data/demo.mp4
ls -lh data
