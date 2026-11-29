
# Windows PowerShell: prepare 30-second project videos
param(
    [string]$RawMain = "VID_raw_main.mp4",
    [string]$RawHard = "VID_raw_hard.mp4"
)

New-Item -ItemType Directory -Force -Path data | Out-Null

# Prepare the complete 30-second main video
ffmpeg -y -i $RawMain -t 30 -vf scale=1920:1080 -r 30 -c:v libx264 -crf 23 -an data\main.mp4

# Prepare the complete 30-second hard video
ffmpeg -y -i $RawHard -t 30 -vf scale=1920:1080 -r 30 -c:v libx264 -crf 23 -an data\hard.mp4

# Use the complete main video for tracking ground truth
ffmpeg -y -i data\main.mp4 -t 30 -c:v libx264 -crf 18 -r 30 data\track_gt.mp4

# Use the complete main video for the demo
ffmpeg -y -i data\main.mp4 -t 30 -c:v libx264 -crf 23 data\demo.mp4

Get-ChildItem data
