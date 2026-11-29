# %% [markdown]
# # 05 · Score the tracking with IDF1 and MOTA (Part 4)
# **Kaggle accelerator: GPU T4.** Inputs: `cv-scene-mot` (`track_gt.mp4` = the 45 s you annotated as tracks,
# and CVAT's `gt.txt` from the **MOT 1.1** export), `cv-scene-code`, notebook 03 output (`best_n.pt`).
#
# - **MOTA** = 1 − (misses + false boxes + ID switches) / true boxes. Mostly a detection score.
# - **IDF1** = how long each true object keeps the *same* ID. The one that matters for counting.

# %%
import subprocess, sys, os, glob
if os.path.exists('/kaggle/input'):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics>=8.3', 'lap', 'motmetrics'], check=False)
CODE = glob.glob('/kaggle/input/**/cvproject.py', recursive=True) + glob.glob('../src/cvproject.py')
sys.path.insert(0, os.path.dirname(os.path.abspath(CODE[0])))
from cvproject import *

CLIP = find('track_gt.mp4')
GT = find('gt.txt')
WEIGHTS = find('best_n.pt')
LINE_X, IMGSZ = 960, 960          # same as before  <- CHANGE ME
print(video_info(CLIP))
g = pd.read_csv(GT, header=None)
print('GT:', g[0].nunique(), 'frames,', g[1].nunique(), 'tracks, first frame', g[0].min())

# %% [markdown]
# ## 1. ByteTrack vs BoT-SORT on the same 45 s

# %%
BYTE = make_tracker_yaml('bytetrack', track_high_thresh=0.5, track_low_thresh=0.1,
                         new_track_thresh=0.6, track_buffer=60, match_thresh=0.8)
BOT = make_tracker_yaml('botsort', track_high_thresh=0.5, track_low_thresh=0.1,
                        new_track_thresh=0.6, track_buffer=60, match_thresh=0.8)
scores = []
for name, trk in [('ByteTrack', BYTE), ('BoT-SORT', BOT)]:
    out = f'{RESULTS}/pred_{name}.txt'
    track_and_count(CLIP, WEIGHTS, trk, conf=0.1, imgsz=IMGSZ, line_x=LINE_X, mot_out=out)
    scores.append(mot_score(out, GT, name=name))
res = pd.concat(scores)
print(res.round(3))
res.to_csv(f'{RESULTS}/tracking_scores.csv')

# %% [markdown]
# ## 2. Tuning, one setting at a time
# | setting | raise it when | risk |
# |---|---|---|
# | track_buffer | objects hidden behind cars come back with a new ID | a new object steals an old ID |
# | new_track_thresh | many short fake tracks | real objects start late or never |
# | track_low_thresh (lower it) | tracks die when half hidden | noise boxes join tracks |
# | match_thresh | fast objects lose their ID | IDs swap between neighbours |
#
# Tuning on this clip and reporting on it is optimistic: say so in the README.

# %%
rows = []
for tb in [10, 30, 60, 120]:
    y = make_tracker_yaml('bytetrack', out=f'{WORK}/bt_{tb}.yaml', track_buffer=tb)
    out = f'{RESULTS}/pred_bt_{tb}.txt'
    track_and_count(CLIP, WEIGHTS, y, conf=0.1, imgsz=IMGSZ, line_x=LINE_X, mot_out=out, verbose=False)
    rows.append(mot_score(out, GT, name=f'track_buffer={tb}'))
print(pd.concat(rows)[['idf1', 'mota', 'num_switches']].round(3))
