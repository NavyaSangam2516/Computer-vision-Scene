# %% [markdown]
# # 04 · Tracking and the final measure (Part 4)
# **Kaggle accelerator: GPU T4.** Inputs: `cv-scene-videos`, `cv-scene-code`, `cv-scene-gt`, and the output of notebook 03 (`best_n.pt`).
#
# - **ByteTrack**: motion (Kalman filter) + box overlap. Uses low-confidence boxes to keep tracks alive.
# - **BoT-SORT**: ByteTrack + camera-motion correction (+ optional appearance ReID). Slower, better with crossings/shake.

# %%
import subprocess, sys, os, glob
if os.path.exists('/kaggle/input'):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics>=8.3', 'lap'], check=False)
CODE = glob.glob('/kaggle/input/**/cvproject.py', recursive=True) + glob.glob('../src/cvproject.py')
sys.path.insert(0, os.path.dirname(os.path.abspath(CODE[0])))
from cvproject import *

MAIN = find('main.mp4')
WEIGHTS = find('best_n.pt')
LINE_X = 960            # SAME value as notebook 01  <- CHANGE ME
IMGSZ = 960
TEST_START = 420        # seconds: the minutes the detector never saw (7:00 -> end)
gt = load_ground_truth(find('counts_main.csv'))

# %% [markdown]
# ## 1. Tracker settings (start from the defaults, change one thing at a time, write why)

# %%
BYTE = make_tracker_yaml('bytetrack',
    track_high_thresh=0.5,   # boxes above this enter the 1st matching round
    track_low_thresh=0.1,    # boxes between low and high are used in the 2nd (rescue) round
    new_track_thresh=0.6,    # a box must be this confident to START a new ID
    track_buffer=60,         # frames an ID survives unmatched (60 = 2 s at 30 fps)
    match_thresh=0.8)        # how loose matching is (higher = accepts worse matches)
BOT = make_tracker_yaml('botsort', track_high_thresh=0.5, track_low_thresh=0.1,
                        new_track_thresh=0.6, track_buffer=60, match_thresh=0.8)
print(open(BYTE).read())

# %% [markdown]
# ## 2. Run on the main clip, count crossings, save an annotated video

# %%
ev, secs = track_and_count(MAIN, WEIGHTS, BYTE, conf=0.1, imgsz=IMGSZ, line_x=LINE_X,
                           video_out=f'{WORK}/main_tracked.mp4')
ev.to_csv(f'{RESULTS}/pipeline_events_main.csv', index=False)
print(ev.groupby(['cls', 'direction']).size().unstack(fill_value=0))

# %%
tab = results_table({'Ground truth (hand)': count_table(gt), 'YOLO + ByteTrack': count_table(ev)})
tab_test = results_table({'Ground truth (hand)': count_table(gt, TEST_START), 'YOLO + ByteTrack': count_table(ev, TEST_START)})
print('Full clip\n', tab, '\n\nTest minutes only\n', tab_test)

# %% [markdown]
# ## 3. ByteTrack vs BoT-SORT (keep the better one; confirm with IDF1 in notebook 05)

# %%
rows = {'Ground truth (hand)': count_table(gt)}
times = {}
for name, trk in [('ByteTrack', BYTE), ('BoT-SORT', BOT)]:
    e, s = track_and_count(MAIN, WEIGHTS, trk, conf=0.1, imgsz=IMGSZ, line_x=LINE_X)
    rows[name] = count_table(e); times[name] = round(s)
    e.to_csv(f'{RESULTS}/pipeline_events_main_{name.lower().replace("-", "")}.csv', index=False)
print(results_table(rows, extra={'seconds': times}))

# %% [markdown]
# ## 4. One setting, predicted before running (defense practice)
# Write your prediction here first: *"track_buffer 60 → 5 will ... because ..."*

# %%
for tb in [5, 60, 300]:
    y = make_tracker_yaml('bytetrack', out=f'{WORK}/bt_{tb}.yaml', track_buffer=tb)
    e, _ = track_and_count(MAIN, WEIGHTS, y, conf=0.1, imgsz=IMGSZ, line_x=LINE_X, verbose=False)
    print('track_buffer', tb, '-> crossings', len(e), '| abs error',
          int(results_table({'Ground truth (hand)': count_table(gt), 'x': count_table(e)}).loc['x', 'abs error']))

# %% [markdown]
# ## Other measures (if your question is not a line count)
# ```python
# # time in a zone (queue, feeder): use the bottom-centre of the box
# ZONE = np.array([[300, 500], [900, 480], [950, 900], [250, 950]], np.int32)
# inside = cv2.pointPolygonTest(ZONE, ((x1 + x2) / 2, y2), False) >= 0
# if inside: enter.setdefault(tid, t); exit_[tid] = t
# durations = {tid: exit_[tid] - enter[tid] for tid in enter}
# # occupancy (parking): per minute, how many fixed space polygons contain a box centre
# # speed: distance between two lines (metres, measured on the ground) / time between the two crossings
# ```
# Copy `track_and_count` from `src/cvproject.py` and replace the crossing test with your measure.
#
# Download `main_tracked.mp4` from the Output panel for the defense (blur faces before showing it).
