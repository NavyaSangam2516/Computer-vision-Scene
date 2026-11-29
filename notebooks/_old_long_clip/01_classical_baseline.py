# %% [markdown]
# # 01 · Classical baseline (Part 1)
# Background subtraction (MOG2) + contours + a simple centre tracker, counting crossings of a line.
# No AI, no training. **Kaggle accelerator: None** (CPU is enough). Inputs: `cv-scene-videos`, `cv-scene-code`, `cv-scene-gt`.

# %%
import subprocess, sys, os, glob
if os.path.exists('/kaggle/input'):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics>=8.3', 'lap', 'motmetrics'], check=False)
CODE = glob.glob('/kaggle/input/**/cvproject.py', recursive=True) + glob.glob('../src/cvproject.py')
sys.path.insert(0, os.path.dirname(os.path.abspath(CODE[0])))
from cvproject import *
import matplotlib.pyplot as plt

MAIN = find('main.mp4')
print(MAIN, video_info(MAIN))

# %% [markdown]
# ## 1. Choose the counting line and the road area (ROI)
# Run, look at the picture, change `LINE_X` and `ROI` until the red line crosses the road
# and the green box covers only the road. **Use the same LINE_X in every notebook.**

# %%
LINE_X = 960                 # x position (pixels, full resolution) of the vertical counting line  <- CHANGE ME
info = video_info(MAIN)
ROI = (0, 400, info['width'], info['height'])   # x1, y1, x2, y2  <- CHANGE ME
frame = read_frame(MAIN, 5)
plt.figure(figsize=(12, 7)); plt.imshow(draw_setup(frame, LINE_X, ROI)[..., ::-1]); plt.axis('off'); plt.show()

# %% [markdown]
# ## 2. Look at the foreground mask on one frame (to understand the settings)

# %%
bg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=32, detectShadows=True)
cap = cv2.VideoCapture(MAIN)
for _ in range(300):                       # let MOG2 learn the background for 10 s
    ok, fr = cap.read(); m = bg.apply(cv2.resize(fr, None, fx=0.5, fy=0.5))
cap.release()
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].imshow(cv2.resize(fr, None, fx=0.5, fy=0.5)[..., ::-1]); ax[0].set_title('frame')
ax[1].imshow(m, cmap='gray'); ax[1].set_title('MOG2 mask (white = moving, grey = shadow)')
for a in ax: a.axis('off')
plt.show()

# %% [markdown]
# ## 3. Run the baseline on the main clip

# %%
ev = classical_count(MAIN, LINE_X, ROI, history=500, var_threshold=32, min_area=800)
print(ev.groupby('direction').size())

# %% [markdown]
# ## 4. Split bikes / scooters with a crude size rule
# Background subtraction does not know *what* a blob is. Tune `AREA_SPLIT` on **minutes 0–2 only**
# (look at the histogram), then keep it fixed. Say clearly in the README that it is a guess.

# %%
plt.hist(ev[ev['time'] < 120]['area'], bins=40); plt.xlabel('blob area (px²)'); plt.title('Blob areas, minutes 0-2'); plt.show()
AREA_SPLIT = 6000            # <- CHANGE ME after looking at the histogram
ev['cls'] = np.where(ev['area'] > AREA_SPLIT, 'bike', 'scooter')
ev.to_csv(f'{RESULTS}/classical_events_main.csv', index=False)
json.dump(dict(LINE_X=LINE_X, ROI=ROI, AREA_SPLIT=AREA_SPLIT), open(f'{RESULTS}/settings.json', 'w'))

# %% [markdown]
# ## 5. Compare with your hand count

# %%
gt = load_ground_truth(find('counts_main.csv'))
tab = results_table({'Ground truth (hand)': count_table(gt), 'Classical (MOG2)': count_table(ev)})
print(tab)
tab.to_csv(f'{RESULTS}/classical_vs_gt_main.csv')

# %% [markdown]
# ## 6. Save frames where it fails
# Put the times (seconds) where you saw a mistake while watching. Typical failures: two bikes side by side
# = one blob; one scooter split in two blobs; shadows/headlights; a stopped person becomes background; camera shake.

# %%
misses, extras, wrong = match_events(gt, ev)
print(len(misses), 'missed |', len(extras), 'extra |', len(wrong), 'wrong class')
save_error_frames(MAIN, misses['time'] if len(misses) else [], f'{RESULTS}/classical_errors', 'miss', line_x=LINE_X)
save_error_frames(MAIN, extras['time'], f'{RESULTS}/classical_errors', 'extra', line_x=LINE_X)
print(sorted(os.listdir(f'{RESULTS}/classical_errors'))[:10])

# %% [markdown]
# ## 7. Sensitivity: change one setting and predict first
# Before running, write what you expect. Then run and compare (good practice for the defense).

# %%
for vt in [16, 32, 64]:
    e = classical_count(MAIN, LINE_X, ROI, var_threshold=vt, area_split=AREA_SPLIT)
    print('varThreshold', vt, '->', len(e), 'crossings')
