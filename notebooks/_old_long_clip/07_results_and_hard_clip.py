# %% [markdown]
# # 07 · Results table, error analysis, hard clip (Part 4)
# **Kaggle accelerator: GPU T4.** Inputs: `cv-scene-videos`, `cv-scene-code`, `cv-scene-gt` (both hand counts),
# and the outputs of notebooks 01, 03, 04, 05, 06 (*Add Input → Your Work → Notebooks*).

# %%
import subprocess, sys, os, glob
if os.path.exists('/kaggle/input'):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics>=8.3', 'lap', 'google-genai', 'anthropic'], check=False)
CODE = glob.glob('/kaggle/input/**/cvproject.py', recursive=True) + glob.glob('../src/cvproject.py')
sys.path.insert(0, os.path.dirname(os.path.abspath(CODE[0])))
from cvproject import *

MAIN, HARD = find('main.mp4'), find('hard.mp4')
WEIGHTS = find('best_n.pt')
S = json.load(open(find('settings.json')))          # LINE_X, ROI, AREA_SPLIT saved by notebook 01
LINE_X, ROI, AREA_SPLIT = S['LINE_X'], S['ROI'], S['AREA_SPLIT']
IMGSZ, TEST_START = 960, 420
gt = load_ground_truth(find('counts_main.csv'))

classical = pd.read_csv(find('classical_events_main.csv'))
pipeline = pd.read_csv(find('pipeline_events_main.csv'))
llm = json.load(open(find('llm_main.json')))
det = json.load(open(find('detection_map.json')))
trk = pd.read_csv(find('tracking_scores.csv'), index_col=0)

# %% [markdown]
# ## 1. One table for every method (paste it into the README)
# Absolute error per cell matters: +3 L→R and −3 R→L cancel out in the total but are 6 errors.

# %%
def table_for(t_start=0, t_end=None):
    rows = {
        'Ground truth (hand)': count_table(gt, t_start, t_end),
        'Classical (MOG2)': count_table(classical, t_start, t_end),
        'YOLO11n fine-tuned + ByteTrack': count_table(pipeline, t_start, t_end),
    }
    if t_start == 0 and t_end is None:          # the LLM ran on the whole clip
        rows['Multimodal LLM'] = llm_events_table(llm)
    return results_table(rows)

full = table_for()
full['runtime s'] = pd.Series({'Classical (MOG2)': None, 'YOLO11n fine-tuned + ByteTrack': None,
                               'Multimodal LLM': round(llm['seconds'])})
full['cost $'] = pd.Series({'Classical (MOG2)': 0, 'YOLO11n fine-tuned + ByteTrack': 0,
                            'Multimodal LLM': round(llm['cost_usd'], 4)})
print('FULL CLIP\n', full)
test_only = table_for(TEST_START)
print('\nTEST MINUTES ONLY (honest number for the detector)\n', test_only)
full.to_csv(f'{RESULTS}/results_table_main.csv'); test_only.to_csv(f'{RESULTS}/results_table_main_test.csv')
print('\n', full.to_markdown())
print('\nDetection mAP:', det)
print('\nTracking:\n', trk[['idf1', 'mota', 'num_switches']].round(3))

# %% [markdown]
# ## 2. Error analysis: every missed / extra / wrong-class crossing, with its frame
# Then look at each image (and a few frames around it) and decide which stage failed:
#
# | what you see | stage | typical cause |
# |---|---|---|
# | no box, or very low confidence | detection (miss) | small/far, occluded, blurred, rare in training |
# | box on something else | detection (false positive) | pedestrian with a bag, motorbike, reflection |
# | boxes fine but ID changes near the line | tracking (ID switch) | occlusion longer than track_buffer |
# | two objects swap IDs | tracking | crossing paths, match_thresh too loose |
# | counted with the wrong class | detection class | bike/scooter alike from far |
# | tracked well, crossing missed or doubled | measure (line logic) | centre jumps over line, stops on line |

# %%
misses, extras, wrong = match_events(gt, pipeline)
print(len(misses), 'missed |', len(extras), 'extra |', len(wrong), 'wrong class')
print(wrong)
ERR = f'{RESULTS}/errors'
save_error_frames(MAIN, misses['time'] if len(misses) else [], ERR, 'miss', WEIGHTS, LINE_X, IMGSZ)
save_error_frames(MAIN, extras['time'], ERR, 'extra', WEIGHTS, LINE_X, IMGSZ)
save_error_frames(MAIN, wrong['time'] if len(wrong) else [], ERR, 'wrongcls', WEIGHTS, LINE_X, IMGSZ)
print(sorted(os.listdir(ERR)))

# %%
# Fill in after looking at the frames, then paste into the README
error_table = pd.DataFrame([
    dict(error='missed crossing', count=len(misses), stage='?', example='errors/miss_....jpg'),
    dict(error='extra crossing', count=len(extras), stage='?', example='errors/extra_....jpg'),
    dict(error='wrong class', count=len(wrong), stage='?', example='errors/wrongcls_....jpg'),
])
print(error_table.to_markdown(index=False))

# %% [markdown]
# ## 3. The hard clip: run EVERYTHING UNCHANGED (same weights, thresholds, line)
# Only allowed change: redraw the line if the camera angle is different (and say so).

# %%
gt_h = load_ground_truth(find('counts_hard.csv'))
pipe_h, secs_h = track_and_count(HARD, WEIGHTS, make_tracker_yaml('bytetrack', track_high_thresh=0.5,
                                 track_low_thresh=0.1, new_track_thresh=0.6, track_buffer=60, match_thresh=0.8),
                                 conf=0.1, imgsz=IMGSZ, line_x=LINE_X, video_out=f'{WORK}/hard_tracked.mp4')
pipe_h.to_csv(f'{RESULTS}/pipeline_events_hard.csv', index=False)
clas_h = classical_count(HARD, LINE_X, ROI, area_split=AREA_SPLIT)
clas_h.to_csv(f'{RESULTS}/classical_events_hard.csv', index=False)

RUN_LLM_HARD = False         # costs money: set True when ready
rows_h = {'Ground truth (hand)': count_table(gt_h), 'Classical (MOG2)': count_table(clas_h),
          'YOLO11n fine-tuned + ByteTrack': count_table(pipe_h)}
if RUN_LLM_HARD:
    KEY = get_secret('GEMINI_API_KEY')
    llm_h = llm_count(HARD, ask_gemini, KEY, llm['model'], LINE_X)
    json.dump(llm_h, open(f'{RESULTS}/llm_hard.json', 'w'), indent=1)
    rows_h['Multimodal LLM'] = llm_events_table(llm_h)
hard = results_table(rows_h)
print('HARD CLIP\n', hard)
hard.to_csv(f'{RESULTS}/results_table_hard.csv')

# %% [markdown]
# ## 4. Explain the drop with a number, not a guess
# Annotate ~20 frames of the hard clip in CVAT (export YOLO), upload as `cv-scene-yolo-hard` with its own
# data.yaml (`test: images/test`), and compare its mAP with the main test mAP. If detection mAP falls a lot,
# detection explains the drop; if mAP holds but the count error grows, look at tracking (crowds → ID switches).

# %%
hard_yaml = [p for p in glob.glob('/kaggle/input/**/data.yaml', recursive=True) if 'yolo-hard' in p]
if hard_yaml:
    import yaml, shutil
    from ultralytics import YOLO
    src = os.path.dirname(hard_yaml[0]); dst = f'{WORK}/ds_hard'
    shutil.copytree(src, dst, dirs_exist_ok=True)
    c = yaml.safe_load(open(f'{dst}/data.yaml')); c['path'] = dst; c.setdefault('val', c.get('test'))
    yaml.safe_dump(c, open(f'{dst}/data.yaml', 'w'))
    m = YOLO(WEIGHTS).val(data=f'{dst}/data.yaml', split='test', imgsz=IMGSZ, device=device())
    print('hard clip mAP50', round(float(m.box.map50), 3), 'vs main test', det['finetuned']['all'])
