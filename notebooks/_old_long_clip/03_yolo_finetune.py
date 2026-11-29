# %% [markdown]
# # 03 · Pretrained vs fine-tuned YOLO, and the mAP (Part 3)
# **Kaggle accelerator: GPU T4 x2, Internet On.** Inputs: `cv-scene-yolo` (images/ labels/ data.yaml),
# `cv-scene-code`, optionally `cv-scene-prelabels`.
#
# mAP50 = a box counts as right if it overlaps yours by ≥ 50 %. mAP50-95 = average over stricter overlaps
# (rewards tight boxes). Always report both, per class, **on the test frames** (minutes never used for training).

# %%
import subprocess, sys, os, glob, shutil
if os.path.exists('/kaggle/input'):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics>=8.3'], check=False)
CODE = glob.glob('/kaggle/input/**/cvproject.py', recursive=True) + glob.glob('../src/cvproject.py')
sys.path.insert(0, os.path.dirname(os.path.abspath(CODE[0])))
from cvproject import *
import yaml
from ultralytics import YOLO

# Copy the dataset to a writable folder and point data.yaml at it
SRC = os.path.dirname(find('data.yaml'))
DS = f'{WORK}/ds'
shutil.copytree(SRC, DS, dirs_exist_ok=True)
cfg = yaml.safe_load(open(f'{DS}/data.yaml'))
cfg['path'] = DS
yaml.safe_dump(cfg, open(f'{DS}/data.yaml', 'w'))
for s in ['train', 'val', 'test']:
    n_img = len(glob.glob(f'{DS}/images/{s}/*'))
    n_box = sum(len(open(f).read().split('\n')) - 1 for f in glob.glob(f'{DS}/labels/{s}/*.txt'))
    print(f'{s}: {n_img} images, {n_box} boxes')
print(cfg)

# %% [markdown]
# ## 1. The pretrained model (COCO) on your test frames
# COCO has no "scooter": we score it in COCO's own class numbers, your `bike` vs COCO `bicycle` (1) and your
# `scooter` vs COCO `motorcycle` (3). A low scooter score **is** a finding.

# %%
COCO = YOLO('yolo11n.pt').names
CD = f'{WORK}/ds_coco'
os.makedirs(f'{CD}/labels/test', exist_ok=True)
shutil.copytree(f'{DS}/images/test', f'{CD}/images/test', dirs_exist_ok=True)
OURS_TO_COCO = {0: 1, 1: 3}
for f in glob.glob(f'{DS}/labels/test/*.txt'):
    lines = [l.split() for l in open(f) if l.strip()]
    open(f'{CD}/labels/test/{os.path.basename(f)}', 'w').write(
        ''.join(f'{OURS_TO_COCO[int(l[0])]} ' + ' '.join(l[1:]) + '\n' for l in lines))
yaml.safe_dump({'path': CD, 'train': 'images/test', 'val': 'images/test', 'names': COCO}, open(f'{CD}/data.yaml', 'w'))

pre = YOLO('yolo11n.pt').val(data=f'{CD}/data.yaml', imgsz=960, batch=16, device=device(), name='pretrained_test')
pre_rows = {}
for i, c in enumerate(pre.box.ap_class_index):
    if c in (1, 3):
        pre_rows[COCO[c]] = dict(mAP50=round(float(pre.box.ap50[i]), 3), mAP50_95=round(float(pre.box.ap[i]), 3))
print('Pretrained YOLO11n on our test frames:', pre_rows)

# %% [markdown]
# ## 2. Fine-tune (transfer learning from the COCO weights), about 10–20 min on a T4
# Watch `runs/detect/ft_n/results.png`: train loss down + val mAP flat = learned what it can;
# val mAP going **down** = overfitting.

# %%
EPOCHS, IMGSZ = 80, 960
model = YOLO('yolo11n.pt')
model.train(data=f'{DS}/data.yaml', epochs=EPOCHS, patience=20, imgsz=IMGSZ, batch=16,
            device=device(), seed=0, name='ft_n', exist_ok=True, fliplr=0.5, mosaic=1.0)

# %%
from IPython.display import Image, display
display(Image(filename='runs/detect/ft_n/results.png', width=900))

# %% [markdown]
# ## 3. Score the fine-tuned model on the **test** frames

# %%
best = YOLO('runs/detect/ft_n/weights/best.pt')
ft = best.val(data=f'{DS}/data.yaml', split='test', imgsz=IMGSZ, batch=16, device=device(), name='ft_test', exist_ok=True)
ft_rows = {best.names[c]: dict(mAP50=round(float(ft.box.ap50[i]), 3), mAP50_95=round(float(ft.box.ap[i]), 3))
           for i, c in enumerate(ft.box.ap_class_index)}
ft_rows['all'] = dict(mAP50=round(float(ft.box.map50), 3), mAP50_95=round(float(ft.box.map), 3))
print('Fine-tuned YOLO11n:', ft_rows)
shutil.copy('runs/detect/ft_n/weights/best.pt', f'{WORK}/best_n.pt')
json.dump(dict(pretrained=pre_rows, finetuned=ft_rows), open(f'{RESULTS}/detection_map.json', 'w'), indent=2)
display(Image(filename='runs/detect/ft_test/confusion_matrix.png', width=600))

# %% [markdown]
# ## 4. Speed (you will need it to choose a model for tracking)

# %%
import time
imgs = sorted(glob.glob(f'{DS}/images/test/*'))[:30]
for w in [f'{WORK}/best_n.pt']:
    m = YOLO(w); m.predict(imgs[:2], imgsz=IMGSZ, verbose=False, device=device())
    t0 = time.time(); m.predict(imgs, imgsz=IMGSZ, verbose=False, device=device())
    print(w, f'{len(imgs) / (time.time() - t0):.1f} images/s')

# %% [markdown]
# ## 5. Optional: a bigger model (yolo11s). If mAP rises a lot, the small model was the limit; if not, the data is.

# %%
RUN_SMALL = False
if RUN_SMALL:
    YOLO('yolo11s.pt').train(data=f'{DS}/data.yaml', epochs=EPOCHS, patience=20, imgsz=IMGSZ, batch=16,
                             device=device(), seed=0, name='ft_s', exist_ok=True)
    fs = YOLO('runs/detect/ft_s/weights/best.pt').val(data=f'{DS}/data.yaml', split='test', imgsz=IMGSZ, device=device())
    print('yolo11s test mAP50', round(float(fs.box.map50), 3), 'mAP50-95', round(float(fs.box.map), 3))
    shutil.copy('runs/detect/ft_s/weights/best.pt', f'{WORK}/best_s.pt')

# %% [markdown]
# ## 6. How many pre-label boxes did you correct? (needs the `prelabels_train` folder as input)

# %%
pre_dir = glob.glob('/kaggle/input/**/prelabels_train/obj_train_data', recursive=True) if ON_KAGGLE else glob.glob('**/prelabels_train/obj_train_data', recursive=True)
if pre_dir:
    print(count_corrections(f'{DS}/labels/train', pre_dir[0]))
else:
    print('prelabels_train not found: add it as an input, or report your manual tally instead.')

# %% [markdown]
# When done: **Save Version → Save & Run All**. Later notebooks get `best_n.pt` via
# *Add Input → Your Work → Notebooks → this notebook*.
