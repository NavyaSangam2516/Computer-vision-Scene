# %% [markdown]
# # 02 · Pre-label your frames with the pretrained YOLO (Part 2)
# Makes one zip per split (`prelabels_train.zip`, ...) to upload into CVAT as **YOLO 1.1** annotations.
# COCO knows `bicycle` (1) and `motorcycle` (3) but has **no scooter**: you will draw most scooters yourself.
# **Kaggle accelerator: GPU T4** (CPU also works, slower). Inputs: `cv-scene-frames` (the folder made by
# `scripts/extract_frames.py`), `cv-scene-code`.

# %%
import subprocess, sys, os, glob, shutil
if os.path.exists('/kaggle/input'):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics>=8.3'], check=False)
CODE = glob.glob('/kaggle/input/**/cvproject.py', recursive=True) + glob.glob('../src/cvproject.py')
sys.path.insert(0, os.path.dirname(os.path.abspath(CODE[0])))
from cvproject import *
from ultralytics import YOLO

FRAMES_ROOT = os.path.dirname(os.path.dirname(find('main_f*.jpg')))   # folder that holds train/ val/ test/
print(FRAMES_ROOT, os.listdir(FRAMES_ROOT))

# %%
COCO_TO_OURS = {1: 0, 3: 1}      # COCO bicycle -> our 0 'bike', COCO motorcycle -> our 1 'scooter' (closest)
model = YOLO('yolo11n.pt')

for split in ['train', 'val', 'test']:
    imgs = sorted(glob.glob(f'{FRAMES_ROOT}/{split}/*.jpg'))
    d = f'{WORK}/prelabels_{split}'
    out = f'{d}/obj_train_data'
    os.makedirs(out, exist_ok=True)
    n_boxes = 0
    for r in model.predict(imgs, conf=0.25, imgsz=960, stream=True, verbose=False, device=device()):
        name = os.path.splitext(os.path.basename(r.path))[0]
        with open(f'{out}/{name}.txt', 'w') as fh:
            for c, xywhn in zip(r.boxes.cls.int().tolist(), r.boxes.xywhn.tolist()):
                if c in COCO_TO_OURS:
                    fh.write(f'{COCO_TO_OURS[c]} ' + ' '.join(f'{v:.6f}' for v in xywhn) + '\n')
                    n_boxes += 1
    open(f'{d}/obj.names', 'w').write('\n'.join(CLASSES) + '\n')
    open(f'{d}/obj.data', 'w').write(f'classes = {len(CLASSES)}\nnames = obj.names\ntrain = train.txt\n')
    open(f'{d}/train.txt', 'w').write(''.join(f'obj_train_data/{os.path.basename(p)}\n' for p in imgs))
    shutil.make_archive(d, 'zip', d)
    print(f'{split}: {len(imgs)} images, {n_boxes} pre-label boxes -> {d}.zip')

# %% [markdown]
# Download the three zips from the **Output** panel (right side) and keep them: notebook 03 uses
# `prelabels_train` to count how many boxes you corrected. Upload them to a small private dataset `cv-scene-prelabels`.
