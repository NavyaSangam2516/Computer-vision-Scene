# %% [markdown]
# # 08 · OPTIONAL: a classifier by transfer learning (Part 2)
# Only if your question needs a finer label than the detector gives (e.g. detector = "two-wheeler",
# classifier = bike / scooter, or helmet / no helmet). Pipeline: detector box → crop → classifier.
# **Kaggle accelerator: GPU T4.** Inputs: `cv-scene-yolo`, `cv-scene-code`.

# %%
import subprocess, sys, os, glob, shutil
if os.path.exists('/kaggle/input'):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics>=8.3'], check=False)
CODE = glob.glob('/kaggle/input/**/cvproject.py', recursive=True) + glob.glob('../src/cvproject.py')
sys.path.insert(0, os.path.dirname(os.path.abspath(CODE[0])))
from cvproject import *
from ultralytics import YOLO

DS = os.path.dirname(find('data.yaml'))
CROPS = f'{WORK}/crops'
NAMES = {i: n for i, n in enumerate(CLASSES)}     # or your classifier's own labels

# %% [markdown]
# ## 1. Crops from your annotated boxes, same time split as the detector (no leakage)

# %%
for split in ['train', 'val', 'test']:
    n = 0
    for img_p in glob.glob(f'{DS}/images/{split}/*.jpg'):
        img = cv2.imread(img_p); H, W = img.shape[:2]
        lab = img_p.replace(f'{os.sep}images{os.sep}', f'{os.sep}labels{os.sep}').rsplit('.', 1)[0] + '.txt'
        if not os.path.exists(lab):
            continue
        for k, l in enumerate(open(lab)):
            if not l.strip():
                continue
            c, x, y, w, h = map(float, l.split()[:5])
            x1, y1 = int((x - w * 0.55) * W), int((y - h * 0.55) * H)     # 10 % margin
            x2, y2 = int((x + w * 0.55) * W), int((y + h * 0.55) * H)
            crop = img[max(0, y1):y2, max(0, x1):x2]
            if crop.size == 0:
                continue
            d = f'{CROPS}/{split}/{NAMES[int(c)]}'; os.makedirs(d, exist_ok=True)
            cv2.imwrite(f'{d}/{os.path.basename(img_p)[:-4]}_{k}.jpg', crop); n += 1
    print(split, n, 'crops')

# %% [markdown]
# ## 2. Fine-tune a pretrained (ImageNet) classifier, then compare with a frozen backbone

# %%
YOLO('yolo11n-cls.pt').train(data=CROPS, epochs=30, imgsz=224, batch=64, device=device(), name='cls_full', exist_ok=True)
YOLO('yolo11n-cls.pt').train(data=CROPS, epochs=30, imgsz=224, batch=64, device=device(), name='cls_frozen',
                             exist_ok=True, freeze=10)     # only the last layers learn
for name in ['cls_full', 'cls_frozen']:
    r = YOLO(f'runs/classify/{name}/weights/best.pt').val(data=CROPS, split='test', device=device())
    print(name, 'test top-1 accuracy:', round(float(r.top1), 3))
shutil.copy('runs/classify/cls_full/weights/best.pt', f'{WORK}/best_cls.pt')
