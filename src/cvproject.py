"""
cvproject.py - shared code for the Computer Vision course project (30-second clips version).

Question: how many bicycles and motorbikes (motorcycles + scooters) cross the counting line, per direction?
Pipeline: classical MOG2 baseline -> YOLO (pretrained / fine-tuned) -> ByteTrack / BoT-SORT -> line count
          + multimodal LLM baseline + (bonus) YOLO segmentation.

Every notebook imports this file, so each function lives in ONE place.
Works on Google Colab (project folder in Google Drive) and on your own PC.
"""
import os
import re
import glob
import json
import time
import base64
import shutil
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
import cv2

# ----------------------------------------------------------------------------------------------
# Where things live
# ----------------------------------------------------------------------------------------------
try:
    import google.colab  # noqa: F401
    ON_COLAB = True
except ImportError:
    ON_COLAB = False

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # folder that contains src/
WORK = os.path.join(PROJECT, 'work')
RESULTS = os.path.join(WORK, 'results')
os.makedirs(RESULTS, exist_ok=True)
SEARCH_DIRS = [PROJECT]

# Classes of the DETECTOR and of the MEASURE (same order as the labels in CVAT!)
CLASSES = ['bicycle', 'motorbike']          # motorbike = any motorised two-wheeler (motorcycle or scooter)
COCO_IDS = {'bicycle': 1, 'motorbike': 3}   # matching classes of the pretrained COCO model
NAME_ALIASES = {'motorcycle': 'motorbike', 'scooter': 'motorbike', 'bike': 'bicycle', 'cycle': 'bicycle'}

# Default settings, overwritten by settings.json (written by notebook 01) so every notebook uses the SAME line
DEFAULTS = dict(
    LINE=[[288, 0], [288, 1024]],        # two points (x, y). Vertical line through the middle of a 576x1024 frame
    DIRECTIONS=['L->R', 'R->L'],         # vertical line drawn top->bottom: ['L->R','R->L']; horizontal left->right: ['up','down']
    MARGIN=8,                            # px: a point must be this far from the line to count as "on a side" (stops jitter)
    ROI=[0, 470, 576, 800],              # classical baseline only looks inside this box (x1, y1, x2, y2): the road
    IMGSZ=1024,                          # YOLO image size (the frames are 576x1024)
)


def load_settings():
    p = os.path.join(PROJECT, 'settings.json')
    s = dict(DEFAULTS)
    if os.path.exists(p):
        s.update(json.load(open(p)))
    return s


def save_settings(**kw):
    s = load_settings()
    s.update(kw)
    json.dump(s, open(os.path.join(PROJECT, 'settings.json'), 'w'), indent=1)
    print('saved settings.json:', s)
    return s


def find(name, required=True, under=None):
    """Find a file anywhere inside the project folder (or under one of its sub-folders)."""
    dirs = [os.path.join(d, under) for d in SEARCH_DIRS] if under else SEARCH_DIRS
    for d in dirs:
        hits = sorted(glob.glob(os.path.join(d, '**', name), recursive=True))
        hits = [h for h in hits if 'old_stretched' not in h and '_old_long_clip' not in h]
        if hits:
            return hits[0]
    if required:
        raise FileNotFoundError(f"'{name}' not found under {dirs}. Put it inside the project folder in Google Drive.")
    return None


def device():
    try:
        import torch
        return 0 if torch.cuda.is_available() else 'cpu'
    except ImportError:
        return 'cpu'


def get_secret(name):
    """API keys: Colab Secrets (key icon, left bar), or an environment variable on your PC."""
    if ON_COLAB:
        from google.colab import userdata
        return userdata.get(name)
    key = os.environ.get(name)
    if not key:
        raise RuntimeError(f'Set the environment variable {name} first.')
    return key


def canon(name):
    n = str(name).strip().lower()
    return NAME_ALIASES.get(n, n)


# ----------------------------------------------------------------------------------------------
# Video helpers
# ----------------------------------------------------------------------------------------------
def video_info(path):
    cap = cv2.VideoCapture(path)
    info = dict(fps=cap.get(cv2.CAP_PROP_FPS), frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    info['seconds'] = round(info['frames'] / info['fps'], 2) if info['fps'] else 0
    return info


def read_frame(video, t_sec):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t_sec * cap.get(cv2.CAP_PROP_FPS))))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f'Could not read {video} at {t_sec}s')
    return frame


def draw_line(img, line, color=(0, 0, 255), th=3):
    (x1, y1), (x2, y2) = line
    cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), color, th)
    return img


def draw_setup(frame, line, roi=None, label=None):
    vis = draw_line(frame.copy(), line)
    if roi is not None:
        cv2.rectangle(vis, (int(roi[0]), int(roi[1])), (int(roi[2]), int(roi[3])), (0, 255, 0), 2)
    if label:
        cv2.putText(vis, label, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    return vis


def show(images, titles=None, cols=4, size=4):
    """Show BGR images side by side in a notebook."""
    import matplotlib.pyplot as plt
    rows = (len(images) + cols - 1) // cols
    fig, ax = plt.subplots(rows, cols, figsize=(cols * size * 0.6, rows * size), squeeze=False)
    for i, a in enumerate(ax.flat):
        a.axis('off')
        if i < len(images):
            im = images[i]
            a.imshow(im if im.ndim == 2 else im[..., ::-1], cmap='gray' if im.ndim == 2 else None)
            if titles:
                a.set_title(titles[i], fontsize=9)
    plt.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------------------------
# The measure: crossing a line (works for vertical, horizontal or slanted lines)
# ----------------------------------------------------------------------------------------------
class LineCounter:
    """
    Counts each (track id, direction) at most once.
    A point is on side +1 or -1 of the line only when it is more than `margin` px away from it
    (hysteresis: a point wobbling on the line does not create extra crossings).
    Going from side +1 to side -1 = directions[0]. For a vertical line drawn top->bottom, side +1 is
    the LEFT, so directions[0] = 'L->R'. For a horizontal line drawn left->right, side +1 is BELOW,
    so directions[0] = 'up'.
    """

    def __init__(self, line, directions=('L->R', 'R->L'), margin=8):
        self.p1 = np.array(line[0], float)
        self.p2 = np.array(line[1], float)
        self.d = self.p2 - self.p1
        self.len2 = float(self.d @ self.d)
        self.directions = list(directions)
        self.margin = margin
        self.side = {}
        self.counted = set()

    def signed_dist(self, pt):
        v = np.asarray(pt, float) - self.p1
        return (self.d[0] * v[1] - self.d[1] * v[0]) / np.sqrt(self.len2)

    def _within(self, pt):
        t = float((np.asarray(pt, float) - self.p1) @ self.d) / self.len2
        return -0.05 <= t <= 1.05

    def update(self, tid, pt):
        s = self.signed_dist(pt)
        if abs(s) <= self.margin or not self._within(pt):
            return None
        side = 1 if s > 0 else -1
        prev = self.side.get(tid)
        self.side[tid] = side
        if prev is None or prev == side:
            return None
        direction = self.directions[0] if prev > 0 else self.directions[1]
        if (tid, direction) in self.counted:
            return None
        self.counted.add((tid, direction))
        return direction


# ----------------------------------------------------------------------------------------------
# Ground truth (hand count)
# ----------------------------------------------------------------------------------------------
def _to_seconds(v):
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    s = 0.0
    for p in str(v).strip().split(':'):
        s = s * 60 + float(p)
    return s


def load_ground_truth(path):
    """CSV with columns time,cls,direction[,note]. time in seconds or mm:ss. cls bicycle/motorbike."""
    gt = pd.read_csv(path, comment='#', skipinitialspace=True)
    gt.columns = [c.strip().lower() for c in gt.columns]
    gt = gt.dropna(subset=['time', 'cls', 'direction'])
    gt['time'] = gt['time'].map(_to_seconds)
    gt['cls'] = gt['cls'].map(canon)
    d = gt['direction'].astype(str).str.strip().str.upper().str.replace('→', '->').str.replace(' ', '')
    gt['direction'] = d.replace({'LR': 'L->R', 'RL': 'R->L', 'L-R': 'L->R', 'R-L': 'R->L',
                                 'UP': 'up', 'DOWN': 'down'})
    bad = gt[~gt['cls'].isin(CLASSES)]
    if len(bad):
        print('WARNING: unknown classes in', path, '\n', bad)
    return gt.sort_values('time').reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
# Part 1 - classical baseline: MOG2 background subtraction + contours + centroid tracker + line
# ----------------------------------------------------------------------------------------------
def classical_count(video, line, roi, directions=('L->R', 'R->L'), history=300, var_threshold=32,
                    min_area=300, max_area=None, max_dist=60, max_missing=8, margin=8, warmup_s=2.0,
                    area_split=None, return_masks_at=None):
    """
    MOG2 learns the background; every blob (contour) bigger than min_area (and smaller than max_area,
    to drop cars) inside the ROI is a candidate; blobs are linked frame to frame by nearest bottom-centre;
    a blob's bottom-centre crossing the line = one event.
      history       frames used to learn the background (bigger = adapts slower)
      var_threshold how different a pixel must be to count as moving (lower = more noise)
      min_area      smallest blob kept (px^2)      max_area  biggest blob kept (None = no limit)
      max_dist      max jump (px) of a blob between two frames      max_missing  frames a blob may vanish
      margin        hysteresis around the line (px)      warmup_s  ignore the first seconds (MOG2 still learning)
      area_split    optional crude class rule: area > area_split -> 'motorbike' else 'bicycle'
    MOG2 cannot tell WHAT a blob is: without area_split the class is 'any'.
    """
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    bg = cv2.createBackgroundSubtractorMOG2(history=history, varThreshold=var_threshold, detectShadows=True)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    x1, y1, x2, y2 = [int(v) for v in roi]
    counter = LineCounter(line, directions, margin)
    tracks, next_id, events, f = {}, 0, [], 0
    masks = {}
    want = set(int(round(t * fps)) for t in (return_masks_at or []))
    t0 = time.time()
    roi_mask = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        mask = bg.apply(frame)
        mask[mask == 127] = 0                                   # 127 = shadow -> ignore
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)    # remove noise specks
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)   # fill holes
        if roi_mask is None:
            roi_mask = np.zeros_like(mask)
            roi_mask[y1:y2, x1:x2] = 255
        mask = cv2.bitwise_and(mask, roi_mask)
        if f in want:
            masks[round(f / fps, 2)] = (frame.copy(), mask.copy())
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        for c in cnts:
            a = cv2.contourArea(c)
            if a < min_area or (max_area and a > max_area):
                continue
            x, y, w, h = cv2.boundingRect(c)
            dets.append((x + w / 2, y + h, a, w, h))            # bottom-centre = where the wheels touch the road
        t = f / fps
        used = set()
        for tid, tr in list(tracks.items()):
            best, bd = None, max_dist
            for i, d in enumerate(dets):
                if i in used:
                    continue
                dist = np.hypot(d[0] - tr['x'], d[1] - tr['y'])
                if dist < bd:
                    best, bd = i, dist
            if best is None:
                tr['missing'] += 1
                if tr['missing'] > max_missing:
                    del tracks[tid]
                continue
            used.add(best)
            d = dets[best]
            tr.update(x=d[0], y=d[1], missing=0)
            if t >= warmup_s:
                direction = counter.update(tid, (d[0], d[1]))
                if direction:
                    events.append(dict(time=round(t, 2), track=tid, direction=direction, area=d[2], w=d[3], h=d[4]))
        for i, d in enumerate(dets):
            if i not in used:
                tracks[next_id] = dict(x=d[0], y=d[1], missing=0)
                next_id += 1
        f += 1
    cap.release()
    el = time.time() - t0
    print(f'classical: {f} frames in {el:.1f}s = {f / max(el, 1e-9):.0f} fps, {len(events)} crossings')
    ev = pd.DataFrame(events, columns=['time', 'track', 'direction', 'area', 'w', 'h'])
    ev['cls'] = np.where(ev['area'] > area_split, 'motorbike', 'bicycle') if area_split else 'any'
    ev.attrs['seconds'] = el
    if return_masks_at:
        return ev, masks
    return ev


# ----------------------------------------------------------------------------------------------
# Part 4 - tracking with ultralytics (ByteTrack / BoT-SORT) + the line
# ----------------------------------------------------------------------------------------------
def make_tracker_yaml(kind='bytetrack', out=None, **overrides):
    """Copy ultralytics' default tracker settings, change some, save to WORK. Returns the path."""
    import yaml
    import ultralytics
    base = os.path.join(os.path.dirname(ultralytics.__file__), 'cfg', 'trackers', f'{kind}.yaml')
    cfg = yaml.safe_load(open(base))
    unknown = [k for k in overrides if k not in cfg]
    if unknown:
        print('WARNING: not in the default tracker file, check the spelling:', unknown)
    cfg.update(overrides)
    out = out or os.path.join(WORK, f'my_{kind}.yaml')
    yaml.safe_dump(cfg, open(out, 'w'))
    return out


def track_and_count(video, weights, tracker, line, directions=('L->R', 'R->L'), margin=8, conf=0.1, imgsz=1024,
                    classes=None, mot_out=None, video_out=None, verbose=True, retina_masks=False):
    """
    Detector + tracker on a video, count bottom-centres crossing the line.
      conf     keep LOW (0.1): ByteTrack uses low-confidence boxes in its 2nd (rescue) round
      classes  class ids to keep (pretrained COCO model: [1, 3] = bicycle, motorcycle)
      mot_out  write tracks in MOT format (frame,id,x,y,w,h,conf,-1,-1,-1), frames start at 1 like CVAT
      video_out  annotated .mp4 for the defense
    Class of a track = majority vote over its frames. Returns (events DataFrame, seconds).
    """
    from ultralytics import YOLO
    model = YOLO(weights)
    info = video_info(video)
    vw = cv2.VideoWriter(video_out, cv2.VideoWriter_fourcc(*'mp4v'), info['fps'],
                         (info['width'], info['height'])) if video_out else None
    counter = LineCounter(line, directions, margin)
    votes, events, mot = defaultdict(Counter), [], []
    t0, f = time.time(), 0
    for r in model.track(video, stream=True, persist=True, tracker=tracker, conf=conf, imgsz=imgsz,
                         device=device(), classes=classes, verbose=False, retina_masks=retina_masks):
        f += 1
        t = (f - 1) / info['fps']
        if r.boxes.id is not None:
            for (x1, y1, x2, y2), tid, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist(),
                                                  r.boxes.cls.int().tolist(), r.boxes.conf.tolist()):
                mot.append([f, tid, x1, y1, x2 - x1, y2 - y1, s, -1, -1, -1])
                votes[tid][c] += 1
                direction = counter.update(tid, ((x1 + x2) / 2, y2))
                if direction:
                    events.append(dict(time=round(t, 2), track=tid, direction=direction, frame=f))
        if vw is not None:
            im = draw_line(r.plot(), line)
            cv2.putText(im, f'count {len(events)}', (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            vw.write(im)
    if vw is not None:
        vw.release()
    el = time.time() - t0
    if verbose:
        print(f'tracking: {f} frames in {el:.1f}s = {f / max(el, 1e-9):.1f} fps, {len(events)} crossings')
    ev = pd.DataFrame(events, columns=['time', 'track', 'direction', 'frame'])
    ev['cls'] = [canon(model.names[votes[t].most_common(1)[0][0]]) for t in ev['track']] if len(ev) else []
    if mot_out:
        np.savetxt(mot_out, np.array(mot).reshape(-1, 10), fmt='%d,%d,%.1f,%.1f,%.1f,%.1f,%.3f,%d,%d,%d')
    ev.attrs['seconds'] = el
    return ev, el


# ----------------------------------------------------------------------------------------------
# Comparing with the ground truth
# ----------------------------------------------------------------------------------------------
def count_table(df, directions=('L->R', 'R->L')):
    """{'bicycle L->R': n, ..., 'total L->R': n}. Per-class cells are NaN if the method has no classes (MOG2)."""
    out = {}
    has_cls = df is not None and len(df) and 'cls' in df and df['cls'].isin(CLASSES).any()
    no_cls = df is not None and len(df) and 'cls' in df and (df['cls'] == 'any').all()
    for c in CLASSES:
        for d in directions:
            if no_cls:
                out[f'{c} {d}'] = np.nan
            else:
                out[f'{c} {d}'] = int(((df['cls'] == c) & (df['direction'] == d)).sum()) if has_cls else 0
    for d in directions:
        out[f'total {d}'] = int((df['direction'] == d).sum()) if df is not None and len(df) else 0
    return out


def results_table(rows, truth='Ground truth (hand)', extra=None, directions=('L->R', 'R->L')):
    """rows: {method: count_table dict}. Adds absolute errors against the truth row."""
    tab = pd.DataFrame(rows).T
    per = [f'{c} {d}' for c in CLASSES for d in directions]
    tot = [f'total {d}' for d in directions]
    true = tab.loc[truth]
    tab['abs err (per class)'] = (tab[per] - true[per]).abs().sum(axis=1, min_count=len(per))
    tab['abs err (total)'] = (tab[tot] - true[tot]).abs().sum(axis=1)
    tab['err % (total)'] = (100 * tab['abs err (total)'] / max(true[tot].sum(), 1)).round(1)
    if extra:
        for col, values in extra.items():
            tab[col] = pd.Series(values)
    return tab


def match_events(true_ev, pred_ev, tol=1.0):
    """Pair true and predicted crossings: same direction, within +-tol s. Returns (missed, extra, wrong_class)."""
    pred = pred_ev.copy().reset_index(drop=True)
    pred['used'] = False
    misses, wrong = [], []
    for _, g in true_ev.iterrows():
        c = pred[(~pred['used']) & (pred['direction'] == g['direction']) & ((pred['time'] - g['time']).abs() <= tol)]
        if len(c) == 0:
            misses.append(g)
            continue
        j = (c['time'] - g['time']).abs().idxmin()
        pred.loc[j, 'used'] = True
        if 'cls' in pred and pred.loc[j, 'cls'] in CLASSES and pred.loc[j, 'cls'] != g['cls']:
            wrong.append(dict(time=g['time'], true_cls=g['cls'], pred_cls=pred.loc[j, 'cls']))
    miss = pd.DataFrame(misses).reset_index(drop=True)
    return miss, pred[~pred['used']].drop(columns='used'), pd.DataFrame(wrong)


def save_error_frames(video, times, out_dir, kind, line, weights=None, imgsz=1024, classes=None, limit=12):
    """Save the frame at each error time, with detections drawn if weights are given."""
    os.makedirs(out_dir, exist_ok=True)
    model = None
    if weights:
        from ultralytics import YOLO
        model = YOLO(weights)
    paths = []
    for t in list(times)[:limit]:
        fr = read_frame(video, t)
        im = model.predict(fr, conf=0.1, imgsz=imgsz, classes=classes, verbose=False)[0].plot() if model else fr
        draw_line(im, line)
        cv2.putText(im, f'{kind} {t:.1f}s', (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
        p = os.path.join(out_dir, f'{kind}_{t:05.1f}s.jpg')
        cv2.imwrite(p, im)
        paths.append(p)
    return paths


# ----------------------------------------------------------------------------------------------
# CVAT exports -> YOLO dataset split in time
# ----------------------------------------------------------------------------------------------
def load_cvat_yolo(export_dir):
    """Read a CVAT 'YOLO 1.1' (or 'Ultralytics YOLO Detection') export of a VIDEO task.
    Returns ({frame index: ['cls cx cy w h', ...]} with class ids remapped to CLASSES, names in the export)."""
    names = None
    for nf in glob.glob(os.path.join(export_dir, '**', 'obj.names'), recursive=True):
        names = [l.strip() for l in open(nf) if l.strip()]
    if names is None:
        for yf in glob.glob(os.path.join(export_dir, '**', '*.yaml'), recursive=True):
            import yaml
            y = yaml.safe_load(open(yf))
            n = y.get('names')
            names = [n[k] for k in sorted(n)] if isinstance(n, dict) else n
    if names is None:
        raise FileNotFoundError(f'No obj.names / data.yaml in {export_dir}: is this the unzipped CVAT export?')
    remap = {i: CLASSES.index(canon(n)) for i, n in enumerate(names) if canon(n) in CLASSES}
    ignored = [n for n in names if canon(n) not in CLASSES]
    if ignored:
        print('Labels ignored (not in CLASSES):', ignored)
    labels = {}
    for p in glob.glob(os.path.join(export_dir, '**', '*.txt'), recursive=True):
        m = re.match(r'^(?:frame_)?(\d+)\.txt$', os.path.basename(p))
        if not m:
            continue
        rows = []
        for l in open(p):
            parts = l.split()
            if len(parts) >= 5 and int(parts[0]) in remap:
                rows.append(' '.join([str(remap[int(parts[0])])] + parts[1:5]))
        labels[int(m.group(1))] = rows
    print(f'CVAT export: {len(labels)} label files, names {names}, '
          f'{sum(len(v) for v in labels.values())} boxes')
    return labels, names


def object_timeline(labels, fps=30):
    """How many boxes of each class per second: helps choosing the time split."""
    rows = []
    for fi, boxes in labels.items():
        for b in boxes:
            rows.append(dict(second=int(fi // fps), cls=CLASSES[int(b.split()[0])]))
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).groupby(['second', 'cls']).size().unstack(fill_value=0)


def build_yolo_dataset(video, labels, out, splits, step=3):
    """
    Write images + YOLO labels + data.yaml for every `step`-th frame whose time falls in a split.
    splits: {'train': (t0, t1), 'val': (t0, t1), 'test': (t0, t1)} in seconds - contiguous blocks of time.
    Frames between the blocks are NOT used (a gap, so train and test frames are never neighbours).
    """
    if os.path.exists(out):
        shutil.rmtree(out)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    counts = defaultdict(Counter)
    fi = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        t = fi / fps
        for split, (a, b) in splits.items():
            if a <= t < b and fi % step == 0:
                os.makedirs(f'{out}/images/{split}', exist_ok=True)
                os.makedirs(f'{out}/labels/{split}', exist_ok=True)
                stem = f'{os.path.splitext(os.path.basename(video))[0]}_f{fi:04d}'
                cv2.imwrite(f'{out}/images/{split}/{stem}.jpg', fr)
                rows = labels.get(fi, [])
                open(f'{out}/labels/{split}/{stem}.txt', 'w').write(''.join(r + '\n' for r in rows))
                counts[split]['frames'] += 1
                counts[split]['frames with objects'] += bool(rows)
                for r in rows:
                    counts[split][CLASSES[int(r.split()[0])]] += 1
        fi += 1
    cap.release()
    import yaml
    data = {'path': out, 'names': {i: c for i, c in enumerate(CLASSES)}}
    data.update({s: f'images/{s}' for s in splits})
    if 'val' not in splits:
        data['val'] = 'images/test'
    if 'train' not in splits:
        data['train'] = 'images/test'      # ultralytics needs a train key even for a test-only set
    yaml.safe_dump(data, open(f'{out}/data.yaml', 'w'))
    tab = pd.DataFrame(counts).T.fillna(0).astype(int)
    print(tab)
    for s in splits:
        for c in CLASSES:
            if s in tab.index and tab.loc[s].get(c, 0) == 0:
                print(f'WARNING: no {c} boxes in {s}. Move the split times so every class appears in train AND test.')
    return f'{out}/data.yaml', tab


def make_coco_eval_set(data_yaml, out, coco_names, split='test'):
    """Same images, labels renumbered to COCO ids, to score the PRETRAINED model fairly in its own classes."""
    import yaml
    src = yaml.safe_load(open(data_yaml))
    root = src['path']
    if os.path.exists(out):
        shutil.rmtree(out)
    shutil.copytree(f'{root}/images/{split}', f'{out}/images/{split}')
    os.makedirs(f'{out}/labels/{split}', exist_ok=True)
    for f in glob.glob(f'{root}/labels/{split}/*.txt'):
        rows = [l.split() for l in open(f) if l.strip()]
        open(f'{out}/labels/{split}/{os.path.basename(f)}', 'w').write(
            ''.join(f'{COCO_IDS[CLASSES[int(r[0])]]} ' + ' '.join(r[1:]) + '\n' for r in rows))
    yaml.safe_dump({'path': out, 'train': f'images/{split}', 'val': f'images/{split}', split: f'images/{split}',
                    'names': dict(coco_names)}, open(f'{out}/data.yaml', 'w'))
    return f'{out}/data.yaml'


def det_table(metrics, names, keep=None):
    """mAP50 / mAP50-95 per class from an ultralytics val() result."""
    rows = {}
    for i, c in enumerate(metrics.box.ap_class_index):
        n = canon(names[int(c)])
        if keep and n not in keep:
            continue
        rows[n] = dict(mAP50=round(float(metrics.box.ap50[i]), 3), mAP50_95=round(float(metrics.box.ap[i]), 3))
    return pd.DataFrame(rows).T


# ----------------------------------------------------------------------------------------------
# Tracking metrics (IDF1, MOTA) with motmetrics
# ----------------------------------------------------------------------------------------------
def mot_score(pred_file, gt_file, name='run', max_iou=0.5):
    """Score MOT predictions against CVAT's 'MOT 1.1' gt.txt."""
    if not hasattr(np, 'asfarray'):          # motmetrics still calls np.asfarray, removed in NumPy 2
        np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)
    import motmetrics as mm
    gt = pd.read_csv(gt_file, header=None).iloc[:, :9]
    gt.columns = ['frame', 'id', 'x', 'y', 'w', 'h', 'keep', 'cls', 'vis']
    gt = gt[gt['keep'] == 1]
    pr = pd.read_csv(pred_file, header=None).iloc[:, :6] if os.path.getsize(pred_file) else \
        pd.DataFrame(columns=range(6))
    pr.columns = ['frame', 'id', 'x', 'y', 'w', 'h']
    acc = mm.MOTAccumulator(auto_id=False)
    for f in sorted(set(gt['frame']) | set(pr['frame'])):
        g, p = gt[gt['frame'] == f], pr[pr['frame'] == f]
        d = mm.distances.iou_matrix(g[['x', 'y', 'w', 'h']].values, p[['x', 'y', 'w', 'h']].values, max_iou=max_iou)
        acc.update(g['id'].values, p['id'].values, d, frameid=f)
    mh = mm.metrics.create()
    return mh.compute(acc, name=name, metrics=['idf1', 'mota', 'num_switches', 'num_fragmentations',
                                               'num_misses', 'num_false_positives', 'precision', 'recall'])


def gt_from_mot(gt_file, line, directions=('L->R', 'R->L'), margin=8, fps=30):
    """Crossing events computed from the CVAT tracks: a second, independent check of the hand count."""
    gt = pd.read_csv(gt_file, header=None).iloc[:, :9]
    gt.columns = ['frame', 'id', 'x', 'y', 'w', 'h', 'keep', 'cls', 'vis']
    lab = os.path.join(os.path.dirname(gt_file), 'labels.txt')
    names = [l.strip() for l in open(lab) if l.strip()] if os.path.exists(lab) else CLASSES

    def cname(i):
        i = int(i)
        return canon(names[i - 1]) if 1 <= i <= len(names) else canon(names[i]) if 0 <= i < len(names) else str(i)
    counter = LineCounter(line, directions, margin)
    ev = []
    for _, r in gt.sort_values('frame').iterrows():
        d = counter.update(int(r['id']), (r['x'] + r['w'] / 2, r['y'] + r['h']))
        if d:
            ev.append(dict(time=round((r['frame'] - 1) / fps, 2), track=int(r['id']), direction=d, cls=cname(r['cls'])))
    return pd.DataFrame(ev, columns=['time', 'track', 'direction', 'cls'])


# ----------------------------------------------------------------------------------------------
# Part 3 - multimodal LLM baseline
# ----------------------------------------------------------------------------------------------
def llm_prompt(directions=('L->R', 'R->L')):
    d0, d1 = directions
    return (
        "These are frames from a phone camera at a street intersection, sampled at a fixed rate, each preceded "
        "by its timestamp in seconds. A red line is drawn on every frame. Count every BICYCLE and every MOTORBIKE "
        "(motorcycle or scooter) whose wheels cross the red line during these frames, separately for each "
        f"direction: '{d0}' and '{d1}'. Cars, buses and pedestrians do not count. Each vehicle counts once. "
        'Answer ONLY with JSON like {"bicycle": {"' + d0 + '": 0, "' + d1 + '": 0}, '
        '"motorbike": {"' + d0 + '": 0, "' + d1 + '": 0}}')


def sample_frames(video, line, every_s=1.0, width=576, t_start=0, t_end=None):
    """[(timestamp, jpeg bytes)] every `every_s` seconds with the counting line drawn."""
    info = video_info(video)
    t_end = min(t_end or info['seconds'], info['seconds'])
    scale = width / info['width']
    cap = cv2.VideoCapture(video)
    out, t = [], float(t_start)
    while t < t_end - 1e-6:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * info['fps'])))
        ok, fr = cap.read()
        if not ok:
            break
        if scale != 1:
            fr = cv2.resize(fr, None, fx=scale, fy=scale)
        draw_line(fr, [[p[0] * scale, p[1] * scale] for p in line])
        out.append((round(t, 1), cv2.imencode('.jpg', fr, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()))
        t += every_s
    cap.release()
    return out


def parse_llm_json(txt, directions=('L->R', 'R->L')):
    try:
        ans = json.loads(re.search(r'\{.*\}', txt, re.S).group())
        ok = True
    except Exception:
        print('Could not parse LLM answer:', str(txt)[:300])
        ans, ok = {}, False
    ans = {canon(k): v for k, v in ans.items()}
    res = {c: {d: int((ans.get(c) or {}).get(d, 0) or 0) for d in directions} for c in CLASSES}
    return res, ok


def ask_gemini(frames, api_key, model, prompt):
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=api_key)
    parts = []
    for t, jpg in frames:
        parts += [f't = {t} s', types.Part.from_bytes(data=jpg, mime_type='image/jpeg')]
    t0 = time.time()
    r = client.models.generate_content(model=model, contents=parts + [prompt])
    u = r.usage_metadata
    return r.text, time.time() - t0, u.prompt_token_count or 0, u.candidates_token_count or 0


def ask_claude(frames, api_key, model, prompt):
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    content = []
    for t, jpg in frames:
        content += [{'type': 'text', 'text': f't = {t} s'},
                    {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/jpeg',
                                                 'data': base64.b64encode(jpg).decode()}}]
    content.append({'type': 'text', 'text': prompt})
    t0 = time.time()
    r = client.messages.create(model=model, max_tokens=400, messages=[{'role': 'user', 'content': content}])
    return r.content[0].text, time.time() - t0, r.usage.input_tokens, r.usage.output_tokens


def llm_count(video, ask, api_key, model, line, directions=('L->R', 'R->L'), every_s=1.0, chunk_s=30,
              width=576, price_in=0.0, price_out=0.0):
    """Send the clip in chunks of chunk_s seconds (30 s clip = 1 call). Prices: $ per million tokens."""
    info = video_info(video)
    total = {c: {d: 0 for d in directions} for c in CLASSES}
    secs = tin = tout = 0
    chunks, s, parsed = [], 0.0, True
    prompt = llm_prompt(directions)
    while s < info['seconds'] - 1e-6:
        e = min(s + chunk_s, info['seconds'])
        frames = sample_frames(video, line, every_s, width, s, e)
        txt, dt, i, o = ask(frames, api_key, model, prompt)
        ans, ok = parse_llm_json(txt, directions)
        parsed &= ok
        for c in CLASSES:
            for d in directions:
                total[c][d] += ans[c][d]
        secs, tin, tout = secs + dt, tin + i, tout + o
        chunks.append(dict(start=s, end=e, frames=len(frames), answer=ans, raw=str(txt)[:500], seconds=round(dt, 2)))
        print(f'{s:4.0f}-{e:4.0f}s  {len(frames)} frames  {dt:.1f}s  {ans}')
        s = e
    return dict(total=total, seconds=round(secs, 2), tokens_in=tin, tokens_out=tout,
                cost_usd=round(tin / 1e6 * price_in + tout / 1e6 * price_out, 5),
                model=model, every_s=every_s, parsed=parsed, chunks=chunks)


def llm_table(res, directions=('L->R', 'R->L')):
    out = {f'{c} {d}': res['total'][c][d] for c in CLASSES for d in directions}
    for d in directions:
        out[f'total {d}'] = sum(res['total'][c][d] for c in CLASSES)
    return out
