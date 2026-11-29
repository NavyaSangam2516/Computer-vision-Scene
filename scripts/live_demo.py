"""
Live demo for the defense: the SAME pipeline as notebook 04 (same line, same tracker settings, same counting rule),
shown live in a window: boxes + track IDs + red counting line + running count per class and direction + fps.

Run from the project folder, with the Python that has the GPU PyTorch:
    python scripts\\live_demo.py --video data\\main.mp4                          (pretrained YOLO11n)
    python scripts\\live_demo.py --video data\\main.mp4 --weights work\\best_n.pt (our fine-tuned model)
    python scripts\\live_demo.py --video data\\hard.mp4                          (hard clip)
Keys in the window:  SPACE = pause / continue,  Q = quit.

"Predict before running" (the teacher changes a setting): say what you expect, then run with e.g.
    --conf 0.5   --imgsz 640   --tracker botsort   --track-buffer 5
"""
import argparse
import os
import sys
import time
from collections import Counter, defaultdict

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from cvproject import (CLASSES, LineCounter, canon, device, draw_line, find, load_settings,  # noqa: E402
                       make_tracker_yaml)

S = load_settings()
p = argparse.ArgumentParser(description='Live counting demo')
p.add_argument('--video', default=None, help='video file (default: data/main.mp4)')
p.add_argument('--weights', default='yolo11n.pt', help='yolo11n.pt (pretrained), work/best_n.pt (fine-tuned), yolo11n-seg.pt')
p.add_argument('--conf', type=float, default=0.1)
p.add_argument('--imgsz', type=int, default=S.get('IMGSZ', 1024))
p.add_argument('--tracker', default='bytetrack', choices=['bytetrack', 'botsort'])
p.add_argument('--track-buffer', type=int, default=S.get('TRACKER', {}).get('track_buffer', 30))
p.add_argument('--scale', type=float, default=0.8, help='window size (0.8 = 80 %%)')
p.add_argument('--save', default=None, help='optional: also save the annotated video to this .mp4')
a = p.parse_args()

from ultralytics import YOLO  # noqa: E402

video = a.video or find('main.mp4')
model = YOLO(a.weights)
coco = 'motorcycle' in model.names.values()          # pretrained COCO model -> keep only bicycle (1) and motorcycle (3)
classes = [1, 3] if coco else None
trk = make_tracker_yaml(a.tracker, out=os.path.join(os.path.dirname(os.path.abspath(__file__)), f'demo_{a.tracker}.yaml'),
                        **{**S.get('TRACKER', {}), 'track_buffer': a.track_buffer})
LINE, DIRS = S['LINE'], S['DIRECTIONS']
counter = LineCounter(LINE, DIRS, S.get('MARGIN', 8))
votes, counts, log = defaultdict(Counter), Counter(), []
writer = None
print(f'video={video}  weights={a.weights}  conf={a.conf}  imgsz={a.imgsz}  tracker={a.tracker}  '
      f'track_buffer={a.track_buffer}  device={device()}')

t0, f = time.time(), 0
for r in model.track(video, stream=True, persist=True, tracker=trk, conf=a.conf, imgsz=a.imgsz,
                     device=device(), classes=classes, verbose=False):
    f += 1
    t = (f - 1) / 30.0
    if r.boxes.id is not None:
        for (x1, y1, x2, y2), tid, c in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist(), r.boxes.cls.int().tolist()):
            votes[tid][c] += 1
            d = counter.update(tid, ((x1 + x2) / 2, y2))
            if d:
                cls = canon(model.names[votes[tid].most_common(1)[0][0]])
                counts[f'{cls} {d}'] += 1
                log.append(f'{t:5.1f}s  ID {tid}  {cls}  {d}')
                print('CROSSING', log[-1])
    im = draw_line(r.plot(), LINE)
    y = 40
    for c in CLASSES:
        for d in DIRS:
            cv2.putText(im, f'{c} {d}: {counts[f"{c} {d}"]}', (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            y += 30
    fps = f / max(time.time() - t0, 1e-9)
    cv2.putText(im, f'{t:4.1f}s  {fps:4.1f} fps', (10, im.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    if a.save:
        if writer is None:
            writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*'mp4v'), 30, (im.shape[1], im.shape[0]))
        writer.write(im)
    cv2.imshow('Live demo - SPACE pause, Q quit', cv2.resize(im, None, fx=a.scale, fy=a.scale))
    k = cv2.waitKey(1) & 0xFF
    if k == ord(' '):
        k = cv2.waitKey(0) & 0xFF
    if k == ord('q'):
        break
if writer is not None:
    writer.release()
cv2.destroyAllWindows()
print('\nFINAL COUNT:', dict(counts) or 'no crossing')
print('\n'.join(log))
print(f'{f} frames, {f / max(time.time() - t0, 1e-9):.1f} fps')
