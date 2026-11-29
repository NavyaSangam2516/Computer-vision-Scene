"""
Extract frames from the main clip, SPLIT IN TIME (never randomly: neighbouring frames are near copies).

Usage (Windows):     python scripts\\extract_frames.py main.mp4 frames
Usage (Linux Mint):  python3 scripts/extract_frames.py main.mp4 frames

Default plan for a 10-minute clip (edit SPLITS for your clip length):
    train  0:00-6:00   150 frames
    val    6:00-7:00    25 frames
    test   7:00-10:00   50 frames
Frame numbers are kept in the file names (main_f001234.jpg) so you can always trace a frame back.
"""
import os
import sys
import cv2
import numpy as np

SPLITS = {               # name: (start second, end second, number of frames)
    'train': (0, 360, 150),
    'val': (360, 420, 25),
    'test': (420, 600, 50),
}


def main(video, out):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        sys.exit(f'Cannot open {video}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    print(f'{video}: {dur:.0f} s at {fps:.1f} fps')
    for split, (a, b, n) in SPLITS.items():
        if b > dur + 1:
            print(f'WARNING: {split} ends at {b}s but the clip is {dur:.0f}s long, edit SPLITS')
        os.makedirs(os.path.join(out, split), exist_ok=True)
        saved = 0
        for t in np.linspace(a, min(b, dur), n, endpoint=False):
            idx = int(t * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, fr = cap.read()
            if ok:
                cv2.imwrite(os.path.join(out, split, f'main_f{idx:06d}.jpg'), fr)
                saved += 1
        print(f'{split}: {saved} frames from {a}s to {b}s')
    cap.release()


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
