"""
Merge the three CVAT exports (train, val, test) into one YOLO dataset folder.

Export each CVAT task with "Save images" ticked, in format "Ultralytics YOLO Detection 1.0" or "YOLO 1.1",
unzip each into its own folder, then run:

Windows:     python scripts\\assemble_yolo_dataset.py export_train export_val export_test cv-scene-yolo
Linux Mint:  python3 scripts/assemble_yolo_dataset.py export_train export_val export_test cv-scene-yolo

Result:
    cv-scene-yolo/images/{train,val,test}/*.jpg
    cv-scene-yolo/labels/{train,val,test}/*.txt
    cv-scene-yolo/data.yaml
It also copies the label files to annotations/yolo/ (those go in Git; images do not).
"""
import os
import sys
import glob
import shutil

CLASSES = ['bike', 'scooter']     # same order as the CVAT labels
IMG_EXT = ('.jpg', '.jpeg', '.png')


def collect(export_dir):
    """Find every image and its label file, whatever the CVAT export layout is."""
    imgs = [p for p in glob.glob(os.path.join(export_dir, '**', '*'), recursive=True)
            if p.lower().endswith(IMG_EXT)]
    labels = {os.path.splitext(os.path.basename(p))[0]: p
              for p in glob.glob(os.path.join(export_dir, '**', '*.txt'), recursive=True)
              if os.path.basename(p) not in ('train.txt', 'valid.txt', 'val.txt', 'test.txt')}
    return imgs, labels


def main(train_dir, val_dir, test_dir, out):
    for split, src in [('train', train_dir), ('val', val_dir), ('test', test_dir)]:
        imgs, labels = collect(src)
        os.makedirs(os.path.join(out, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(out, 'labels', split), exist_ok=True)
        os.makedirs(os.path.join('annotations', 'yolo', split), exist_ok=True)
        n_lab = n_box = 0
        for p in imgs:
            stem = os.path.splitext(os.path.basename(p))[0]
            shutil.copy(p, os.path.join(out, 'images', split, os.path.basename(p)))
            dst = os.path.join(out, 'labels', split, stem + '.txt')
            if stem in labels:
                shutil.copy(labels[stem], dst)
                n_lab += 1
                n_box += sum(1 for l in open(labels[stem]) if l.strip())
            else:
                open(dst, 'w').close()          # image with no object = empty label file
            shutil.copy(dst, os.path.join('annotations', 'yolo', split, stem + '.txt'))
        print(f'{split}: {len(imgs)} images, {n_lab} label files, {n_box} boxes')
    with open(os.path.join(out, 'data.yaml'), 'w') as f:
        f.write('path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n')
        for i, c in enumerate(CLASSES):
            f.write(f'  {i}: {c}\n')
    print('Wrote', os.path.join(out, 'data.yaml'))


if __name__ == '__main__':
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
