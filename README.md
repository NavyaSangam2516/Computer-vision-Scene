# Counting bicycles and motorbikes at a street intersection — a video pipeline from our own footage

<!-- ✍️ TODO: write your two names instead of [Name 1], [Name 2]. Search this file for ✍️ to find every place to fill. -->
> Computer Vision course project, EPITA (MSc Data Science & Analytics). Group: [Name 1], [Name 2].
> Every number in this README comes from a notebook in `notebooks/`, run top to bottom with its outputs saved.
> Result files: `results/`.

## 1. Question
**How many bicycles and how many motorbikes cross the counting line, in each direction, during each 30-second clip?**

- **Counting line:** the vertical line through the middle of the picture (x = 288 of 576 px), stored in `settings.json`
  and used by every method. A vehicle is counted when the **bottom-centre of its box** (where the wheels touch the road)
  crosses the line, with a hysteresis margin of 8 px so that a vehicle wobbling on the line is not counted twice.
- **Classes:** `bicycle`, and `motorbike` = any motorised two-wheeler (motorcycle **or** scooter). From this camera,
  at this distance, scooters and motorcycles cannot be told apart reliably, so we merged them on purpose. Most motorbikes
  we counted looked like scooters (noted in the `note` column of the ground truth). Cars and pedestrians are not counted.

## 2. Data

| | Main clip | Hard clip |
|---|---|---|
<!-- ✍️ TODO: in the table below write the place (street, city), the filming date and the time of day of both clips. -->
| Place / date / time | [street intersection, city], [date], [time] | same intersection, [time] |
| What is different | daylight, normal traffic | **another viewpoint** of the intersection |
| Length | 30.0 s, 900 frames, 30 fps | 30.0 s, 900 frames, 30 fps |
| Resolution | 576 × 1024 (phone held vertically) | 576 × 1024 |

- **Clip length:** 30 s instead of "a few minutes", **approved by our professor**. Consequence: very few vehicles
  (3 two-wheeler crossings in the main clip, 4 in the hard clip), so every metric rests on few objects (see Limits).
- **Preparation:** our first trimming script forced 1920 × 1080 and stretched the portrait video ~3× in width. We noticed
  it, discarded those files, and re-encoded from the originals at their real size:
  `ffmpeg -i VID_raw_main.mp4 -t 30 -r 30 -c:v libx264 -crf 20 -an data/main.mp4`.
- **Camera:** hand-held phone. It still moves during the first ~8 s, and a pedestrian walks in front of it at ~26 s.
- **Privacy:** public street, no close-up faces; the videos are **not** in this repository (`.gitignore`); they are shared
<!-- ✍️ TODO (next line): paste the Google Drive link of the data folder (Share → Copy link). -->
  with the teacher by a link: [Drive link].

### Ground truth
- **Measure (`ground_truth/`):** crossings counted by hand, frame by frame in VLC (time, class, direction).
  - Main clip: bicycle 14.7 s, motorbike 15.0 s, motorbike 15.5 s — **3 crossings, all L→R**.
  - Hard clip: motorbike 0.0 s L→R, bicycle 5.5 s L→R, motorbike 18.5 s R→L, motorbike 22.5 s R→L — **2 L→R, 2 R→L**.
- **Cross-check with our CVAT tracks** (notebook 04, section 3): the motorbike crossings computed from the tracks are at
  15.43 s and 15.70 s (main) and 0.53 s, 23.2 s (hard), i.e. within 0.7 s of the hand count. The hard-clip motorbike at
  18.5 s reaches the line but its annotated track ends right on it (281 px vs 288), inside the 8 px margin.
- **Boxes and tracks (`annotations/`):** every bicycle and motorbike annotated as **tracks** in CVAT (key frame every
  ~10 frames, linear interpolation, corrected where it drifted), exported as **YOLO 1.1** (`cvat_main_yolo/`,
  `cvat_hard_yolo/`: one label file per frame). Our CVAT free-plan account then hit its export limit, so the **MOT 1.1**
  files (`cvat_*_mot/gt/gt.txt`) were rebuilt from the YOLO export by linking each box to the box of the same class in the
  next frame (IoU > 0.3); because the tracks are interpolated, this recovers the same track IDs (README inside each folder).
  No pre-labelling was used, so there are no corrections to count.
- **Annotation loss we must declare:** in the main clip the **bicycle track was lost from the CVAT export** (only one box
  at frame 328 remains; we checked by drawing the exported boxes on the frames). The main-clip annotations therefore
  contain only the **2 motorbike tracks** (281 boxes). The hard clip is complete (bicycle + 3 motorbikes, 400 boxes).
- **Split in time (detection, `results/dataset_split_counts.csv`):** every 3rd frame, in contiguous blocks:
  train 0–14.5 s (145 frames, **26 with vehicles**, 51 boxes), val 14.5–15.0 s (5 frames, 10 boxes),
  test 15.5–30 s (145 frames, 14 with vehicles, 22 boxes). 15.0–15.5 s is unused, so no training frame is a neighbour of
  a test frame. **Caveat:** with 30 s there are only two motorbikes, so the test boxes show the same two scooters as the
  training boxes — but *close and large*, while in training they are *far and small*. The hard clip (another viewpoint,
  never used for training) is our truly unseen test.

## 3. Pipeline

| Stage | Method | Key settings | Why |
|---|---|---|---|
| Classical baseline | OpenCV MOG2 + morphology + contours + nearest-centroid tracker + line | history 300, varThreshold 32, min_area 300 px², ROI = road (y 470–800), margin 8 px, warm-up 2 s | no training: shows what "motion only" gives |
| Classical, tuned | same, **warm-up 8 s** | ignores the seconds where the camera still moves | tuned on the main clip only |
| Detector (pretrained) | YOLO11n, COCO weights (bicycle, motorcycle) | imgsz 1024, conf 0.1 | reference |
| Detector (fine-tuned) | YOLO11n fine-tuned on our frames (transfer learning from COCO) | 40 epochs, imgsz 1024, batch 8, RTX 3050 laptop GPU (4.6 min) | adapt to our camera and our two classes |
| Tracker | ByteTrack, BoT-SORT compared | track_high 0.5, track_low 0.1, new_track 0.6, track_buffer 30 (1 s), match 0.8 | one ID per vehicle → counted once |
| Measure | line crossing with hysteresis | each (ID, direction) once; class = majority vote over the track | |
| LLM baseline | Gemini `gemini-3-flash-preview` (free tier) | 1 frame/s with the red line drawn, 1 call per clip, 3 runs; variant 2 frames/s | same question to a general model (`gemini-2.5-flash` returned 404 for our key) |
| Bonus | YOLO11n-seg (pretrained) + ByteTrack; MOG2 vs segmentation masks | same line and tracker | a 3rd pipeline, and a measurement of *why* MOG2 fails |

## 4. Results

### Main clip — count per class and direction (`results/RESULTS_main.csv`, notebook 04)
Ground truth: bicycle 1 L→R, motorbike 2 L→R (3 L→R, 0 R→L).

| Method | bicycle L→R | bicycle R→L | motorbike L→R | motorbike R→L | total L→R | total R→L | abs err (per class) | abs err (total) | err % | time (s) | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Ground truth (hand)** | 1 | 0 | 2 | 0 | 3 | 0 | 0 | 0 | 0 | – | – |
| Classical MOG2 | – | – | – | – | 7 | 0 | – | 4 | 133 | 17.0 | 0 |
| Classical MOG2, warm-up 8 s | – | – | – | – | 5 | 0 | – | 2 | 67 | 16.9 | 0 |
| Pretrained YOLO11n + ByteTrack | 1 | 0 | 0 | 0 | 1 | 0 | 2 | 2 | 67 | 12.2 | 0 |
| Fine-tuned YOLO11n + ByteTrack | 0 | 0 | 1 | 0 | 1 | 0 | 2 | 2 | 67 | 20.2 | 0 |
| Fine-tuned YOLO11n + BoT-SORT | 0 | 0 | 1 | 0 | 1 | 0 | 2 | 2 | 67 | 16.4 | 0 |
| YOLO11n-seg + ByteTrack (bonus) | 1 | 0 | 0 | 0 | 1 | 0 | 2 | 2 | 67 | 18.6 | 0 |
| Gemini, run 0 (1 fps) | 1 | 1 | 1 | 2 | 2 | 3 | 4 | 4 | 133 | 15.0 | 0 $* |
| Gemini, run 1 (1 fps) | 0 | 1 | 0 | 2 | 0 | 3 | 6 | 6 | 200 | 12.4 | 0 $* |
| Gemini, run 2 (1 fps) | 0 | 2 | 0 | 2 | 0 | 4 | 7 | 7 | 233 | 25.1 | 0 $* |
| Gemini, 2 frames/s | 2 | 0 | 2 | 0 | 4 | 0 | 1 | 1 | 33 | 11.7 | 0 $* |

<!-- ✍️ TODO (next line): either fill the paid Gemini price from Google's pricing page, or delete the sentence in [ ]. -->
\* free tier; ~33,400 input tokens per 1-fps call (30 images). [Paid price: x $ per million input tokens → ≈ y $ per call.]
Times of the YOLO pipelines: whole 30 s clip (900 frames) on an RTX 3050 laptop GPU, i.e. 45–74 frames/s.

### Hard clip — everything unchanged (`results/RESULTS_hard.csv`)
Ground truth: bicycle 1 L→R, motorbike 1 L→R + 2 R→L (2 L→R, 2 R→L).

| Method | bicycle L→R | bicycle R→L | motorbike L→R | motorbike R→L | total L→R | total R→L | abs err (per class) | abs err (total) | err % | time (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| **Ground truth (hand)** | 1 | 0 | 1 | 2 | 2 | 2 | 0 | 0 | 0 | – |
| Classical MOG2 | – | – | – | – | 5 | 1 | – | 4 | 100 | 14.7 |
| Classical MOG2, warm-up 8 s | – | – | – | – | 1 | 0 | – | 3 | 75 | 14.7 |
| Pretrained YOLO11n + ByteTrack | 0 | 0 | 1 | 0 | 1 | 0 | 3 | 3 | 75 | 12.9 |
| Fine-tuned YOLO11n + ByteTrack | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 4 | 100 | 15.1 |
| Fine-tuned YOLO11n + BoT-SORT | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 4 | 100 | 16.0 |
| YOLO11n-seg + ByteTrack (bonus) | 0 | 0 | 1 | 0 | 1 | 0 | 3 | 3 | 75 | 18.0 |
| Gemini, run 0 | 3 | 6 | 3 | 2 | 6 | 8 | 10 | 10 | 250 | 64.1 |
| Gemini, run 1 | 1 | 0 | 1 | 0 | 2 | 0 | 2 | 2 | 50 | 37.7 |
| Gemini, run 2 | 1 | 0 | 1 | 1 | 2 | 1 | 1 | 1 | 25 | 13.8 |

### Detection, mAP (`results/detection_map.json`, notebook 03)
| Model | Test set | bicycle mAP50 | motorbike mAP50 | motorbike mAP50-95 |
|---|---|---|---|---|
| YOLO11n pretrained (COCO) | main, test frames 15.5–30 s | – (no bicycle box) | **0.748** | 0.228 |
| YOLO11n fine-tuned | main, test frames | – | **0.000** | 0.000 |
| YOLO11n pretrained | hard clip (300 frames) | 0.093 | 0.134 | 0.053 |
| YOLO11n fine-tuned | hard clip | 0.000 | 0.000 | 0.000 |

During training the fine-tuned model reached **mAP50 0.75 on the validation frames** (14.5–15.0 s, best epoch 31 of 40),
so it did learn the scooters as they look *in the training seconds*.

### Tracking, main clip (`results/tracking_scores_main.csv`)
| Pipeline | IDF1 | MOTA | ID switches | precision | recall |
|---|---|---|---|---|---|
| Fine-tuned + ByteTrack | 0.701 | 0.523 | 0 | 0.94 | 0.56 |
| Fine-tuned + BoT-SORT | 0.701 | 0.523 | 0 | 0.94 | 0.56 |
| Pretrained + ByteTrack | 0.191 | −0.053 | 0 | 0.41 | 0.12 |

`track_buffer` 5 / 30 / 120 frames gave identical results (IDF1 0.701, 0 switches): nothing is hidden long enough in
this clip for the buffer to matter. Hard clip, fine-tuned + ByteTrack: IDF1 0.0, recall 0.0 (no detection at all).

**Which number to trust for the question:** the count error against the hand count (tables above). mAP measures boxes
frame by frame and IDF1 identities over time; they explain the count error but are not the answer.

## 5. Error analysis
Frames with the detections drawn: `results/errors_main/`, `results/errors_hard/`; segmentation overlays `results/seg_overlay_*.jpg`.

| Error | Time | Method | Stage that fails | Why |
|---|---|---|---|---|
| 2 extra crossings | 3.1 s, 3.4 s | Classical | camera | the phone is still moving: the whole street becomes "foreground" (removed by the 8 s warm-up) |
| 1 blob for 3 vehicles | 15.3 s | Classical | detection (blob merge) | the bicycle and the two scooters pass together and merge into one blob → 2 missed |
| extra crossings | 19.0 s, 29.0 s | Classical | measure | cars: MOG2 cannot tell a car from a bike; their blobs are not even larger here, so size cannot separate them |
| extra crossings | 26.4 s, 26.7 s | Classical | camera / measure | the pedestrian walking in front of the camera |
| bicycle missed | 14.7 s | Fine-tuned | detection (class never seen) | no bicycle in our main-clip training data (lost annotation) → the fine-tuned model forgot bicycles |
| 2nd scooter missed | 15.0–15.5 s | Fine-tuned | detection | trained on small far scooters, does not fire on the large close ones (test mAP 0.000) |
| both scooters missed | 15.0–15.5 s | Pretrained | detection / tracking | low recall on the far, small scooters (recall 0.12), boxes too unstable to cross with one ID |
| right event, wrong class | 4.8 s (hard) | Segmentation | detection class | the bicycle is called "motorcycle" from this viewpoint |
| all 4 missed | hard clip | Fine-tuned | detection (domain shift) | other viewpoint: the fine-tuned model has only seen two scooters from one angle → no detection (hard mAP 0.000) |

**Why MOG2 fails, measured (bonus, `results/mog2_vs_segmentation.png`):** we compared MOG2's "moving" pixels with the
pixels that the segmentation model assigns to real objects (people, bicycles, cars, motorbikes) inside the ROI.
MOG2 precision (share of its moving pixels that lie on a real object) is **0.21 during the first 8 s** (camera moving),
**0.31 afterwards**, and 0.28 on average: about 70 % of what MOG2 calls motion is not an object.

### Hard-clip drop
- **Fine-tuned YOLO:** from 1 of 3 crossings (main) to **0 of 4** (hard); detection mAP falls to 0.000 for both classes,
  so **detection explains the whole drop**: trained on ~26 frames of two scooters from one angle, the model does not
  generalise to another viewpoint (overfitting + domain shift).
- **Pretrained YOLO:** detection mAP50 drops from 0.748 (main test) to 0.13 (hard) — the objects are smaller and seen
  from another side — and it counts 1 of 4.
- **Classical:** 4 errors in both clips: its failures (camera motion, merged blobs, cars) do not depend on the viewpoint.
- **Gemini:** 1 to 10 errors across three identical runs: not repeatable.

## 6. Limits
- 30-second clips: 3 and 4 crossings; one mistake changes the error by 25–33 %; all metrics are very uncertain.
- The bicycle annotation of the main clip was lost, so the fine-tuned detector never saw a bicycle.
- Test frames of the main clip show the same two scooters as the training frames (time split inside 30 s).
- The tracking evaluation (IDF1, MOTA) uses the main clip, whose first 14.5 s were also training frames for the
  fine-tuned detector → its IDF1 of 0.70 is optimistic; the missing bicycle track also counts the pretrained model's
  correct bicycle boxes as false positives.
- Hand-held camera (moves at the start), pedestrian in front of the lens at ~26 s.
- Scooters merged with motorcycles (not separable at this resolution).
- Tracker settings chosen and scored on the same clip.
- LLM: sees 1 frame per second, guesses what happens between frames, and changes its answer between runs.
- Hand-count time of the first hard-clip motorbike: 0.0 s by hand, 0.53 s from the tracks (same vehicle).

## 7. Conclusion
On these 30-second clips **no method is reliable**. The **pretrained YOLO** (with or without segmentation) is the most
honest detector — its mAP on our test frames is 0.748 and it finds the right event with the right class (the bicycle) —
while **fine-tuning on ~26 frames of two scooters made the detector worse** on unseen sizes and viewpoints. MOG2 counts
anything that moves (camera shake, cars, people). Gemini is cheap and needs no setup, but at 1 frame/s it confuses the
direction and is not repeatable; at 2 frames/s it was the closest to the truth on the main clip (error 1).
With more footage (more vehicles, both directions, several viewpoints) fine-tuning would have data to learn from.

<!-- ✍️ TODO: rewrite this section in your own words: what the AI tools did, and what you decided and did yourselves. -->
## 8. How we used generative AI
- We used ChatGPT and Claude to [write a first version of `src/cvproject.py` and the notebooks, plan the steps, debug
  errors (Colab/Kaggle paths, Gemini 503 errors) and draft this README].
- We decided / did ourselves: [the scene and question, filming, the hand counts, all CVAT annotations, checking every
  result frame by frame, the choice of settings, ...].
- AI did **not** produce any result: every number comes from running the notebooks on our data.
- Both members re-ran the notebooks and can explain every stage.

## 9. Live demo
`scripts/live_demo.py` runs the full pipeline on a clip and shows boxes, track IDs, the red line and the running count:
`python scripts/live_demo.py --video data/main.mp4` (pretrained YOLO11n) or add `--weights work/best_n.pt` (fine-tuned).
Settings can be changed live for "predict before running": `--conf`, `--imgsz`, `--tracker botsort`, `--track-buffer`.

## 10. How to run
- **Locally (what we used for 03–05):** Python 3.11, `pip install -r requirements.txt` plus PyTorch with CUDA
  (`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`); videos in `data/`;
  run `notebooks/01` → `05` in Jupyter. Outputs go to `work/` (copied to `results/`).
- **Google Colab (what we used for 01–02):** the same notebooks; put the project in `My Drive/cv-scene-project`;
  notebook 02 needs a `GEMINI_API_KEY` Colab secret.
- Layout: `src/cvproject.py` (all shared functions), `notebooks/` (01–05; `_old_long_clip/` = earlier version for long
  clips, not used), `annotations/`, `ground_truth/`, `results/`, `settings.json` (line, ROI, splits, settings used).
