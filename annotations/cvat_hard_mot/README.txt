MOT 1.1 ground truth rebuilt from the CVAT YOLO 1.1 export of our tracks (the free CVAT plan export limit was reached).
CVAT tracks are interpolated, so every annotated object has a box on every frame; boxes of the same class are linked
frame to frame by IoU > 0.3 to recover the track IDs. Columns: frame(1-based),id,x,y,w,h,not_ignored,class(1=bicycle,2=motorbike),visibility.
