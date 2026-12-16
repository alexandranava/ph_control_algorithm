import cv2
import numpy as np
import tifffile

path = "/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Data/Device Dynamics/Camera Videos/30s/30s.mov"

cap = cv2.VideoCapture(path)

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

frames = []

# First 5 and last 5 frames
frame_indices = list(range(5)) + list(range(total_frames - 5, total_frames))

for i in frame_indices:
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)

    ret, frame = cap.read()

    if ret:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

cap.release()

stack = np.stack(frames)

tifffile.imwrite(
    path.replace('.mov', '_first_last.tiff'),
    stack,
    imagej=True,
    photometric="rgb"
)