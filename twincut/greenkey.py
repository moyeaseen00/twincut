"""Green-screen key for presenter clips: writes RGBA PNG frames.
greenness = G - max(R, B); alpha = 1 - (greenness - 12) / 40; spill removed by capping G at max(R, B) + 4."""
import os

import cv2
import numpy as np

from .media import iter_frames


def key_frame(f, low=12, width=40):
    b, g, r = [f[..., i].astype(np.float32) for i in range(3)]
    gx = g - np.maximum(r, b)
    a = cv2.GaussianBlur(np.clip(1 - (gx - low) / width, 0, 1), (0, 0), 0.8)
    g2 = np.minimum(g, np.maximum(r, b) + 4)
    return np.dstack([b, g2, r, a * 255]).clip(0, 255).astype(np.uint8)


def key_video(src, out_dir, low=12, width=40):
    os.makedirs(out_dir, exist_ok=True)
    n = 0
    for i, _, f in iter_frames(src):
        cv2.imwrite(os.path.join(out_dir, f"f{i:05d}.png"), key_frame(f, low, width))
        n += 1
    return n
