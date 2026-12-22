"""Find repeated frames and save only the unique ones.

Many AI video models render at 24 fps and the file is padded to 30 fps by repeating every 5th frame (the
position of the repeat can differ from clip to clip). Retiming or blending such a clip with the repeats left
in gives a jerky camera. Remove them first, then retime (`twincut retime`).
"""
import json
import os

import cv2
import numpy as np

from .media import iter_frames


def repeats(diffs, ratio=0.15):
    """Indexes of frames that repeat the frame before: change under `ratio` x the median change.
    `diffs[k]` is the change from frame k to frame k+1."""
    d = np.asarray(diffs, float)
    if not len(d):
        return []
    med = float(np.median(d))
    if med <= 0:
        return []
    return [int(k) + 1 for k in np.where(d < ratio * med)[0]]


def run(video, out):
    os.makedirs(os.path.join(out, "unique"), exist_ok=True)
    diffs, prev, frames = [], None, []
    for i, t, f in iter_frames(video):
        s = cv2.resize(f, (90, int(90 * f.shape[0] / f.shape[1])), interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev is not None:
            diffs.append(float(np.abs(s - prev).mean()))
        prev = s
        frames.append(t)
    dup = set(repeats(diffs))
    k = 0
    for i, t, f in iter_frames(video):
        if i not in dup:
            cv2.imwrite(os.path.join(out, "unique", f"{k:05d}.png"), f)
            k += 1
    rep = dict(frames=len(frames), repeats=sorted(dup), unique=k,
               repeat_phase_mod5=sorted({i % 5 for i in dup}),
               unique_times=[round(frames[i], 4) for i in range(len(frames)) if i not in dup])
    json.dump(rep, open(os.path.join(out, "dedup.json"), "w"), indent=1)
    return {k_: v for k_, v in rep.items() if k_ != "unique_times"}
