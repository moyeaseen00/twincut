"""Put a generated take back on the reference's clock, frame by frame.

AI video models drift in time inside a shot (up to ~0.3 s ahead or behind) and often output 24 fps. One speed factor
per shot is not enough. For every reference frame we pick the generated frame that shows the same pose:
DTW on 'people only' features (each frame minus the shot's median background, edge strength, low resolution),
kept monotonic and inside a band around the straight-line guess. No new frames are invented.
"""
import json
import os
import subprocess

import cv2
import numpy as np

from .media import iter_frames, probe


def _features(frames):
    g = np.stack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (72, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
                  for f in frames])
    g = np.abs(g - np.median(g, 0))
    g = np.stack([cv2.GaussianBlur(x, (0, 0), 2) for x in g])
    e = np.stack([np.hypot(cv2.Sobel(x, cv2.CV_32F, 1, 0), cv2.Sobel(x, cv2.CV_32F, 0, 1)) for x in g])
    F = e.reshape(len(e), -1)
    return (F - F.mean(1, keepdims=True)) / (F.std(1, keepdims=True) + 1e-6)


def match(ref, take, start=0.0, end=None, slow=1.0, band_s=0.25):
    """Map each reference frame in [start, end) to a frame of `take`.
    `slow`: if the reference segment was slowed down before generation (e.g. 2.0 for a 2x slower input clip,
    used to reach a model's minimum length), give that factor here."""
    import librosa
    ti = probe(take)
    R = [(i, t, f) for i, t, f in iter_frames(ref) if t >= start - 1e-6 and (end is None or t < end - 1e-6)]
    G = [f for _, _, f in iter_frames(take, size=(R[0][2].shape[1], R[0][2].shape[0]))]
    if not R or not G:
        raise SystemExit("empty segment or take")
    Fr, Fg = _features([f for _, _, f in R]), _features(G)
    C = 1 - (Fr @ Fg.T) / Fr.shape[1]
    tfps = ti["fps"] or 24
    lin = np.array([min(len(G) - 1, round((t - R[0][1]) * slow * tfps)) for _, t, _ in R])
    band = max(2, int(band_s * slow * tfps))
    for k in range(len(R)):
        C[k, :max(0, lin[k] - band)] += 10
        C[k, lin[k] + band + 1:] += 10
    _, wp = librosa.sequence.dtw(C=C)
    cand = {}
    for i, j in wp[::-1]:
        cand.setdefault(int(i), []).append(int(j))
    pick, last = [], -1
    for k in range(len(R)):
        c = [j for j in cand.get(k, []) if j > last] or [min(len(G) - 1, last + 1)]
        j = min(c, key=lambda j: C[k, j])
        pick.append(j)
        last = j
    dev = [(pick[k] - lin[k]) / tfps / slow for k in range(len(R))]
    return dict(ref=ref, take=take, ref_frames=[i for i, _, _ in R], ref_times=[round(t, 4) for _, t, _ in R],
                take_frames=pick, slow=slow, max_shift_s=round(float(np.max(np.abs(dev))), 3),
                median_cost=round(float(np.median([C[k, pick[k]] for k in range(len(R))])), 3))


def render(mapping, out_mp4, fps=None):
    """Write the take re-timed to the reference: one picked take frame per reference frame, at the reference fps."""
    ri = probe(mapping["ref"])
    fps = fps or ri["fps"]
    G = {}
    want = set(mapping["take_frames"])
    for i, _, f in iter_frames(mapping["take"]):
        if i in want:
            G[i] = f
    h, w = next(iter(G.values())).shape[:2]
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps),
                          "-i", "-", "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p", out_mp4],
                         stdin=subprocess.PIPE)
    for j in mapping["take_frames"]:
        p.stdin.write(G[j].tobytes())
    p.stdin.close()
    p.wait()


def pair_grid(mapping, out_jpg, per_row=6, cell_w=144):
    """Reference frame | matched take frame, for every mapped frame, in one sheet to check by eye."""
    want_r, want_t = set(mapping["ref_frames"]), set(mapping["take_frames"])
    R = {i: f for i, _, f in iter_frames(mapping["ref"]) if i in want_r}
    T = {i: f for i, _, f in iter_frames(mapping["take"]) if i in want_t}
    first = R[mapping["ref_frames"][0]]
    ch = int(cell_w * first.shape[0] / first.shape[1])
    cells = []
    for r, t in zip(mapping["ref_frames"], mapping["take_frames"]):
        c = np.hstack([cv2.resize(R[r], (cell_w, ch)), cv2.resize(T[t], (cell_w, ch))])
        cv2.putText(c, f"f{r}", (4, ch - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cells.append(c)
    while len(cells) % per_row:
        cells.append(np.zeros_like(cells[0]))
    cv2.imwrite(out_jpg, np.vstack([np.hstack(cells[i:i + per_row]) for i in range(0, len(cells), per_row)]),
                [cv2.IMWRITE_JPEG_QUALITY, 82])


def run(ref, take, out_dir, start=0.0, end=None, slow=1.0):
    os.makedirs(out_dir, exist_ok=True)
    m = match(ref, take, start, end, slow)
    json.dump(m, open(os.path.join(out_dir, "mapping.json"), "w"))
    render(m, os.path.join(out_dir, "retimed.mp4"))
    pair_grid(m, os.path.join(out_dir, "pairs.jpg"))
    return dict(frames=len(m["ref_frames"]), max_shift_s=m["max_shift_s"], median_cost=m["median_cost"],
                retimed=os.path.join(out_dir, "retimed.mp4"), pairs=os.path.join(out_dir, "pairs.jpg"))
