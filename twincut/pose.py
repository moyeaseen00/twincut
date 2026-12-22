"""Does the remake do the same ACTION as the reference, frame by frame? (needs the [pose] extra: mediapipe)

Box, size and face checks can all pass while the action is different (in one of our remakes the actor tossed
an armful overhead where the reference swung it sideways). This compares the SHAPE of each person's pose,
not size or place:
  - angle of each upper arm and forearm, torso lean and head tilt (image plane, degrees)
  - contact: each wrist's distance to the OTHER person's neck, in that person's shoulder widths
People are matched reference <-> remake by their left-to-right order. A frame fails when the median angle
difference over the visible limbs is over `ang` degrees, or a contact the reference has (< 0.8 shoulder
widths) is missing in ours (> 1.6). Runs of 3+ failing frames count; single frames are pose noise.
Both videos must have the same frame rate and start together (frames are paired by index).
"""
import json
import os

import cv2
import numpy as np

from .faces import model_path
from .media import probe

L = dict(nose=0, ls=11, rs=12, le=13, re=14, lw=15, rw=16, lh=23, rh=24)
SEGS = [("ls", "le"), ("le", "lw"), ("rs", "re"), ("re", "rw")]


def _detector():
    try:
        import mediapipe as mp
    except ImportError as e:
        raise SystemExit('twincut pose needs mediapipe: pip install "twincut[pose] @ git+https://github.com/moyeaseen00/twincut"') from e
    o = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path("pose_landmarker_full.task")),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_poses=3,
        min_pose_detection_confidence=0.4, min_pose_presence_confidence=0.4)
    return mp, mp.tasks.vision.PoseLandmarker.create_from_options(o)


def _people(mp, det, frame):
    h, w = frame.shape[:2]
    img = cv2.resize(frame, (720, int(h * 720 / w))) if w > 720 else frame
    r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    out = [{k: (lm[i].x, lm[i].y * h / w, lm[i].visibility) for k, i in L.items()} for lm in r.pose_landmarks]
    out.sort(key=lambda P: (P["ls"][0] + P["rs"][0]) / 2)
    return out


def _ang(a, b):
    return np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0]))


def features(P):
    """Limb, torso and head angles of one person (keys only for joints that are clearly visible)."""
    f = {}
    for a, b in SEGS:
        if min(P[a][2], P[b][2]) > 0.5:
            f[a + b] = _ang(P[a], P[b])
    sm = ((P["ls"][0] + P["rs"][0]) / 2, (P["ls"][1] + P["rs"][1]) / 2)
    if min(P["lh"][2], P["rh"][2], P["ls"][2], P["rs"][2]) > 0.5:
        f["torso"] = _ang(((P["lh"][0] + P["rh"][0]) / 2, (P["lh"][1] + P["rh"][1]) / 2), sm)
    if P["nose"][2] > 0.5 and min(P["ls"][2], P["rs"][2]) > 0.5:
        f["head"] = _ang(sm, P["nose"])
    return f


def contacts(ps):
    """Wrist of person i -> neck of person j, in j's shoulder widths."""
    c = {}
    for i, A in enumerate(ps):
        for j, B in enumerate(ps):
            if i == j:
                continue
            sw = max(1e-3, np.hypot(B["ls"][0] - B["rs"][0], B["ls"][1] - B["rs"][1]))
            neck = ((B["ls"][0] + B["rs"][0]) / 2, (B["ls"][1] + B["rs"][1]) / 2)
            for wk in ("lw", "rw"):
                if A[wk][2] > 0.5:
                    d = np.hypot(A[wk][0] - neck[0], A[wk][1] - neck[1]) / sw
                    c[f"{i}->{j}"] = min(c.get(f"{i}->{j}", 99), d)
    return c


def angle_diff(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def _draw(img, ps):
    im = cv2.resize(img, (360, int(img.shape[0] * 360 / img.shape[1])))
    for col, P in zip([(0, 255, 255), (255, 0, 255), (0, 255, 0)], ps):
        for a, b in SEGS + [("ls", "rs"), ("ls", "lh"), ("rs", "rh")]:
            if min(P[a][2], P[b][2]) > 0.5:
                cv2.line(im, (int(P[a][0] * 360), int(P[a][1] * 360)), (int(P[b][0] * 360), int(P[b][1] * 360)), col, 2)
    return im


def run(ref, ours, out="twincut_pose", ang=40.0):
    if abs((probe(ref)["fps"] or 0) - (probe(ours)["fps"] or 0)) > 0.3:
        raise SystemExit("twincut pose pairs frames by index: both videos need the same frame rate (retime first)")
    os.makedirs(out, exist_ok=True)
    mp, det = _detector()
    ca, cb = cv2.VideoCapture(ref), cv2.VideoCapture(ours)
    fps = ca.get(cv2.CAP_PROP_FPS) or 30
    try:
        return _loop(ca, cb, mp, det, fps, out, ang)
    finally:
        det.close()


def _loop(ca, cb, mp, det, fps, out, ang):
    rows, keep, i = [], {}, 0
    while True:
        oka, fa = ca.read()
        okb, fb = cb.read()
        if not (oka and okb):
            break
        pa, pb = _people(mp, det, fa), _people(mp, det, fb)
        diffs = []
        for k in range(min(len(pa), len(pb))):
            xa, xb = features(pa[k]), features(pb[k])
            diffs += [angle_diff(xa[key], xb[key]) for key in xa if key in xb]
        cr, co = contacts(pa), contacts(pb)
        miss = [k for k, v in cr.items() if v < 0.8 and co.get(k, 99) > 1.6]
        med = round(float(np.median(diffs)), 1) if diffs else None
        row = dict(f=i, t=round(i / fps, 3), n_ref=len(pa), n_ours=len(pb), ang_med=med, contact_missing=miss,
                   fail=bool((med is not None and med > ang) or miss), headcount=len(pa) != len(pb))
        rows.append(row)
        if row["fail"]:
            keep[i] = (fa, fb, pa, pb)
        i += 1
    runs = []
    for r in rows:
        if r["fail"]:
            if runs and r["f"] - runs[-1][-1] <= 1:
                runs[-1].append(r["f"])
            else:
                runs.append([r["f"]])
    real = [x for x in runs if len(x) >= 3]
    for n, rr in enumerate(real):
        tiles = [np.hstack([_draw(keep[f][0], keep[f][2]), _draw(keep[f][1], keep[f][3])]) for f in rr[::max(1, len(rr) // 6)][:6]]
        h = min(t.shape[0] for t in tiles)
        cv2.imwrite(os.path.join(out, f"pose_pairs_{n:02d}.jpg"), np.vstack([t[:h] for t in tiles]))
    meds = [r["ang_med"] for r in rows if r["ang_med"] is not None]
    rep = dict(frames=len(rows), ang_threshold=ang, ang_median_all=round(float(np.median(meds)), 1) if meds else None,
               fail_runs=[dict(start=rows[x[0]]["t"], end=rows[x[-1]]["t"], frames=len(x)) for x in real],
               spike_frames=[x[0] for x in runs if len(x) < 3],
               headcount_differs_at=[r["t"] for r in rows if r["headcount"]][:200], per_frame=rows)
    json.dump(rep, open(os.path.join(out, "pose.json"), "w"), indent=0)
    return rep
