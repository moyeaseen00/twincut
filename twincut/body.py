"""Full-body person swap check: does the new person keep THEIR OWN build, or the reference actor's? (needs [pose])

A face swap alone is not a person swap. AI video models often copy the reference actor's body (width,
shoulders, hair outline) under the new face. This measures, per frame, chest width (the person mask cut
through the body centre, half a shoulder-width below the shoulders) divided by face width, for:
  - your person, on an approved photo of them (the target)
  - the reference actor, on the reference frame
  - your remake, on the frame at the same index
A frame where the remake measures closer to the reference actor than to your person is listed. Frames where an
arm crosses the body or the face is cut by the frame edge measure the arm, not the body: look at every listed
frame yourself before calling it a fail. Example from one of our remakes: target 2.99, remake median 2.91,
reference actor 4.21 -> the remake kept the new person's slim build.
"""
import cv2
import numpy as np

from . import faces
from .faces import model_path
from .media import iter_frames


def _pose_seg():
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
    except ImportError as e:
        raise SystemExit('twincut body needs mediapipe: pip install "twincut[pose] @ git+https://github.com/moyeaseen00/twincut"') from e
    pl = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path("pose_landmarker_full.task")),
        num_poses=1, output_segmentation_masks=True))
    return mp, pl


def chest_to_face(img, mp, pl):
    """Chest width / face width for the main person in `img`, or None when it can't be measured."""
    h, w = img.shape[:2]
    g = cv2.resize(img, (540, int(540 * h / w)))
    fs = faces.detect(g)
    if not fs:
        return None
    fw = fs[0][2]
    r = pl.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(g, cv2.COLOR_BGR2RGB)))
    if not r.pose_landmarks or not r.segmentation_masks:
        return None
    L = r.pose_landmarks[0]
    a, b = L[11], L[12]
    if min(a.visibility, b.visibility) < 0.6:
        return None
    sw = np.hypot((a.x - b.x) * g.shape[1], (a.y - b.y) * g.shape[0])
    M = r.segmentation_masks[0].numpy_view() > 0.5
    y = int((a.y + b.y) / 2 * g.shape[0] + 0.5 * sw)
    if y >= g.shape[0]:
        return None
    cx = int((a.x + b.x) / 2 * g.shape[1])
    row = M[y]
    if not row[min(max(cx, 0), len(row) - 1)]:
        return None
    left = right = min(max(cx, 0), len(row) - 1)
    while left > 0 and row[left - 1]:          # contiguous run through the body centre = chest (arms that leave
        left -= 1                              # the body are excluded)
    while right < len(row) - 1 and row[right + 1]:
        right += 1
    return float((right - left) / max(fw, 1))


def run(remake, reference, person_photo, step=6):
    mp, pl = _pose_seg()
    try:
        return _run(remake, reference, person_photo, step, mp, pl)
    finally:
        pl.close()


def _run(remake, reference, person_photo, step, mp, pl):
    img = cv2.imread(person_photo)
    target = chest_to_face(img, mp, pl) if img is not None else None
    if target is None:
        raise SystemExit("could not measure the person photo: use a photo that shows the face AND both shoulders clearly")
    refs = {i: f for i, _, f in iter_frames(reference, step=step)}
    rows = []
    for i, t, f in iter_frames(remake, step=step):
        if i not in refs:
            continue
        o, r = chest_to_face(f, mp, pl), chest_to_face(refs[i], mp, pl)
        if o is None or r is None:
            continue
        rows.append(dict(frame=i, t=round(t, 2), ours=round(o, 2), reference_actor=round(r, 2),
                         closer_to_actor=bool(abs(o - r) < abs(o - target))))
    O = np.array([x["ours"] for x in rows]) if rows else np.zeros(0)
    R = np.array([x["reference_actor"] for x in rows]) if rows else np.zeros(0)
    return dict(target=round(target, 2), frames_measured=len(rows),
                ours_median=round(float(np.median(O)), 2) if len(O) else None,
                reference_actor_median=round(float(np.median(R)), 2) if len(R) else None,
                look_at_frames=[x["frame"] for x in rows if x["closer_to_actor"]], per_frame=rows)
