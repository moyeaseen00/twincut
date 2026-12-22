"""Faces: detection (OpenCV YuNet) and identity (OpenCV SFace), both small CPU models from Hugging Face.

Identity scores are cosine similarities of SFace embeddings. Rough guide from our tests (phone footage, 720p):
same person, frontal: 0.75-0.95; same person, turned or looking down: 0.3-0.6; different people: usually < 0.35.
Treat the number as a flag for a human check, never as proof.
"""
import os
import urllib.request

import cv2
import numpy as np

from .media import iter_frames, probe

MODEL_DIR = os.environ.get("TWINCUT_MODELS", os.path.join(os.path.expanduser("~"), ".cache", "twincut"))
MODELS = {
    "face_detection_yunet_2023mar.onnx":
        "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx":
        "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx",
    # MediaPipe models for `twincut pose` and `twincut lipsync` (Apache-2.0)
    "pose_landmarker_full.task":
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "face_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
}


def model_path(name):
    p = os.path.join(MODEL_DIR, name)
    if not os.path.exists(p) or os.path.getsize(p) < 100_000:
        os.makedirs(MODEL_DIR, exist_ok=True)
        print(f"downloading {name} ...")
        urllib.request.urlretrieve(MODELS[name], p)
    return p


_DET = _REC = None


def detector():
    global _DET
    if _DET is None:
        _DET = cv2.FaceDetectorYN.create(model_path("face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.6)
    return _DET


def recognizer():
    global _REC
    if _REC is None:
        _REC = cv2.FaceRecognizerSF.create(model_path("face_recognition_sface_2021dec.onnx"), "")
    return _REC


def detect(img, min_size=24, max_side=1280):
    """All faces as YuNet rows [x, y, w, h, 5 landmarks (10 values), confidence], largest first, in the
    coordinates of `img`. Big photos are searched at max_side pixels (YuNet misses large faces at full 2K-4K)."""
    d = detector()
    s = min(1.0, max_side / max(img.shape[:2]))
    small = img if s == 1.0 else cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    d.setInputSize((small.shape[1], small.shape[0]))
    _, f = d.detect(small)
    if f is None:
        return []
    f = f.copy()
    f[:, :14] /= s
    return sorted([r for r in f if min(r[2], r[3]) >= min_size], key=lambda r: -r[2] * r[3])


def embed(img, face=None):
    """Unit-length identity vector of the largest face (or of `face`), or None."""
    if face is None:
        fs = detect(img)
        if not fs:
            return None
        face = fs[0]
    e = recognizer().feature(recognizer().alignCrop(img, face))[0]
    return e / np.linalg.norm(e)


def _images_and_frames(paths, every=0.2):
    for p in paths:
        if p.lower().endswith((".mp4", ".mov", ".webm", ".mkv", ".avi")):
            fps = probe(p)["fps"] or 30
            for _, t, f in iter_frames(p, step=max(1, int(round(fps * every)))):
                yield f"{p}@{t:.2f}s", f
        else:
            im = cv2.imread(p)
            if im is not None:
                yield p, im


def baseline(paths, out):
    """Average identity of one person from their own photos/videos. Saves a .npy file."""
    es = [e for _, im in _images_and_frames(paths) if (e := embed(im)) is not None]
    if not es:
        raise SystemExit("no face found in the given files")
    m = np.mean(es, axis=0)
    np.save(out, m / np.linalg.norm(m))
    return len(es)


def load_identity(path_or_img):
    """A .npy baseline, or an image/video to average on the fly."""
    if path_or_img.endswith(".npy"):
        return np.load(path_or_img)
    es = [e for _, im in _images_and_frames([path_or_img]) if (e := embed(im)) is not None]
    if not es:
        raise SystemExit(f"no face in {path_or_img}")
    m = np.mean(es, axis=0)
    return m / np.linalg.norm(m)


def scan(video, identity, other=None, pass_at=0.6, check_at=0.4):
    """Score the largest face on EVERY frame against `identity` (and optionally against `other`, e.g. the
    reference actor). Verdict per frame: PASS, CHECK (look at it), FAIL, NOFACE, or OTHER (closer to `other`)."""
    me = load_identity(identity)
    ot = load_identity(other) if other else None
    rows = []
    for i, t, f in iter_frames(video):
        fs = detect(f)
        if not fs:
            rows.append(dict(frame=i, t=round(t, 3), verdict="NOFACE"))
            continue
        e = embed(f, fs[0])
        s = float(e @ me)
        so = float(e @ ot) if ot is not None else None
        if so is not None and so > s and so >= check_at:
            v = "OTHER"
        elif s >= pass_at:
            v = "PASS"
        elif s >= check_at or float(fs[0][14]) < 0.7:
            v = "CHECK"
        else:
            v = "FAIL"
        rows.append(dict(frame=i, t=round(t, 3), score=round(s, 3),
                         other=None if so is None else round(so, 3), verdict=v))
    counts = {k: sum(r["verdict"] == k for r in rows) for k in ("PASS", "CHECK", "FAIL", "NOFACE", "OTHER")}
    scored = [r["score"] for r in rows if "score" in r]
    return dict(video=video, frames=len(rows), counts=counts,
                median=round(float(np.median(scored)), 3) if scored else None,
                runs=_runs(rows, ("FAIL", "OTHER", "CHECK")), per_frame=rows)


def _runs(rows, bad):
    out, cur = [], None
    for r in rows:
        if r["verdict"] in bad:
            if cur and r["frame"] - cur[1] <= 2:
                cur[1] = r["frame"]; cur[3] = r["t"]
            else:
                cur = [r["frame"], r["frame"], r["t"], r["t"]]
                out.append(cur)
    return [dict(from_s=a[2], to_s=a[3], frames=a[1] - a[0] + 1) for a in out]


def jitter(ours, source, factor=1.6, margin=2.0):
    """Face-region change from frame to frame in OURS vs SOURCE (same length, same timing).
    A frame fails when ours changes more than factor * source + margin: the face 'shakes' although each frame
    may look fine on its own (typical after per-frame image edits)."""
    A = list(iter_frames(source))
    B = list(iter_frames(ours, size=(A[0][2].shape[1], A[0][2].shape[0])))
    n = min(len(A), len(B))
    res, box = [], None
    for i in range(1, n):
        fs = detect(A[i][2])
        if fs:
            x, y, w, h = [max(0, int(v)) for v in fs[0][:4]]
            box = (x, y, w, h)
        if box is None:
            continue
        x, y, w, h = box

        def d(p, q):
            return float(np.abs(cv2.cvtColor(p[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY).astype(np.float32) -
                                cv2.cvtColor(q[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY).astype(np.float32)).mean())
        res.append((i, A[i][1], d(A[i - 1][2], A[i][2]), d(B[i - 1][2], B[i][2])))
    bad = [dict(frame=i, t=round(t, 3), source=round(a, 1), ours=round(b, 1)) for i, t, a, b in res if b > a * factor + margin]
    src = sum(r[2] for r in res)
    return dict(frames_measured=len(res), shaking_frames=len(bad),
                ratio_ours_to_source=round(sum(r[3] for r in res) / max(src, 1e-9), 2), frames=bad)


def face_boxes(video, size=None, step=1):
    """Largest face box (x, y, w, h) and the face count per frame."""
    out = []
    for i, t, f in iter_frames(video, size=size, step=step):
        fs = detect(f)
        out.append((i, t, None if not fs else tuple(int(v) for v in fs[0][:4]), len(fs)))
    return out
