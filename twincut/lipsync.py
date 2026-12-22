"""Does a lip-synced face look real, or like a mouth pasted onto a face? (needs the [pose] extra: mediapipe)

Lip-sync models change the mouth. Viewers notice when the rest of the lower face does not follow: the chin
keeps moving to the OLD words, or the mouth area jerks and its skin "swims" on its own. A lip-sync result
can have perfect audio sync and still look wrong for these reasons. Four numbers, all compared with a REAL
clip of the same person (a different clip of them simply talking):

  jaw_r          when the lips part, does the chin drop with them? correlation of chin and lip opening
                 after removing slow head motion (real talking: about 0.5)
  mouth_jitter   frame-to-frame jumps of the mouth centre on the face, % of the eye distance
  ring_jerk      jerk of the motion of the chin/jaw/cheek ring with the head held still
  skin_swim      how much the skin inside that ring moves against itself (texture "boiling")

Rules (PASS when all hold): jaw_r >= real - 0.15, mouth_jitter <= 1.25x real, ring_jerk <= 1.25x real,
skin_swim <= 1.10x real. These limits come from one person's footage where viewers saw the problems; treat
them as a starting point, and always watch the mouth yourself.
"""
import cv2
import numpy as np

from .faces import model_path

RIGID = [33, 133, 362, 263, 168, 6, 197, 195, 10, 151, 9, 8, 234, 454]
JAW = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]


def _landmarker():
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
    except ImportError as e:
        raise SystemExit('twincut lipsync needs mediapipe: pip install "twincut[pose] @ git+https://github.com/moyeaseen00/twincut"') from e
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path("face_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO, num_faces=1))
    return mp, lm


def measure(path, skip=0.0):
    """All four numbers for one video, in one pass. `skip`: ignore the first seconds."""
    mp, lm = _landmarker()
    c = cv2.VideoCapture(path)
    fps = c.get(cv2.CAP_PROP_FPS) or 30
    i, ref, s, prev = 0, None, 1.0, None
    jaw, mouth, mpos, vec, mag = [], [], [], [], []
    while True:
        ok, f = c.read()
        if not ok:
            break
        r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), int(i * 1000 / fps))
        t = i / fps
        i += 1
        if not r.face_landmarks or t < skip:
            prev = None
            continue
        P = np.array([[q.x * f.shape[1], q.y * f.shape[0]] for q in r.face_landmarks[0]], np.float32)
        h = np.linalg.norm(P[10] - P[152])
        jaw.append(np.linalg.norm(P[1] - P[152]) / h)
        mouth.append(np.linalg.norm(P[13] - P[14]) / h)
        ex = P[263] - P[33]
        d = np.linalg.norm(ex)
        ux = ex / d
        uy = np.array([-ux[1], ux[0]])
        mc = (P[61] + P[291]) / 2 - P[1]
        mpos.append([mc @ ux / d, mc @ uy / d])
        # head held still: warp the face onto the first frame's rigid points, then flow in the jaw ring
        if ref is None:
            ref = P[RIGID]
            s = 256.0 / max(1.0, P[:, 0].max() - P[:, 0].min())
        M, _ = cv2.estimateAffinePartial2D(P[RIGID], ref, method=cv2.LMEDS)
        if M is None:
            prev = None
            continue
        M = M * s
        W = H = int(1.4 * 256)
        M[:, 2] += [W / 2 - ref[:, 0].mean() * s, H * 0.35 - ref[:, 1].mean() * s]
        g = cv2.cvtColor(cv2.warpAffine(f, M, (W, H), flags=cv2.INTER_CUBIC), cv2.COLOR_BGR2GRAY)
        Pw = cv2.transform(P[None], M)[0]
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.int32(np.r_[Pw[JAW], Pw[[1]]])], 1)
        cv2.fillPoly(m, [np.int32(Pw[LIPS])], 0)
        m = cv2.erode(m, np.ones((5, 5), np.uint8))
        m[:max(0, int(Pw[1, 1])), :] = 0
        if prev is not None:
            fl = cv2.calcOpticalFlowFarneback(prev[0], g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mm = (m > 0) & (prev[1] > 0)
            if mm.sum() > 200:
                vec.append(fl[mm].mean(0))
                mag.append(float(np.linalg.norm(fl[mm] - fl[mm].mean(0), axis=1).mean()))
        prev = (g, m)
    lm.close()
    out = dict(frames=len(jaw))
    if len(jaw) >= 15:
        k = 9   # remove slow head-pose drift (~0.3 s) so only the talking motion is compared
        hp = lambda x: np.asarray(x) - np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, mode="valid")
        out["jaw_r"] = round(float(np.corrcoef(hp(jaw), hp(mouth))[0, 1]), 3)
    mp_ = np.array(mpos)
    if len(mp_) >= 5:
        out["mouth_jitter"] = round(float(np.median(np.linalg.norm(mp_[2:] - 2 * mp_[1:-1] + mp_[:-2], axis=1)) * 100), 3)
    v = np.array(vec)
    if len(v) >= 5:
        out["ring_jerk"] = round(float(np.median(np.linalg.norm(v[2:] - 2 * v[1:-1] + v[:-2], axis=1))), 3)
        out["skin_swim"] = round(float(np.median(mag)), 3)
    return out


def check(ours, real, skip=0.0):
    o, r = measure(ours, skip), measure(real)
    checks = []

    def add(name, ok, value, rule):
        checks.append(dict(check=name, status="PASS" if ok else "FAIL", value=value, rule=rule))

    def have(k):
        return k in o and k in r
    if have("jaw_r"):
        add("jaw moves with the mouth", o["jaw_r"] >= r["jaw_r"] - 0.15, f'r ours {o["jaw_r"]:+.2f} vs real {r["jaw_r"]:+.2f}', ">= real - 0.15")
    for k, name, lim in (("mouth_jitter", "mouth steady on the face", 1.25), ("ring_jerk", "lower face steady", 1.25),
                         ("skin_swim", "skin not swimming", 1.10)):
        if have(k):
            x = o[k] / max(r[k], 1e-6)
            add(name, x <= lim, f"ours {o[k]:.3f} vs real {r[k]:.3f} (x{x:.2f})", f"<= {lim}x real")
    missing = [k for k in ("jaw_r", "mouth_jitter", "ring_jerk", "skin_swim") if not have(k)]
    return dict(ours=o, real=r, checks=checks, not_measured=missing,
                ok=bool(checks) and all(c["status"] == "PASS" for c in checks) and not missing)
