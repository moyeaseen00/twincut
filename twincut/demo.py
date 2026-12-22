"""Make a small reference clip and a 'remake' with typical AI-remake mistakes, then compare them.
Nothing is downloaded and no real person is shown: both clips are drawn in code.

Mistakes planted in the remake: the cut is 0.2 s late, colours are 30% more saturated, the picture is
over-sharpened, the sound is 80 ms late, and around 4-5 s the camera drifts 10% tighter (the kind of
framing drift an AI video model adds on its own). The report should catch every one of them.
"""
import os
import subprocess

import cv2
import numpy as np

W, H, FPS, DUR, SR = 720, 1280, 30, 6.0, 48000


def _frame(t, cut_at, remake):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if t < cut_at:      # shot 1: warm room, a ball bouncing
        f = np.dstack([60 + 40 * yy / H, 90 + 50 * yy / H, 150 + 60 * yy / H])
        cx, cy = W * (0.3 + 0.4 * (t / cut_at)), H * (0.55 - 0.18 * abs(np.sin(t * 3)))
        col = (40, 160, 230)
    else:               # shot 2: cool room, the ball rolls back
        f = np.dstack([170 + 50 * yy / H, 120 + 40 * yy / H, 70 + 30 * yy / H])
        cx, cy = W * (0.7 - 0.3 * ((t - cut_at) / (DUR - cut_at))), H * 0.62
        col = (80, 200, 90)
    f = f.astype(np.uint8)
    _room(f, 1 if t < cut_at else 2)
    rng = np.random.default_rng(int(t * FPS))
    f = cv2.add(f, rng.integers(0, 8, f.shape, dtype=np.uint8))      # a little sensor grain
    cv2.circle(f, (int(cx), int(cy)), 90, col, -1, cv2.LINE_AA)
    cv2.rectangle(f, (60, int(H * 0.8)), (W - 60, int(H * 0.82)), (40, 40, 40), -1)
    for txt, y in (("that one moment when", 210), ("the remake is 0.2s late", 270)):
        size = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, 1.25, 3)[0]
        x = (W - size[0]) // 2
        cv2.putText(f, txt, (x, y), cv2.FONT_HERSHEY_DUPLEX, 1.25, (0, 0, 0), 9, cv2.LINE_AA)
        cv2.putText(f, txt, (x, y), cv2.FONT_HERSHEY_DUPLEX, 1.25, (255, 255, 255), 3, cv2.LINE_AA)
    if remake and 3.7 < t < 5.3:       # framing drift: eases in to 10% tighter, holds 4.0-5.0 s, eases out
        k = min(1.0, (t - 3.7) / 0.3, (5.3 - t) / 0.3)
        z = 1 + 0.1 * k
        f = cv2.warpAffine(f, np.float32([[z, 0, (1 - z) * W / 2], [0, z, (1 - z) * H / 2]]), (W, H), borderMode=cv2.BORDER_REFLECT)
    if remake:
        lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32)      # more colour, same brightness
        lab[..., 1:] = np.clip(128 + (lab[..., 1:] - 128) * 1.35, 0, 255)
        f = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
        f = cv2.addWeighted(f, 1.4, cv2.GaussianBlur(f, (0, 0), 1.0), -0.4, 0)  # over-sharpened
    return f


def _room(f, shot):
    """Things that stay put on the walls (picture frames, a shelf, tiles), so the camera framing can be measured
    the way it is on real footage."""
    rng = np.random.default_rng(10 + shot)
    for _ in range(14):
        x, y = int(rng.integers(20, W - 160)), int(rng.integers(330, int(H * 0.75)))
        w, h = int(rng.integers(50, 140)), int(rng.integers(40, 120))
        g, tint = int(rng.integers(80, 180)), int(rng.integers(-18, 18))
        col = (g + tint, g, g - tint)                    # mostly neutral: the planted saturation boost stays a colour change
        cv2.rectangle(f, (x, y), (x + w, y + h), col, -1)
        cv2.rectangle(f, (x, y), (x + w, y + h), tuple(max(0, c - 45) for c in col), 3)
        cv2.line(f, (x + 6, y + h // 2), (x + w - 6, y + h // 3), tuple(min(255, c + 45) for c in col), 2)
    for k in range(9):                                  # a row of tiles along the floor line
        cv2.rectangle(f, (40 + 72 * k, int(H * 0.86)), (96 + 72 * k, int(H * 0.86) + 50), (90 + 15 * k, 70, 160 - 12 * k), -1)


def _audio(delay):
    t = np.arange(int(DUR * SR)) / SR
    y = 0.002 * np.random.default_rng(1).standard_normal(len(t))
    for b in (0.8, 1.6, 2.4, 3.6, 4.4, 5.2):
        m = (t >= b + delay) & (t < b + delay + 0.12)
        y[m] += 0.4 * np.sin(2 * np.pi * 880 * t[m]) * np.exp(-(t[m] - b - delay) * 30)
    return y.astype(np.float32)


def _write(path, cut_at, remake, delay):
    import soundfile as sf
    wav = path + ".wav"
    sf.write(wav, _audio(delay), SR)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-i", wav, "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
                          "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", path], stdin=subprocess.PIPE)
    for n in range(int(DUR * FPS)):
        p.stdin.write(_frame(n / FPS, cut_at, remake).tobytes())
    p.stdin.close()
    p.wait()
    os.remove(wav)


def make(out_dir="twincut_demo"):
    os.makedirs(out_dir, exist_ok=True)
    ref, ours = os.path.join(out_dir, "reference.mp4"), os.path.join(out_dir, "remake.mp4")
    _write(ref, 3.0, False, 0.0)
    _write(ours, 3.2, True, 0.08)
    return ref, ours
