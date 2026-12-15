"""Make a small reference clip and a 'remake' with typical AI-remake mistakes, then compare them.
Nothing is downloaded and no real person is shown: both clips are drawn in code.

Mistakes planted in the remake: the cut is 0.2 s late, colours are 30% more saturated, the picture is
over-sharpened, and the sound is 80 ms late. The report should catch every one of them.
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
    rng = np.random.default_rng(int(t * FPS))
    f = cv2.add(f, rng.integers(0, 8, f.shape, dtype=np.uint8))      # a little sensor grain
    cv2.circle(f, (int(cx), int(cy)), 90, col, -1, cv2.LINE_AA)
    cv2.rectangle(f, (60, int(H * 0.8)), (W - 60, int(H * 0.82)), (40, 40, 40), -1)
    for txt, y in (("that one moment when", 210), ("the remake is 0.2s late", 270)):
        size = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, 1.25, 3)[0]
        x = (W - size[0]) // 2
        cv2.putText(f, txt, (x, y), cv2.FONT_HERSHEY_DUPLEX, 1.25, (0, 0, 0), 9, cv2.LINE_AA)
        cv2.putText(f, txt, (x, y), cv2.FONT_HERSHEY_DUPLEX, 1.25, (255, 255, 255), 3, cv2.LINE_AA)
    if remake:
        lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32)      # more colour, same brightness
        lab[..., 1:] = np.clip(128 + (lab[..., 1:] - 128) * 1.35, 0, 255)
        f = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
        f = cv2.addWeighted(f, 1.8, cv2.GaussianBlur(f, (0, 0), 1.0), -0.8, 0)  # over-sharpened
    return f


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
