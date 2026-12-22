import os

import cv2
import numpy as np

from twincut.camera import differs, similarity, stills
from twincut.compare import audio_offset, cuts
from twincut.dedup import repeats


def test_audio_offset_finds_a_known_delay():
    sr = 24000
    rng = np.random.default_rng(0)
    y = np.zeros(sr * 3, np.float32)
    for t in (0.4, 1.1, 1.9, 2.5):                     # four clicks
        i = int(t * sr)
        y[i:i + 600] = rng.standard_normal(600) * 0.8
    late = np.concatenate([np.zeros(int(0.08 * sr), np.float32), y])[: len(y)]
    assert abs(audio_offset(y, late, sr) - 0.08) <= 0.002
    assert abs(audio_offset(late, y, sr) + 0.08) <= 0.002


def test_cuts_finds_one_jump():
    fps = 30.0
    n = 90
    tl = np.zeros((n, 3))
    tl[:, 0] = np.arange(n)
    tl[:, 1] = np.arange(n) / fps
    tl[:, 2] = 1.0 + np.random.default_rng(1).random(n)   # quiet frame differences
    tl[45, 2] = 60.0                                      # one hard cut
    found = cuts(tl, fps)
    assert [c["frame"] for c in found] == [45]
    assert abs(found[0]["time"] - 1.5) < 1e-6


def test_cuts_finds_a_cut_inside_fast_motion():
    # busy handheld clip: frame differences swing 10-60, so the global threshold lands above a real cut
    fps = 30.0
    rng = np.random.default_rng(2)
    d = 10 + 50 * rng.random(120)
    d[60], d[59], d[61] = 130.0, 20.0, 25.0        # one-frame spike = a cut
    tl = np.zeros((120, 3))
    tl[:, 1] = np.arange(120) / fps
    tl[:, 2] = d
    assert 60 in [c["frame"] for c in cuts(tl, fps)]


def _texture(seed=3, w=540, h=960):
    rng = np.random.default_rng(seed)
    img = (rng.random((h // 8, w // 8, 3)) * 255).astype(np.uint8)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)
    for _ in range(60):                               # corners and edges for SIFT
        x, y = rng.integers(0, w - 60), rng.integers(0, h - 60)
        cv2.rectangle(img, (int(x), int(y)), (int(x) + 40, int(y) + 25), tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    return img


def _zoom(img, s, dx=0):
    h, w = img.shape[:2]
    M = np.float32([[s, 0, (1 - s) * w / 2 + dx], [0, s, (1 - s) * h / 2]])
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


def test_similarity_reads_zoom_and_shift():
    a = _texture()
    same = similarity(a, a.copy())
    assert abs(same["scale"] - 1) < 0.005 and abs(same["dx"]) < 0.005
    z = similarity(a, _zoom(a, 1.12))
    assert abs(z["scale"] - 1.12) < 0.02 and differs(z)
    sh = similarity(a, _zoom(a, 1.0, dx=54))           # 10% of the width
    assert abs(sh["dx"] - 0.10) < 0.01 and differs(sh)
    assert not differs(same)


def test_stills_pass_and_fail(tmp_path):
    a = _texture()
    cv2.imwrite(str(tmp_path / "ref.png"), a)
    cv2.imwrite(str(tmp_path / "good.png"), cv2.resize(a, (1080, 1920)))   # same framing, other resolution
    cv2.imwrite(str(tmp_path / "tight.png"), _zoom(a, 1.08))
    rows = {os.path.basename(r["still"]): r for r in stills(str(tmp_path / "ref.png"), [str(tmp_path / "good.png"), str(tmp_path / "tight.png")])}
    assert rows["good.png"]["status"] == "PASS"
    assert rows["tight.png"]["status"] == "FAIL"
    assert os.path.exists(tmp_path / "tight_aligned.png")


def test_repeats_finds_padded_frames():
    d = [5.0] * 29
    for k in (3, 8, 13, 18, 23, 28):                  # every 5th frame repeats the one before
        d[k - 1] = 0.05
    assert repeats(d) == [3, 8, 13, 18, 23, 28]
    assert repeats([5.0] * 10) == []


def test_caption_mask_keeps_a_fixed_caption_from_hiding_a_zoom():
    a = _texture(5)
    b = _zoom(a, 1.12)
    band = slice(80, 260)                              # the same burned-in caption on both, in the same place
    cap = np.full((180, a.shape[1], 3), 255, np.uint8)
    for k in range(14):
        cv2.putText(cap, "WHEN THE REMAKE"[k % 15], (20 + 36 * k, 120), cv2.FONT_HERSHEY_DUPLEX, 1.4, (0, 0, 0), 4)
    a[band], b[band] = cap, cap
    mask = np.full(a.shape[:2], 255, np.uint8)
    mask[band] = 0
    m = similarity(a, b, mask=mask)
    assert abs(m["scale"] - 1.12) < 0.02 and differs(m)
