import numpy as np

from twincut.compare import audio_offset, cuts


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
