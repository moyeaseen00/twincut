"""Fit a new voice line onto the timing of the reference line it replaces.

The new take is trimmed, aligned to the reference line with MFCC-DTW anchors every 0.25 s and time-mapped with
rubberband (formants kept). Total stretch is limited to 0.72-1.3x and local stretch to 0.6-1.8x so speech stays
natural. Without rubberband it falls back to one uniform stretch (librosa).

Use only voices you have permission to use.
"""
import os
import shutil
import subprocess
import tempfile

import numpy as np


def fit(take_wav, ref_audio, start, end, out_wav, sr=44100):
    import librosa
    import soundfile as sf
    y, _ = librosa.load(take_wav, sr=sr)
    y, _ = librosa.effects.trim(y, top_db=35)
    iv = list(librosa.effects.split(y, top_db=30))
    # drop only a tiny click/breath far after the speech (a stricter rule once cut a real last word)
    while len(iv) > 1 and (iv[-1][1] - iv[-1][0]) < 0.15 * sr and (iv[-1][0] - iv[-2][1]) > 0.3 * sr:
        iv.pop()
    y = y[iv[0][0]:iv[-1][1]]
    r, _ = librosa.load(ref_audio, sr=sr, offset=start, duration=end - start)
    T = end - start
    L = len(y) / sr
    T2 = float(np.clip(T, 0.72 * L, 1.3 * L))
    if shutil.which("rubberband") is None:
        out = librosa.effects.time_stretch(y, rate=L / T2)
        sf.write(out_wav, out, sr)
        return dict(method="uniform (install rubberband for word-level fitting)", take_s=round(L, 2), slot_s=round(T, 2),
                    out_s=round(len(out) / sr, 2))
    hop = 441
    A = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, hop_length=hop)
    B = librosa.feature.mfcc(y=r, sr=sr, n_mfcc=20, hop_length=hop)
    A = (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-6)
    B = (B - B.mean(1, keepdims=True)) / (B.std(1, keepdims=True) + 1e-6)
    _, wp = librosa.sequence.dtw(A, B, metric="cosine")
    anchors = [(0, 0)]
    for ia, ib in wp[::-1]:
        sa, sb = ia * hop, ib * hop
        if sa - anchors[-1][0] >= int(0.25 * sr) and sb > anchors[-1][1]:
            anchors.append((sa, sb))
    anchors.append((len(y), len(r)))
    fixed = [anchors[0]]
    for a, b in anchors[1:]:
        da, db = a - fixed[-1][0], b - fixed[-1][1]
        if da <= 0:
            continue
        fixed.append((a, fixed[-1][1] + int(np.clip(db, 0.6 * da, 1.8 * da))))
    fixed[-1] = (len(y), fixed[-1][1])
    sc = T2 * sr / fixed[-1][1]
    fixed = [(a, int(b * sc)) for a, b in fixed]
    fixed = [fixed[0]] + [p for i, p in enumerate(fixed[1:], 1) if p[1] > fixed[i - 1][1]]
    tmp = tempfile.mkdtemp()
    src, mp = os.path.join(tmp, "in.wav"), os.path.join(tmp, "map.txt")
    sf.write(src, y, sr)
    with open(mp, "w") as f:
        for a, b in fixed:
            f.write(f"{a} {b}\n")
    subprocess.run(["rubberband", "-q", "--timemap", mp, "-D", f"{fixed[-1][1] / sr:.4f}", "--formant", src, out_wav], check=True,
                   capture_output=True)
    o, _ = sf.read(out_wav)
    return dict(method="rubberband timemap", take_s=round(L, 2), slot_s=round(T, 2), out_s=round(len(o) / sr, 2),
                stretch=round(len(o) / sr / L, 2), anchors=len(fixed))
