"""Name the sounds in a video (speech, laughter, cough, applause, music, door...) with an AudioSet classifier
(MIT AST, 527 classes). Needs the optional extra: pip install "twincut[sounds]"."""
import os
import subprocess
import tempfile

MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"


def labels(path, win=1.0, hop=0.5, top=3, min_p=0.15):
    try:
        import soundfile as sf
        import torch
        from transformers import ASTForAudioClassification, AutoFeatureExtractor
        from transformers.utils import logging as hf_log
    except ImportError:
        raise SystemExit('sound labels need: pip install "twincut[sounds]"  (torch + transformers)')
    hf_log.set_verbosity_error()
    tmp = os.path.join(tempfile.gettempdir(), "twincut_snd16.wav")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-ac", "1", "-ar", "16000", tmp], check=True)
    a, sr = sf.read(tmp, dtype="float32")
    fe = AutoFeatureExtractor.from_pretrained(MODEL)
    m = ASTForAudioClassification.from_pretrained(MODEL).eval()
    out, t = [], 0.0
    while t < len(a) / sr - 0.2:
        x = a[int(t * sr):int((t + win) * sr)]
        with torch.no_grad():
            p = torch.sigmoid(m(**fe(x, sampling_rate=16000, return_tensors="pt")).logits)[0]
        tv = p.topk(top)
        labs = [(m.config.id2label[int(i)], round(float(v), 2)) for v, i in zip(tv.values, tv.indices) if float(v) >= min_p]
        out.append(dict(start=round(t, 2), end=round(t + win, 2), labels=labs))
        t += hop
    return out
