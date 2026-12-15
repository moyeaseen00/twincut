"""Reading video and audio: probing, exact frame times, frames at analysis size, audio as an array."""
import json
import os
import subprocess
import tempfile

import cv2
import numpy as np

ANALYSIS_WIDTH = 540


def probe(path):
    """fps, frame count, size, duration and whether there is an audio stream (ffprobe)."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "stream=codec_type,width,height,avg_frame_rate,nb_frames:format=duration",
                          "-of", "json", path], capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    v = next((s for s in j["streams"] if s.get("codec_type") == "video"), None)
    if v is None:
        raise ValueError(f"no video stream in {path}")
    num, den = (v.get("avg_frame_rate") or "0/1").split("/")
    fps = float(num) / float(den) if float(den) else 0.0
    cap = cv2.VideoCapture(path)
    if not fps:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(v.get("nb_frames") or 0) or int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return dict(fps=round(fps, 3), frames=n, width=int(v["width"]), height=int(v["height"]),
                duration=round(float(j.get("format", {}).get("duration") or n / fps), 3),
                has_audio=any(s.get("codec_type") == "audio" for s in j["streams"]))


_PTS = {}


def frame_times(path):
    """Presentation time of every frame in seconds, starting at 0. Correct for variable frame rate files."""
    if path not in _PTS:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                              "frame=best_effort_timestamp_time", "-of", "csv=p=0", path],
                             capture_output=True, text=True).stdout.split()
        v = [float(x.strip(",")) for x in out if x.strip(",") not in ("", "N/A")]
        _PTS[path] = [t - v[0] for t in v] if v else None
    return _PTS[path]


def analysis_size(info, width=ANALYSIS_WIDTH):
    """Width 540, height kept in proportion (even numbers)."""
    h = int(round(info["height"] * width / info["width"])) // 2 * 2
    return width, h


def iter_frames(path, size=None, step=1):
    """Yield (index, time_s, frame). Frames are resized to `size` (w, h) when given. Every frame is read."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    times = frame_times(path)
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            t = times[i] if times and i < len(times) else i / fps
            if size is not None and (f.shape[1], f.shape[0]) != tuple(size):
                f = cv2.resize(f, tuple(size), interpolation=cv2.INTER_AREA)
            yield i, t, f
        i += 1
    cap.release()


def read_all(path, size=None):
    return [f for _, _, f in iter_frames(path, size)]


def load_audio(path, sr=24000):
    """Mono float32 audio at `sr`. Returns (samples, sr); empty array when the file has no audio."""
    tmp = tempfile.mktemp(suffix=".wav")
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-vn", "-ac", "1", "-ar", str(sr), tmp],
                       capture_output=True)
    if r.returncode != 0 or not os.path.exists(tmp):
        return np.zeros(0, np.float32), sr
    import soundfile as sf
    y, _ = sf.read(tmp, dtype="float32")
    os.remove(tmp)
    return y, sr
