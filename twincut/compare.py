"""Measure a reference video and compare a remake against it, frame by frame.

Every frame is read for cuts, motion, flicker and drift. Look numbers (brightness, contrast, saturation,
sharpness, grain) use every 3rd frame with burned-in captions masked out of BOTH videos, so captions do not
fake sharpness. Audio onsets and the audio offset are measured to about 1 ms.
"""
import os
import subprocess

import cv2
import numpy as np

from . import faces
from .media import analysis_size, iter_frames, load_audio, probe

# ours / reference ratio that counts as a match. Sharpness is lopsided on purpose: remakes that viewers called
# "AI-looking" were 30-50% sharper than the reference, the ones they liked were up to ~28% softer.
LOOK_RANGE = dict(brightness=(0.90, 1.10), contrast=(0.90, 1.10), saturation=(0.90, 1.10),
                  sharpness=(0.70, 1.15), grain=(0.75, 1.25))
CUT_TOL = 0.10        # s
AUDIO_TOL = 0.04      # s
LOUDNESS_TOL = 1.0    # LU
DURATION_TOL = 0.10   # s


# ---------------------------------------------------------------- captions
_ocr = None


def caption_rows(path, size, n=16):
    """Boolean mask of the rows that hold burned-in captions. Uses OCR (rapidocr) when installed: it reads the
    caption words, so bright walls are not mistaken for captions. Falls back to a pixel method."""
    global _ocr
    H = size[1]
    try:
        from rapidocr_onnxruntime import RapidOCR
        if _ocr is None:
            _ocr = RapidOCR()
    except Exception:
        return _caption_rows_pixels(path, size)
    total = probe(path)["frames"]
    rows = np.zeros(H, bool)
    for _, _, f in iter_frames(path, size, step=max(1, total // n)):
        res, _ = _ocr(f)
        for box, txt, sc in (res or []):
            b = np.array(box)
            y0, y1, x0, x1 = int(b[:, 1].min()), int(b[:, 1].max()), int(b[:, 0].min()), int(b[:, 0].max())
            if float(sc) < 0.6 or (y1 - y0) < H * 0.018 or len(txt.strip()) < 2:
                continue
            patch = cv2.cvtColor(f[max(0, y0):y1, max(0, x0):x1], cv2.COLOR_BGR2GRAY)
            if patch.size == 0 or np.percentile(patch, 95) < 200:   # captions have bright letters
                continue
            rows[max(0, y0 - 16):min(H, y1 + 16)] = True
    return rows


def _caption_rows_pixels(path, size, n=40):
    H = size[1]
    hits = np.zeros(H, np.float32)
    cnt = 0
    total = probe(path)["frames"]
    for _, _, f in iter_frames(path, size, step=max(1, total // n)):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        white = (f.min(axis=2) > 210).astype(np.uint8)
        dark = cv2.dilate((g < 40).astype(np.uint8), np.ones((5, 5), np.uint8))
        tophat = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, np.ones((9, 9), np.uint8)) > 35
        text = white & (dark | tophat.astype(np.uint8))
        hits += (text.sum(axis=1) > 6).astype(np.float32)
        cnt += 1
    rows = hits / max(cnt, 1) > 0.25
    return cv2.dilate(rows.astype(np.uint8).reshape(-1, 1), np.ones((25, 1), np.uint8)).ravel().astype(bool)


# ---------------------------------------------------------------- look
def look(path, size, rows, step=3):
    keep = ~rows
    vals = []
    for _, _, f in iter_frames(path, size, step):
        f = f[keep]
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        vals.append((g.mean(), g.std(), hsv[..., 1].mean(), cv2.Laplacian(g, cv2.CV_32F).var(),
                     np.median(np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.5))) * 1.4826))
    a = np.median(np.array(vals), axis=0)
    return dict(brightness=round(float(a[0]), 1), contrast=round(float(a[1]), 1), saturation=round(float(a[2]), 1),
                sharpness=round(float(a[3]), 1), grain=round(float(a[4]), 3))


def look_compare(ref, ours):
    out = {}
    for k, (lo, hi) in LOOK_RANGE.items():
        r = ours[k] / ref[k] if ref[k] else 0.0
        ok = lo <= r <= hi
        out[k] = dict(ref=ref[k], ours=ours[k], ratio=round(r, 2), ok=bool(ok),
                      fix="ok" if ok else ("lower it" if r > hi else "raise it"))
    return out


# ---------------------------------------------------------------- per-frame timeline
def timeline(path, size, rows):
    """Per frame: index, time, frame difference (cuts), global motion (optical flow), brightness (flicker).
    Caption rows are blanked first, so a caption change is not reported as a cut."""
    prev = prev_c = None
    out = []
    for i, t, f in iter_frames(path, size):
        f = f.copy()
        f[rows] = 0
        sc = cv2.resize(f, (135, int(135 * f.shape[0] / f.shape[1])), interpolation=cv2.INTER_AREA)
        small = cv2.cvtColor(sc, cv2.COLOR_BGR2GRAY)
        if prev is None:
            diff = motion = 0.0
        else:
            # colour difference: two shots with the same brightness but different colours are still a cut
            diff = float(np.mean(np.abs(sc.astype(np.float32) - prev_c.astype(np.float32))))
            flow = cv2.calcOpticalFlowFarneback(prev, small, None, 0.5, 2, 9, 2, 5, 1.1, 0)
            motion = float(np.median(np.linalg.norm(flow, axis=2)))
        out.append((i, t, diff, motion, float(small.mean())))
        prev, prev_c = small, sc
    return np.array(out)


def cuts(tl, fps):
    d = tl[:, 2]
    if len(d) < 3:
        return []
    thr = max(10.0, np.median(d) + 6 * (np.median(np.abs(d - np.median(d))) * 1.4826 + 1e-6))
    n = len(d)
    idx = [int(i) for i in np.where(d > thr)[0] if i < n - 2]
    # In a fast-moving clip the global threshold can rise above the real cuts. A cut is also a one-frame spike:
    # over 20 and over 3x both neighbours (motion never jumps like that for a single frame).
    idx = sorted(set(idx) | {i for i in range(1, n - 2) if d[i] > 20 and d[i] > 3 * max(d[i - 1], d[i + 1], 1.0)})
    keep = []
    for i in idx:
        if not keep or i - keep[-1] > 0.3 * fps:
            keep.append(i)
    return [dict(frame=i, time=round(float(tl[i, 1]), 3)) for i in keep]


# ---------------------------------------------------------------- audio
def onsets(y, sr):
    import librosa
    if len(y) < sr * 0.1:
        return []
    return [round(float(t), 3) for t in librosa.onset.onset_detect(y=y, sr=sr, hop_length=128, units="time", backtrack=True)]


def audio_offset(y1, y2, sr, max_shift=2.0):
    """Seconds ours is late (+) or early (-) against the reference, by envelope cross-correlation (1 ms steps)."""
    import scipy.signal as ss
    hop = max(1, sr // 1000)
    if len(y1) < hop * 10 or len(y2) < hop * 10:
        return None
    e1 = np.abs(y1)[: len(y1) // hop * hop].reshape(-1, hop).mean(1)
    e2 = np.abs(y2)[: len(y2) // hop * hop].reshape(-1, hop).mean(1)
    n = min(len(e1), len(e2))
    e1, e2 = e1[:n] - e1[:n].mean(), e2[:n] - e2[:n].mean()
    c = ss.correlate(e2, e1, mode="full")
    lags = np.arange(-n + 1, n)
    m = np.abs(lags) <= int(max_shift * 1000)
    return round(float(lags[m][np.argmax(c[m])]) * hop / sr, 4)


def loudness(path):
    r = subprocess.run(["ffmpeg", "-v", "info", "-i", path, "-af", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True).stderr
    try:
        return float(r[r.rfind("Summary:"):].split("I:")[1].split("LUFS")[0])
    except Exception:
        return None


# ---------------------------------------------------------------- one light pass per video for faces and drift
def light_pass(path, size, face_step=2):
    """Small grey frame for drift (every frame) + largest face box, face count and a 96x96 face crop
    (every `face_step` frames). Keeps memory small even for long videos."""
    times, smalls, track = [], [], []
    for i, t, f in iter_frames(path, size):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        times.append(t)
        sm = cv2.GaussianBlur(cv2.resize(g, (135, 240), interpolation=cv2.INTER_AREA), (0, 0), 1.0).astype(np.float32)
        smalls.append(((sm - sm.mean()) / (sm.std() + 1e-6) * 32).astype(np.float16))  # grade-independent: shape/pose/timing only
        if i % face_step == 0:
            fs = faces.detect(f)
            if fs:
                x, y, w, h = [max(0, int(v)) for v in fs[0][:4]]
                crop = cv2.resize(g[y:y + h, x:x + w], (96, 96)) if w > 4 and h > 4 else None
                track.append((i, t, (x, y, w, h), len(fs), crop))
            else:
                track.append((i, t, None, 0, None))
    return dict(times=np.array(times), smalls=np.array(smalls), track=track)


def expression_activity(track, win=0.25):
    """How much the main face changes per 0.25 s (96x96 grey crop of the largest face, sample to sample).
    A frozen or under-acting face shows as low numbers."""
    prev, d = None, {}
    for i, t, box, _, crop in track:
        if crop is None:
            prev = None
            continue
        c = crop.astype(np.float32)
        if prev is not None:
            d.setdefault(round(int(t / win) * win, 2), []).append(float(np.mean(np.abs(c - prev))))
        prev = c
    return {k: round(float(np.mean(v)), 1) for k, v in sorted(d.items())}


def framing(track_ref, track_ours, size):
    """Face size and position, ours vs reference at the same time. Flags runs of 3+ samples outside
    0.85-1.18x size or 8% position (single-sample spikes are detector noise)."""
    to = np.array([r[1] for r in track_ours]) if track_ours else np.zeros(0)
    per, bad = [], []
    for _, t, ba, _, _ in track_ref:
        if ba is None or not len(to):
            continue
        j = int(np.argmin(np.abs(to - t)))
        if abs(to[j] - t) > 0.05 or track_ours[j][2] is None:
            continue
        bb = track_ours[j][2]
        s = bb[2] / max(ba[2], 1)
        dx = (bb[0] + bb[2] / 2 - ba[0] - ba[2] / 2) / size[0]
        dy = (bb[1] + bb[3] / 2 - ba[1] - ba[3] / 2) / size[1]
        per.append((round(t, 2), round(s, 2), round(dx, 3), round(dy, 3)))
        if not (0.85 <= s <= 1.18) or abs(dx) > 0.08 or abs(dy) > 0.08:
            bad.append(round(t, 2))
    ts = [p[0] for p in per]
    flag = [t for k, t in enumerate(ts) if t in bad and
            sum(1 for q in range(max(0, k - 2), min(len(ts), k + 3)) if ts[q] in bad) >= 3]
    return dict(per_sample=per, check_by_eye_at_seconds=flag)


def headcount(track):
    per = {}
    for _, t, _, n, _ in track:
        per.setdefault(int(t), []).append(n)
    return {s: int(np.median(v)) for s, v in per.items()}


# ---------------------------------------------------------------- drift and visuals
def drift(pa, pb, top=8):
    """Picture difference ref vs ours at the same time, after normalising each frame's brightness and contrast,
    so colour grading does not hide timing or pose mistakes (the look check covers grading). Returns the worst
    moments, at least 0.5 s apart."""
    tb = pb["times"]
    res = []
    for i, t in enumerate(pa["times"]):
        if not len(tb):
            break
        j = int(np.argmin(np.abs(tb - t)))
        if abs(tb[j] - t) < 0.05:
            res.append((i, float(t), j, float(np.mean(np.abs(pa["smalls"][i].astype(np.float32) - pb["smalls"][j].astype(np.float32))))))
    curve = [(round(t, 3), round(d, 2)) for _, t, _, d in res]
    res.sort(key=lambda x: -x[3])
    picked = []
    for r in res:
        if all(abs(r[1] - p[1]) > 0.5 for p in picked):
            picked.append(r)
        if len(picked) >= top:
            break
    return [dict(frame=i, time=round(t, 2), ours_frame=j, diff=round(d, 1)) for i, t, j, d in sorted(picked, key=lambda x: x[1])], curve


def side_by_side(ref, ours, out_mp4, height=1280):
    vf = (f"[0:v]scale=-2:{height},setsar=1[a];[1:v]scale=-2:{height},setsar=1[b];[a][b]hstack=inputs=2,"
          "drawtext=text='%{pts\\:hms}  f%{n}':x=20:y=20:fontsize=36:fontcolor=yellow:box=1:boxcolor=black@0.6[v]")
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", ref, "-i", ours, "-filter_complex", vf, "-map", "[v]", "-map", "0:a?",
           "-c:v", "libx264", "-crf", "20", "-preset", "veryfast", "-c:a", "aac", "-shortest", out_mp4]
    if subprocess.run(cmd, capture_output=True).returncode != 0:   # ffmpeg without drawtext (no freetype)
        vf = vf.split(",drawtext")[0] + "[v]"
        subprocess.run(cmd[:cmd.index("-filter_complex") + 1] + [vf] + cmd[cmd.index("-filter_complex") + 2:], check=True)


# ---------------------------------------------------------------- the whole comparison
def compare(ref, ours, out="twincut_report", progress=print):
    os.makedirs(out, exist_ok=True)
    for old in os.listdir(out):          # thumbnails from an earlier run in the same folder
        if old.startswith("moment_") and old.endswith(".jpg"):
            os.remove(os.path.join(out, old))
    ri, oi = probe(ref), probe(ours)
    size = analysis_size(ri)
    progress("reading captions ...")
    rows = caption_rows(ref, size) | caption_rows(ours, size)
    progress("timeline: cuts, motion, flicker (every frame) ...")
    rt, ot = timeline(ref, size, rows), timeline(ours, size, rows)
    rc, oc = cuts(rt, ri["fps"]), cuts(ot, oi["fps"])
    cut_rows = []
    for c in rc:
        near = min(oc, key=lambda d: abs(d["time"] - c["time"]), default=None)
        dt = None if near is None else round(near["time"] - c["time"], 3)
        cut_rows.append(dict(ref=c["time"], ours=None if near is None else near["time"], delta=dt,
                             ok=dt is not None and abs(dt) <= CUT_TOL))
    extra_cuts = [c["time"] for c in oc if all(abs(c["time"] - r["time"]) > CUT_TOL for r in rc)]
    progress("audio ...")
    yr, sr = load_audio(ref)
    yo, _ = load_audio(ours)
    aoff = audio_offset(yr, yo, sr)
    ro, oo = onsets(yr, sr), onsets(yo, sr)
    om = np.array([min(oo, key=lambda x: abs(x - t)) - t for t in ro]) if ro and oo else np.zeros(0)
    progress("look (captions masked) ...")
    lk = look_compare(look(ref, size, rows), look(ours, size, rows))
    progress("faces: framing, reaction size, headcount ...")
    pa, pb = light_pass(ref, size), light_pass(ours, size)
    tr, to = pa["track"], pb["track"]
    ea, eb = expression_activity(tr), expression_activity(to)
    weak = [k for k in ea if k in eb and ea[k] >= 6 and eb[k] < 0.5 * ea[k]]
    hr, ho = headcount(tr), headcount(to)
    progress("camera framing (SIFT, every 3rd frame) ...")
    from .camera import framing as camera_framing
    cf = camera_framing(ref, ours, size, caption_rows=rows)
    progress("drift and side-by-side video ...")
    worst, curve = drift(pa, pb)
    sbs = os.path.join(out, "side_by_side.mp4")
    side_by_side(ref, ours, sbs)
    _thumbs(ref, ours, size, worst, out)

    checks = []

    def add(name, ok, value, hint):
        checks.append(dict(check=name, status=ok, value=value, hint=hint))

    dd = round(oi["duration"] - ri["duration"], 3)
    add("Duration", "PASS" if abs(dd) <= DURATION_TOL else "FAIL", f"{dd:+.3f} s", "same length as the reference")
    bad_cuts = [c for c in cut_rows if not c["ok"]]
    add("Cuts", "PASS" if not bad_cuts and not extra_cuts else "FAIL",
        f"{len(rc) - len(bad_cuts)}/{len(rc)} within {CUT_TOL} s" + (f"; extra cuts in ours at {extra_cuts}" if extra_cuts else ""),
        "every cut on the same frame (or within 0.1 s)")
    if aoff is None:
        add("Audio offset", "CHECK", "no audio in one of the files", "")
    else:
        add("Audio offset", "PASS" if abs(aoff) <= AUDIO_TOL else "FAIL", f"{aoff * 1000:+.0f} ms", "sound in sync with the reference")
    if len(om):
        add("Sound events", "INFO", f"{np.mean(np.abs(om) <= 0.04) * 100:.0f}% of reference onsets within 40 ms "
            f"(median {np.median(np.abs(om)) * 1000:.0f} ms)", "action sounds land on time; new voices differ naturally")
    lr, lo = loudness(ref), loudness(ours)
    if lr is not None and lo is not None:
        add("Loudness", "PASS" if abs(lo - lr) <= LOUDNESS_TOL else "FAIL", f"ref {lr:.1f} / ours {lo:.1f} LUFS", "within 1 LU")
    for k, v in lk.items():
        add(f"Look: {k}", "PASS" if v["ok"] else "FAIL", f"{v['ratio']}x reference", v["fix"])
    fr = framing(tr, to, size)
    if fr["per_sample"]:
        add("Face framing", "PASS" if not fr["check_by_eye_at_seconds"] else "CHECK",
            "matches" if not fr["check_by_eye_at_seconds"] else f"look at {fr['check_by_eye_at_seconds'][:10]} s",
            "face size within 0.85-1.18x, position within 8%")
    if cf["measured"]:
        runs = [f'{r["start"]:.2f}-{r["end"]:.2f}s (scale up to {r["worst_scale"]:.2f}x'
                + (f', shift up to {r["worst_shift_pct"]}% of the width' if r["worst_shift_pct"] >= 0.5 else "") + ")"
                for r in cf["differs_runs"]]
        add("Camera framing", "FAIL" if runs else "PASS",
            "; ".join(runs[:5]) if runs else f'{cf["measured"]} moments match' + (f'; single-moment spikes at {cf["spikes"][:10]} s' if cf["spikes"] else ""),
            "same zoom and position as the reference at every moment (scale within 3%, shift within 5.5% of the width)")
    else:
        add("Camera framing", "INFO", "not measurable (too little matching detail)", "check the framing by eye")
    if ea:
        tot = round(sum(eb.get(k, 0) for k in ea) / max(1e-6, sum(ea.values())), 2)
        add("Reaction size", "PASS" if not weak else "FAIL",
            f"total {tot}x reference" + (f"; under half at {weak[:10]} s" if weak else ""),
            "the face moves as much as the reference at every moment")
    else:
        add("Reaction size", "INFO", "no faces found in the reference", "")
    hc = [s for s in hr if s in ho and hr[s] != ho[s]]
    add("Headcount (faces)", "PASS" if not hc else "CHECK", "same" if not hc else f"differs at {hc[:10]} s",
        "same number of visible faces; check flagged seconds by eye")
    add("Camera motion", "INFO", f"ref {np.median(rt[1:, 3]):.3f} / ours {np.median(ot[1:, 3]):.3f} px per frame",
        "a remake that is much steadier than a handheld reference looks AI")

    rep = dict(ref=ref, ours=ours, ref_info=ri, ours_info=oi, checks=checks, cuts=cut_rows, extra_cuts=extra_cuts,
               audio_offset_s=aoff, look=lk, framing=fr, camera_framing=cf, expression=dict(ref=ea, ours=eb, under_half=weak),
               headcount=dict(ref=hr, ours=ho), worst_moments=worst, drift_curve=curve,
               side_by_side=os.path.basename(sbs))
    import json
    json.dump(rep, open(os.path.join(out, "report.json"), "w"), indent=1)
    from .report import write_html
    write_html(rep, out)
    return rep


def _thumbs(ref, ours, size, worst, out):
    want_a = {w["frame"] for w in worst}
    want_b = {w["ours_frame"] for w in worst}
    A = {i: f for i, _, f in iter_frames(ref, size) if i in want_a}
    B = {i: f for i, _, f in iter_frames(ours, size) if i in want_b}
    for w in worst:
        a = A[w["frame"]]
        b = cv2.resize(B[w["ours_frame"]], (a.shape[1], a.shape[0]))
        pair = np.hstack([a, b])
        cv2.putText(pair, f"{w['time']:.2f}s  ref | ours", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imwrite(os.path.join(out, f"moment_{w['time']:06.2f}.jpg"), pair, [cv2.IMWRITE_JPEG_QUALITY, 85])


# ---------------------------------------------------------------- analysis of one video
def analyze(path, out="twincut_analysis"):
    os.makedirs(out, exist_ok=True)
    info = probe(path)
    size = analysis_size(info)
    rows = caption_rows(path, size)
    tl = timeline(path, size, rows)
    y, sr = load_audio(path)
    rep = dict(info=info, cuts=cuts(tl, info["fps"]), look=look(path, size, rows),
               camera_motion_median=round(float(np.median(tl[1:, 3])), 3) if len(tl) > 1 else 0.0,
               flicker_std=round(float(np.std(np.diff(tl[:, 4]))), 3) if len(tl) > 1 else 0.0,
               audio_onsets=onsets(y, sr)[:300], loudness_lufs=loudness(path),
               caption_rows_masked=int(rows.sum()))
    import json
    json.dump(rep, open(os.path.join(out, "analysis.json"), "w"), indent=1)
    return rep


def frames_breakdown(path, out, max_gap=0.5):
    """Save EVERY frame as a JPG plus a keyframe plan: first/last frame, both sides of every cut, every frame
    of fast motion, motion start/peak/end, and at least one frame every `max_gap` seconds."""
    os.makedirs(os.path.join(out, "all_frames"), exist_ok=True)
    info = probe(path)
    size = analysis_size(info)
    diffs, prev = [], None
    for i, t, f in iter_frames(path):
        cv2.imwrite(os.path.join(out, "all_frames", f"{i:05d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 92])
        s = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (90, int(90 * f.shape[0] / f.shape[1]))).astype(np.float32)
        diffs.append(0.0 if prev is None else float(np.abs(s - prev).mean()))
        prev = s
    d = np.array(diffs)
    n, fps = len(d), info["fps"] or 30
    thr = max(10.0, np.median(d) + 6 * (np.median(np.abs(d - np.median(d))) * 1.4826 + 1e-6))
    fast = max(4.0, np.percentile(d, 85))
    keys = {0: "first frame", n - 1: "last frame"}
    for i in range(1, n):
        if d[i] > thr:
            keys.setdefault(i - 1, "before cut"); keys.setdefault(i, "cut")
        elif d[i] > fast:
            keys.setdefault(i, "fast motion")
    sm = np.convolve(d, np.ones(5) / 5, mode="same")
    for i in range(2, n - 2):
        if sm[i] > fast * 0.5 and sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1]:
            keys.setdefault(i, "motion peak")
        if (sm[i - 1] < fast * 0.25) != (sm[i] < fast * 0.25):
            keys.setdefault(i, "motion start/end")
    last = 0
    for i in sorted(keys) + [n - 1]:
        while i - last > max_gap * fps:
            last += int(max_gap * fps); keys.setdefault(last, f"every {max_gap} s")
        last = i
    plan = [dict(frame=k, t=round(k / fps, 3), why=v) for k, v in sorted(keys.items())]
    import json
    json.dump(dict(fps=fps, frames=n, keyframes=plan), open(os.path.join(out, "keyframes.json"), "w"), indent=1)
    tiles = []
    for k in plan:
        f = cv2.resize(cv2.imread(os.path.join(out, "all_frames", f"{k['frame']:05d}.jpg")), (144, int(144 * size[1] / size[0])))
        cv2.putText(f, f"{k['frame']} {k['t']:.2f}s", (3, 14), 0, 0.42, (0, 255, 255), 1)
        tiles.append(f)
    while len(tiles) % 10:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(os.path.join(out, "keyframes_sheet.jpg"), np.vstack([np.hstack(tiles[r:r + 10]) for r in range(0, len(tiles), 10)]))
    return dict(frames=n, fps=fps, keyframes=len(plan), folder=os.path.join(out, "all_frames"))
