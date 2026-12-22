"""Camera framing, reference vs remake, at the same moment.

For each sampled moment, SIFT features of the reference frame are matched to our frame and a similarity
transform (scale + shift + rotation, RANSAC) is fitted. Same framing means scale about 1.00 and a small
shift. This catches a remake that is zoomed in, zoomed out or shifted against the reference for a stretch,
which face-based checks miss when the face itself looks fine (in one of our remakes two stretches were
1.04-1.59x tighter and shifted by up to 22% of the height, and every other check passed).

People move between the two videos, so a single moment can be off by pose alone: only runs of 2+ sampled
moments count as a difference; single moments are listed as spikes to look at.
"""
import cv2
import numpy as np

from .media import iter_frames

SCALE_TOL = 0.03          # |scale - 1|
SHIFT_TOL = 40 / 720      # shift as a fraction of the frame width (40 px at 720 wide)
MIN_MATCHES = 8


def similarity(a, b, sift=None, matcher=None, mask=None):
    """Similarity transform mapping frame `a` onto frame `b` (same size, BGR or grey).
    `mask` (uint8, 0 = ignore) keeps burned-in captions out: a caption sits in the same place in both videos and
    would otherwise "prove" the framing matches while the picture behind it is zoomed.
    Returns dict(scale, dx, dy, rot, inliers, M) with dx, dy as fractions of the width, or None when not measurable."""
    sift = sift or cv2.SIFT_create(3000)
    matcher = matcher or cv2.BFMatcher()
    ga = a if a.ndim == 2 else cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gb = b if b.ndim == 2 else cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    ka, da = sift.detectAndCompute(ga, mask)
    kb, db = sift.detectAndCompute(gb, mask)
    if da is None or db is None or len(ka) < MIN_MATCHES or len(kb) < MIN_MATCHES:
        return None
    good = [m for m, *n in matcher.knnMatch(da, db, k=2) if n and m.distance < 0.75 * n[0].distance]
    if len(good) < MIN_MATCHES:
        return None
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    M, inl = cv2.estimateAffinePartial2D(pa, pb, ransacReprojThreshold=4, maxIters=4000)
    if M is None or inl is None or int(inl.sum()) < max(MIN_MATCHES, 0.15 * len(good)):
        return None
    sc = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
    if not 0.5 <= sc <= 2.0:     # two different pictures (e.g. one video already cut to the next shot)
        return None
    # the transform maps a point p to M @ p; measure the shift of the frame centre
    h, w = ga.shape[:2]
    c = np.array([w / 2, h / 2, 1.0])
    moved = M @ c
    return dict(scale=round(sc, 3),
                dx=round(float((moved[0] - c[0]) / w), 4), dy=round(float((moved[1] - c[1]) / w), 4),
                rot=round(float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))), 2),
                inliers=int(inl.sum()), M=M.tolist())


def differs(m):
    return abs(m["scale"] - 1) > SCALE_TOL or np.hypot(m["dx"], m["dy"]) > SHIFT_TOL


def framing(ref, ours, size, step=3, caption_rows=None):
    """Compare the camera framing of `ours` against `ref` every `step` reference frames, pairing frames by time.
    `size` is the (w, h) both videos are measured at. `caption_rows` (bool per row) are left out of the matching;
    when not given they are found here (OCR when installed, else the pixel method)."""
    if caption_rows is None:
        from .compare import caption_rows as find_rows
        caption_rows = find_rows(ref, size) | find_rows(ours, size)
    mask = np.full((size[1], size[0]), 255, np.uint8)
    mask[np.asarray(caption_rows, bool)] = 0
    sift, matcher = cv2.SIFT_create(3000), cv2.BFMatcher()
    it = iter_frames(ours, size)
    cur = nxt = None
    samples, unmeasured = [], []
    for i, t, fa in iter_frames(ref, size, step):
        # advance ours to the frame nearest in time to t
        if cur is None:
            cur = next(it, None)
            nxt = next(it, None)
        while nxt is not None and abs(nxt[1] - t) <= abs(cur[1] - t):
            cur, nxt = nxt, next(it, None)
        if cur is None or abs(cur[1] - t) > 0.05:
            continue
        m = similarity(fa, cur[2], sift, matcher, mask)
        if m is None:
            unmeasured.append(round(t, 2))
            continue
        m.pop("M")
        samples.append(dict(t=round(t, 3), **m, differs=bool(differs(m))))
    runs, cur_run = [], []
    for k, s in enumerate(samples):
        if s["differs"] and cur_run and k == cur_run[-1] + 1:
            cur_run.append(k)
        elif s["differs"]:
            if cur_run:
                runs.append(cur_run)
            cur_run = [k]
    if cur_run:
        runs.append(cur_run)
    real = [r for r in runs if len(r) >= 2]
    spikes = [samples[r[0]]["t"] for r in runs if len(r) < 2]

    def worst(r):
        ss = [samples[k] for k in r]
        sc = max(ss, key=lambda s: abs(s["scale"] - 1))["scale"]
        sh = max(np.hypot(s["dx"], s["dy"]) for s in ss)
        return dict(start=ss[0]["t"], end=ss[-1]["t"], samples=len(ss), worst_scale=sc, worst_shift_pct=round(float(sh) * 100, 1))
    return dict(measured=len(samples), step=step, caption_rows_masked=int(np.count_nonzero(mask == 0) // size[0]), differs_runs=[worst(r) for r in real], spikes=spikes,
                unmeasured=unmeasured, samples=samples)


STILL_SHIFT_TOL = 12 / 720   # a keyframe still must sit almost exactly where the reference frame is
STILL_ROT_TOL = 0.5          # degrees


def stills(reference_frame, still_paths, write_aligned=True, width=720):
    """Check keyframe stills against the reference frame they were made from, BEFORE paying for a video
    generation: same zoom (scale within 3%), same place (centre shift within 12 px at 720 wide), no tilt.
    A still that fails here makes a clip that starts or ends with the wrong framing. With `write_aligned`,
    each still is also saved warped into the reference geometry as NAME_aligned.png."""
    import os
    ref = cv2.imread(reference_frame)
    if ref is None:
        raise SystemExit(f"cannot read {reference_frame}")
    size = (width, int(round(ref.shape[0] * width / ref.shape[1])) // 2 * 2)
    a = cv2.resize(ref, size, interpolation=cv2.INTER_AREA)
    sift, matcher = cv2.SIFT_create(6000), cv2.BFMatcher()
    out = []
    for p in still_paths:
        im = cv2.imread(p)
        if im is None:
            out.append(dict(still=p, status="FAIL", reason="cannot read"))
            continue
        b = cv2.resize(im, size, interpolation=cv2.INTER_AREA)
        m = similarity(a, b, sift, matcher)
        if m is None:
            out.append(dict(still=p, status="FAIL", reason="no match: a different picture, or too little detail"))
            continue
        shift = float(np.hypot(m["dx"], m["dy"]))
        ok = abs(m["scale"] - 1) <= SCALE_TOL and shift <= STILL_SHIFT_TOL and abs(m["rot"]) <= STILL_ROT_TOL
        row = dict(still=p, status="PASS" if ok else "FAIL", scale=m["scale"], shift_px_at_720=round(shift * 720, 1),
                   rot_deg=m["rot"], inliers=m["inliers"])
        if write_aligned:
            M = np.array(m["M"], np.float64)
            k = im.shape[1] / width
            Mi = cv2.invertAffineTransform(M)
            Mi[:, 2] *= k
            W, H = int(round(size[0] * k)), int(round(size[1] * k))
            ap = os.path.splitext(p)[0] + "_aligned.png"
            cv2.imwrite(ap, cv2.warpAffine(im, Mi, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE))
            row["aligned"] = ap
        out.append(row)
    return out
