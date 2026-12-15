"""twincut command line. Run `twincut <command> -h` for the options of each command."""
import argparse
import json
import sys

from . import __version__


def _print(obj):
    print(json.dumps(obj, indent=1, default=str)[:20000])


def main(argv=None):
    p = argparse.ArgumentParser(prog="twincut", description="Check an AI remake against its reference video, frame by frame.")
    p.add_argument("--version", action="version", version=f"twincut {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compare", help="full report: reference vs remake (HTML + JSON + side-by-side video)")
    c.add_argument("reference"); c.add_argument("remake"); c.add_argument("-o", "--out", default="twincut_report")

    c = sub.add_parser("demo", help="make two small test clips with planted mistakes and compare them")
    c.add_argument("-o", "--out", default="twincut_demo")

    c = sub.add_parser("analyze", help="measure one video: cuts, look, motion, flicker, onsets, loudness")
    c.add_argument("video"); c.add_argument("-o", "--out", default="twincut_analysis")

    c = sub.add_parser("frames", help="save every frame + a keyframe plan and sheet")
    c.add_argument("video"); c.add_argument("-o", "--out", default="twincut_frames")
    c.add_argument("--gap", type=float, default=0.5, help="at least one keyframe every GAP seconds")

    c = sub.add_parser("sounds", help="name the sounds every 0.5 s (needs the [sounds] extra)")
    c.add_argument("video")

    c = sub.add_parser("retime", help="put a generated take on the reference clock, frame by frame")
    c.add_argument("reference"); c.add_argument("take"); c.add_argument("-o", "--out", default="twincut_retime")
    c.add_argument("--start", type=float, default=0.0); c.add_argument("--end", type=float)
    c.add_argument("--slow", type=float, default=1.0, help="factor the reference segment was slowed by before generation")

    c = sub.add_parser("fitvoice", help="fit a new voice line onto the timing of a reference line")
    c.add_argument("take_wav"); c.add_argument("reference"); c.add_argument("start", type=float); c.add_argument("end", type=float)
    c.add_argument("-o", "--out", default="fitted.wav")

    f = sub.add_parser("faces", help="identity and face-shake checks")
    fs = f.add_subparsers(dest="fcmd", required=True)
    c = fs.add_parser("baseline", help="average face of one person from their own photos/videos -> .npy")
    c.add_argument("out_npy"); c.add_argument("files", nargs="+")
    c = fs.add_parser("scan", help="score the main face on EVERY frame against a person (and optionally the original actor)")
    c.add_argument("video"); c.add_argument("identity", help=".npy baseline, photo or video of the person")
    c.add_argument("--other", help="the person who must NOT appear (e.g. the reference actor)")
    c.add_argument("--pass-at", type=float, default=0.6); c.add_argument("--check-at", type=float, default=0.4)
    c.add_argument("--json", help="write every frame's score here")
    c = fs.add_parser("jitter", help="does the face shake more than in the source video?")
    c.add_argument("ours"); c.add_argument("source")

    c = sub.add_parser("greenkey", help="key a green-screen clip into RGBA PNG frames")
    c.add_argument("video"); c.add_argument("-o", "--out", default="keyed")

    a = p.parse_args(argv)
    if a.cmd == "compare":
        from .compare import compare
        rep = compare(a.reference, a.remake, a.out)
        _summary(rep, a.out)
    elif a.cmd == "demo":
        from .compare import compare
        from .demo import make
        print("drawing two test clips ...")
        ref, ours = make(a.out)
        rep = compare(ref, ours, f"{a.out}/report")
        _summary(rep, f"{a.out}/report")
    elif a.cmd == "analyze":
        from .compare import analyze
        _print(analyze(a.video, a.out))
    elif a.cmd == "frames":
        from .compare import frames_breakdown
        _print(frames_breakdown(a.video, a.out, a.gap))
    elif a.cmd == "sounds":
        from .sounds import labels
        for r in labels(a.video):
            print(f'{r["start"]:5.1f}-{r["end"]:5.1f}s  ' + (", ".join(f"{n} {p:.2f}" for n, p in r["labels"]) or "quiet/unclear"))
    elif a.cmd == "retime":
        from .retime import run
        _print(run(a.reference, a.take, a.out, a.start, a.end, a.slow))
    elif a.cmd == "fitvoice":
        from .fitvoice import fit
        _print(fit(a.take_wav, a.reference, a.start, a.end, a.out))
    elif a.cmd == "faces":
        from . import faces
        if a.fcmd == "baseline":
            print(f"{faces.baseline(a.files, a.out_npy)} faces averaged -> {a.out_npy}")
        elif a.fcmd == "scan":
            r = faces.scan(a.video, a.identity, a.other, a.pass_at, a.check_at)
            if a.json:
                json.dump(r, open(a.json, "w"), indent=1)
            r.pop("per_frame")
            _print(r)
            sys.exit(1 if r["counts"]["FAIL"] or r["counts"]["OTHER"] else 0)
        elif a.fcmd == "jitter":
            r = faces.jitter(a.ours, a.source)
            _print(r)
            sys.exit(1 if r["shaking_frames"] else 0)
    elif a.cmd == "greenkey":
        from .greenkey import key_video
        print(f"keyed {key_video(a.video, a.out)} frames -> {a.out}/")


def _summary(rep, out):
    w = max(len(c["check"]) for c in rep["checks"])
    for c in rep["checks"]:
        print(f'  {c["status"]:<5}  {c["check"]:<{w}}  {c["value"]}')
    print(f"\nreport: {out}/report.html   side by side: {out}/{rep['side_by_side']}")


if __name__ == "__main__":
    main()
