# twincut

**Your AI remake looks right. twincut tells you where it isn't.**

You recreated a viral clip with AI video, new actors and a new voice. It looks close, but a cut lands 4 frames late, the voice is 80 ms behind the lips, the colours are a bit too rich and the grain is wrong. You can't see all of that by eye, but viewers feel it.

twincut puts the reference and your remake side by side and checks them frame by frame: cuts, audio sync, loudness, look (brightness, contrast, saturation, sharpness, grain), framing, headcount and timing drift. You get one HTML report with PASS / FAIL for every check, the worst moments as side-by-side images, and a side-by-side video.

![twincut report on the built-in demo](docs/report.png)

*The built-in demo: a remake with five planted mistakes. twincut finds all five.*

## Try it in one minute

You need Python 3.10+ and `ffmpeg` on your PATH.

```bash
pip install git+https://github.com/moyeaseen00/twincut
twincut demo
```

`twincut demo` draws two short test clips (a reference and a remake with planted mistakes), compares them and writes `twincut_demo/report/report.html`. Open it in a browser.

Then run it on your own videos:

```bash
twincut compare reference.mp4 remake.mp4 -o report
```

## What it checks

| Check | What it means | Passes when |
|---|---|---|
| Duration | same length | within 0.1 s |
| Cuts | every shot change on the same moment | each reference cut matched within 0.1 s, no extra cuts |
| Audio offset | sound in sync with the reference | within 40 ms |
| Loudness | same perceived level (EBU R128) | within 1 LU |
| Look: brightness, contrast, saturation | same grade | ours ÷ reference between 0.90 and 1.10 |
| Look: sharpness | not over-sharpened or soft | between 0.70 and 1.15 |
| Look: grain | same noise texture | between 0.75 and 1.25 |
| Framing | faces the same size and place | no run of 3+ frames far off |
| Headcount | same number of visible faces | flags seconds that differ |
| Reaction size | expressions as big as the reference | flags reactions under half the size |
| Sound events, camera motion | extra information | shown as INFO, never fail |

Captions and on-screen text are masked out before the look is measured, so a different subtitle does not count as a grading change. The "difference over time" curve removes colour grading first, so it shows timing and pose mistakes.

These ranges are starting points that worked for vertical social clips. They are constants at the top of `twincut/compare.py`; change them if your work needs other limits.

## Every command

| Command | What it does |
|---|---|
| `twincut compare REF OURS -o DIR` | the full report: `report.html`, `report.json`, `side_by_side.mp4`, worst-moment images |
| `twincut demo` | test clips with planted mistakes, then a compare |
| `twincut analyze VIDEO` | measure one video: cuts, look, motion, onsets, loudness |
| `twincut frames VIDEO` | save every frame, a keyframe plan (`keyframes.json`) and a contact sheet |
| `twincut retime REF TAKE --start S --end E` | put a generated take on the reference clock, frame by frame (dynamic time warping) |
| `twincut fitvoice TAKE.wav REF START END` | stretch a new voice line onto the timing of a reference line (uses `rubberband` if installed) |
| `twincut faces baseline person.npy IMAGES…` | average face of one person from their own photos |
| `twincut faces scan VIDEO person.npy` | is it the same person in every frame? PASS / CHECK / FAIL per frame |
| `twincut faces jitter OURS SOURCE` | does the face shake more than in the source? |
| `twincut greenkey VIDEO` | key a green-screen clip into transparent PNG frames |
| `twincut sounds VIDEO` | name the sounds every 0.5 s (needs the `sounds` extra) |

`faces scan` and `faces jitter` exit with code 1 on failure, so they work in scripts and CI.

## Install options

```bash
pip install "twincut[ocr] @ git+https://github.com/moyeaseen00/twincut"     # better caption masking (rapidocr)
pip install "twincut[sounds] @ git+https://github.com/moyeaseen00/twincut"  # sound labels (torch + transformers, large)
```

Optional system tools: `rubberband` (better voice fitting). On Ubuntu: `sudo apt install ffmpeg rubberband-cli`. On macOS: `brew install ffmpeg rubberband`.

The face models (YuNet and SFace from the OpenCV model zoo) download on first use into `~/.cache/twincut`. Set `TWINCUT_MODELS` to use another folder.

## Who it is for

- People remaking trending clips with AI video tools who want the remake to match the original's timing and look.
- Editors who need a second pair of eyes before a client sees a cut.
- Anyone testing an AI video model: run the same reference through several models and compare the reports.

## Honest limits

- twincut measures. It does not judge acting, humour or whether a line lands. A remake can pass every check and still feel wrong; look at the worst moments yourself.
- Cut detection works on clear shot changes. Slow cross-fades and whip pans can be missed or counted twice.
- The face checks use one detector and one recognizer. Small, turned or blurred faces can be missed (NOFACE), and lighting changes move the score. Treat CHECK as "look at this frame", not as a verdict.
- Audio offset is measured on the whole track. If only one line is out of sync, the overall number can still pass; look at the sound events line.
- It runs on CPU. In our test a 6-second 720×1280 pair took about 40 seconds on a 2-core machine with no GPU. Time grows with length and resolution, so long or 4K files take much longer.

## Responsible use

twincut checks videos; it does not make faces or voices. It contains no face swap and no voice cloning. If you use it alongside tools that do, use only people who agreed to it, label AI content where platforms or laws require, and don't pass anyone off as someone they are not. See [ETHICS.md](ETHICS.md).

## Credits

- [OpenCV](https://opencv.org/) and the OpenCV model zoo: YuNet face detector (MIT) and SFace face recognizer (Apache-2.0).
- [librosa](https://librosa.org/), [SciPy](https://scipy.org/), [soundfile](https://github.com/bastibe/python-soundfile), [NumPy](https://numpy.org/).
- [FFmpeg](https://ffmpeg.org/) for decoding, loudness (ebur128) and the side-by-side video.
- Optional: [Rubber Band](https://breakfastquay.com/rubberband/), [RapidOCR](https://github.com/RapidAI/RapidOCR), and the Audio Spectrogram Transformer via [transformers](https://github.com/huggingface/transformers).

Each keeps its own licence.

## Roadmap

- Per-shot look checks (today the look is measured over the whole clip).
- Lip-sync offset per spoken line.
- A small web page where you drop two files and get the report.

Ideas and pull requests are welcome: open an issue.

## Licence

MIT. See [LICENSE](LICENSE).
