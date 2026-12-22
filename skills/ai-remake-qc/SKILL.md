---
name: ai-remake-qc
description: Plan, check and report an AI video remake of a reference clip with twincut, frame by frame, so mistakes are caught before anyone else sees them. Use when remaking a trending video with AI actors or voices, checking an AI-generated or lip-synced clip, or writing a QC report for a remake.
---

# AI remake QC with twincut

Use this whenever you remake a reference video with AI (new actors, new voice, generated clips) or check an
AI-generated or lip-synced clip. The goal: the person you hand the video to never has to point out a mistake.
The reasons behind each step are in PLAYBOOK.md of the twincut repo; read it once.

Install the tool: `pip install "twincut[pose] @ git+https://github.com/moyeaseen00/twincut"` (needs ffmpeg).

## 1. Understand the reference first
- `twincut analyze REF.mp4`, `twincut frames REF.mp4`, `twincut sounds REF.mp4` (sounds needs the [sounds] extra).
- Watch it at full speed and look at every 4th frame. Write, second by second, what each person does (eyes, mouth,
  head, hands, body path), every sound and who reacts to it, who makes each laugh (by looking, not by pitch), and
  one line on why it is funny or why it works. Share that summary before you start.

## 2. Prepare, then generate once per clip
- Plan the fewest clips; cut where the camera settles; keyframes at most ~1.5 s apart.
- Confirm in the generator's own docs that it pins the first AND last frame. Don't plan with a model you haven't
  confirmed.
- Make each clip's first and last frame as a still from the reference frame, then:
  `twincut stills REF_FRAME.png STILL.png ...` must PASS for every still (same zoom and place). Also check identity
  (`twincut faces scan` on the stills, against your person and the reference actor) and the full body.
- State the cost (clips x price) and get approval before any paid call. One generation per clip, no test clips.

## 3. After each generated clip
- Look at its first and last 15 frames at full size (no cross-fade, no double image).
- `twincut dedup CLIP.mp4` to remove padded repeats, then `twincut retime REF TAKE --start S --end E`.
- `twincut framing REF OURS` (every frame), `twincut pose REF OURS`, `twincut body OURS REF --person PHOTO`,
  `twincut faces scan OURS person.npy --other actor.npy`, `twincut faces jitter OURS SOURCE`.
- Lip-synced talking: `twincut lipsync OURS --real REAL_CLIP_OF_SAME_PERSON`.
- Fix what fails with your own editing. Never blend frames across a big step; never patch a face frame by frame
  with an image editor (it shakes).

## 4. Final compare and report
- `twincut compare REF FINAL -o report`. Open report.html and the side-by-side video; watch the worst moments.
- Check every action from step 1 line by line against the final. A missing action is a FAIL.
- Report: every check as PASS or FAIL with its evidence (numbers, frame times). Never PASS a check that did not
  run. Never call a FAIL final. List every remaining difference plainly, then a section "What I said that was not
  true" (claims caught before saying them, and claims found false later).
