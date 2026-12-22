# Changelog

## 0.2.0 (2026-12-22)
- New `twincut framing`: camera framing of the remake vs the reference at every frame (SIFT similarity), and a
  "Camera framing" check in `twincut compare`. It catches zoomed-in or shifted stretches that face checks miss.
  Burned-in caption rows are left out of the matching.
- New `twincut stills`: check keyframe stills against the reference frame before paying for a generation.
- New `twincut dedup`: drop the repeated frames of 24 fps clips padded to 30.
- New `twincut pose`: same action as the reference, per frame (needs the `pose` extra).
- New `twincut body`: full-body swap check, your person's build vs the reference actor's (needs `pose`).
- New `twincut lipsync`: does a lip-synced face look real or pasted, compared with a real clip (needs `pose`).
- Cut detection: a one-frame spike now counts as a cut even in fast, busy clips, where the old threshold rose
  above the real cuts.
- The face-based framing check is now called "Face framing".
- The demo remake has one more planted mistake: one second zoomed in 10%.
- PLAYBOOK.md: 26 lessons from our own AI remakes. `skills/ai-remake-qc`: an Agent Skill for the whole workflow.

## 0.1.0 (2026-12-15)
- First version: `compare`, `demo`, `analyze`, `frames`, `retime`, `fitvoice`, `faces`, `greenkey`, `sounds`.
