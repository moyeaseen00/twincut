# The AI remake playbook

What went wrong in our own AI video work (remakes of trending clips, ads with AI actors, lip-synced presenters),
how we found it, and the check that catches it now. Every rule here cost us a redo, a paid generation or a
client's trust before we wrote it down. Names and clients are left out; the numbers are real.

The short version: **a remake can pass every check you thought of and still look wrong.** Each failure below
passed the checks that existed at the time.

## Before you generate anything

1. **Understand the reference before you touch a tool.** Watch it at full speed, then as a strip of every 4th
   frame. Write down what each person does second by second (eyes, mouth, head, hands, the body's path) and why
   it is funny. A remake that copies the picture but misses the joke is a failed remake. We re-voiced a line
   that belonged to an off-screen AI voice and killed the joke; we replaced two meme pictures with "nice" ones
   and lost the punchline.
2. **Name every sound.** `twincut sounds` labels each half second (speech, laugh, cough, door, music...). One
   remake under-reacted to sounds nobody had identified; the face moved 2-5x less than the reference's.
3. **Find out who makes each laugh or scream by looking, not by pitch.** A man's falsetto laugh was assigned to
   the woman's voice because it was high.
4. **Check the generator can do the job before you plan with it.** One model promised to start and end on our
   stills and did not, three times; it also had a hidden weekly video limit. Confirm in the model's own docs that
   it pins the FIRST and LAST frame.
5. **One generation per clip.** Prepare everything first: keyframe stills for the first and last frame of each
   clip, made from the reference frame and checked (`twincut stills`), the prompt with every beat timed, the cost
   stated. Then generate once. "Let's see what comes out" generations are how budgets disappear.
6. **Plan the fewest clips, cut at moments where the camera settles.** Keyframes about 1.5 s apart at most.

## After you generate

7. **Look at the first and last 15 frames of every clip at full size.** One model cross-faded into its end
   still and left a double image for 0.4 s.
8. **Remove repeated frames first** (`twincut dedup`). Many models render 24 fps and pad to 30 by repeating every
   5th frame; retiming with the repeats left in makes the camera stutter.
9. **Retime frame by frame, not with one speed factor.** A generated take's speed drifts inside a shot by up to
   0.34 s. `twincut retime` matches every frame to the reference by pose (dynamic time warping).
10. **Never blend two frames across a big step.** Optical-flow in-betweens across a jump of 24 frames doubled the
    edges of a cabinet. Move the nearest real frame instead.
11. **Check the camera framing on every frame** (`twincut framing`). Two stretches of one remake were 1.04-1.59x
    tighter and up to 22% of the height off. Cuts, sync, look, pose and face checks all passed, and contact
    sheets every 0.5 s did not show it.
12. **Check the action, not just the boxes** (`twincut pose`). An actor tossed an armful overhead where the
    reference swung it sideways; every size and timing number passed.
13. **A person swap is a full-body swap** (`twincut body`). Keep only what the reference person DOES; everything
    they ARE (face, hair, build, neck) must be your person's. One model kept the reference actress's heavier body
    and hair under the new face; another made a slim neck 4-11% wider when hands grabbed it.
14. **Check identity on every frame, not a few** (`twincut faces scan`). A face that was right on the frames we
    looked at turned into someone else for a second after a head turn. Score against your person AND the
    reference actor: one swap looked new by eye but scored closer to the original actor.
15. **A moving face needs one identity on every frame.** Fixing frames one by one with an image editor gives a
    face that is right in every frame and shakes in motion (`twincut faces jitter`).
16. **A still pose with a gesture leaks.** A keyframe with a hand over the mouth made the model hold that hand
    there for 2 seconds of another moment.
17. **Lip-sync: check the jaw, not only the sync.** Perfect audio sync can still look like a pasted mouth: the
    chin follows the old words, or the skin around the mouth swims (`twincut lipsync`, compared with a real clip
    of the same person). Close the lips in the pauses.

## Look and sound

18. **Don't make it cleaner than the reference.** The remakes viewers called "AI-looking" were 32-53% sharper
    and up to 40% more saturated than their reference; the ones they liked were slightly softer. Mask captions
    before measuring sharpness, or the text inflates it.
19. **Measure the look per shot.** One grade for the whole video made one shot pass and the other fail.
20. **Clothing colour moves saturation.** Navy vs royal-blue scrubs dropped whole-frame saturation to 0.73x with
    a correct grade. Measure the background with people masked before grading.
21. **Loudness: raise the voices, not the room.** Normalising the whole mix made the background hum 10 dB louder
    than the reference in the pauses.
22. **Check every spoken word in the final mix.** A word that was clear in the voice take was masked by the music
    in the mix; another was cut by a click-removal trim.

## Honesty

23. **No PASS without a check that ran.** Write the evidence next to every PASS: numbers, frame times.
24. **When a person finds a mistake your report marked PASS, fix the check the same day.** Most of the checks in
    this repo exist because of exactly that.
25. **A number never overrules your eyes.** A face stabiliser cut the shake number from 23 to 3 while melting the
    face and the wall into a smear. A camera check once counted a person's own movement as camera movement.
26. **End every report with "What I said that was not true".** Claims you were about to make and caught, and
    claims you made and later found false.
