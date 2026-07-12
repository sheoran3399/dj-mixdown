---
name: dj-mixdown
description: "Render a folder of sequenced DJ-set tracks into one continuous, beatmatched, EQ-mixed audio file — stereo, EQ-based bass swaps, phrase-aware mix points, and mixer-bus loudness, not a naive crossfade."
triggers:
  - mix these tracks into one set
  - render a dj mix
  - can you mix this like rekordbox
  - turn this playlist into a continuous mix
  - build a dj mixdown
allowed-tools:
  - Read
  - Write
  - Edit
  - Bash
  - Skill
---

## When to invoke this skill

The user has a folder of individual tracks already sorted into play order
(typically named `01_Artist_-_Title.mp3`, `02_...`, etc. — see the "sorting
300 tracks into sets" workflow that usually precedes this) and wants them
rendered into one continuous DJ-mix audio file, the way Rekordbox or a human
DJ would produce one. Don't invoke this for "just crossfade these" one-off
requests where the user explicitly wants something quick and rough — ask
first if unsure, since a full render of a long set takes real wall-clock time
(see Performance notes below).

This skill does **not** produce a naive linear crossfade. It exists because a
naive full-spectrum crossfade was built and directly compared against a real
Rekordbox recording of the same tracks, and the difference was audible and
measurable: muddy overlapping bass, mix points chosen by beat-count alone
with no awareness of song structure, and a quiet, headroom-heavy render next
to a real mixer's hot output. The four fixes below are the actual, verified
difference between "sounds continuous" and "sounds like a DJ mixed it."

## The quality bar (all four, not a subset)

1. **Stereo throughout.** Never downmix to mono for processing — it discards
   stereo width/imaging that a real mixer output has.
2. **EQ-based bass swap at every transition**, not a full-spectrum fade. Split
   each side of the transition into bass (<120Hz) and everything else. Cut
   the outgoing track's bass out and bring the incoming track's bass in with
   a brief gap between them (mimicking a mixer's low-EQ kill knob). Mids/
   highs get a separate, full-window equal-power crossfade. Verified against
   a real recording: a real DJ's bass cut lands near-silent (RMS ratio
   ~0.01-0.02 of peak) within 1-2 seconds; this technique gets to a
   comparable near-silent minimum but more gradually (6-10s), which is worth
   disclosing to the user as a known gap, not silently claiming parity.
3. **Phrase-aware mix points**, not pure beat-counting. Snap the crossfade
   start/end to a detected structural (timbral-change) boundary near the
   beat-count anchor — see `assets/mix_engine.py`'s `snap_to_boundary`. This
   is spectral-change detection (MFCC + agglomerative segmentation), **not**
   true downbeat/bar-1/phrase detection. In direct comparison against a real
   DJ's chosen mix points, this improved one transition and made two others
   land *further* from the human's choice than plain beat-counting did.
   Report this nuance to the user rather than claiming the phrase-snap always
   wins — it's a better default, not a solved problem.
4. **Gain-staging + master limiter**, not a bare peak-normalize. Normalize
   each track's steady-state loudness before mixing (like a DJ setting
   channel trim), then apply a master-bus limiter afterward targeting a real
   measured club-recording loudness (~0.27 RMS at a ~0.97 peak ceiling — see
   `MASTER_TARGET_RMS`/`LIMITER_CEILING` in the script), not just "don't
   clip." A bare-normalize render measured RMS 0.18 against a real reference
   recording's 0.28 — audibly and measurably quieter/flatter.

## Pipeline

### 1. Confirm the track folder and play order

Tracks must be named with a two-digit sequence prefix establishing play
order (`01_...`, `02_...`, ...). If the folder isn't already organized this
way, that's a separate sorting/sequencing task — do that first (see the "sort
N tracks into M DJ sets" workflow), then come back to this skill.

### 2. Check dependencies once per machine

```bash
python3 -c "import librosa, soundfile, numpy, scipy" && echo OK
which ffmpeg
```

`librosa`/`soundfile`/`scipy` via pip if missing. `ffmpeg` (`brew install
ffmpeg` on macOS) is needed for the final MP3 encode; if it's genuinely
unavailable, ship the WAV instead and say so.

### 3. Render

```bash
python3 ~/.claude/skills/dj-mixdown/assets/mix_engine.py \
  "<track_folder>" "<scratch_output>.wav"
```

Run this as a background task — a full-length set (15-20 tracks, ~100 min of
audio) takes several minutes for beat/structure analysis plus real compute
for the stereo phase-vocoder time-stretch. Cache the analysis (the script
already does this automatically, keyed to `<output>.wav.cache/`) so a
re-render after a bug fix or parameter tweak doesn't redo the expensive part.

**Do not write the output file into the same folder as the source tracks
before the run starts** — the script excludes anything starting with
`DJ_Mix` from its own track scan specifically because this was tried and
broke: an earlier mixdown left in the source folder got picked up and mixed
into the new one as an extra "track." Render to a scratch path, verify, then
move/copy the final file into the source folder using the `DJ_Mix_` prefix.

### 4. Verify before treating the output as done

```bash
python3 ~/.claude/skills/dj-mixdown/assets/verify_mix.py "<scratch_output>.wav"
```

This always checks for dropout windows and reports RMS/peak. If a real
DJ-mixed recording of the same or comparable tracks exists (e.g. a Rekordbox
`.cue` + `.wav` in `~/Music/rekordbox/Recording/`), pass `--reference` and
`--at <timestamps>` to compare bass-envelope dip shape and loudness directly
— this is the check that actually surfaces whether the EQ swap and gain
staging are working, not just whether the file is the right length.

A **monotonically increasing per-track cumulative duration** in the render
log is itself a load-bearing check — a crossfade-offset bug once silently
truncated a 100+ minute mix down to 12 minutes while still producing a valid,
playable WAV. Duration-only or dropout-only checks would have missed it.
Read the "total so far" lines in the render log and confirm they only go up.

### 5. Encode and place

```bash
ffmpeg -y -i "<scratch_output>.wav" -codec:a libmp3lame -b:a 320k \
  -metadata title="<Set Title> (DJ Mix)" -metadata artist="<Series/Artist>" \
  "<track_folder>/DJ_Mix_<Set_Name>.mp3"
```

### 6. Report honestly, don't oversell

Tell the user, every time, in plain terms:
- This is stereo, EQ-swapped, phrase-snapped, and loudness-matched to a real
  reference — a real improvement over a naive crossfade.
- It is still not what a human DJ or Rekordbox's own engine produces: the
  bass cut is more gradual than a real knob-turn on longer transitions, and
  the phrase detection is spectral-change detection, not true musical-phrase
  awareness, so some mix points won't land where a human would put them.
- If a reference recording exists, show the actual comparison numbers (bass
  dip depth/shape, RMS/peak deltas) rather than asserting quality.

### 7. Optional next step: documentation

If the folder wasn't already documented by `dj-set-sorting` (tracklist,
narrative, genre/mood tags, cover art), that skill's step 5 covers exactly
that — same track order this skill just rendered, no extra work to redo.

## Performance notes

- Stereo time-stretching (independent L/R phase vocoder) is roughly 2x the
  cost of a mono render.
- MFCC + agglomerative segmentation for phrase detection adds real but modest
  time per track.
- A ~100-minute, 17-track set takes on the order of several minutes of wall
  time end to end on typical hardware, once analysis is cached. Always run
  as a background task and check in rather than blocking on it.

## Known bugs already found and fixed — don't reintroduce them

1. **Cumulative-offset bug**: crossfade math must track where each track's
   *own* timeline (sample 0) lands inside the growing cumulative output
   buffer (`last_track_start` in the script), not just use each track's
   beat/boundary times as if they were absolute indices into the cumulative
   buffer. Getting this wrong silently truncates most of the mix while still
   producing a "valid" file — caught only by checking that cumulative
   duration increases monotonically per track, not by checking final length
   alone.
2. **Phrase-boundary edge bug**: `librosa.segment.agglomerative` includes a
   track's own start and end frames as boundaries. Without filtering those
   out, phrase-snapping can pick "the literal end of the track" as a mix
   point, leaving ~0 samples to crossfade with and crashing the bass filter
   (`sosfiltfilt` needs a minimum input length). Fixed by dropping boundaries
   within 5s of either edge, plus a hard minimum-crossfade-length fallback.
3. **Self-inclusion bug**: writing a finished mixdown into the source track
   folder before a later re-render causes the scanner to pick it up as an
   extra track. Fixed by excluding `DJ_Mix*` filenames from the scan, but the
   safer habit is to render to a scratch path first regardless.
