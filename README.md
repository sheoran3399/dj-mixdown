# dj-mixdown

A Claude Code plugin covering the full DJ-set pipeline: **sort** a folder of
unsorted tracks into coherent sets by how they actually mix together, **build**
each set (tagged files, README, cover art), then **render** a folder into one
continuous, beatmatched, EQ-mixed audio file — the way Rekordbox or a human
DJ would, not a naive crossfade.

Two skills, meant to run in sequence:

1. **`dj-set-sorting`** — clusters and sequences a pile of loose tracks.
2. **`dj-mixdown`** — renders an already-sequenced folder into one mixed file.

## Why this exists

### The sorting problem

A first attempt at organizing a large track collection grouped everything by
which source folder/playlist/artist a track came from. That's a filing
system, not DJ curation — two tracks by the same artist can be harmonically
incompatible, and two tracks from unrelated genres can flow into each other
perfectly. `dj-set-sorting` throws source identity away entirely and clusters
on measured audio compatibility instead: tempo, harmonic key (Camelot),
percussive density, timbral fingerprint (MFCC), and sub-bass energy (to catch
mud risk between bass-heavy tracks). Sequencing then follows a **multi-wave
tension/release curve** — two or three cycles of build-and-release across a
set — instead of one flat build-to-a-single-peak arc.

Verified result on a 229-track real-world collection: source-blind
compatibility clustering before sequencing brought flagged (harmonically/
rhythmically risky) transitions from ~50% down to effectively 0%, because
grouping did the compatibility work upfront instead of hoping same-origin
tracks happened to mix well.

### The rendering problem

A first-pass naive full-spectrum crossfade was built and directly compared
against a real Rekordbox recording of the same tracks. The difference was
audible and measurable: muddy overlapping bass at transitions, mix points
chosen by beat-count alone with no awareness of song structure, and a quiet,
headroom-heavy render next to a real mixer's hot output (RMS 0.18 vs the real
recording's 0.28). `dj-mixdown` bakes in the four fixes that closed most of
that gap:

1. **Stereo throughout** — no mono downmix during processing.
2. **EQ-based bass swap at transitions** — bass and highs crossfade
   independently, mimicking a mixer's low-EQ kill knob, instead of one
   full-spectrum fade that leaves both tracks' basslines clashing.
3. **Phrase-aware mix points** — crossfade points snap to detected
   structural (timbral-change) boundaries near the beat-count anchor,
   instead of pure "N beats before the end."
4. **Gain-staging + master limiter** — per-track loudness normalization
   before mixing plus a master-bus limiter targeting a real measured
   club-recording loudness, instead of a bare peak-normalize.

Renders at 24-bit WAV internally and 320kbps MP3 for the final file.

None of this is claimed to be a perfect match for a human DJ or Rekordbox's
own engine — see each skill's own "known limitations" section for the
specific, measured gaps that remain (the bass cut is more gradual than a
real knob-turn on longer transitions; phrase detection is spectral-change
detection, not true musical-phrase awareness; audio-feature similarity is a
proxy for a DJ's ear, not the same thing).

## What's included

```
dj-mixdown-plugin/
├── .claude-plugin/
│   └── plugin.json
├── skills/
│   ├── dj-set-sorting/
│   │   ├── SKILL.md              # clustering philosophy, pipeline, pitfalls
│   │   └── assets/
│   │       ├── sort_engine.py    # feature extraction, clustering, sequencing
│   │       └── cover_art.py      # abstract cover art generator, 8 styles
│   └── dj-mixdown/
│       ├── SKILL.md              # rendering pipeline, quality bar, known bugs
│       └── assets/
│           ├── mix_engine.py     # the renderer
│           └── verify_mix.py     # dropout/loudness/bass-envelope verification
└── README.md
```

## Requirements

- Python 3 with `librosa`, `soundfile`, `numpy`, `scipy`, `scikit-learn`, `Pillow`, `mutagen`
  (`pip install librosa soundfile numpy scipy scikit-learn Pillow mutagen`)
- `ffmpeg` for the final MP3 encode (`brew install ffmpeg` on macOS)

## Install / test locally

```bash
claude --plugin-dir /path/to/dj-mixdown-plugin
```

Then just ask Claude to sort a folder of tracks into DJ sets, or to mix an
already-sequenced folder into one file — both skills activate automatically
on relevant requests. No slash command needed; these are knowledge/capability
skills, not user-invoked commands.

## Usage (manual)

**1. Sort a pile of tracks into sets:**

```python
import sys; sys.path.insert(0, "skills/dj-set-sorting/assets")
from sort_engine import analyze_track, cluster_tracks, sequence_group

tracks = [analyze_track(p, cache_dir="cache/") for p in all_mp3_paths]
clusters = cluster_tracks(tracks, distance_threshold=0.7)  # tune per collection
for cluster in clusters:
    sequence, transitions = sequence_group(cluster, n_waves=2)
```

Then build the output folder (copy + rename `01_Artist_-_Title.mp3`, tag
Title/TrackNumber via `mutagen`, write a README) and generate cover art:

```bash
python3 skills/dj-set-sorting/assets/cover_art.py "<set_folder>/cover.jpg" \
  --eyebrow "SERIES NAME" --title "Set Title" --tag "GENRE / MOOD" \
  --style radial-pulse --seed 1
```

**2. Render a sequenced folder into a continuous mix:**

```bash
python3 skills/dj-mixdown/assets/mix_engine.py "<track_folder>" "<output>.wav"
python3 skills/dj-mixdown/assets/verify_mix.py "<output>.wav" \
  --reference "<a_real_dj_recording>.wav" --at 254 670 879
ffmpeg -i "<output>.wav" -codec:a libmp3lame -b:a 320k "<track_folder>/DJ_Mix_<name>.mp3"
```

`<track_folder>` must contain tracks named with a leading two-digit sequence
number (`01_Artist_-_Title.mp3`, `02_...`) establishing play order — exactly
what step 1 produces.
