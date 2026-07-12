---
name: dj-set-sorting
description: This skill should be used when the user asks to "sort these tracks into sets", "organize this folder into DJ sets", "group these tracks by set", "build sets from this playlist", or otherwise hands over a folder of loose, unsorted tracks and wants them organized into coherent DJ sets by how they actually mix together (rhythm, key, timbre, energy) — never by source folder, artist, or which "radio" compilation a track happened to be ripped from. Use before dj-mixdown.
version: 1.0.0
license: MIT
---

## The core rule: never sort by artist or source folder

This skill exists because a first attempt at this task grouped 229 tracks into
9 sets primarily by which source folder each track came from (a "Bedouin"
pool, an "Adam Ten" pool, a "SIDEPIECE" pool, and so on). The user rejected
that outright: **"i am not a fan of sorting the pieces by artists."** Source
folder, artist, and which curated "radio" compilation a track was ripped from
are metadata, not music. Two tracks by the same artist can be harmonically
and rhythmically incompatible; two tracks from completely different scenes
can flow into each other perfectly. Grouping by origin is a filing system,
not a DJ set.

**Never use pool/artist/source-folder identity as a grouping signal.** Pool
the entire track collection into one undifferentiated set of candidates
before any clustering begins, then let the audio itself — not its folder of
origin — decide what belongs together.

## The actual criteria (verbatim from the user's own challenge)

> "seamless track selection, masterful phrasing, and emotional pacing.
> Rather than rushing from one drop to the next, a successful set builds a
> hypnotic 'story' by blending complementary rhythms, managing EQs without
> muddying the mix, and manipulating tension and release."

Break this into what's actually measurable and buildable:

1. **Seamless track selection** — tracks land in the same set because they
   are demonstrably compatible (tempo, key, timbre, rhythmic character), not
   because they share a source folder.
2. **Complementary rhythms** — go beyond BPM matching. Measure percussive
   density (how busy/sparse the drums are), the percussive-vs-harmonic
   balance (via HPSS), and a broad timbral fingerprint (MFCC). Two tracks at
   the same BPM can still clash badly if one is a sparse minimal groove and
   the other is a dense, busy breakbeat — that's a rhythm mismatch a BPM
   number alone won't catch.
3. **Managing EQs without muddying the mix** — this is partly a rendering
   concern (see `dj-mixdown`'s EQ-based bass swap), but at the *sorting*
   stage it means: don't place two bass-heavy, sub-frequency-dense tracks
   back to back without something to bridge them. Measure sub-bass energy
   (<150Hz band) per track and factor its similarity/clash risk into the
   compatibility score.
4. **Manipulating tension and release** — the energy arc within a set should
   not be a single monotonic build-peak-close. A "hypnotic story" has
   multiple waves: tension rising, a release or breather, tension building
   again, possibly more than once, before a final resolution. A single-arc
   template (what an earlier version of this skill used) is a shortcut, not
   a story — build a multi-wave energy target curve instead (see
   `assets/sort_engine.py`'s `multi_wave_target_energy`).
5. **Masterful phrasing** — sequencing should prefer transitions where the
   *next* track's character extends or answers the current one (compatible
   key, compatible rhythm, a deliberate mood shift) over transitions chosen
   just because they're next in some arbitrary order.

## Pipeline

### 1. Extract rich per-track features, not just BPM/key

The bare minimum (BPM, Camelot key, overall RMS energy) is not enough to
judge rhythmic or timbral compatibility. For every track, extract:

- BPM and Camelot key (as before)
- **Percussive ratio**: `librosa.effects.hpss` split, then
  `RMS(percussive) / (RMS(percussive) + RMS(harmonic))` — how drum-driven
  vs. melodic/harmonic a track is.
- **Onset density**: onsets per second via `librosa.onset.onset_detect` — a
  proxy for rhythmic busyness/syncopation.
- **Bass-band energy**: RMS of a <150Hz low-passed version — for mud-risk
  scoring between adjacent tracks.
- **Timbral fingerprint**: mean MFCC vector (13 coefficients) — used for
  cosine-similarity comparisons between tracks, independent of genre labels
  or source folder.
- **Overall RMS energy and spectral centroid** (as before, for the energy
  arc and brightness).

See `assets/sort_engine.py`'s `analyze_track` for the full extraction.

### 2. Build a compatibility distance, not a genre bucket

For any two tracks A and B, compute a weighted distance combining:

- BPM proximity (tracks within ~6% of each other are very compatible;
  penalize sharply beyond that, matching real DJ beatmatching tolerance)
- Camelot harmonic distance (same key = 0, relative major/minor = small,
  adjacent on the wheel = small, everything else = large)
- Timbral cosine distance (MFCC vectors)
- Percussive-ratio difference (busy vs. sparse mismatch)
- Bass-band energy difference (mud-risk between two heavy-bass tracks)

This distance is what determines whether two tracks belong in the same set —
**not** whether they came from the same folder. See
`assets/sort_engine.py`'s `compatibility_distance`.

### 3. Cluster the whole pool, source-blind

Run hierarchical/agglomerative clustering (or a graph-community method) on
the full compatibility distance matrix across the *entire* collection at
once. Let the natural cluster count and membership emerge from the audio,
not from a pre-decided number of sets or source folders. If the result
doesn't divide cleanly, report the natural groupings you found and propose a
split with reasoning — same discipline as the original "sort N tracks into M
sets" workflow, but the *inputs* to that grouping decision must be musical
compatibility, never source metadata.

**Present the discovered groupings to the user before building anything.**
Cluster count, size, and character will not be predictable in advance —
confirm before doing the full sequencing + folder-build for potentially
hundreds of tracks.

### 4. Sequence for a multi-wave story, not a single arc

Within each confirmed group, sequence using:

- A **multi-wave target energy curve** (2-3 tension/release cycles across
  the set, not one build-peak-close shape) — see
  `multi_wave_target_energy` in `assets/sort_engine.py`.
- Greedy or 2-opt-style path selection that scores each candidate next track
  by (a) how close its energy is to the current point on the wave curve, (b)
  harmonic/rhythmic/timbral compatibility with the previous track, and (c) a
  mud-risk penalty if both are bass-heavy with similar sub-frequency
  character and no time has passed since the last bass-heavy track.
- Report the resulting arc back to the user in plain language — where the
  tension builds, where it releases, where it resolves — not just a BPM/key
  table. That's the difference between documenting a sequence and describing
  a story.

### 5. Build the output folders: copy, tag, document, and cover

Once a group's sequence is confirmed:

- Copy (never move) tracks into a numbered destination folder
  (`01_Artist_-_Title.mp3`, `02_...`), preserving originals.
- Write the sequence number into both the ID3 Title tag (prefixed, e.g. `01
  Cold Start`) and the Track Number tag (`N/total`) — Rekordbox and similar
  DJ software read tags, not filenames, so the play order needs to live in
  the metadata too, not just the filename.
- Write a `README.md` per set: genre tags, mood tags, a narrative in
  mood/scene/tension-release language (not a track-by-track rundown, no
  em-dashes, no AI-writing tics — hedge openers, "not just X but Y," rule-
  of-three adjective padding), a set-notes section documenting the arc and
  any flagged transitions, and the full tracklist as a reference table.
- Generate cover art with `assets/cover_art.py`: a shared "chrome" (title/
  eyebrow/tag overlay, consistent across a series) wrapping a swappable
  abstract background style. Pick or tune a style based on the set's actual
  measured character (BPM, percussive_ratio, bass_energy) and its narrative,
  not just whichever style is first in the list — see the module's own
  docstring for the available styles and the reasoning per style.

```bash
python3 assets/cover_art.py "<set_folder>/cover.jpg" \
  --eyebrow "SERIES NAME" --title "Set Title" --tag "GENRE / MOOD" \
  --style radial-pulse --seed <vary-per-set>
```

### 6. Hand off to `dj-mixdown` for rendering

Once sets are sorted, sequenced, and documented, `dj-mixdown` (a separate
skill) handles turning a folder into a continuous mixed audio file. That
skill already implements EQ-based bass swaps at the rendering stage; this
skill's job is making sure the *right tracks are next to each other* in the
first place so that rendering step has good material to work with.

## Known limitation, state it plainly

MFCC/percussive/onset features are real signal, not guesses, but they are
still a proxy for "how a human DJ would judge whether two tracks blend."
Audio feature similarity is not the same as lived mixing experience —
report this honestly rather than implying the clustering is equivalent to a
skilled DJ's ear. Flag any grouping or transition that looks numerically fine
but might be a poor real-world call (e.g. two tracks that are timbrally
similar but tonally at odds, like a happy-sounding track and a genuinely dark
one at the same BPM/key) if you can tell from the actual titles/artists/mood
context, even if the numbers say they're compatible.
