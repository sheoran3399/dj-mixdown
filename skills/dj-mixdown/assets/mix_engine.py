#!/usr/bin/env python3
"""
DJ mixdown engine: renders a folder of sequenced, numbered tracks (01_..., 02_...)
into one continuous, beatmatched, EQ-mixed audio file.

Quality bar (calibrated against a real Rekordbox recording, see skill README):
  - Stereo throughout (not mono).
  - EQ-based bass swap at each transition: low end (<120Hz by default) is cut on
    the outgoing track and brought in on the incoming track with a brief gap
    between them, mimicking a DJ killing the bass EQ on a mixer channel. Mids/
    highs use a separate, full-window equal-power crossfade.
  - Phrase-aware mix points: crossfade start/end points are snapped to detected
    structural (timbral) boundaries near the beat-count anchor, not just "N
    beats before the end." This is spectral-change detection, not true
    downbeat/bar-1 phrase detection — it will not always agree with where a
    human DJ would actually mix, so treat it as a better default, not ground
    truth. Verify against a reference recording if one exists.
  - Per-track gain-staging + a master limiter, targeting a realistic "hot"
    mixer-bus loudness instead of a quiet, headroom-heavy render.

Usage:
    python3 mix_engine.py <track_folder> <output.wav> [options]

<track_folder> must contain tracks named with a leading two-digit sequence
number (01_Artist_-_Title.mp3, 02_..., ...) establishing play order. Any file
starting with "DJ_Mix" is excluded automatically (so re-running against a
folder that already has a prior mixdown in it doesn't feed the mix into itself
-- this bit us once, don't repeat it).

Known limitations worth telling the user about before they treat the output
as a finished master:
  - Time-stretch uses librosa's phase vocoder per-channel; large stretch
    ratios (outside roughly +/-5%) will sound audibly artifacted.
  - The bass-cut speed scales with each transition's crossfade length rather
    than a fixed real-world duration, so it's more gradual than a human's
    instant knob-turn on longer transitions. If matching a fast hard-cut
    matters, tighten BASS_CUT_FRACTION / BASS_IN_FRACTION below or make them
    fixed-seconds instead of fixed-percentage.
  - Structural segmentation (librosa.segment.agglomerative on MFCCs) finds
    timbral change points, not musical phrase/bar-1 boundaries. Don't oversell
    it as "true phrase detection" when reporting results.
"""
import argparse
import os
import sys

import numpy as np
import librosa
import soundfile as sf
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import maximum_filter1d, uniform_filter1d

SR = 44100
CROSSFADE_BEATS = 32          # ~8 bars, the beat-count anchor phrase-snap searches around
PHRASE_TOLERANCE_S = 20.0     # max distance a structural boundary can be from the anchor
BASS_CUTOFF = 120             # Hz, low/high split point for the EQ swap
MIN_CROSSFADE_S = 6.0         # never let a crossfade collapse below this
BASS_CUT_FRACTION = (0.28, 0.45)   # outgoing bass ramps to zero across this % of the window
BASS_IN_FRACTION = (0.52, 0.72)    # incoming bass ramps to full across this % of the window
TRACK_TARGET_RMS = 0.15       # per-track gain-staging target (pre-master)
MASTER_TARGET_RMS = 0.27      # matches a measured real Rekordbox club-recording loudness
LIMITER_CEILING = 0.97


def load_track_list(set_dir):
    files = sorted(
        f for f in os.listdir(set_dir)
        if f.lower().endswith((".mp3", ".wav", ".flac", ".aiff", ".m4a"))
        and not f.startswith("DJ_Mix")
    )
    if not files:
        raise SystemExit(f"No tracks found in {set_dir}")
    return [os.path.join(set_dir, f) for f in files]


def analyze(path, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, os.path.basename(path) + ".npz")
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        yL, yR, bounds = d["yL"], d["yR"], d["bounds"]
        duration = len(yL) / SR
        bounds = bounds[(bounds > 5.0) & (bounds < duration - 5.0)]
        return yL, yR, float(d["tempo"]), d["beats"], bounds

    y, sr = librosa.load(path, sr=SR, mono=False)
    if y.ndim == 1:
        y = np.stack([y, y])
    yL, yR = y[0].astype(np.float32), y[1].astype(np.float32)
    y_mono = y.mean(axis=0)

    onset_env = librosa.onset.onset_strength(y=y_mono, sr=sr)
    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, tightness=100)
    tempo = float(np.atleast_1d(tempo)[0])
    while tempo < 100:
        tempo *= 2
    while tempo > 145:
        tempo /= 2
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)

    # structural ("phrase") boundaries via MFCC agglomerative segmentation.
    # agglomerative() includes the track's own start/end frames as boundaries;
    # drop anything within 5s of either edge or a snap can land on "the
    # literal end of the track" and leave ~0 samples to crossfade with.
    hop = 2048
    mfcc = librosa.feature.mfcc(y=y_mono, sr=sr, hop_length=hop, n_mfcc=13)
    duration = len(y_mono) / sr
    k = max(4, min(16, int(duration / 20)))
    bound_frames = librosa.segment.agglomerative(mfcc, k)
    bound_times = librosa.frames_to_time(bound_frames, sr=sr, hop_length=hop)
    bound_times = bound_times[(bound_times > 5.0) & (bound_times < duration - 5.0)]

    np.savez(cache_path, yL=yL, yR=yR, tempo=tempo, beats=beat_times, bounds=bound_times)
    return yL, yR, tempo, beat_times, bound_times


def snap_to_boundary(candidate_time, boundaries, tolerance=PHRASE_TOLERANCE_S):
    if len(boundaries) == 0:
        return candidate_time, False
    diffs = np.abs(boundaries - candidate_time)
    idx = np.argmin(diffs)
    if diffs[idx] <= tolerance:
        return float(boundaries[idx]), True
    return candidate_time, False


def time_stretch_stereo(yL, yR, rate):
    if abs(rate - 1.0) < 0.001:
        return yL, yR
    sL = librosa.effects.time_stretch(yL, rate=rate)
    sR = librosa.effects.time_stretch(yR, rate=rate)
    n = min(len(sL), len(sR))
    return sL[:n], sR[:n]


def lowpass(y, cutoff=BASS_CUTOFF, sr=SR, order=4):
    sos = butter(order, cutoff, btype="low", fs=sr, output="sos")
    return sosfiltfilt(sos, y)


def raised_cosine(n, rising=True):
    if n <= 0:
        return np.array([])
    t = np.linspace(0, 1, n)
    return (1 - np.cos(t * np.pi)) / 2 if rising else (1 + np.cos(t * np.pi)) / 2


def bass_swap_crossfade(aL, aR, bL, bR):
    n = min(len(aL), len(bL))
    aL, aR, bL, bR = aL[:n], aR[:n], bL[:n], bR[:n]

    a_low_L, a_low_R = lowpass(aL), lowpass(aR)
    a_high_L, a_high_R = aL - a_low_L, aR - a_low_R
    b_low_L, b_low_R = lowpass(bL), lowpass(bR)
    b_high_L, b_high_R = bL - b_low_L, bR - b_low_R

    t = np.linspace(0, 1, n)
    fade_out = np.cos(t * np.pi / 2)
    fade_in = np.sin(t * np.pi / 2)

    bass_out = np.ones(n)
    bass_in = np.zeros(n)
    cut_start, cut_end = int(n * BASS_CUT_FRACTION[0]), int(n * BASS_CUT_FRACTION[1])
    in_start, in_end = int(n * BASS_IN_FRACTION[0]), int(n * BASS_IN_FRACTION[1])
    bass_out[cut_start:cut_end] = raised_cosine(cut_end - cut_start, rising=False)
    bass_out[cut_end:] = 0.0
    bass_in[in_start:in_end] = raised_cosine(in_end - in_start, rising=True)
    bass_in[in_end:] = 1.0

    outL = a_high_L * fade_out + b_high_L * fade_in + a_low_L * bass_out + b_low_L * bass_in
    outR = a_high_R * fade_out + b_high_R * fade_in + a_low_R * bass_out + b_low_R * bass_in
    return outL, outR, n


def limiter_stereo(yL, yR, ceiling=LIMITER_CEILING, window_ms=60, smooth_ms=15, sr=SR):
    peak = np.maximum(np.abs(yL), np.abs(yR))
    win = max(1, int(sr * window_ms / 1000))
    env = maximum_filter1d(peak, size=win)
    smooth_win = max(1, int(sr * smooth_ms / 1000))
    env = uniform_filter1d(env, size=smooth_win)
    env = np.maximum(env, peak)
    gain = np.minimum(1.0, ceiling / np.maximum(env, 1e-9))
    return yL * gain, yR * gain


def rms(y):
    return float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("track_folder", help="Folder of numbered tracks (01_..., 02_...) in play order")
    ap.add_argument("output_wav", help="Output path for the rendered WAV")
    ap.add_argument("--cache-dir", default=None, help="Analysis cache dir (default: <output_wav>.cache/)")
    ap.add_argument("--master-target-rms", type=float, default=MASTER_TARGET_RMS)
    ap.add_argument("--ceiling", type=float, default=LIMITER_CEILING)
    args = ap.parse_args()

    cache_dir = args.cache_dir or (args.output_wav + ".cache")

    tracks = load_track_list(args.track_folder)
    print(f"Found {len(tracks)} tracks")

    analyzed = []
    for i, p in enumerate(tracks):
        yL, yR, tempo, beats, bounds = analyze(p, cache_dir)
        analyzed.append({"path": p, "yL": yL, "yR": yR, "tempo": tempo, "beats": beats, "bounds": bounds})
        print(f"[{i+1}/{len(tracks)}] {os.path.basename(p)} -> {tempo:.1f} BPM, "
              f"{len(beats)} beats, {len(bounds)} phrase boundaries, {len(yL)/SR:.1f}s", flush=True)

    target_bpm = float(np.median([t["tempo"] for t in analyzed]))
    print(f"Target set tempo: {target_bpm:.2f} BPM")

    for t in analyzed:
        rate = target_bpm / t["tempo"]
        t["yL_s"], t["yR_s"] = time_stretch_stereo(t["yL"], t["yR"], rate)
        t["beats_s"] = t["beats"] / rate
        t["bounds_s"] = t["bounds"] / rate
        n = len(t["yL_s"])
        lo, hi = int(n * 0.2), int(n * 0.8)
        steady_rms = rms(np.concatenate([t["yL_s"][lo:hi], t["yR_s"][lo:hi]]))
        gain = (TRACK_TARGET_RMS / steady_rms) if steady_rms > 1e-6 else 1.0
        gain = float(np.clip(gain, 0.3, 3.0))
        t["yL_s"] *= gain
        t["yR_s"] *= gain
        print(f"{os.path.basename(t['path'])}: stretch rate={rate:.4f}, gain-stage x{gain:.2f}")

    outL = analyzed[0]["yL_s"].copy()
    outR = analyzed[0]["yR_s"].copy()
    last_track_start = 0
    n_snapped_out = n_snapped_in = 0

    for i in range(1, len(analyzed)):
        prev, cur = analyzed[i - 1], analyzed[i]
        prev_beats, cur_beats = prev["beats_s"], cur["beats_s"]

        if len(prev_beats) < CROSSFADE_BEATS + 1 or len(cur_beats) < CROSSFADE_BEATS + 1:
            mix_out_rel = max(0.0, len(prev["yL_s"]) / SR - 8.0)
            mix_in_end_rel = min(8.0, len(cur["yL_s"]) / SR)
        else:
            mix_out_rel = prev_beats[-CROSSFADE_BEATS - 1]
            mix_in_end_rel = cur_beats[CROSSFADE_BEATS]

        mix_out_snapped, snapped_out = snap_to_boundary(mix_out_rel, prev["bounds_s"])
        mix_in_snapped, snapped_in = snap_to_boundary(mix_in_end_rel, cur["bounds_s"])

        min_samples = int(MIN_CROSSFADE_S * SR)

        out_start_sample = last_track_start + int(mix_out_snapped * SR)
        out_start_sample = max(last_track_start, min(out_start_sample, len(outL) - 1))
        if len(outL) - out_start_sample < min_samples:
            fallback_start = last_track_start + int(mix_out_rel * SR)
            fallback_start = max(last_track_start, min(fallback_start, len(outL) - 1))
            if len(outL) - fallback_start >= min_samples:
                out_start_sample = fallback_start
            else:
                out_start_sample = max(last_track_start, len(outL) - min_samples)
            snapped_out = False

        in_end_sample = min(int(mix_in_snapped * SR), len(cur["yL_s"]) - 1)
        if in_end_sample < min_samples:
            fallback_end = min(int(mix_in_end_rel * SR), len(cur["yL_s"]) - 1)
            in_end_sample = fallback_end if fallback_end >= min_samples else min(min_samples, len(cur["yL_s"]) - 1)
            snapped_in = False
        in_end_sample = max(in_end_sample, 1)

        n_snapped_out += int(snapped_out)
        n_snapped_in += int(snapped_in)

        aL, aR = outL[out_start_sample:], outR[out_start_sample:]
        bL, bR = cur["yL_s"][:in_end_sample], cur["yR_s"][:in_end_sample]

        cfL, cfR, n = bass_swap_crossfade(aL, aR, bL, bR)
        b_restL, b_restR = cur["yL_s"][n:], cur["yR_s"][n:]

        outL = np.concatenate([outL[:out_start_sample], cfL, b_restL])
        outR = np.concatenate([outR[:out_start_sample], cfR, b_restR])
        last_track_start = out_start_sample

        print(f"Mixed in [{i+1}/{len(analyzed)}] {os.path.basename(cur['path'])} "
              f"(crossfade {n/SR:.1f}s, mix-out {'phrase-snapped' if snapped_out else 'beat-fallback'}, "
              f"mix-in {'phrase-snapped' if snapped_in else 'beat-fallback'}, "
              f"total so far {len(outL)/SR/60:.1f} min)", flush=True)

    n_transitions = len(analyzed) - 1
    print(f"Phrase-snap rate: mix-out {n_snapped_out}/{n_transitions}, mix-in {n_snapped_in}/{n_transitions}")

    pre_rms = rms(np.concatenate([outL, outR]))
    makeup_gain = float(np.clip(args.master_target_rms / pre_rms, 0.5, 4.0))
    outL *= makeup_gain
    outR *= makeup_gain
    print(f"Pre-master RMS: {pre_rms:.4f}, makeup gain x{makeup_gain:.2f}")

    outL, outR = limiter_stereo(outL, outR, ceiling=args.ceiling)
    post_rms = rms(np.concatenate([outL, outR]))
    post_peak = float(np.max(np.maximum(np.abs(outL), np.abs(outR))))
    print(f"Post-limiter RMS: {post_rms:.4f}, peak: {post_peak:.4f}")

    stereo = np.stack([outL, outR], axis=1)
    # explicit 24-bit PCM: soundfile's default subtype for float input is
    # ambiguous across versions, and 16-bit truncates headroom the limiter
    # just spent effort shaping. 24-bit is the studio-standard intermediate.
    sf.write(args.output_wav, stereo, SR, subtype="PCM_24")
    print(f"Wrote {args.output_wav} ({len(outL)/SR/60:.1f} min, stereo)")


if __name__ == "__main__":
    main()
