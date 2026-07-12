#!/usr/bin/env python3
"""
DJ set sorting engine: clusters a pile of tracks into coherent sets by
rhythmic/harmonic/timbral compatibility, never by source folder or artist.

See SKILL.md for the full philosophy. Short version: a first attempt at this
grouped tracks by which source folder they came from (a "Bedouin" pool, an
"Adam Ten" pool, etc.) and the user rejected it outright -- source metadata
is not music. This engine pools every track together and lets audio
similarity, not folder-of-origin, decide what belongs in the same set.

Usage as a library (typical call pattern):

    tracks = [analyze_track(path) for path in all_mp3_paths]
    clusters = cluster_tracks(tracks, distance_threshold=0.55)
    for cluster in clusters:
        sequence, transitions = sequence_group(cluster, n_waves=2)

Command-line usage (prints cluster membership + basic stats, does not build
folders -- wire that up per-project since output layout varies):

    python3 sort_engine.py <folder_of_mp3s_recursive>
"""
import argparse
import os
import sys

import numpy as np
import librosa
from scipy.signal import butter, sosfiltfilt
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

SR = 22050
CLIP_OFFSET = 45
CLIP_DURATION = 75
BASS_CUTOFF = 150

MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
PITCH_CLASSES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
CAMELOT_MAJOR = {'C': '8B', 'G': '9B', 'D': '10B', 'A': '11B', 'E': '12B', 'B': '1B',
                 'F#': '2B', 'C#': '3B', 'G#': '4B', 'D#': '5B', 'A#': '6B', 'F': '7B'}
CAMELOT_MINOR = {'A': '8A', 'E': '9A', 'B': '10A', 'F#': '11A', 'C#': '12A', 'G#': '1A',
                 'D#': '2A', 'A#': '3A', 'F': '4A', 'C': '5A', 'G': '6A', 'D': '7A'}


def detect_key(y, sr):
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    chroma_mean = chroma.mean(axis=1)
    best_score, best_key, best_mode = -np.inf, None, None
    for shift in range(12):
        s_maj = np.corrcoef(chroma_mean, np.roll(MAJOR_PROFILE, shift))[0, 1]
        s_min = np.corrcoef(chroma_mean, np.roll(MINOR_PROFILE, shift))[0, 1]
        if s_maj > best_score:
            best_score, best_key, best_mode = s_maj, PITCH_CLASSES[shift], 'major'
        if s_min > best_score:
            best_score, best_key, best_mode = s_min, PITCH_CLASSES[shift], 'minor'
    camelot = CAMELOT_MAJOR[best_key] if best_mode == 'major' else CAMELOT_MINOR[best_key]
    return f"{best_key} {best_mode}", camelot


def detect_tempo(y, sr):
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo, _ = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
    tempo = float(np.atleast_1d(tempo)[0])
    while tempo < 100:
        tempo *= 2
    while tempo > 160:
        tempo /= 2
    return tempo


def analyze_track(path, cache_dir=None):
    """Extract the full feature set used for compatibility scoring."""
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, os.path.basename(path) + ".npz")
        if os.path.exists(cache_path):
            d = np.load(cache_path)
            return {
                'path': path, 'bpm': float(d['bpm']), 'key': str(d['key']),
                'camelot': str(d['camelot']), 'rms_energy': float(d['rms_energy']),
                'spectral_centroid': float(d['spectral_centroid']),
                'percussive_ratio': float(d['percussive_ratio']),
                'onset_density': float(d['onset_density']),
                'bass_energy': float(d['bass_energy']),
                'mfcc_mean': d['mfcc_mean'],
            }

    y, sr = librosa.load(path, sr=SR, mono=True, offset=CLIP_OFFSET, duration=CLIP_DURATION)
    tempo = detect_tempo(y, sr)
    key, camelot = detect_key(y, sr)
    rms_energy = float(np.mean(librosa.feature.rms(y=y)[0]))
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)[0]))

    y_perc, y_harm = librosa.effects.hpss(y)
    perc_rms = np.sqrt(np.mean(y_perc ** 2))
    harm_rms = np.sqrt(np.mean(y_harm ** 2))
    percussive_ratio = float(perc_rms / (perc_rms + harm_rms + 1e-9))

    onsets = librosa.onset.onset_detect(y=y, sr=sr, units='time')
    onset_density = float(len(onsets) / (len(y) / sr))

    sos = butter(4, BASS_CUTOFF, btype='low', fs=sr, output='sos')
    bass_energy = float(np.sqrt(np.mean(sosfiltfilt(sos, y) ** 2)))

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean = mfcc.mean(axis=1)

    result = {
        'path': path, 'bpm': round(tempo, 1), 'key': key, 'camelot': camelot,
        'rms_energy': round(rms_energy, 5), 'spectral_centroid': round(centroid, 1),
        'percussive_ratio': round(percussive_ratio, 4), 'onset_density': round(onset_density, 3),
        'bass_energy': round(bass_energy, 5), 'mfcc_mean': mfcc_mean,
    }

    if cache_dir:
        np.savez(cache_path, **result)

    return result


def camelot_distance(a, b):
    if not a or not b:
        return 1.0
    try:
        na, la = int(a[:-1]), a[-1]
        nb, lb = int(b[:-1]), b[-1]
    except (ValueError, IndexError):
        return 1.0
    if na == nb and la == lb:
        return 0.0
    if na == nb and la != lb:
        return 0.15
    diff = min(abs(na - nb), 12 - abs(na - nb))
    if diff == 1 and la == lb:
        return 0.25
    return 0.55 + diff * 0.04


def compatibility_distance(a, b, weights=None):
    """Lower = more compatible. This is the core 'never sort by artist'
    function -- it only looks at measured audio characteristics."""
    w = weights or {'bpm': 0.25, 'camelot': 0.20, 'timbre': 0.30, 'percussive': 0.15, 'bass': 0.10}

    bpm_ratio = max(a['bpm'], b['bpm']) / min(a['bpm'], b['bpm']) if min(a['bpm'], b['bpm']) > 0 else 2.0
    bpm_cost = min(1.0, max(0.0, (bpm_ratio - 1.0) / 0.15))  # ~6% is near-free, 21%+ maxes out

    camelot_cost = camelot_distance(a['camelot'], b['camelot'])

    mfcc_a, mfcc_b = a['mfcc_mean'], b['mfcc_mean']
    cos_sim = np.dot(mfcc_a, mfcc_b) / (np.linalg.norm(mfcc_a) * np.linalg.norm(mfcc_b) + 1e-9)
    timbre_cost = (1 - cos_sim) / 2  # cosine sim in [-1,1] -> cost in [0,1]

    percussive_cost = abs(a['percussive_ratio'] - b['percussive_ratio'])

    bass_range = max(a['bass_energy'], b['bass_energy'], 1e-6)
    bass_cost = abs(a['bass_energy'] - b['bass_energy']) / bass_range

    return (w['bpm'] * bpm_cost + w['camelot'] * camelot_cost + w['timbre'] * timbre_cost +
            w['percussive'] * percussive_cost + w['bass'] * bass_cost)


def cluster_tracks(tracks, distance_threshold=0.55):
    """Source-blind clustering: only compatibility_distance decides grouping.
    Returns a list of clusters (each a list of track dicts). Tune
    distance_threshold to control how many natural clusters emerge --
    lower = more, smaller, tighter clusters; higher = fewer, looser ones."""
    n = len(tracks)
    if n < 2:
        return [tracks]

    dist_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = compatibility_distance(tracks[i], tracks[j])
            dist_matrix[i, j] = dist_matrix[j, i] = d

    condensed = squareform(dist_matrix, checks=False)
    Z = linkage(condensed, method='average')
    labels = fcluster(Z, t=distance_threshold, criterion='distance')

    clusters = {}
    for track, label in zip(tracks, labels):
        clusters.setdefault(label, []).append(track)
    return list(clusters.values())


def multi_wave_target_energy(pos_frac, n_waves=2):
    """Multiple tension/release cycles across the set instead of one
    build-peak-close arc. n_waves=2 gives two rises and two releases before
    a final resolution; tune per set length (shorter sets: 1-2 waves, longer
    sets: 2-3)."""
    base = 0.35 + 0.15 * pos_frac  # gentle overall upward drift across the set
    wave = 0.30 * np.sin(pos_frac * n_waves * np.pi * 2 - np.pi / 2)
    # taper the wave amplitude down near the very end for a settled close
    taper = 1.0 if pos_frac < 0.9 else max(0.3, 1.0 - (pos_frac - 0.9) * 7)
    return float(np.clip(base + wave * 0.5 * taper, 0.05, 0.95))


def sequence_group(tracks, n_waves=2, harmonic_weight=0.8, mud_penalty=0.3, mud_window=2):
    """Sequence a cluster for a multi-wave emotional arc. mud_window: number
    of preceding tracks checked for bass-heavy clash risk (not just the
    immediately preceding one -- two heavy-bass tracks with one lighter
    track between them can still read as muddy back-to-back energy)."""
    n = len(tracks)
    if n == 0:
        return [], []

    sorted_by_energy = sorted(tracks, key=lambda t: t.get('rms_energy', 0))
    for i, t in enumerate(sorted_by_energy):
        t['_energy_rank'] = i / (n - 1) if n > 1 else 0.5

    bass_vals = [t['bass_energy'] for t in tracks]
    bass_high_threshold = np.percentile(bass_vals, 70) if len(bass_vals) > 2 else max(bass_vals)

    remaining = tracks.copy()
    sequence = []
    transitions = []

    for pos in range(n):
        pos_frac = pos / (n - 1) if n > 1 else 0
        target = multi_wave_target_energy(pos_frac, n_waves=n_waves)

        def score(t):
            energy_cost = abs(t['_energy_rank'] - target)
            harmonic_cost = 0.0
            if sequence:
                harmonic_cost = compatibility_distance(sequence[-1], t) * harmonic_weight
            mud_cost = 0.0
            if t['bass_energy'] >= bass_high_threshold:
                recent = sequence[-mud_window:] if len(sequence) >= mud_window else sequence
                if any(r['bass_energy'] >= bass_high_threshold for r in recent):
                    mud_cost = mud_penalty
            return energy_cost + harmonic_cost + mud_cost

        best = min(remaining, key=score)
        if sequence:
            d = compatibility_distance(sequence[-1], best)
            transitions.append({
                'from': sequence[-1]['path'], 'to': best['path'],
                'compatibility_distance': round(d, 3), 'flagged': d > 0.45,
            })
        sequence.append(best)
        remaining.remove(best)

    return sequence, transitions


def find_mp3s(folder):
    paths = []
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith('.mp3'):
                paths.append(os.path.join(root, f))
    return sorted(paths)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="Folder to scan recursively for .mp3 files")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--distance-threshold", type=float, default=0.55)
    ap.add_argument("--n-waves", type=int, default=2)
    args = ap.parse_args()

    paths = find_mp3s(args.folder)
    print(f"Found {len(paths)} tracks (recursive, source folder ignored for grouping)")

    tracks = []
    for i, p in enumerate(paths):
        t = analyze_track(p, cache_dir=args.cache_dir)
        tracks.append(t)
        print(f"[{i+1}/{len(paths)}] {os.path.basename(p)} -> {t['bpm']} BPM {t['camelot']} "
              f"perc={t['percussive_ratio']:.2f} onset_density={t['onset_density']:.2f}", flush=True)

    clusters = cluster_tracks(tracks, distance_threshold=args.distance_threshold)
    clusters.sort(key=len, reverse=True)
    print(f"\n{len(clusters)} natural clusters found (source-blind):")
    for i, c in enumerate(clusters):
        bpms = [t['bpm'] for t in c]
        print(f"  Cluster {i+1}: {len(c)} tracks, BPM {min(bpms):.0f}-{max(bpms):.0f}")


if __name__ == '__main__':
    main()
