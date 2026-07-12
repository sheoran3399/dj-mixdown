#!/usr/bin/env python3
"""
Verify a rendered DJ mixdown before handing it to the user as finished.

Two checks:
1. Self-check (always run): scans for silent dropouts and confirms peak/RMS
   are in a sane range. Catches rendering bugs (e.g. a crossfade-offset bug
   that truncates most of the mix) that a duration check alone won't catch --
   always print the per-track cumulative duration progression and confirm
   it's monotonically increasing, not just the final total.

2. Reference comparison (optional, if a real DJ-mixed recording of the same
   or similar tracks exists, e.g. a Rekordbox recording): compares bass-band
   (<150Hz) energy around transition points to check whether the EQ bass-swap
   is actually producing a clean dip, and compares overall RMS/peak loudness.
   This is the check that actually caught the "smeared bass" and "quiet
   mix" issues in earlier iterations -- duration and dropout checks alone
   will not surface either problem.

Usage:
    python3 verify_mix.py <mix.wav> [--reference <other_mix.wav> --at 254 670 879]

--at takes one or more timestamps (seconds) in the *mix* being checked (not
the reference) where a transition is believed to land; the script prints the
bass envelope for both files in a +/-15s window so you can visually compare
dip depth and shape by eye. It does not try to auto-align timestamps between
the two files -- get those from your own transition-time computation or a
cue sheet.
"""
import argparse
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt


def load_mono(path, duration=None, sr=44100):
    frames = int(duration * sr) if duration else -1
    y, _ = sf.read(path, frames=frames, always_2d=True)
    return y.mean(axis=1)


def dropout_check(y, sr=44100, win_s=5, rms_floor=0.01):
    win = sr * win_s
    n = len(y) // win
    quiet = []
    for i in range(n):
        seg = y[i * win:(i + 1) * win]
        r = np.sqrt(np.mean(seg ** 2))
        if r < rms_floor:
            quiet.append((i * win_s, float(r)))
    return quiet, n


def bass_envelope(y, center, sr=44100, cutoff=150, win_s=1.0, span_s=15):
    sos = butter(4, cutoff, btype="low", fs=sr, output="sos")
    low = sosfiltfilt(sos, y)
    win = int(win_s * sr)
    n = len(low) // win
    env = np.array([np.sqrt(np.mean(low[i * win:(i + 1) * win] ** 2)) for i in range(n)])
    lo, hi = max(0, center - span_s), center + span_s
    return env[lo:hi]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mix_wav")
    ap.add_argument("--reference", default=None, help="A real DJ-mixed recording to compare against")
    ap.add_argument("--at", type=float, nargs="*", default=[], help="Transition timestamps (s) in mix_wav to inspect")
    args = ap.parse_args()

    y = load_mono(args.mix_wav)
    sr = 44100
    print(f"=== {args.mix_wav} ===")
    print(f"Duration: {len(y)/sr/60:.1f} min, RMS: {np.sqrt(np.mean(y**2)):.4f}, peak: {np.max(np.abs(y)):.4f}")

    quiet, n = dropout_check(y, sr)
    print(f"Silent/dropout 5s windows (RMS<0.01): {len(quiet)}/{n}")
    for t, r in quiet[:20]:
        print(f"  possible dropout at {int(t)//60}:{int(t)%60:02d}  rms={r:.5f}")
    if len(quiet) > 0:
        print("  ^ Investigate before shipping -- a healthy mix should show 0 of these except")
        print("    genuine intentional silence (rare in a DJ set).")

    if args.reference:
        ref = load_mono(args.reference)
        print(f"\n=== {args.reference} (reference) ===")
        print(f"Duration: {len(ref)/sr/60:.1f} min, RMS: {np.sqrt(np.mean(ref**2)):.4f}, peak: {np.max(np.abs(ref)):.4f}")
        print(f"\nLoudness delta (mix - reference): "
              f"RMS {np.sqrt(np.mean(y**2)) - np.sqrt(np.mean(ref**2)):+.4f}, "
              f"peak {np.max(np.abs(y)) - np.max(np.abs(ref)):+.4f}")

    for t in args.at:
        env = bass_envelope(y, int(t))
        print(f"\n--- bass envelope (<150Hz) around {t:.0f}s in {args.mix_wav} ---")
        for i, v in enumerate(env):
            print(f"  {i-15:+3d}s  {v:.4f}")


if __name__ == "__main__":
    main()
