#!/usr/bin/env python3
"""Record prompted sentences, one WAV per sentence. Runs on Linux (arecord) and macOS (ffmpeg).

Run it on the machine the microphone is plugged into. It needs only the Python standard
library, so on a laptop it can be run from a copy of scripts/ and configs/ and the
output directory copied back afterwards.

    python scripts/record.py configs/sentences_test.txt  data/raw/jack/test_take1
    python scripts/record.py configs/sentences_test.txt  data/raw/jack/test_take2
    python scripts/record.py configs/sentences_clone.txt data/raw/jack/clone_ref

Enter starts a take, Enter stops it. After each take: Enter keeps it, r re-records,
p plays it back, q quits. Existing files are skipped, so the script can be resumed.
Use --device to pick a microphone. Linux: a name from `arecord -L`. macOS: with sox
installed (`brew install sox`) and no --device, the input selected in System Settings >
Sound is used. Otherwise ffmpeg records from the audio device index given by --device
(see `ffmpeg -f avfoundation -list_devices true -i ""`, default 0).
"""
import argparse
import array
import math
import platform
import shutil
import signal
import subprocess
import sys
import time
import wave
from pathlib import Path


MAC = platform.system() == "Darwin"


def record(path: Path, device: str, rate: int) -> None:
    if MAC and shutil.which("sox") and device == "default":
        # sox reads Core Audio directly, from the input selected in System Settings > Sound.
        cmd = ["sox", "-q", "-d", "-c", "1", "-r", str(rate), "-b", "16", str(path)]
    elif MAC:
        dev = "0" if device == "default" else device
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "avfoundation", "-i", f":{dev}",
               "-ac", "1", "-ar", str(rate), "-c:a", "pcm_s16le", str(path)]
    else:
        cmd = ["arecord", "-q", "-D", device, "-f", "S16_LE", "-c", "1", "-r", str(rate), str(path)]
    path.unlink(missing_ok=True)
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # Capture starts up to a second after launch, so wait for the file before prompting.
    deadline = time.time() + 10
    while not (path.exists() and path.stat().st_size > 0) and proc.poll() is None and time.time() < deadline:
        time.sleep(0.05)
    if proc.poll() is not None:
        sys.exit(f"    recorder exited with code {proc.returncode}. Command: {' '.join(cmd)}")
    time.sleep(0.3)
    input("    RECORDING, speak now, then press Enter to stop ")
    time.sleep(0.3)
    proc.send_signal(signal.SIGINT)
    proc.wait()


def level(path: Path) -> str:
    """Duration and peak level of a take, with a warning when it is silent or clipped."""
    try:
        with wave.open(str(path)) as w:
            seconds = w.getnframes() / w.getframerate()
            samples = array.array("h", w.readframes(w.getnframes()))
    except Exception as e:
        return f"could not read the file ({e})"
    peak = max((abs(x) for x in samples), default=0)
    db = 20 * math.log10(peak / 32768) if peak else float("-inf")
    note = ""
    if db < -40:
        note = "  << SILENT: check microphone permission and --device"
    elif db < -20:
        note = "  << quiet: move closer or raise input gain"
    elif db > -1:
        note = "  << clipped: lower input gain"
    return f"{seconds:.1f} s, peak {db:.1f} dBFS{note}"


def play(path: Path) -> None:
    subprocess.run(["afplay", str(path)] if MAC else ["aplay", "-q", str(path)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompts", type=Path)
    ap.add_argument("outdir", type=Path)
    ap.add_argument("--device", default="default")
    ap.add_argument("--rate", type=int, default=48000)
    args = ap.parse_args()

    prompts = [l.strip() for l in args.prompts.read_text().splitlines() if l.strip()]
    args.outdir.mkdir(parents=True, exist_ok=True)
    for i, text in enumerate(prompts, 1):
        path = args.outdir / f"{i:02d}.wav"
        if path.exists():
            continue
        while True:
            print(f"\n[{i}/{len(prompts)}]  {text}")
            input("    press Enter to start ")
            record(path, args.device, args.rate)
            print(f"    {level(path)}")
            choice = input("    Enter = keep, r = redo, p = play, q = quit: ").strip().lower()
            while choice == "p":
                play(path)
                choice = input("    Enter = keep, r = redo, p = play, q = quit: ").strip().lower()
            if choice == "r":
                path.unlink(missing_ok=True)
                continue
            if choice == "q":
                sys.exit(0)
            break
    print(f"\nDone. {len(prompts)} files in {args.outdir}")


if __name__ == "__main__":
    main()
