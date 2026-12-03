"""E2b: do commercial diarisers hear a real voice and its clone as one speaker or two?

    python -m voicebench.experiments.e2_diarisation

Each conversation alternates turns from two sources with a fixed gap. Three kinds are built:
    same_speaker   one LibriSpeech speaker on both sides           expected: 1 speaker
    two_speakers   two different LibriSpeech speakers              expected: 2 speakers
    real_vs_<c>    Jack (take 2) against each data/generated/<c>   the question

The two controls bound the result, as a diariser that splits one real speaker in two or
merges two real speakers says nothing useful about clones. Paid, cached. Providers
without a key in .env are skipped.

Outputs: results/e2/diarisation.csv and results/e2/diarisation.md.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from .. import DATA, RESULTS, SR
from ..audio import load, wav_files
from ..data import librispeech_utterances
from ..providers.assemblyai import AssemblyAI
from ..providers.base import MissingKey, Transcript
from ..providers.deepgram import Deepgram
from ..providers.elevenlabs import ElevenLabs
from ..providers.speechmatics import Speechmatics

OUT = RESULTS / "e2"
GAP_S = 0.6
TURNS_PER_SIDE = 5
N_CONTROL = 5


def build(a: list[np.ndarray], b: list[np.ndarray]) -> tuple[np.ndarray, list[tuple[float, float, str]]]:
    """Interleave turns a0 b0 a1 b1 ... Returns the audio and (start, end, side) per turn."""
    gap = np.zeros(int(GAP_S * SR), dtype=np.float32)
    chunks, turns, t = [], [], 0.0
    for wa, wb in zip(a, b):
        for side, w in (("A", wa), ("B", wb)):
            turns.append((t, t + len(w) / SR, side))
            chunks += [w, gap]
            t += (len(w) + len(gap)) / SR
    return np.concatenate(chunks), turns


def score(tr: Transcript, turns: list[tuple[float, float, str]]) -> dict:
    """Assign each turn the label most of its words carry, then compare the two sides."""
    per_side: dict[str, Counter] = {"A": Counter(), "B": Counter()}
    for start, end, side in turns:
        labels = [w.speaker for w in tr.words
                  if w.kind == "word" and w.speaker is not None and start - 0.2 <= (w.start + w.end) / 2 <= end + 0.2]
        if labels:
            per_side[side][Counter(labels).most_common(1)[0][0]] += 1
    top_a = per_side["A"].most_common(1)[0][0] if per_side["A"] else None
    top_b = per_side["B"].most_common(1)[0][0] if per_side["B"] else None
    n_turns = sum(sum(c.values()) for c in per_side.values())
    # Turn accuracy under the best one-to-one mapping of sides to labels.
    correct = (per_side["A"][top_a] + per_side["B"][top_b]) if top_a != top_b else 0
    return {"n_labels": len(tr.speakers), "sides_separated": top_a is not None and top_a != top_b,
            "turn_accuracy": correct / n_turns if n_turns else float("nan"),
            "labels_A": dict(per_side["A"]), "labels_B": dict(per_side["B"])}


def conversations(seed: int = 0) -> list[tuple[str, str, np.ndarray, list]]:
    rng = np.random.default_rng(seed)
    by_spk: dict[str, list] = {}
    for u in librispeech_utterances(3.0, 8.0):
        by_spk.setdefault(u.speaker, []).append(u)
    speakers = sorted(s for s, us in by_spk.items() if len(us) >= 2 * TURNS_PER_SIDE)
    out = []

    def pick(spk: str, n: int) -> list[np.ndarray]:
        idx = rng.choice(len(by_spk[spk]), size=n, replace=False)
        return [load(by_spk[spk][i].path) for i in idx]

    for i in range(N_CONTROL):
        s = speakers[rng.integers(len(speakers))]
        clips = pick(s, 2 * TURNS_PER_SIDE)
        out.append(("same_speaker", f"same-{i}-{s}", *build(clips[:TURNS_PER_SIDE], clips[TURNS_PER_SIDE:])))
    for i in range(N_CONTROL):
        s1, s2 = rng.choice(speakers, size=2, replace=False)
        out.append(("two_speakers", f"two-{i}-{s1}-{s2}",
                    *build(pick(s1, TURNS_PER_SIDE), pick(s2, TURNS_PER_SIDE))))

    real_dir, gen = DATA / "processed" / "jack" / "test_take2", DATA / "generated"
    if real_dir.exists() and gen.exists():
        real = {p.stem: p for p in wav_files(real_dir)}
        for cond in sorted(d for d in gen.iterdir() if d.is_dir()):
            fake = {p.stem: p for p in wav_files(cond)}
            ids = sorted(set(real) & set(fake))
            # Different sentences on each side, so the text does not repeat within a conversation.
            for i in range(len(ids) // (2 * TURNS_PER_SIDE)):
                block = ids[i * 2 * TURNS_PER_SIDE:(i + 1) * 2 * TURNS_PER_SIDE]
                a = [load(real[j]) for j in block[:TURNS_PER_SIDE]]
                b = [load(fake[j]) for j in block[TURNS_PER_SIDE:]]
                out.append((f"real_vs_{cond.name}", f"{cond.name}-{i}", *build(a, b)))
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    convs = conversations()
    rows = []
    for client in (Deepgram(), AssemblyAI(), Speechmatics(), ElevenLabs()):
        try:
            client.key
        except MissingKey as e:
            print(f"skipping {client.name}: {e}")
            continue
        for kind, conv_id, wav, turns in convs:
            tr = client.transcribe(wav, diarize=True)
            rows.append({"provider": client.name, "model": tr.model, "kind": kind, "conversation": conv_id,
                         "seconds": len(wav) / SR, **score(tr, turns)})
    if not rows:
        print("No provider keys found, nothing to do.")
        return
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "diarisation.csv", index=False)
    table = (df.groupby(["provider", "model", "kind"], sort=False)
             .agg(n=("conversation", "count"), mean_labels=("n_labels", "mean"),
                  separated=("sides_separated", "mean"), turn_accuracy=("turn_accuracy", "mean"))
             .round(2).reset_index())
    md = ("# E2b diarisation\n\n`separated` is the share of conversations in which the two sides received "
          "different majority labels. n is small, so read these as counts.\n\n" + table.to_markdown(index=False) + "\n")
    (OUT / "diarisation.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
