"""Synthetic LoCoMo-format data for the laptop smoke test: 4 conversations of 5 sessions x 60 turns
(about 3,150 Qwen tokens each), one "moved to <city>" fact per session with a question on it.

Not data for any result: it only exercises every stage of E15 and E16 end to end.
Usage: python experiments/smoke/make_data.py OUTPUT_DIR
"""
import json
import random
import sys
from pathlib import Path

from jeval_v2.locomo import segment_sample

CITIES = ["Boston", "Denver", "Austin", "Seattle", "Chicago", "Portland"]
FILLERS = ["That sounds great, tell me more about it.", "I have been busy with work lately.",
           "We should catch up over coffee soon.", "The weather has been nice this week.",
           "I finished reading a long novel yesterday.", "My dog keeps chewing the furniture."]


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    samples = []
    for c in range(4):
        conv, qa = {"speaker_a": "Al", "speaker_b": "Bo"}, []
        for s in range(1, 6):
            turns = []
            for t in range(60):
                if t == 10:
                    city = CITIES[(c + s) % len(CITIES)]
                    text = f"I finally moved to {city} last month for the new job."
                    qa.append({"question": "Where did they move?", "answer": city, "category": 4,
                               "evidence": [f"D{s}:{t + 1}"]})
                else:
                    text = rng.choice(FILLERS)
                turns.append({"speaker": "Al" if t % 2 == 0 else "Bo", "dia_id": f"D{s}:{t + 1}", "text": text})
            conv[f"session_{s}"] = turns
            conv[f"session_{s}_date_time"] = f"{s} May 2023"
        samples.append({"sample_id": f"conv-{c}", "conversation": conv, "qa": qa})
    (out / "locomo_smoke.json").write_text(json.dumps(samples))
    with (out / "segments.jsonl").open("w") as f:
        for sample in samples:
            for seg in segment_sample(sample, 12):
                f.write(json.dumps(seg) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
