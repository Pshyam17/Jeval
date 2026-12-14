# STALE (marked 2026-12-14): EPE-vs-cosine side study (E00-E11). Nothing on the E15/E16 compressor path uses this. See jeval_v2/STALE.md.
"""Show which conversations a fold used for train/validation/test and the QA results for one split."""
import argparse
from collections import defaultdict

from jeval_v2.locomo import ARMS, fold_splits, read_jsonl, score_answer


def question_key(question_id):
    group, index = question_id.rsplit(":", 1)
    return group, int(index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="directory holding predictions.jsonl")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--split", choices=["train", "validation", "test"], default="test")
    parser.add_argument("--only-differing", action="store_true", help="only questions where EPE and cosine scored differently")
    parser.add_argument("--limit", type=int, default=0, help="print at most this many questions (0 = all)")
    args = parser.parse_args()

    results, meta = defaultdict(dict), {}
    for row in read_jsonl(f"{args.run_dir}/predictions.jsonl"):
        score = score_answer(row["prediction"], row["gold"], row["category"])
        results[row["id"]][row["arm"]] = (score, row["prediction"])
        meta[row["id"]] = row
    splits = fold_splits(sorted({m["group_id"] for m in meta.values()}), args.folds, args.fold)
    counts = defaultdict(int)
    for m in meta.values():
        counts[m["group_id"]] += 1
    print(f"fold {args.fold}: every question below was answered from each arm's memory; the predictor trained on segments only, never on questions")
    for name in ("train", "validation", "test"):
        groups = sorted(g for g, s in splits.items() if s == name)
        print(f"  {name:<10} {', '.join(f'{g} ({counts[g]} q)' for g in groups)}")

    chosen = sorted((q for q in meta if splits[meta[q]["group_id"]] == args.split), key=question_key)
    arms = ["original", *ARMS]
    print(f"\n{args.split} split: {len(chosen)} questions; mean F1 per arm")
    for arm in arms:
        values = [results[q][arm][0] for q in chosen if arm in results[q]]
        print(f"  {arm:<9} {sum(values) / len(values):.4f}")
    if args.only_differing:
        chosen = [q for q in chosen if results[q]["epe"][0] != results[q]["cosine"][0]]
        print(f"\n{len(chosen)} questions where EPE and cosine scored differently")
    shown = chosen[:args.limit] if args.limit else chosen
    for q in shown:
        m = meta[q]
        print(f"\n[{q}] category {m['category']}\n  Q: {m['question']}\n  gold: {m['gold']}")
        for arm in arms:
            score, prediction = results[q][arm]
            print(f"  {arm:<9} F1 {score:.2f} | {prediction}")


if __name__ == "__main__":
    main()
