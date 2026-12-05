"""Test-phase analysis, per pre-registration §7–§8, Amendment 1 and the PLAN's false-positive breakdown.

  uv run python -m ner.analyze test     # reads runs/{B0,B3,Q-lr2e-04-ep2}_test.jsonl -> docs/test_results.json

Written and committed before any test run. Stdlib only.

- **Paired bootstrap (§7):** 10,000 resamples of test sentences with replacement, seed 20261126, the same resampled
  indices for both systems. Each resample recomputes micro-F1 from summed TP/FP/FN. The 95% interval is the 2.5th to
  97.5th percentile of F1(Q) − F1(base), with linear interpolation between order statistics (h = (N − 1) q).
- **Decision (§8):** "fine-tuning helped" if the lower bound > 0, "fine-tuning hurt" if the upper bound < 0, otherwise
  "inconclusive".
- **Amendment 1:** the same, on the test sentences whose token sequence does not appear in train.
- **False positives (PLAN step 8):** each FP is one of: a span overlapping no gold span; a span overlapping a gold span
  with the wrong boundary; a string matching no tokens in the sentence (a phantom).
"""

import json
import random
import sys
from pathlib import Path

from ner.data import read_conll
from ner.infer import CONLL, RUNS, SEED
from ner.score import prf

N_RESAMPLES = 10_000
BASE = "B0"  # the base comparator fixed on dev (README, commit 9876b52)
Q_ADAPTER = "lr2e-04-ep2"  # the Q fixed on dev (README, commit 8ae09e4)
FILES = {"B0": "B0_test.jsonl", "B3": "B3_test.jsonl", "Q": f"Q-{Q_ADAPTER}_test.jsonl"}
OUT = Path("docs/test_results.json")

Counts = tuple[int, int, int]


def micro_f1(rows: list[Counts]) -> float:
    return prf(sum(r[0] for r in rows), sum(r[1] for r in rows), sum(r[2] for r in rows))[2]


def percentile(sorted_xs: list[float], q: float) -> float:
    """Linear interpolation between order statistics, h = (N - 1) q."""
    h = (len(sorted_xs) - 1) * q
    lo = int(h)
    hi = min(lo + 1, len(sorted_xs) - 1)
    return sorted_xs[lo] + (h - lo) * (sorted_xs[hi] - sorted_xs[lo])


def paired_bootstrap(a: list[Counts], b: list[Counts], n: int = N_RESAMPLES, seed: int = SEED) -> list[float]:
    """F1(a) - F1(b) for each resample; both systems use the same resampled sentence indices."""
    if len(a) != len(b):
        raise ValueError("systems must be scored on the same sentences")
    rng = random.Random(seed)
    idx = range(len(a))
    diffs = []
    for _ in range(n):
        s = rng.choices(idx, k=len(a))
        diffs.append(micro_f1([a[i] for i in s]) - micro_f1([b[i] for i in s]))
    return diffs


def ci(a: list[Counts], b: list[Counts]) -> dict:
    d = sorted(paired_bootstrap(a, b))
    lo, hi = percentile(d, 0.025), percentile(d, 0.975)
    verdict = "fine-tuning helped" if lo > 0 else "fine-tuning hurt" if hi < 0 else "inconclusive"
    return {"diff": micro_f1(a) - micro_f1(b), "ci95": [lo, hi], "verdict": verdict}


def fp_breakdown(rec: dict) -> dict[str, int]:
    """Classify the FPs of one sentence record (as written by ner.infer)."""
    gold = [tuple(g) for g in rec["gold_spans"]]
    out = {"no_overlap": 0, "boundary": 0, "phantom": rec["phantoms"]}
    for a, b in (tuple(p) for p in rec["pred_spans"]):
        if (a, b) in gold:
            continue
        out["boundary" if any(a < gb and ga < b for ga, gb in gold) else "no_overlap"] += 1
    return out


def overlap_with_train(test: list[list[str]], train: list[list[str]]) -> list[int]:
    """Indices of test sentences whose token sequence appears verbatim in train (Amendment 1)."""
    seen = {tuple(t) for t in train}
    return [i for i, t in enumerate(test) if tuple(t) in seen]


def summarise(recs: list[dict]) -> dict:
    tp, fp, fn = (sum(r[k] for r in recs) for k in ("tp", "fp", "fn"))
    p, r, f = prf(tp, fp, fn)
    inv = sum(not x["valid"] for x in recs)
    fps = {"no_overlap": 0, "boundary": 0, "phantom": 0}
    for x in recs:
        for k, v in fp_breakdown(x).items():
            fps[k] += v
    assert sum(fps.values()) == fp, "FP breakdown must account for every FP"
    return {"n": len(recs), "tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f, "invalid": inv,
            "invalid_rate": inv / len(recs), "fp_breakdown": fps}


def analyse(runs: dict[str, list[dict]], exclude: list[int]) -> dict:
    n = {len(v) for v in runs.values()}
    if len(n) != 1:
        raise ValueError(f"runs differ in length: { {k: len(v) for k, v in runs.items()} }")
    for k, v in runs.items():  # same sentences, same order, same gold
        if [r["gold_spans"] for r in v] != [r["gold_spans"] for r in runs[BASE]]:
            raise ValueError(f"{k} is not aligned with {BASE}")
    keep = [i for i in range(n.pop()) if i not in set(exclude)]
    sub = {k: [v[i] for i in keep] for k, v in runs.items()}
    rows = {k: [(r["tp"], r["fp"], r["fn"]) for r in v] for k, v in sub.items()}
    return {"systems": {k: summarise(v) for k, v in sub.items()},
            "primary": {"comparison": f"Q - {BASE}", **ci(rows["Q"], rows[BASE])},
            "secondary_point_differences": {"Q - B3": micro_f1(rows["Q"]) - micro_f1(rows["B3"]),
                                            "B3 - B0": micro_f1(rows["B3"]) - micro_f1(rows["B0"])}}


def main() -> None:
    if sys.argv[1:] != ["test"]:
        sys.exit("usage: python -m ner.analyze test")
    runs = {}
    for k, f in FILES.items():
        runs[k] = [json.loads(x) for x in (RUNS / f).read_text(encoding="utf-8").splitlines() if x.strip()]
    test = [t for t, _ in read_conll(CONLL / "test.tsv")]
    train = [t for t, _ in read_conll(CONLL / "train.tsv")]
    if len(runs[BASE]) != len(test):
        sys.exit(f"expected {len(test)} test sentences, found {len(runs[BASE])}")
    excl = overlap_with_train(test, train)
    summaries = {}
    for line in (RUNS / "runs.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line) if line.strip() else None
        if r and r["split"] == "test":
            summaries[r["system"]] = r  # one test run per system (§6)
    out = {"base": BASE, "q_adapter": Q_ADAPTER, "bootstrap": {"resamples": N_RESAMPLES, "seed": SEED},
           "full": analyse(runs, []),
           "amendment1": {"excluded_test_indices": excl, "excluded_sentences": [" ".join(test[i]) for i in excl],
                          **analyse(runs, excl)},
           "run_summaries": summaries}
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: out[k] for k in ("full", "amendment1")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
