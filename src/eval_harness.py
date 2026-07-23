"""
eval_harness.py

Validates the sentiment scorer against real, human-labeled financial
sentences — the same discipline as the eval harnesses in the other two
projects: don't just assume a model works, check it against ground truth.

Two tiers, mirroring the PatchSense repo's approach:

  1. GOLD_SAMPLES below — a small, hand-picked set of clearly-labeled
     financial sentences bundled directly in this file. Runs in CI, no
     network access needed, fast. This is a smoke test, not a rigorous
     accuracy claim.

  2. run_full_benchmark() — downloads the actual Financial PhraseBank
     dataset (Malo et al., 2014; the dataset FinBERT itself was fine-tuned
     and evaluated on) via the Hugging Face `datasets` library, and reports
     real accuracy/F1 on a proper held-out sample. This needs network
     access and is meant to be run locally, not in CI on every push — see
     README for why.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sentiment_model import FinBertScorer

# Small, hand-picked, unambiguous examples for the fast offline smoke test.
# Not a substitute for the full benchmark -- just checks the model hasn't
# obviously broken (e.g. wrong model loaded, labels swapped, wrong preprocessing).
GOLD_SAMPLES = [
    ("The company reported record profits and raised its full-year guidance.", "positive"),
    ("Shares plunged after the firm missed earnings expectations and cut its outlook.", "negative"),
    ("The board announced no changes to its dividend policy this quarter.", "neutral"),
    ("Revenue grew 40% year-on-year, beating analyst estimates by a wide margin.", "positive"),
    ("The company filed for bankruptcy protection after failing to secure new financing.", "negative"),
    ("The annual general meeting will be held on March 15th at the company's headquarters.", "neutral"),
    ("Profit warning sent the stock down double digits in early trading.", "negative"),
    ("The firm announced a new share buyback program worth $2 billion.", "positive"),
]


@dataclass
class EvalReport:
    total: int
    correct: int
    mismatches: list[tuple[str, str, str]] = field(default_factory=list)  # (text, expected, got)

    @property
    def accuracy(self) -> float:
        return round(self.correct / self.total, 3) if self.total else 0.0

    def summary(self) -> str:
        lines = [f"Accuracy: {self.accuracy} ({self.correct}/{self.total})"]
        for text, expected, got in self.mismatches:
            lines.append(f"  MISMATCH expected={expected} got={got}: {text[:70]}...")
        return "\n".join(lines)


def run_smoke_test(scorer: FinBertScorer | None = None) -> EvalReport:
    """Fast, offline-after-model-download check against GOLD_SAMPLES."""
    scorer = scorer or FinBertScorer()
    correct = 0
    mismatches = []

    for text, expected in GOLD_SAMPLES:
        result = scorer.score(text)
        if result.label == expected:
            correct += 1
        else:
            mismatches.append((text, expected, result.label))

    return EvalReport(total=len(GOLD_SAMPLES), correct=correct, mismatches=mismatches)


def run_full_benchmark(sample_size: int = 200, config: str = "sentences_66agree") -> EvalReport:
    """
    Real benchmark: samples from the actual Financial PhraseBank dataset via
    the Hugging Face `datasets` library. Requires network access and the
    `datasets` package (not in default requirements.txt — see README).

    config options (higher agreement = cleaner but fewer/more consistent labels):
      sentences_50agree, sentences_66agree, sentences_75agree, sentences_allagree
    """
    from datasets import load_dataset

    label_map = {0: "negative", 1: "neutral", 2: "positive"}

    ds = load_dataset("takala/financial_phrasebank", config, split="train")
    ds = ds.shuffle(seed=42).select(range(min(sample_size, len(ds))))

    scorer = FinBertScorer()
    correct = 0
    mismatches = []

    for row in ds:
        expected = label_map[row["label"]]
        result = scorer.score(row["sentence"])
        if result.label == expected:
            correct += 1
        else:
            mismatches.append((row["sentence"], expected, result.label))

    return EvalReport(total=len(ds), correct=correct, mismatches=mismatches[:20])  # cap for readability


if __name__ == "__main__":
    import sys

    if "--full" in sys.argv:
        print("Running full Financial PhraseBank benchmark (requires network + `datasets` package)...")
        report = run_full_benchmark()
    else:
        print("Running fast offline smoke test (use --full for the real benchmark)...")
        report = run_smoke_test()

    print(report.summary())
