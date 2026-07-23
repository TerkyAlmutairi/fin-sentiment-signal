"""
sentiment_model.py

Wraps ProsusAI/finbert (a BERT model fine-tuned on financial text) to score
headlines/text as positive, negative, or neutral, with class probabilities.

We use the pretrained model as-is rather than retraining it — FinBERT is
already fine-tuned on the Financial PhraseBank dataset (Malo et al., 2014)
specifically for this task, and is the standard reference model in financial
NLP research. eval_harness.py verifies its accuracy against a held-out
labeled sample rather than assuming it works.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "ProsusAI/finbert"
LABELS = ["positive", "negative", "neutral"]  # FinBERT's label order


@dataclass
class SentimentResult:
    label: str
    positive_prob: float
    negative_prob: float
    neutral_prob: float

    @property
    def score(self) -> float:
        """A single signed score in [-1, 1]: positive_prob - negative_prob."""
        return round(self.positive_prob - self.negative_prob, 4)


class FinBertScorer:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
        self.model.eval()

    @torch.no_grad()
    def score(self, text: str) -> SentimentResult:
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=1).squeeze().tolist()

        label = LABELS[probs.index(max(probs))]
        return SentimentResult(
            label=label,
            positive_prob=round(probs[0], 4),
            negative_prob=round(probs[1], 4),
            neutral_prob=round(probs[2], 4),
        )

    @torch.no_grad()
    def score_batch(self, texts: list[str]) -> list[SentimentResult]:
        return [self.score(t) for t in texts]


if __name__ == "__main__":
    scorer = FinBertScorer()
    examples = [
        "The company reported record profits and raised its full-year guidance.",
        "Shares plunged after the firm missed earnings expectations and cut its outlook.",
        "The board announced no changes to its dividend policy this quarter.",
    ]
    for text in examples:
        result = scorer.score(text)
        print(f"{result.label:8s} (score={result.score:+.3f})  {text}")
