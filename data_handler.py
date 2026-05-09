"""
Dataset handling for the NLP Sentiment Analysis Pipeline.

Covers:
- Loading raw labelled data (JSON / CSV)
- Schema validation and quality checks
- Label distribution analysis
- Train/validation/test splitting
- Dataset export
"""

from __future__ import annotations

import csv
import json
import logging
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from preprocessor import TextSample, LABEL_MAP

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------

VALID_LABELS = set(LABEL_MAP.keys())


def validate_sample(row: dict, index: int) -> list[str]:
    """Return validation errors for a single raw data row."""
    errors: list[str] = []

    if "text" not in row or not str(row.get("text", "")).strip():
        errors.append(f"Row {index}: missing or empty 'text' field")

    if "label" not in row:
        errors.append(f"Row {index}: missing 'label' field")
    elif row["label"].lower().strip() not in VALID_LABELS:
        errors.append(
            f"Row {index}: invalid label '{row['label']}' — must be one of {VALID_LABELS}"
        )

    return errors


# ---------------------------------------------------------------------------
# Quality checks
# ---------------------------------------------------------------------------

@dataclass
class DatasetQualityReport:
    total_samples: int
    valid_samples: int
    invalid_samples: int
    label_distribution: dict[str, int]
    avg_token_count: float
    min_token_count: int
    max_token_count: int
    duplicate_count: int
    empty_after_preprocessing: int
    quality_issues: list[str]

    def is_healthy(self) -> bool:
        return len(self.quality_issues) == 0

    def summary(self) -> str:
        lines = [
            f"Dataset Quality Report",
            f"  Total samples      : {self.total_samples}",
            f"  Valid samples      : {self.valid_samples}",
            f"  Invalid samples    : {self.invalid_samples}",
            f"  Label distribution : {self.label_distribution}",
            f"  Avg token count    : {self.avg_token_count:.1f}",
            f"  Token count range  : {self.min_token_count} – {self.max_token_count}",
            f"  Duplicates found   : {self.duplicate_count}",
            f"  Empty after prep   : {self.empty_after_preprocessing}",
        ]
        if self.quality_issues:
            lines.append("  ⚠ Quality issues:")
            for issue in self.quality_issues:
                lines.append(f"    - {issue}")
        else:
            lines.append("  ✓ No quality issues detected")
        return "\n".join(lines)


def run_quality_checks(samples: list[TextSample]) -> DatasetQualityReport:
    """Analyse a preprocessed dataset and return a quality report."""
    issues: list[str] = []

    # Label distribution
    label_dist = Counter(s.label for s in samples)

    # Check class imbalance (flag if any class is < 10% of total)
    total = len(samples)
    for label, count in label_dist.items():
        ratio = count / total
        if ratio < 0.10:
            issues.append(
                f"Class imbalance: '{label}' has only {count} samples ({ratio:.0%})"
            )

    # Token counts
    token_counts = [len(s.tokens or []) for s in samples]
    avg_tokens = sum(token_counts) / len(token_counts) if token_counts else 0
    min_tokens = min(token_counts) if token_counts else 0
    max_tokens = max(token_counts) if token_counts else 0

    # Empty after preprocessing
    empty = sum(1 for t in token_counts if t == 0)
    if empty > 0:
        issues.append(f"{empty} sample(s) are empty after preprocessing")

    # Duplicates (by cleaned text)
    cleaned_texts = [s.cleaned_text for s in samples]
    dup_count = len(cleaned_texts) - len(set(cleaned_texts))
    if dup_count > 0:
        issues.append(f"{dup_count} duplicate(s) detected after cleaning")

    # Minimum dataset size warning
    if total < 50:
        issues.append(f"Dataset is small ({total} samples) — model may underfit")

    return DatasetQualityReport(
        total_samples=total,
        valid_samples=total - empty,
        invalid_samples=empty,
        label_distribution=dict(label_dist),
        avg_token_count=avg_tokens,
        min_token_count=min_tokens,
        max_token_count=max_tokens,
        duplicate_count=dup_count,
        empty_after_preprocessing=empty,
        quality_issues=issues,
    )


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_json(path: str | Path) -> tuple[list[dict], list[str]]:
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        raw = json.load(f)
    return _validate_rows(raw)


def load_csv(path: str | Path) -> tuple[list[dict], list[str]]:
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as f:
        raw = list(csv.DictReader(f))
    return _validate_rows(raw)


def _validate_rows(raw: list[dict]) -> tuple[list[dict], list[str]]:
    valid_rows, all_errors = [], []
    for i, row in enumerate(raw):
        errors = validate_sample(row, i)
        if errors:
            all_errors.extend(errors)
        else:
            valid_rows.append(row)
    return valid_rows, all_errors


def rows_to_samples(rows: list[dict]) -> list[TextSample]:
    return [TextSample(text=r["text"], label=r["label"].lower().strip()) for r in rows]


# ---------------------------------------------------------------------------
# Train / val / test split
# ---------------------------------------------------------------------------

def split_dataset(
    samples: list[TextSample],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[TextSample], list[TextSample], list[TextSample]]:
    """
    Stratified split into train / validation / test sets.
    Preserves class distribution across splits.
    """
    random.seed(seed)

    # Group by label
    by_label: dict[str, list[TextSample]] = {}
    for s in samples:
        by_label.setdefault(s.label, []).append(s)

    train, val, test = [], [], []
    for label_samples in by_label.values():
        shuffled = list(label_samples)
        random.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        train.extend(shuffled[:n_train])
        val.extend(shuffled[n_train:n_train + n_val])
        test.extend(shuffled[n_train + n_val:])

    random.shuffle(train)
    return train, val, test


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def export_split(
    split: list[TextSample],
    path: str | Path,
    include_tokens: bool = True,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for s in split:
        rec: dict[str, Any] = {
            "text": s.text,
            "cleaned_text": s.cleaned_text,
            "label": s.label,
            "label_id": s.label_id,
        }
        if include_tokens:
            rec["tokens"] = s.tokens
        records.append(rec)
    with path.open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    logger.info("Exported %d samples to %s", len(records), path)
