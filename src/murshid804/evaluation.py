"""Unified evaluation metrics, calibration (Brier + ECE), bootstrap CIs, and triage analysis."""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Sequence, Tuple


def compute_ece(labels: Sequence[int], probs: Sequence[float], n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) using equal-width probability bins."""
    n = len(labels)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        indices = [
            i
            for i, p in enumerate(probs)
            if (p >= lo and (p < hi or (b == n_bins - 1 and p <= hi)))
        ]
        if not indices:
            continue
        avg_conf = sum(probs[i] for i in indices) / len(indices)
        avg_acc = sum(labels[i] for i in indices) / len(indices)
        ece += (len(indices) / n) * abs(avg_acc - avg_conf)
    return float(ece)


def compute_binary_metrics_pure(
    labels: Sequence[int],
    probs: Sequence[float],
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute core classification & calibration metrics (works with or without sklearn)."""
    n = len(labels)
    if n == 0:
        return {}

    preds = [1 if p >= threshold else 0 for p in probs]
    tp = sum(1 for y, yh in zip(labels, preds) if y == 1 and yh == 1)
    fp = sum(1 for y, yh in zip(labels, preds) if y == 0 and yh == 1)
    fn = sum(1 for y, yh in zip(labels, preds) if y == 1 and yh == 0)
    tn = sum(1 for y, yh in zip(labels, preds) if y == 0 and yh == 0)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / n
    brier = sum((float(p) - float(y)) ** 2 for y, p in zip(labels, probs)) / n
    ece = compute_ece(labels, probs)

    try:
        from sklearn.metrics import average_precision_score, roc_auc_score

        pr_auc = float(average_precision_score(labels, probs))
        roc_auc = float(roc_auc_score(labels, probs)) if len(set(labels)) > 1 else 0.5
    except ImportError:
        pr_auc, roc_auc = _pure_pr_and_roc_auc(labels, probs)

    return {
        "pr_auc": float(pr_auc),
        "roc_auc": float(roc_auc),
        "f1_at_0_5": float(f1),
        "precision_at_0_5": float(precision),
        "recall_at_0_5": float(recall),
        "accuracy_at_0_5": float(accuracy),
        "brier_score": float(brier),
        "ece": float(ece),
    }


def _pure_pr_and_roc_auc(labels: Sequence[int], probs: Sequence[float]) -> Tuple[float, float]:
    """Exact rank-based ROC-AUC and average-precision fallback when sklearn is absent."""
    pairs = sorted(zip(probs, labels), key=lambda x: x[0], reverse=True)
    pos_total = sum(labels)
    neg_total = len(labels) - pos_total
    if pos_total == 0 or neg_total == 0:
        return float(pos_total / max(len(labels), 1)), 0.5

    # Exact tie-safe average precision matching sklearn.metrics.average_precision_score:
    # group all samples sharing identical predicted probability at each unique threshold.
    tp = 0
    prev_recall = 0.0
    ap = 0.0
    idx = 0
    total = len(pairs)
    while idx < total:
        score = pairs[idx][0]
        j = idx
        pos_in_group = 0
        while j < total and pairs[j][0] == score:
            if pairs[j][1] == 1:
                pos_in_group += 1
            j += 1
        tp += pos_in_group
        recall = tp / pos_total
        precision = tp / j
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        idx = j
    pr_auc = ap

    # ROC-AUC via Mann-Whitney U with tie handling
    indexed = sorted(enumerate(probs), key=lambda x: x[1])
    ranks = [0.0] * len(probs)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1

    sum_pos_ranks = sum(r for r, y in zip(ranks, labels) if y == 1)
    roc_auc = (sum_pos_ranks - pos_total * (pos_total + 1) / 2.0) / (pos_total * neg_total)
    return float(pr_auc), float(roc_auc)


def compute_triage_curve(
    labels: Sequence[int],
    probs: Sequence[float],
    confidences: Sequence[float],
    thresholds: Sequence[float] = (0.0, 0.2, 0.4, 0.6, 0.8),
) -> List[Dict[str, Any]]:
    """Evaluate selective prediction (auto-deciding trials with confidence >= tau)."""
    total = len(labels)
    rows: List[Dict[str, Any]] = []
    for tau in thresholds:
        kept = [i for i, c in enumerate(confidences) if c >= tau]
        coverage = len(kept) / total if total else 0.0
        if not kept:
            rows.append(
                {
                    "confidence_threshold": tau,
                    "coverage": 0.0,
                    "auto_decided_trials": 0,
                    "deferred_trials": total,
                    "accuracy": None,
                    "f1": None,
                    "brier_score": None,
                }
            )
            continue
        sub_y = [labels[i] for i in kept]
        sub_p = [probs[i] for i in kept]
        m = compute_binary_metrics_pure(sub_y, sub_p, threshold=0.5)
        rows.append(
            {
                "confidence_threshold": tau,
                "coverage": round(coverage, 4),
                "auto_decided_trials": len(kept),
                "deferred_trials": total - len(kept),
                "accuracy": round(m["accuracy_at_0_5"], 4),
                "f1": round(m["f1_at_0_5"], 4),
                "brier_score": round(m["brier_score"], 4),
            }
        )
    return rows


def evaluate_predictions_report(
    phase: str,
    labels: Sequence[int],
    probs: Sequence[float],
    bootstrap: int = 1000,
    seed: int = 20260802,
    confidences: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Generate a full evaluation report compatible with scripts/evaluate_hint_predictions.py."""
    point = compute_binary_metrics_pure(labels, probs, threshold=0.5)
    prevalence = sum(labels) / max(len(labels), 1)
    const_probs = [prevalence] * len(labels)
    all_pos_metrics = compute_binary_metrics_pure(labels, [1.0] * len(labels), threshold=0.5)
    const_metrics = compute_binary_metrics_pure(labels, const_probs, threshold=0.5)

    rng = random.Random(seed)
    n = len(labels)
    boot_samples: List[Dict[str, float]] = []
    for _ in range(bootstrap):
        idxs = [rng.randrange(n) for _ in range(n)]
        sy = [labels[i] for i in idxs]
        if len(set(sy)) < 2:
            continue
        sp = [probs[i] for i in idxs]
        boot_samples.append(compute_binary_metrics_pure(sy, sp, threshold=0.5))

    cis: Dict[str, Dict[str, float]] = {}
    for metric in point:
        vals = sorted(sample[metric] for sample in boot_samples)
        if vals:
            lo_idx = int(0.025 * (len(vals) - 1))
            hi_idx = int(0.975 * (len(vals) - 1))
            cis[metric] = {"lower_95": float(vals[lo_idx]), "upper_95": float(vals[hi_idx])}

    report: Dict[str, Any] = {
        "phase": phase,
        "trials": int(n),
        "positive_prevalence": float(prevalence),
        "threshold": 0.5,
        "bootstrap_samples": len(boot_samples),
        "seed": seed,
        "metrics": point,
        "confidence_intervals": cis,
        "baselines": {
            "positive_prevalence": float(prevalence),
            "constant_probability_pr_auc": float(const_metrics["pr_auc"]),
            "constant_probability_roc_auc": 0.5,
            "constant_probability_brier_score": float(const_metrics["brier_score"]),
            "all_positive_f1": float(all_pos_metrics["f1_at_0_5"]),
        },
    }
    if confidences is not None:
        report["triage_curve"] = compute_triage_curve(labels, probs, confidences)
    return report
