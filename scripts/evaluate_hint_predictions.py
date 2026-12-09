#!/usr/bin/env python3

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

parser = argparse.ArgumentParser()
parser.add_argument("--phase", choices=["I", "II", "III"], required=True)
parser.add_argument("--predictions", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--bootstrap", type=int, default=1000)
parser.add_argument("--seed", type=int, default=20260802)
args = parser.parse_args()

project = Path(__file__).resolve().parents[1]
test_file = project / "vendor" / "hint" / "data" / f"phase_{args.phase}_test.csv"

frame = pd.read_csv(test_file)

with args.predictions.open("rb") as stream:
    prediction_map = pickle.load(stream)

missing = sorted(set(frame["nctid"]) - set(prediction_map))
if missing:
    raise ValueError(f"Missing predictions for {len(missing)} trials")

labels = frame["label"].astype(int).to_numpy()
probabilities = np.array(
    [prediction_map[nctid] for nctid in frame["nctid"]],
    dtype=float,
)


def calculate_metrics(y, p):
    predicted = (p >= 0.5).astype(int)
    return {
        "pr_auc": average_precision_score(y, p),
        "roc_auc": roc_auc_score(y, p),
        "f1_at_0_5": f1_score(y, predicted),
        "precision_at_0_5": precision_score(y, predicted, zero_division=0),
        "recall_at_0_5": recall_score(y, predicted, zero_division=0),
        "brier_score": brier_score_loss(y, p),
    }


# Point estimates
point_estimates = calculate_metrics(labels, probabilities)

# Baselines
prevalence = float(labels.mean())
constant_probabilities = np.full(len(labels), prevalence)
all_positive = np.ones(len(labels), dtype=int)

baselines = {
    "positive_prevalence": prevalence,
    "constant_probability_pr_auc": float(
        average_precision_score(labels, constant_probabilities)
    ),
    "constant_probability_roc_auc": float(
        roc_auc_score(labels, constant_probabilities)
    ),
    "constant_probability_brier_score": float(
        brier_score_loss(labels, constant_probabilities)
    ),
    "all_positive_f1": float(
        f1_score(labels, all_positive)
    ),
}

# Bootstrap confidence intervals
rng = np.random.default_rng(args.seed)
bootstrap_results = []

for _ in range(args.bootstrap):
    indices = rng.integers(0, len(labels), len(labels))
    sampled_labels = labels[indices]

    # ROC-AUC is undefined if only one class is present
    if len(np.unique(sampled_labels)) < 2:
        continue

    bootstrap_results.append(
        calculate_metrics(sampled_labels, probabilities[indices])
    )

confidence_intervals = {}

for metric in point_estimates:
    values = np.array([result[metric] for result in bootstrap_results])
    confidence_intervals[metric] = {
        "lower_95": float(np.quantile(values, 0.025)),
        "upper_95": float(np.quantile(values, 0.975)),
    }

# Final report
report = {
    "phase": args.phase,
    "trials": int(len(labels)),
    "positive_prevalence": prevalence,
    "threshold": 0.5,
    "bootstrap_samples": len(bootstrap_results),
    "seed": args.seed,
    "metrics": {key: float(value) for key, value in point_estimates.items()},
    "confidence_intervals": confidence_intervals,
    "baselines": baselines,
}

args.output.parent.mkdir(parents=True, exist_ok=True)

with args.output.open("w") as stream:
    json.dump(report, stream, indent=2)

print(json.dumps(report, indent=2))