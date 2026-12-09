import json
import argparse
from pathlib import Path
from statistics import mean, stdev
parser = argparse.ArgumentParser(
    description="Summarize multi-seed model evaluations."
)
parser.add_argument(
    "model",
    help="Model results directory name, such as biobert or clinicalbert.",
)
args = parser.parse_args()

results_directory = Path("results/multiseed") / args.model
evaluation_files = sorted(results_directory.glob("evaluation_seed*.json"))

print("Evaluation files found:", len(evaluation_files))
metrics = {
    "pr_auc": [],
    "roc_auc": [],
    "f1_at_0_5": [],
    "brier_score": [],
}

for evaluation_file in evaluation_files:
    with evaluation_file.open() as file:
        evaluation = json.load(file)

    for metric_name in metrics:
        metrics[metric_name].append(evaluation["metrics"][metric_name])
title = f"Five-seed {args.model} summary"
print(f"\n{title}")
print("-" * len(title))

for metric_name, values in metrics.items():
    metric_mean = mean(values)
    metric_sd = stdev(values)
    print(
        f"{metric_name:15s} "
        f"mean: {metric_mean:.4f} "
        f"SD: {metric_sd:.4f}"
     )
