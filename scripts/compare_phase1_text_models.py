import json
from pathlib import Path
from statistics import mean, stdev
models = ["biobert", "clinicalbert", "pubmedbert"]
metric_names = [
	"pr_auc",

	"roc_auc",
	"f1_at_0_5",
	"brier_score",
]
results_root = Path("results/multiseed")
results = {}

for model in models:
    evaluation_files = sorted(
        (results_root / model).glob("evaluation_seed*.json")
    )

    if len(evaluation_files) != 5:
        raise ValueError(
            f"Expected 5 evaluation files for {model}, "
            f"but found {len(evaluation_files)}."
        )

    results[model] = {metric: [] for metric in metric_names}

    for evaluation_file in evaluation_files:
        evaluation = json.loads(evaluation_file.read_text())

        for metric in metric_names:
            results[model][metric].append(
                evaluation["metrics"][metric]
            )
display_names = {
    "biobert": "BioBERT",
    "clinicalbert": "Clinical-BERT",
    "pubmedbert": "PubMedBERT",
}

metric_labels = {
    "pr_auc": "PR-AUC",
    "roc_auc": "ROC-AUC",
    "f1_at_0_5": "F1 at 0.5",
    "brier_score": "Brier score",
}

paper_results = {
    "pr_auc": "0.567 ± 0.010",
    "roc_auc": "0.576 ± 0.008",
    "f1_at_0_5": "0.665 ± 0.010",
    "brier_score": "Not reported",
}

baseline_results = {
    "pr_auc": "0.5534 prevalence",
    "roc_auc": "0.5000 random",
    "f1_at_0_5": "0.7125 all-positive",
    "brier_score": "0.2471 constant",
}

print(
    "| Metric | BioBERT | Clinical-BERT | PubMedBERT "
    "| Published HINT | Baseline |"
)
print("|---|---:|---:|---:|---:|---:|")

for metric in metric_names:
    cells = []

    for model in models:
        values = results[model][metric]
        cells.append(f"{mean(values):.4f} ± {stdev(values):.4f}")

    print(
        f"| {metric_labels[metric]} "
        f"| {cells[0]} "
        f"| {cells[1]} "
        f"| {cells[2]} "
        f"| {paper_results[metric]} "
        f"| {baseline_results[metric]} |"
    )
