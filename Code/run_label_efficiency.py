from pathlib import Path
from datetime import datetime
import subprocess
import sys
import json
import csv
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "Code"
EXPERIMENTS = ROOT / "Experiments"
RESULTS = ROOT / "Results"

OUT = RESULTS / (
    "label_efficiency_seed42_" +
    datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)
OUT.mkdir(parents=True, exist_ok=False)

split = json.loads(
    (EXPERIMENTS / "coronacases_development_split.json")
    .read_text(encoding="utf-8-sig")
)

full_train = split["train"]

assert len(full_train) == 6

# Fixed nested subsets selected without
# consulting validation performance.
rng = np.random.default_rng(2026)
order = list(rng.permutation(full_train))
order = [str(case) for case in order]

budgets = {
    1: order[:1],
    2: order[:2],
    3: order[:3],
    6: order
}

methods = {
    "supervised": {
        "train_script": "train_swin3d_baseline.py",
        "train_prefix": "swin3d_baseline_seed42_",
        "eval_script": "evaluate_swin3d_thresholds.py",
        "eval_prefix": "swin3d_threshold_overlap_",
        "old_run": "swin3d_baseline_seed42_20261126_211721_895382",
        "full_eval": "swin3d_threshold_overlap_20261126_211928_856669"
    },
    "ssl": {
        "train_script": "train_swin3d_ssl_finetune.py",
        "train_prefix": "swin3d_ssl_finetune_seed42_",
        "eval_script": "evaluate_swin3d_ssl_thresholds.py",
        "eval_prefix": "swin3d_ssl_threshold_overlap_",
        "old_run": "swin3d_ssl_finetune_seed42_20261126_212400_540213",
        "full_eval": "swin3d_ssl_threshold_overlap_20261126_212603_214131"
    },
    "anatomy": {
        "train_script": "train_swin3d_supervised_anatomy.py",
        "train_prefix": "swin3d_supervised_anatomy_seed42_",
        "eval_script": "evaluate_swin3d_supervised_anatomy_20261126_212901_220502.py",
        "eval_prefix": "swin3d_supervised_anatomy_threshold_overlap_",
        "old_run": "swin3d_supervised_anatomy_seed42_20261126_212901_220502",
        "full_eval": "swin3d_supervised_anatomy_threshold_overlap_20261126_213038_367295"
    },
    "proposed": {
        "train_script": "train_swin3d_ssl_anatomy.py",
        "train_prefix": "swin3d_ssl_anatomy_seed42_",
        "eval_script": "evaluate_swin3d_ssl_anatomy_thresholds.py",
        "eval_prefix": "swin3d_ssl_anatomy_threshold_overlap_",
        "old_run": "swin3d_ssl_anatomy_seed42_20261126_212622_039642",
        "full_eval": "swin3d_ssl_anatomy_threshold_overlap_20261126_212841_190845"
    }
}

protocol = {
    "seed": 42,
    "subset_selection_seed": 2026,
    "label_budgets": budgets,
    "validation": split["validation"],
    "reserved": split["reserved"],
    "supervised_updates_per_run": 600,
    "ssl_pretraining_cases": full_train,
    "ssl_pretraining_labels_used": False,
    "subset_repetitions": 1,
    "scope": "COVID supporting experiment",
    "limitations": [
        "One nested subset sequence",
        "One model seed",
        "Actual budgets are 16.7, 33.3, 50 and 100 percent",
        "SSL methods use all six unlabeled training volumes",
        "Validation-selected inference parameters",
        "No trauma-specific validation"
    ]
}

(OUT / "protocol.json").write_text(
    json.dumps(protocol, indent=2),
    encoding="utf-8"
)

def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(
            f"Expected one match: {old}"
        )
    return text.replace(old, new, 1)

def save_script(name, text):
    path = CODE / name
    compile(text, str(path), "exec")

    if path.exists():
        assert path.read_text(
            encoding="utf-8-sig"
        ) == text
    else:
        with path.open("x", encoding="utf-8") as f:
            f.write(text)

    return path

def execute(path):
    subprocess.run(
        [sys.executable, str(path)],
        check=True
    )

def new_directory(parent, prefix, before):
    after = set(parent.glob(prefix + "*"))
    created = after - before
    assert len(created) == 1
    return created.pop()

rows = []

def save_results():
    with (OUT / "label_efficiency.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

def collect(method, n, run, evaluation):

    training_summary = json.loads(
        (run / "summary.json").read_text(
            encoding="utf-8-sig"
        )
    )

    summary = json.loads(
        (evaluation / "summary.json").read_text(
            encoding="utf-8-sig"
        )
    )

    assert summary["reserved_cases_accessed"] is False
    assert training_summary["reserved_cases_accessed"] is False

    selected = summary["best_validation_configuration"]

    rows.append({
        "method": method,
        "labeled_cases": n,
        "label_percent": 100*n/6,
        "training_cases": ";".join(
            budgets[n] if n < 6 else full_train
        ),
        "original_dice":
            training_summary["best_validation_dice"],
        "optimized_dice": selected["mean_dice"],
        "precision": selected["mean_precision"],
        "recall": selected["mean_recall"],
        "threshold": selected["threshold"],
        "reconstruction": selected["method"],
        "training_seconds":
            training_summary["total_runtime_seconds"],
        "checkpoint_epoch":
            summary["checkpoint_epoch"],
        "experiment_path":
            run.relative_to(ROOT).as_posix(),
        "evaluation_path":
            evaluation.relative_to(ROOT).as_posix()
    })

    save_results()

# Reuse existing full-budget results.
for method, info in methods.items():
    collect(
        method, 6,
        EXPERIMENTS / info["old_run"],
        RESULTS / info["full_eval"]
    )

print("Fixed label subsets:")
print(json.dumps(budgets, indent=2))

start_all = time.perf_counter()
completed = 0

for n in (1, 2, 3):

    for method, info in methods.items():

        print(
            f"\n===== RUN {completed+1}/12 | "
            f"{method} | {n}/6 labeled cases =====",
            flush=True
        )

        prefix = (
            f"label_eff_{method}_{n}cases_seed42_"
        )

        train = (
            CODE / info["train_script"]
        ).read_text(encoding="utf-8-sig")

        train = replace_once(
            train,
            "train_ids = split[\"train\"]",
            f"train_ids = {budgets[n]!r}"
        )

        train = replace_once(
            train,
            '"' + info["train_prefix"] + '"',
            '"' + prefix + '"'
        )

        # SSL can use all six training volumes
        # without using their infection labels.
        if method in ("ssl", "proposed"):

            train = replace_once(
                train,
                'assert set(pretrained["config"]["training_cases"]) == set(train_ids)',
                'assert set(pretrained["config"]["training_cases"]) == set(split["train"])'
            )

        train_path = save_script(
            f"train_label_eff_{method}_{n}cases.py",
            train
        )

        before = set(
            EXPERIMENTS.glob(prefix + "*")
        )

        execute(train_path)

        run = new_directory(
            EXPERIMENTS, prefix, before
        )

        evaluation_text = (
            CODE / info["eval_script"]
        ).read_text(encoding="utf-8-sig")

        evaluation_text = replace_once(
            evaluation_text,
            info["old_run"],
            run.name
        )

        eval_prefix = (
            f"label_eff_eval_{method}_{n}cases_"
        )

        evaluation_text = replace_once(
            evaluation_text,
            '"' + info["eval_prefix"] + '"',
            '"' + eval_prefix + '"'
        )

        eval_path = save_script(
            f"evaluate_label_eff_{method}_{n}cases_"
            + run.name.split("seed42_")[1]
            + ".py",
            evaluation_text
        )

        before = set(
            RESULTS.glob(eval_prefix + "*")
        )

        execute(eval_path)

        evaluation = new_directory(
            RESULTS, eval_prefix, before
        )

        collect(method, n, run, evaluation)

        completed += 1

        print(
            f"COMPLETED {completed}/12 | "
            f"Dice={rows[-1]['optimized_dice']:.4f}",
            flush=True
        )

        print(
            f"Elapsed: "
            f"{(time.perf_counter()-start_all)/60:.2f} min",
            flush=True
        )

assert len(rows) == 16

# Generate final label-efficiency figure.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(
    1, 2, figsize=(10, 4),
    constrained_layout=True
)

styles = {
    "supervised": ("Supervised Swin", "#3976A8"),
    "ssl": ("SSL Swin", "#D47B42"),
    "anatomy": ("Anatomical Swin", "#777777"),
    "proposed": ("Proposed framework", "#299D8F")
}

for method, (label, color) in styles.items():

    selected = sorted(
        [r for r in rows if r["method"] == method],
        key=lambda r: r["labeled_cases"]
    )

    x = [r["label_percent"] for r in selected]

    for ax, key, title in zip(
        axes,
        ["original_dice", "optimized_dice"],
        ["Original inference", "Optimized inference"]
    ):

        ax.plot(
            x,
            [r[key] for r in selected],
            marker="o",
            linewidth=1.8,
            color=color,
            label=label
        )

        ax.set_title(title)
        ax.set_xlabel("Labeled training volumes (%)")
        ax.set_ylabel("Validation Dice")
        ax.set_xticks(
            [100/6, 200/6, 50, 100],
            ["16.7", "33.3", "50", "100"]
        )
        ax.set_ylim(0, 1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.15)

axes[0].legend(frameon=False, fontsize=8)

for ax, letter in zip(axes, "AB"):
    ax.text(
        -0.12, 1.05, letter,
        transform=ax.transAxes,
        fontweight="bold",
        fontsize=12
    )

fig.savefig(
    OUT / "label_efficiency.png",
    dpi=600, bbox_inches="tight"
)

fig.savefig(
    OUT / "label_efficiency.pdf",
    bbox_inches="tight"
)

plt.close(fig)

summary = {
    "new_training_runs": completed,
    "reused_full_budget_runs": 4,
    "total_configurations": len(rows),
    "runtime_seconds":
        time.perf_counter()-start_all,
    "reserved_cases_accessed": False,
    "scope": protocol["scope"]
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nLABEL EFFICIENCY EXPERIMENTS COMPLETE")
print(json.dumps(summary, indent=2))
print("Saved:", OUT)

for row in sorted(
    rows,
    key=lambda r: (r["labeled_cases"], r["method"])
):
    print(
        row["labeled_cases"],
        row["method"],
        round(row["optimized_dice"], 4)
    )

