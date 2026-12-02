
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import deanonymization as da


def match_graph(task):
    """Perform structural-only matching without any seed correspondences."""

    split, directory, gt_name, output_dir, tau = task

    inst = da.load_instance(Path(directory), gt_name)

    # Absolutely no known node correspondences.
    empty_seeds = np.zeros((0, 2), dtype=int)

    # Compute structural features and similarity.
    S_struct, G = da.precompute(inst)

    # r=None disables seed-based propagation.
    prep = da.prepare_finish(
        inst,
        empty_seeds,
        None,
        S_struct,
        G
    )

    # Structural-only matching: [0.0, 0.0, 1.0].
    pairs, scores = da.assign(
        prep,
        da.WEIGHTS[da.STRUCT_W]
    )

    result = {
        "split": split,
        "name": Path(directory).name,
        "directory": str(directory),
        "pairs": pairs,
        "scores": scores,
        "family": inst["family"],
        "difficulty": inst["difficulty"],
        "n": len(inst["A"]),
    }

    # Generate test predictions without using ground truth.
    if split == "test":

        keep = scores >= tau

        # Diagnose assignments excluded by the threshold.
        below_threshold = ~keep

        if np.any(below_threshold):

            print(
                f"\nBelow-threshold assignments: "
                f"{Path(directory).name}"
            )

            for pair, score in zip(
                pairs[below_threshold],
                scores[below_threshold]
            ):

                node_a = inst["ids_a"][pair[0]]
                node_b = inst["ids_b"][pair[1]]

                print(
                    f"node_a={node_a}, "
                    f"node_b={node_b}, "
                    f"score={score:.6f}, "
                    f"threshold={tau:.2f}"
                )

        print(
            f"{Path(directory).name}: "
            f"{len(pairs)} candidate assignments, "
            f"{int(keep.sum())} retained, "
            f"{int(below_threshold.sum())} excluded"
        )

        selected_pairs = pairs[keep]
        selected_scores = scores[keep]

        folder = (
            Path(output_dir)
            / "predictions"
            / Path(directory).name
        )

        folder.mkdir(parents=True, exist_ok=True)

        df = pd.DataFrame({
            "node_a": [
                inst["ids_a"][i]
                for i in selected_pairs[:, 0]
            ],
            "node_b": [
                inst["ids_b"][j]
                for j in selected_pairs[:, 1]
            ],
            "score": selected_scores,
        })

        df.to_csv(
            folder / "predictions_seedfree.csv",
            index=False
        )

    # Ground truth is used only for training and validation evaluation.
    if split in ("train", "val"):

        gt = inst["gt"]

        if gt is None:
            raise RuntimeError(
                f"Ground truth missing in {directory}"
            )

        correct = (
            gt[pairs[:, 0]] == pairs[:, 1]
        )

        result["correct"] = correct
        result["n_eval"] = int(np.count_nonzero(gt >= 0))

    return result


def evaluate_test(task):
    """Evaluate generated test predictions against available ground truth."""

    directory, pairs, scores, tau, gt_name = task

    inst = da.load_instance(Path(directory), gt_name)

    if inst["gt"] is None:
        raise RuntimeError(
            f"Ground truth missing in {directory}"
        )

    gt = inst["gt"]
    keep = scores >= tau

    correct = (
        gt[pairs[keep, 0]] == pairs[keep, 1]
    )

    n_eval = int(np.count_nonzero(gt >= 0))

    precision, recall, f1, coverage = da.metrics(
        n_eval,
        0,
        0,
        scores,
        gt[pairs[:, 0]] == pairs[:, 1],
        tau
    )

    return {
        "split": "test",
        "instance": Path(directory).name,
        "family": inst["family"],
        "difficulty": inst["difficulty"],
        "n_eval": n_eval,
        "predictions": int(keep.sum()),
        "correct": int(correct.sum()),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "coverage": coverage,
    }


def calculate_metrics(records, tau):
    """Calculate metrics for each graph instance."""

    rows = []

    for record in records:

        precision, recall, f1, coverage = da.metrics(
            record["n_eval"],
            0,
            0,
            record["scores"],
            record["correct"],
            tau
        )

        rows.append({
            "split": record["split"],
            "instance": record["name"],
            "family": record["family"],
            "difficulty": record["difficulty"],
            "n_eval": record["n_eval"],
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "coverage": coverage,
        })

    return pd.DataFrame(rows)


def main():

    parser = argparse.ArgumentParser(
        description="Seed-free graph de-anonymization"
    )

    parser.add_argument(
        "--data",
        required=True
    )

    parser.add_argument(
        "--out",
        default="results_seedfree"
    )

    parser.add_argument(
        "--jobs",
        type=int,
        default=1
    )

    parser.add_argument(
        "--gt-name",
        default=None
    )

    args = parser.parse_args()

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)

    instances = da.find_instances(args.data)

    train_dirs = [
        (
            split,
            str(directory),
            args.gt_name,
            str(output),
            None
        )
        for split, directory in instances
        if split == "train"
    ]

    val_dirs = [
        (
            split,
            str(directory),
            args.gt_name,
            str(output),
            None
        )
        for split, directory in instances
        if split == "val"
    ]

    test_dirs = [
        (
            split,
            str(directory),
            args.gt_name,
            str(output),
            None
        )
        for split, directory in instances
        if split == "test"
    ]

    print("Seed-free graph de-anonymization")
    print("Known seed correspondences: 0")
    print(f"Train instances: {len(train_dirs)}")
    print(f"Validation instances: {len(val_dirs)}")
    print(f"Test instances: {len(test_dirs)}")

    if not train_dirs:
        raise RuntimeError(
            "No training instances found."
        )

    if not val_dirs:
        raise RuntimeError(
            "No validation instances found."
        )

    # --------------------------------------------------
    # 1. Evaluate training instances without seeds.
    # --------------------------------------------------

    print("\nEvaluating training instances...")

    train = da.run_parallel(
        match_graph,
        train_dirs,
        args.jobs,
        "train"
    )

    if not train:
        raise RuntimeError(
            "Training evaluation returned no results."
        )

    # --------------------------------------------------
    # 2. Select confidence threshold using TRAIN only.
    # --------------------------------------------------

    print("\nSelecting threshold using training data...")

    candidates = []

    for tau in da.TAU_GRID:

        f1_values = []

        for record in train:

            _, _, f1, _ = da.metrics(
                record["n_eval"],
                0,
                0,
                record["scores"],
                record["correct"],
                float(tau)
            )

            f1_values.append(f1)

        candidates.append(
            (float(np.mean(f1_values)), float(tau))
        )

    best_f1, best_tau = max(
        candidates,
        key=lambda x: x[0]
    )

    params = {
        "method": "structural_only",
        "seed_correspondences": 0,
        "weights": list(da.WEIGHTS[da.STRUCT_W]),
        "r": None,
        "tau": best_tau,
        "training_mean_f1": round(best_f1, 4),
    }

    (output / "seedfree_best_params.json").write_text(
        json.dumps(params, indent=2)
    )

    print(f"Selected threshold: {best_tau:.2f}")
    print(f"Training mean F1: {best_f1:.4f}")

    # --------------------------------------------------
    # 3. Evaluate validation using the training threshold.
    # --------------------------------------------------

    print("\nEvaluating validation instances...")

    val = da.run_parallel(
        match_graph,
        val_dirs,
        args.jobs,
        "validation"
    )

    val_df = calculate_metrics(
        val,
        best_tau
    )

    val_df.to_csv(
        output / "seedfree_validation.csv",
        index=False
    )

    if not val_df.empty:

        print("\nValidation summary:")

        print(
            val_df[
                ["precision", "recall", "f1", "coverage"]
            ].mean().round(4)
        )

    # --------------------------------------------------
    # 4. Generate test predictions without seeds or ground truth.
    # --------------------------------------------------

    print("\nGenerating seed-free test predictions...")

    test_tasks = [
        (
            split,
            directory,
            gt_name,
            out_dir,
            best_tau
        )
        for split, directory, gt_name, out_dir, _ in test_dirs
    ]

    test_matches = da.run_parallel(
        match_graph,
        test_tasks,
        args.jobs,
        "test prediction"
    )

    print(
        f"\nTest prediction generation completed: "
        f"{len(test_matches)} instances."
    )

    # --------------------------------------------------
    # 5. Evaluate test predictions only when ground truth exists.
    # --------------------------------------------------

    print("\nChecking test ground truth...")

    eval_tasks = []
    missing_gt = []

    for record in test_matches:

        directory = Path(record["directory"])

        gt_path = da.find_gt(
            directory,
            args.gt_name
        )

        if gt_path is None:

            missing_gt.append(directory.name)
            continue

        eval_tasks.append(
            (
                record["directory"],
                record["pairs"],
                record["scores"],
                best_tau,
                args.gt_name
            )
        )

    if eval_tasks:

        print(
            f"\nEvaluating {len(eval_tasks)} test instances..."
        )

        test_results = da.run_parallel(
            evaluate_test,
            eval_tasks,
            args.jobs,
            "test evaluation"
        )

        test_df = pd.DataFrame(test_results)

    else:

        print(
            "\nNo test ground-truth files found. "
            "Skipping test evaluation."
        )

        test_df = pd.DataFrame(
            columns=[
                "split",
                "instance",
                "family",
                "difficulty",
                "n_eval",
                "predictions",
                "correct",
                "precision",
                "recall",
                "f1",
                "coverage",
            ]
        )

    test_df.to_csv(
        output / "seedfree_test_evaluation.csv",
        index=False
    )

    if missing_gt:

        print(
            f"\nSkipped evaluation for {len(missing_gt)} "
            "test instances without ground truth:"
        )

        for name in missing_gt:
            print(f"  - {name}")

    if not test_df.empty:

        print("\nFinal test summary:")

        print(
            test_df[
                ["precision", "recall", "f1", "coverage"]
            ].mean().round(4)
        )

    print(
        f"\nDone. Seed-free results saved in {output}"
    )


if __name__ == "__main__":
    main()
