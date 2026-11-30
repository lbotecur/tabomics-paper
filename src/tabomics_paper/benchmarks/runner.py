# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 IODA group (Universidad Rey Juan Carlos)
"""Runs a model on the folds of benchmark suites and writes one row per fold to a CSV (resumable).

Brought from tabomics 0.1.0 (src/tabomics/benchmarks/runner.py), where it was part of the package until 0.2.0.
"""

from __future__ import annotations

import gc
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from tabomics_paper.benchmarks import hdlss, mlomics, shamir
from tabomics_paper.benchmarks.metrics import accuracy, check_probabilities, roc_auc

SUITES = {"hdlss": hdlss, "mlomics": mlomics, "shamir": shamir}
COLUMNS = ["suite", "dataset", "fold", "model", "rows", "features", "classes", "roc_auc", "accuracy", "seconds",
           "status", "error"]  # fmt: skip
# Outcome of a fold: "ok", "oom" (out of memory) or "error" (any other exception, its message in "error").
STATUSES = ("ok", "oom", "error")

# Builds the estimator for one fold, given the indices of the categorical columns of the task.
EstimatorFactory = Callable[[list[int]], object]


class SettingsMismatch(ValueError):
    """The output of a run was written with other settings of the estimator."""


def check_settings(estimator: object, output: Path) -> None:
    """Refuses to resume an output written with other settings of the estimator.

    The settings are the parameters of the estimator (scikit-learn get_params), recorded next to the output in
    <output>.settings.json on the first run; an estimator without get_params is not checked. Without this, a model
    name reused after changing its settings would mix their results, or skip folds that should run again.

    Raises:
        SettingsMismatch: The output was written with other settings.
    """
    if not hasattr(estimator, "get_params"):
        return
    params = {key: str(value) for key, value in estimator.get_params(deep=False).items()}
    settings = {"estimator": type(estimator).__name__, "params": params}
    path = output.with_name(output.name + ".settings.json")
    if path.exists():
        recorded = json.loads(path.read_text())
        if recorded != settings:
            raise SettingsMismatch(f"{output} was written with other settings ({path}); use another output")
    else:
        path.write_text(json.dumps(settings, indent=1, sort_keys=True) + "\n")


def run_benchmark(
    make_estimator: EstimatorFactory,
    model_name: str,
    suites: list[str],
    data_root: str | Path,
    output: str | Path,
    datasets: list[str] | None = None,
    verbose: bool = True,
    retry_failed: bool = False,
) -> pd.DataFrame:
    """Evaluates one model on every fold of the given suites.

    The estimator only needs fit(X, y) and predict_proba(X), as in scikit-learn. A fresh one is built for every
    fold, so nothing carries over between folds. It receives the rows of the fold as the suite prepares them, with
    anything fitted (MLOmics: features dropped, missing values filled) fitted on the training rows only. Rows
    already in the output (same suite, dataset, fold and model name) are skipped, so an interrupted run can be
    resumed, but only with the same settings of the estimator (check_settings).

    A fold that raises an exception does not stop the run: its row records the status "oom" (out of memory) or
    "error" (with the message), NaN metrics and the seconds spent, and the next fold follows. Failed rows count as
    done when resuming, unless retry_failed is set.

    Args:
        make_estimator: Called with the categorical columns of the task; returns the estimator.
        model_name: Name written in the CSV.
        suites: Names in SUITES.
        data_root: Folder with the benchmark data (see each suite's module).
        output: CSV to write (appended to if it exists).
        datasets: Only these tasks (e.g. "arcene", "BRCA/mrna"); default all the tasks of the suites.
        verbose: Print a line per fold.
        retry_failed: Evaluate again the folds whose row has a status other than "ok".

    Returns:
        All the rows of the output.
    """
    unknown = set(suites) - set(SUITES)
    if unknown:
        raise ValueError(f"Unknown suites {sorted(unknown)}; available: {sorted(SUITES)}")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    results = pd.read_csv(output) if output.exists() else pd.DataFrame(columns=COLUMNS)
    if "status" not in results:  # written before the status column existed: every row was a success
        results["status"], results["error"] = "ok", ""
    if retry_failed:
        results = results[results.status == "ok"].reset_index(drop=True)
    done = set(map(tuple, results[["suite", "dataset", "fold", "model"]].astype(str).values))
    checked = False
    for suite in suites:
        module = SUITES[suite]
        for task in module.tasks(data_root):
            if datasets is not None and task not in datasets:
                continue
            X, y, categorical = module.load_task(task, data_root)
            for fold, (train, test) in enumerate(module.folds(y)):
                if (suite, task, str(fold), model_name) in done:
                    continue
                start = time.time()
                row = {"suite": suite, "dataset": task, "fold": fold, "model": model_name, "rows": len(y),
                       "features": X.shape[1], "classes": int(y.max()) + 1}  # fmt: skip
                try:
                    X_train, X_test, _ = module.prepare(X, train, test)  # fitted on the training rows only
                    row["features"] = X_train.shape[1]  # the columns the model receives
                    estimator = make_estimator(categorical)
                    if not checked:  # the first estimator of this run, before anything is written
                        check_settings(estimator, output)
                        checked = True
                    estimator.fit(X_train, y[train])
                    proba = check_probabilities(estimator.predict_proba(X_test), len(test))
                    row.update(roc_auc=roc_auc(y[test], proba), accuracy=accuracy(y[test], proba), status="ok",
                               error="")  # fmt: skip
                except SettingsMismatch:
                    raise
                except Exception as exc:  # recorded, not raised: the other folds still run (Ctrl-C still stops)
                    row.update(roc_auc=np.nan, accuracy=np.nan, status=failure_status(exc),
                               error=f"{type(exc).__name__}: {exc}"[:500])  # fmt: skip
                    estimator = proba = X_train = X_test = None
                    release_memory()
                row["seconds"] = round(time.time() - start, 2)
                results = pd.concat([results, pd.DataFrame([row])[COLUMNS]], ignore_index=True)
                results.to_csv(output, index=False)
                if verbose:
                    outcome = f"AUROC {row['roc_auc']:.4f}" if row["status"] == "ok" else row["status"].upper()
                    print(f"{suite}/{task} fold {fold}: {outcome} ({row['seconds']}s)", flush=True)
    return results


TIMING_COLUMNS = ["suite", "dataset", "fold", "model", "repeat", "rows", "features", "seconds", "peak_gpu_mb",
                  "status", "error"]  # fmt: skip


def time_benchmark(
    make_estimator: EstimatorFactory,
    model_name: str,
    suites: list[str],
    data_root: str | Path,
    output: str | Path,
    datasets: list[str] | None = None,
    repeats: int = 3,
) -> pd.DataFrame:
    """Times one model on the first fold of every task, `repeats` times, after one fold that is not timed.

    The time is the wall clock from building the estimator, its weights included, to the predicted probabilities of
    the test rows; peak_gpu_mb is the peak GPU memory allocated by PyTorch in that time (NaN without CUDA). Meant
    for a machine running nothing else. Rows already in the output are skipped, so a run can be resumed.
    """
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    results = pd.read_csv(output) if output.exists() else pd.DataFrame(columns=TIMING_COLUMNS)
    done = set(map(tuple, results[["suite", "dataset", "repeat"]].astype(str).values))
    torch = _cuda_torch()
    warm = False
    for suite in suites:
        module = SUITES[suite]
        for task in module.tasks(data_root):
            if datasets is not None and task not in datasets:
                continue
            X, y, categorical = module.load_task(task, data_root)
            train, test = module.folds(y)[0]
            X_train, X_test, _ = module.prepare(X, train, test)  # outside the timings, as the loading
            if not warm:  # starts CUDA and reads the weights once, outside the timings
                estimator = make_estimator(categorical)
                check_settings(estimator, output)
                try:
                    estimator.fit(X_train, y[train]).predict_proba(X_test)
                    warm = True
                except Exception:  # not raised: the timed repeats of this task record the failure
                    pass
                estimator = None
                release_memory()
            for repeat in range(repeats):
                if (suite, task, str(repeat)) in done:
                    continue
                release_memory()
                if torch:
                    torch.cuda.reset_peak_memory_stats()
                row = {"suite": suite, "dataset": task, "fold": 0, "model": model_name, "repeat": repeat,
                       "rows": len(y), "features": X_train.shape[1]}  # fmt: skip
                start = time.perf_counter()
                try:
                    proba = make_estimator(categorical).fit(X_train, y[train]).predict_proba(X_test)
                    check_probabilities(proba, len(test))  # the estimator is not kept: its memory is released
                    row.update(status="ok", error="")
                except Exception as exc:  # recorded, not raised, as in run_benchmark
                    row.update(status=failure_status(exc), error=f"{type(exc).__name__}: {exc}"[:500])
                row["seconds"] = round(time.perf_counter() - start, 3)
                row["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2**20) if torch else np.nan
                results = pd.concat([results, pd.DataFrame([row])[TIMING_COLUMNS]], ignore_index=True)
                results.to_csv(output, index=False)
                print(f"{suite}/{task} repeat {repeat}: {row['status']} {row['seconds']}s, "
                      f"{row['peak_gpu_mb']} MB", flush=True)  # fmt: skip
    return results


def _cuda_torch():
    """torch, if it is installed and CUDA is available; else None."""
    try:
        import torch
    except ImportError:
        return None
    return torch if torch.cuda.is_available() else None


def failure_status(exc: BaseException) -> str:
    """Status of a failed fold: "oom" for an out-of-memory error (CUDA or host), "error" for anything else."""
    if isinstance(exc, MemoryError) or type(exc).__name__ == "OutOfMemoryError" or "out of memory" in str(exc):
        return "oom"
    return "error"


def release_memory() -> None:
    """Frees what a failed fold left behind, so that the next fold starts with the memory it would otherwise have."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Mean AUROC, accuracy and seconds per fold, per suite and model, over the folds that succeeded.

    Folds are averaged per dataset first, so every dataset weighs the same whatever its number of folds. The column
    "failed" counts the folds that did not succeed (status other than "ok"), which the means leave out.
    """
    status = results["status"] if "status" in results else pd.Series("ok", index=results.index)
    ok = results[status == "ok"]
    per_dataset = ok.groupby(["suite", "model", "dataset"])[["roc_auc", "accuracy", "seconds"]].mean()
    summary = per_dataset.groupby(["suite", "model"]).mean()
    summary["datasets"] = per_dataset.groupby(["suite", "model"]).size()
    failed = results[status != "ok"].groupby(["suite", "model"]).size()
    summary = summary.reindex(summary.index.union(failed.index))  # a model whose folds all failed is still listed
    summary["datasets"] = summary["datasets"].fillna(0).astype(int)
    summary["failed"] = failed.reindex(summary.index, fill_value=0).astype(int)
    return summary
