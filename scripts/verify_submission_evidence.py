"""Check compact numerical evidence without rerunning training or historical audits."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from real_workers.final_study import configuration_grid


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(results, output):
    results, output = Path(results), Path(output)
    raw = pd.read_csv(results / "raw_results.csv")
    saved = pd.read_csv(results / "aggregate_results.csv")
    manifest = json.loads((results / "experiment_config.json").read_text())
    errors = []

    def check(condition, message):
        if not condition:
            errors.append(message)

    check(manifest["complete"] and len(raw) == 171 and raw.run_id.is_unique,
          "Expected 171 unique completed runs")
    check([asdict(c) for c in configuration_grid()] == manifest["configurations"],
          "Current frozen grid/order differs from saved protocol")
    check(raw.groupby("study_phase").size().to_dict() ==
          {"primary": 120, "scaling": 15, "sensitivity": 36}, "Phase allocation differs")
    for phase, frame in raw.groupby("study_phase"):
        check(set(frame.seed) == ({201, 202} if phase == "sensitivity" else set(range(101, 106))),
              f"Seed allocation differs: {phase}")
        check(frame.time_budget.eq(3 if phase == "sensitivity" else 10).all(),
              f"Training budgets differ: {phase}")
    check(raw.loc[raw.study_phase.eq("sensitivity"), ["test_loss", "test_accuracy"]].isna().all().all(),
          "Sensitivity unexpectedly contains test scores")
    expected_data = dict(source_samples=581012, selected_samples=581012, features=54,
                         train_samples=406708, validation_samples=87152, test_samples=87152)
    check(all(manifest["dataset"][k] == v for k, v in expected_data.items()),
          "Dataset manifest dimensions differ")
    group = np.where(raw.method.eq("sync"), raw.workers,
                     np.where(raw.method.eq("minibatch"), raw.minibatch_gradients, 1))
    check(np.array_equal(raw.effective_batch_size, group * raw.sample_batch_size),
          "Effective-batch arithmetic differs")
    check(raw.loc[raw.batch_regime.eq("matched"), "effective_batch_size"].eq(1024).all(),
          "Matched effective batches differ")
    check(np.allclose(raw.worker_throughput,
                      raw.gradients_computed_in_budget / raw.wall_clock_seconds, rtol=1e-12),
          "Gradient-throughput denominator differs")
    for condition, name in [
        (raw.gradients_computed.eq(raw.gradients_accepted + raw.gradients_discarded), "returned accounting"),
        (raw.gradients_accepted.eq(raw.gradients_used + raw.gradients_pending), "accepted accounting"),
        (raw.gradients_used.eq(group * raw.optimizer_updates), "update accounting"),
        (raw.training_examples_processed.eq(raw.gradients_computed * raw.sample_batch_size), "example accounting"),
        (raw.gradients_computed.eq(raw.gradients_computed_in_budget + raw.gradients_after_budget), "budget accounting"),
    ]:
        check(condition.all(), name)

    # Recompute every published aggregate independently of experiments.aggregate.
    keys = [c for c in saved if not c.endswith(("_mean", "_std")) and c != "seed_count"]
    groups = raw.groupby(keys, dropna=False)
    metrics = [c[:-5] for c in saved if c.endswith("_mean")]
    calculated = groups[metrics].agg(["mean", "std"])
    calculated.columns = [f"{metric}_{stat}" for metric, stat in calculated.columns]
    calculated["seed_count"] = groups.size()
    measured = saved.set_index(keys).sort_index()
    calculated = calculated.sort_index()
    same_strata = measured.index.to_frame(index=False).equals(calculated.index.to_frame(index=False))
    check(same_strata, "Aggregate strata differ")
    if same_strata:
        check(np.allclose(measured[calculated.columns], calculated, rtol=1e-10, atol=1e-12, equal_nan=True),
              "Aggregate mean/sample SD/seed counts differ")

    sources_checked = 0
    for name, expected in manifest["source_sha256"].items():
        for path in [ROOT / name, results / "source_snapshot" / name]:
            check(digest(path) == expected, f"Measurement-source hash differs: {path}")
            sources_checked += 1
    provenance = json.loads((ROOT / "paper/build_provenance.json").read_text())
    for section, base in [("inputs", results), ("analysis_sources", ROOT),
                          ("manuscript_sources", ROOT / "paper"), ("generated_files", ROOT / "paper")]:
        check(bool(provenance.get(section)), f"Missing provenance section: {section}")
        for name, expected in provenance.get(section, {}).items():
            check(digest(base / name) == expected, f"Provenance hash differs: {section}/{name}")
    severe = raw.query("study_phase == 'primary' and scenario == 'severe'").copy()
    selections = {
        "early_progress": severe,
        "full_progress": severe,
        "matched_work": severe[severe.batch_regime.eq("matched")],
        "staleness": severe,
        "sensitivity": raw[raw.study_phase.eq("sensitivity")],
        "worker_scaling": raw[raw.method.eq("async") & raw.scenario.eq("natural") &
                              (raw.study_phase.eq("scaling") | (raw.study_phase.eq("primary") & raw.batch_regime.eq("native")))],
    }
    for name, frame in selections.items():
        check(sorted(frame.run_id) == provenance["figure_run_ids"][name], f"Figure selection differs: {name}")
    for name, ids in {"primary": sorted(severe.run_id), "scaling": sorted(selections["worker_scaling"].run_id),
                      "all_strata": sorted(raw.run_id)}.items():
        check(ids == provenance["table_run_ids"][name], f"Table selection differs: {name}")
    focus = severe[severe.batch_regime.eq("matched")].copy()
    focus["test_accuracy_percent"] = 100 * focus.test_accuracy
    focus["stale_percent"] = 100 * focus.gradients_stale / focus.gradients_computed_in_budget
    columns = ["training_loss", "test_accuracy_percent", "worker_throughput", "stale_percent"]
    focus.groupby("method_label")[columns].agg(["mean", "std", "count"]).to_csv(
        output.with_name("matched_severe_recomputed.csv"))
    report = dict(passed=not errors, scope="Compact evidence; no raw event audit or training rerun",
                  runs_checked=len(raw), aggregate_strata_checked=len(saved),
                  measurement_source_hashes_checked=sources_checked,
                  sample_sd_ddof=1, primary_seeds=list(range(101, 106)),
                  throughput="in-budget returned gradients / measured training-clock seconds (not updates/s)",
                  stale_rejection="100 * stale rejections / in-budget returned gradients, averaged per seed",
                  historical_event_audit_repeated=False, errors=errors)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if errors:
        raise AssertionError(errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results/final_study")
    parser.add_argument("--output", default="reports/submission_checks/numerical_evidence.json")
    args = parser.parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    verify(args.results, args.output)
