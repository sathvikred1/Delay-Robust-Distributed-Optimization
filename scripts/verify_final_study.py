"""Independently validate the final-study per-run checksums and stored checkpoints."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from real_workers.artifacts import sha256
from real_workers.data import load_dataset
from scripts.verify_real_worker_models import score_split


def verify(directory,cache_dir,compact=False,report_path=None):
    directory=Path(directory)
    manifest=json.loads((directory/"experiment_config.json").read_text())
    if not manifest["complete"]:
        raise ValueError("Cannot audit an unfinished timed study")
    raw=pd.read_csv(directory/"raw_results.csv")
    errors=[]
    checkpoints=files=0
    missing=[]
    with threadpool_limits(limits=1):
        data=load_dataset(manifest["dataset"]["name"],cache_dir)
        if data.metadata["sha256"]!=manifest["dataset"]["sha256"]:
            errors.append("Dataset fingerprint mismatch")
        for row in raw.itertuples():
            folder=directory/"runs"/row.run_id
            complete=json.loads((folder/"run_complete.json").read_text())
            for name,expected in complete["files"].items():
                if compact and not (folder/name).exists() and name.startswith("gradient_event_parts/") and name.endswith(".csv.gz"):
                    missing.append(f"{row.run_id}/{name}")
                    continue
                files+=1
                if sha256(folder/name)!=expected:
                    errors.append(f"Changed per-run artifact: {row.run_id}/{name}")
            history=pd.read_csv(folder/"training_history.csv")
            config=json.loads((folder/"config.json").read_text())
            if config!=complete["configuration"] or config not in manifest["configurations"]:
                errors.append(f"Per-run config mismatch: {row.run_id}")
            with np.load(folder/"model.npz",allow_pickle=False) as saved:
                snapshots=saved["checkpoints"]
                checkpoints+=len(snapshots)
                if len(snapshots)!=len(history) or not np.array_equal(snapshots[-1],saved["parameters"]):
                    errors.append(f"Checkpoint/final-model mismatch: {row.run_id}")
                if not np.isfinite(snapshots).all() or not np.array_equal(snapshots[0],np.zeros(data.problem.dimension)):
                    errors.append(f"Invalid checkpoint state: {row.run_id}")
                # First, middle, and final checkpoint independently rescored.
                for index in sorted({0,len(snapshots)//2,len(snapshots)-1}):
                    metrics={}
                    for prefix,x,y in [("training",data.problem.x_train,data.problem.y_train),
                                       ("validation",data.problem.x_validation,data.problem.y_validation)]:
                        loss,accuracy=score_split(x,y,snapshots[index],data.problem.l2)
                        metrics.update({prefix+"_loss":loss,prefix+"_accuracy":accuracy})
                    for name,value in metrics.items():
                        if not np.isclose(value,history.iloc[index][name],rtol=1e-10,atol=1e-12):
                            errors.append(f"Checkpoint score mismatch: {row.run_id}/{index}/{name}")
            if history.elapsed_seconds.diff().dropna().lt(0).any() or history.iloc[0].elapsed_seconds!=0:
                errors.append(f"Checkpoint timestamps not monotonic: {row.run_id}")
    report=dict(passed=not errors,runs_checked=len(raw),files_checksummed=files,
                checkpoint_states_checked=checkpoints,checkpoints_rescored_per_run="first, middle, final",
                errors=errors)
    if compact:
        report.update(scope="Available compact-checkout files and checkpoints only; historical event audit not repeated",
                      complete_archive_verified=not missing,missing_event_parts=len(missing),
                      omitted_event_paths=missing)
    destination=Path(report_path) if report_path else directory/("compact_checkpoint_verification.json" if compact else "checkpoint_verification.json")
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(report,indent=2)+"\n")
    if errors:
        raise AssertionError(errors)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",default="results/final_study")
    parser.add_argument("--cache-dir",default="data/cache")
    parser.add_argument("--compact",action="store_true",help="Check available files and checkpoints; explicitly report omitted raw event parts")
    parser.add_argument("--report",help="Write a separate report without replacing the historical audit")
    args=parser.parse_args()
    report=verify(args.results,args.cache_dir,args.compact,args.report)
    print({k:v for k,v in report.items() if k!="omitted_event_paths"})
