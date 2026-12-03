"""Create an inventoried, compact source package without duplicating event logs."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]
PACKAGE_ROOT="delay_robust_sgd_source"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package(results,output):
    results=Path(results).resolve()
    output=Path(output).resolve()
    manuscript=ROOT/"paper"
    pdf=manuscript/"output/delay_robust_sgd_paper.pdf"
    if not pdf.exists():
        raise ValueError("Build and visually inspect the final PDF before packaging")
    pdf_check=manuscript/"output/pdf_verification.json"
    check=json.loads(pdf_check.read_text())
    if not check["passed"] or check["pdf_sha256"]!=sha(pdf):
        raise ValueError("PDF verification is missing, failed, or stale")
    for name,expected in check.get("manuscript_source_sha256",{}).items():
        if sha(ROOT/name)!=expected:
            raise ValueError(f"PDF source verification is stale: {name}")
    for name in ("artifact_verification","model_verification","checkpoint_verification","software_verification"):
        if not json.loads((results/f"{name}.json").read_text())["passed"]:
            raise ValueError(f"Unverified results: {name}")
    paths=[manuscript/"main.tex",manuscript/"references.bib",manuscript/"README.md",
           manuscript/"build_provenance.json",pdf,pdf_check,ROOT/"README.md",ROOT/"requirements.txt",
           ROOT/"requirements-real-workers-lock.txt",ROOT/"run_final_study.py",
           ROOT/"reports/final_study_report.md",ROOT/"docs/reproducibility.md"]
    paths.extend(p for p in (ROOT/"verification").glob("*")
                 if p.is_file() and p.suffix in {".json",".txt",".csv"})
    paths.extend(ROOT.glob("*.py"))
    for folder in (manuscript/"generated",manuscript/"figures",manuscript/"tables",
                   ROOT/"real_workers",ROOT/"src",ROOT/"experiments",ROOT/"scripts",ROOT/"tests",ROOT/"dashboard"):
        paths.extend(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix in {".py",".tex",".pdf",".png",".csv",".json",".md"})
    # Retain numerical evidence sufficient to reproduce tables/figures and final
    # model scores. Full event verification additionally needs the excluded logs.
    names=["experiment_config.json","hardware_info.json","raw_results.csv","aggregate_results.csv",
           "training_history.csv","worker_timing.csv","final_models.npz","artifact_verification.json",
           "model_verification.json","checkpoint_verification.json","software_verification.json",
           "software_test_output.txt"]
    entries={str(p.relative_to(ROOT)):p for p in paths}
    entries.update({f"results/final_study/{name}":results/name for name in names})
    entries["results/final_study/README.md"]=ROOT/"results/final_study/README.md"
    for p in (results/"source_snapshot").rglob("*"):
        if p.is_file():
            entries[f"results/final_study/source_snapshot/{p.relative_to(results/'source_snapshot')}"]=p
    # A small, real run supplies representative configuration, logs and checkpoint
    # arrays. Its completion marker/index intentionally still identify omitted events.
    representative="async_tauNone_w8_severe_s101__primary_matched_lr0.05_b1024"
    folder=results/"runs"/representative
    if folder.exists():
        for name in ("config.json","summary.json","training_history.csv","worker_timing.csv",
                     "model.npz","run_complete.json","gradient_event_parts/index.json"):
            entries[f"results/final_study/runs/{representative}/{name}"]=folder/name
    global_index=results/"gradient_event_parts/index.json"
    entries["results/final_study/gradient_event_parts/index.json"]=global_index
    inventory=dict(format_version=2,package_kind="implementation, paper source and compact numerical evidence",
        archive_root=PACKAGE_ROOT+"/",hash_paths_relative_to="extracted project folder",
        included_sha256={name:sha(path) for name,path in sorted(entries.items())},
        excluded=["556 per-run raw gradient event parts (about 3.4 GiB); absent from the compact repository and ZIP; no external download published",
                  "Per-run checkpoint arrays except the representative run; all final models and global scored histories are included",
                  "Ancillary project notes and local troubleshooting logs; retained in the repository",
                  "Downloaded dataset cache and Python environment"],
        historical_audit_scope="Saved full-archive audits are historical evidence; this packaging step does not rerun them",
        regenerate="python run_final_study.py --output results/final_study_new (from the extracted root)",
        results_directory="results/final_study",
        event_csv_sha256=json.loads((results/"gradient_event_parts/index.json").read_text())["csv_sha256"])
    output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as bundle:
        for name,path in sorted(entries.items()):
            bundle.write(path,f"{PACKAGE_ROOT}/{name}")
        bundle.writestr(f"{PACKAGE_ROOT}/SOURCE_PACKAGE_INVENTORY.json",json.dumps(inventory,indent=2)+"\n")
        bundle.writestr(f"{PACKAGE_ROOT}/COMPACT_PACKAGE.txt",
            "This is the editable paper source and compact numerical evidence package.\n"
            "It contains final models, global checkpoint histories, tables, figures, protocol, source snapshots, and audit reports.\n"
            "It omits 556 raw event parts (about 3.4 GiB) and per-run checkpoint arrays except one representative run.\n"
            "The omitted events are also absent from a fresh clone; no external archive download link is published.\n"
            "Full historical event/checkpoint audits require the original archive. A fresh experiment regenerates complete artifacts.\n"
            "Saved audits are historical evidence; verification/ contains additional scoped checks.\n"
            "Start with README.md, then docs/reproducibility.md for exact commands and SOURCE_PACKAGE_INVENTORY.json for checksums.\n")
    # Check every packaged byte against the inventory rather than trusting zip CRC only.
    with zipfile.ZipFile(output) as bundle:
        for name,expected in inventory["included_sha256"].items():
            if hashlib.sha256(bundle.read(f"{PACKAGE_ROOT}/{name}")).hexdigest()!=expected:
                raise AssertionError(f"Package checksum mismatch: {name}")
    (manuscript/"output/source_package_inventory.json").write_text(json.dumps(inventory,indent=2)+"\n")
    print(f"Verified {len(entries)} packaged files: {output} ({output.stat().st_size:,} bytes)")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",default=str(ROOT/"results/final_study"))
    parser.add_argument("--output",default=str(ROOT/"paper/output/delay_robust_sgd_source.zip"))
    args=parser.parse_args()
    package(args.results,args.output)
