# Reproducing the experiments

Run all commands from the folder containing `README.md`, `run_final_study.py`,
and `requirements.txt`. After extracting the ZIP, this is
`delay_robust_sgd_source/`.

## 1. Install dependencies

Use Python 3.10 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, use `.venv\Scripts\activate` instead of the `source` command.
The original measured versions are listed in `requirements-real-workers-lock.txt`
and `results/final_study/hardware_info.json`. The environment used for the included
verification records is in `verification/environment.json`.

## 2. Regenerate the reported tables and figures

The compact saved results are sufficient for this step; no training or dataset
download is required:

```bash
python scripts/build_final_paper.py --results results/final_study
```

Outputs:

- `paper/tables/severe_primary.csv`: severe-delay primary comparison.
- `paper/tables/all_strata_summary.csv`: all experimental groups.
- `paper/tables/individual_runs.csv`: individual runs.
- `paper/figures/`: six PDF/PNG figures, including the supplementary full-horizon view.
- `paper/generated/`: numerical LaTeX inputs.
- `reports/final_study_report.md`: results summary.
- `paper/build_provenance.json`: source/data hashes and figure/table run selections.

This command recalculates summaries from saved CSVs. It reads saved verification
records as prerequisites and does not repeat the historical raw-event audit.
Means and sample standard deviations are calculated within each configuration;
primary comparisons use five seeds. Different batch regimes are not pooled.

## 3. Check the supplied results

Check the protocol, accounting, source hashes, aggregate statistics, and the
current generated-file hashes:

```bash
python scripts/verify_submission_evidence.py --output verification/numerical_evidence.json
```

Check all 171 final models against the dataset, writing a new verification record
without replacing the saved historical audit:

```bash
python scripts/verify_real_worker_models.py --results results/final_study --report verification/final_models.json
```

The first model check downloads CoverType through scikit-learn's `fetch_covtype`
into `data/cache/`. Internet access is required unless that cache is already
populated. To use another cache, append `--cache-dir /path/to/cache`.

The loader converts original class 2 to label 1 and all remaining classes to
label 0, makes stratified 70/15/15 splits using seeds 2027/2028, fits feature
standardization on training data only, and appends an intercept. No manual dataset
editing is required. The prepared-data and split fingerprints are in
`results/final_study/experiment_config.json`. Sensitivity runs have no test scores.

## 4. Run the software tests

```bash
python -m pytest -q
```

The compact ZIP omits the earlier quick-study dataset. Its optional dashboard
fixture test is therefore skipped; this does not skip a final-study optimizer
test. Process tests require permission to create POSIX shared memory on Unix.

## 5. Run a new complete study

First inspect the frozen protocol without running training:

```bash
python run_final_study.py --dry-run
```

Then use a new output directory:

```bash
python run_final_study.py --output results/final_study_new
```

The study runs 171 configurations sequentially: 120 primary comparisons, 15
additional scaling runs and 36 validation-only sensitivity runs. It has 1,458
seconds of nominal training budgets, plus startup, scoring and file-writing time.
The exact hyperparameters, worker counts, batch sizes, seeds and shuffled order
are saved in the new `experiment_config.json`. The README summarizes the protocol.

Keep the machine free of concurrent tests, plotting and other training jobs during
timing. Fixed seeds do not fix asynchronous arrival order or wall-clock results.
The original experiment hardware is documented in the saved hardware JSON; a new
machine is not expected to reproduce the exact throughput values.

To resume interrupted work with unchanged sources and configuration:

```bash
python run_final_study.py --output results/final_study_new --resume
```

After training, verify the new complete artifacts before generating its figures:

```bash
python scripts/real_worker_artifacts.py --results results/final_study_new --verify
python scripts/verify_real_worker_models.py --results results/final_study_new
python scripts/verify_final_study.py --results results/final_study_new
python scripts/check_final_software.py --results results/final_study_new
python scripts/build_final_paper.py --results results/final_study_new
```

The full event/checkpoint audits above apply to a freshly generated complete
study. They cannot be repeated on the included compact historical data alone.
The default model/software checks write verification records into the new results
directory. Keep the supplied results directory unchanged when running new training.

## 6. Compile the paper

With Tectonic installed, run from the project root:

```bash
tectonic --keep-logs --outdir paper/output paper/main.tex
cp paper/output/main.pdf paper/output/delay_robust_sgd_paper.pdf
```

Tectonic may download TeX resources on its first run. Alternatively, upload the
entire `paper/` folder to Overleaf and compile `main.tex`, keeping its subfolders.
After compiling, `python scripts/verify_final_pdf.py` checks page count, fonts,
authors, contributions and unresolved references. It requires Poppler's `pdfinfo`
and `pdffonts`/`pdftotext`, or `pdfinfo` and the Python package `pypdf`.

## Included evidence and omitted artifacts

The package includes all seed-level metrics, aggregate metrics, global scored
checkpoint histories, all final models, worker timings, the frozen protocol,
measurement-source snapshots, and saved audit records. One representative run
also includes its configuration, model/checkpoint arrays, history, timing log,
completion marker and event index.

The following are omitted:

- 556 original compressed event parts, about 3.4 GiB. No external archive download
  is published. Their indices/checksums remain included.
- Other per-run checkpoint arrays. All final models and global scored histories
  are included; all per-run checkpoint arrays are available in the repository.
- Downloaded dataset cache, installed environments and compilation caches; acquire
  these using the commands above.

Saved successful full-archive audits describe the original complete experiment.
They do not verify the missing bytes in this ZIP. A fresh study regenerates complete
new artifacts, not the exact original nondeterministic event stream.

`SOURCE_PACKAGE_INVENTORY.json` lists the included file hashes relative to this
project folder. Technical verification outputs are in `verification/`; original
experiment audits remain in `results/final_study/`.

## References

See [paper/README.md](../paper/README.md#code-attribution-and-algorithm-adaptations)
for algorithm adaptations, external library/data use and the file mapping.
The full bibliography is `paper/references.bib`.
