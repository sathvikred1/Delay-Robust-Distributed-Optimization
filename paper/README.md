# Final conference paper and reproducibility

The paper is an empirical implementation study in the IEEE conference layout.
It does not claim either motivating paper's full adaptive algorithm or an
optimal-time theorem. The authors are Surya Teja Pulletikurthy and Sathvik Reddy
Musuku, in that order, affiliated with the University of Georgia. Unspecified
department, location, and email fields are omitted.

## Use the completed deliverables

- `output/delay_robust_sgd_paper.pdf`: final typeset paper.
- `output/delay_robust_sgd_source.zip`: editable LaTeX, bibliography, figures,
  numerical tables, protocol, verification records, source snapshots, and scripts.
- `build_provenance.json`: SHA256 links from manuscript inputs to measured data,
  plus the exact run IDs used in each figure and table.
- `../reports/final_study_report.md`: readable results and limitations.

The compact source ZIP includes global checkpoint histories, final models, and
one representative run's configuration, history, checkpoint arrays, and logs.
It omits 556 compressed raw event parts (about 3.4 GiB), retained on the original
experiment machine, and the other per-run checkpoint arrays. A fresh clone does
not contain the original events. There is no published external archive download
link. The source package inventory documents this boundary. Historical successful
audits are preserved; new submission checks are recorded separately in
`../reports/submission_checks/` and `../reports/submission_readiness.md`.

For Overleaf, upload the entire extracted `paper/` directory, including
`generated/`, `figures/`, and `references.bib`, and select `main.tex`. Keep these
relative paths; uploading `main.tex` alone omits `generated/macros.tex`.

## Compile the existing manuscript

With [Tectonic](https://tectonic-typesetting.github.io/), from this directory:

```bash
mkdir -p output
tectonic --keep-logs --outdir output main.tex
cp output/main.pdf output/delay_robust_sgd_paper.pdf
```

The first build needs network access to fetch standard LaTeX resources, including
IEEEtran. Alternatively, use an installed TeX Live/MiKTeX distribution with
IEEEtran and BibTeX:

```bash
pdflatex -output-directory=output main.tex
cd output
BIBINPUTS=..: bibtex main
cd ..
pdflatex -output-directory=output main.tex
pdflatex -output-directory=output main.tex
```

## Reproduce the experiment

From the repository root, with Python 3.10 or newer and the project requirements:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_final_study.py --dry-run
python run_final_study.py --output results/final_study_new
```

CoverType is downloaded once and cached. The grid is frozen before running. There
are 171 runs, with 1,458 nominal training seconds plus process startup, deferred
evaluation, persistence, and audit time. Run sequentially without simultaneous
plots, tests, or compilation. Results depend on hardware and scheduling. Expected
elapsed time is longer than the sum of training budgets.

`requirements-real-workers-lock.txt` records the original measurement environment;
`requirements.txt` gives compatible version ranges. The independent submission
review used the versions in `reports/submission_checks/environment.json`. These
environments are distinct; neither a seed nor a dependency lock fixes operating-
system scheduling. Dataset acquisition is implemented by scikit-learn's
`fetch_covtype`, cached under `data/cache` by default, with no synthetic fallback.
Pass `--cache-dir /path/to/cache` to the experiment and scoring commands to use
an existing cache. Preprocessing and split fingerprints are in the frozen manifest.

An interrupted study can resume with the exact same sources and configurations:

```bash
python run_final_study.py --output results/final_study_new --resume
```

Resume validates each completed run's configuration and file checksums. It refuses
changed measurement sources, different datasets, and accidental overwrites.
Incomplete temporary runs are not counted. Use a new directory after code changes.

## Independently verify and regenerate

The event and checkpoint audits below require the complete results directory;
the compact source ZIP omits the large raw event parts and per-run checkpoint
arrays. Final-model scoring and paper regeneration use the compact numerical
evidence included in the ZIP. A fresh experiment recreates the full artifacts.

```bash
python scripts/real_worker_artifacts.py --results results/final_study_new --verify
python scripts/verify_real_worker_models.py --results results/final_study_new
python scripts/verify_final_study.py --results results/final_study_new
python scripts/check_final_software.py --results results/final_study_new
python scripts/build_final_paper.py --results results/final_study_new
```

In a repository checkout, the included per-run models also permit a scoped check:

```bash
python scripts/verify_final_study.py --results results/final_study --compact \
  --report reports/submission_checks/compact_checkpoints.json
```

This checks all available file hashes and checkpoint structures and rescores the
first, middle, and final states of each run. It explicitly reports missing event
parts and does not replace the saved full audit or verify omitted bytes. The
compact ZIP includes only one representative per-run model, so this 171-run
checkpoint command requires a repository checkout or freshly generated results.
Final-model scoring and all tables/figures work with the ZIP alone. The generator
reads saved audit records as prerequisites; generation is not a new event audit.

After compiling, run `python scripts/verify_final_pdf.py` (requires `pdfinfo`, plus
either Poppler's `pdffonts`/`pdftotext` or the Python `pypdf` package), render and inspect every page, then package
the editable source with
`python scripts/package_final_paper.py --results results/final_study_new`.

The software checker runs pytest once, records its actual result, and rejects any
test failure. The manuscript generator refuses incomplete or unverified results.
It never reruns optimizers, tunes a rate, or scores sensitivity models on the test
set. Test metrics for the primary/scaling models are retained for transparency;
this test split had already been examined in the historical project.

To retain the original software/model records during a review, run pytest with
its output redirected to a new review log, and copy `experiment_config.json`,
`raw_results.csv`, and `final_models.npz` into a temporary directory before passing
that directory to `verify_real_worker_models.py`. Its report is written alongside
those copies. Do not reinterpret an old success JSON as a newly executed check.

## Code attribution and algorithm adaptations

The algorithmic references are Mishchenko et al. (NeurIPS 2022), Maranjyan,
Tyurin, and Richtarik (ICML 2025), and Attia, Gaash, and Koren (ICML 2025), cited
in `references.bib`. The project declares simplified implementations rather than
the complete adaptive algorithms. CoverType is Jock Blackard's UCI dataset
(DOI 10.24432/C50K5N), acquired through scikit-learn. The Breast Cancer demonstration
uses the UCI dataset cited in the bibliography. NumPy, SciPy, scikit-learn, pandas,
Matplotlib, threadpoolctl, pytest, and Streamlit provide library functionality;
their versions are documented in the dependency files. IEEEtran provides the
publication layout and Tectonic/TeX supplies compilation resources. The downloaded
datasets and installed library environments are omitted from this package.

The following mapping identifies the external mathematical resources and the
project-specific implementation choices. These are algorithmic adaptations;
the mapping does not assert that an upstream source file was copied.

| Resource | Project files | Adaptation or use |
| --- | --- | --- |
| [Mishchenko et al., 2022](https://papers.neurips.cc/paper_files/paper/2022/hash/029df12a9363313c3e41047844ecad94-Abstract-Conference.html) | `real_workers/engine.py`, `real_workers/config.py` | Immediate asynchronous updates provide a baseline; the project uses a fixed learning rate instead of the paper's delay-adaptive schedule. |
| [Ringmaster ASGD, 2025](https://proceedings.mlr.press/v267/maranjyan25b.html) | `src/update_rule.py`, `real_workers/engine.py` | Non-cancelling acceptance mechanism, with inclusive tau=2/5/10 corresponding to strict R=3/6/11; no computation cancellation or theoretical parameter prescription. |
| [Attia et al., 2025](https://proceedings.mlr.press/v267/attia25a.html) | `src/update_rule.py`, `real_workers/engine.py` | Fixed B=4, tau=5 collection instead of strict freshness, the age-two experimental policy, or the adaptive quantile sweep. |
| scikit-learn and UCI datasets | `real_workers/data.py` | Library acquisition, stratified splits, train-only standardization, binary class-2 target and intercept preparation; no synthetic fallback. |
| NumPy, SciPy and Python multiprocessing | `real_workers/engine.py`, `src/objective.py` | Library kernels, shared memory and process/queue APIs; project timing, checkpoint and accounting rules are described in the manuscript. |
| Matplotlib, pandas and IEEEtran | `scripts/build_final_paper.py`, `paper/main.tex` | Library-based figures/tables and the conference document class; generated outputs use the frozen final-study evidence. |

`real_workers/final_study.py` defines the local 171-run protocol and persistence;
`tests/` and `scripts/verify_*.py` provide project verification. The exact source
snapshot used for the measurements is included separately. The implemented
methods are not the motivating authors' complete reference implementations.

The prepared dataset fingerprint, split hashes, source snapshot, hardware, package
versions, shuffled run order, checkpoints, and compression checksums are saved in
the results directory. Compare them before interpreting a rerun. Different
operating-system schedules can change async arrival order despite fixed seeds.

Open the dashboard from the repository root:

```bash
streamlit run dashboard/app.py
```

Select the final study, phase, batch regime, and learning rate before comparing
methods. The dashboard keeps those factors separate. Historical online-evaluation
results are a separate experiment from the new deferred-evaluation measurements.

## Data and figure interpretation

Primary comparisons use five seeds (101–105), ten-second admission budgets, and
learning rate 0.05. Native batching uses 1,024 examples per worker gradient.
Matched batching fixes 1,024 examples per optimizer update. Sensitivity uses
three-second budgets and two separate seeds (201/202), validation only. Its results
do not select the primary learning rate. Staleness thresholds are inclusive.

Means and sample SDs are descriptive. Step curves carry the last recorded state
over shared seed support; approximately 50-ms checkpointing does not identify
sub-checkpoint convergence times. In-budget throughput excludes late draining;
raw total computation includes it. Example counts include repeated sampling and
rejected work. Stale-discard percentages exclude after-budget results.

The filtered rule maps to Ringmaster Algorithm 4 with R = tau + 1. The mini-batch
rule is fixed B=4, tau=5 and differs from Attia et al.'s strict freshness,
experimental age-two policy, and adaptive Algorithm 2. Multi-machine experiments,
longer training, additional datasets, isolated background load, and adaptive
parameter rules remain future research, explicitly outside this final study.
