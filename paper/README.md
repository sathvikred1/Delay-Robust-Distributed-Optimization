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

The compact source ZIP includes the global checkpoint history and final models;
the full compressed event archive remains in `results/final_study/runs/`.
No historical result directory is replaced. The source package's inventory states
which data files it includes, so it cannot be mistaken for a full event archive.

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

After compiling, run `python scripts/verify_final_pdf.py` (requires `pdfinfo`, plus
either Poppler's `pdffonts`/`pdftotext` or the Python `pypdf` package), render and inspect every page, then package
the editable source with
`python scripts/package_final_paper.py --results results/final_study_new`.

The software checker runs pytest once, records its actual result, and rejects any
test failure. The manuscript generator refuses incomplete or unverified results.
It never reruns optimizers, tunes a rate, or scores sensitivity models on the test
set. Test metrics for the primary/scaling models are retained for transparency;
this test split had already been examined in the historical project.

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
