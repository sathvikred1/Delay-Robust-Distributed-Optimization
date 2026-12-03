# Delay-Robust SGD on a Single-Machine Parameter Server

Surya Teja Pulletikurthy and Sathvik Reddy Musuku

University of Georgia

This project compares synchronous SGD, asynchronous SGD, three staleness-filtered
variants, and fixed asynchronous mini-batching using separate Python worker
processes. The paper reports 171 runs of binary logistic regression on CoverType.

## Start here

- [Research paper](paper/output/delay_robust_sgd_paper.pdf)
- [Detailed reproduction instructions](docs/reproducibility.md)
- [Results summary](reports/final_study_report.md)
- [References and implementation details](paper/README.md)

## Setup

Use Python 3.10 or newer. Run these commands from the extracted project folder:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.
`requirements-real-workers-lock.txt` records the original experiment environment.

## Recreate the tables and figures

The saved results are included, so this step does not require running training:

```bash
python scripts/build_final_paper.py --results results/final_study
```

Tables are written to `paper/tables/`, figures to `paper/figures/`, and numerical
LaTeX inputs to `paper/generated/`. See the [reproduction guide](docs/reproducibility.md)
to verify saved models, compile the paper, or check file hashes.

## Run the experiment again

```bash
python run_final_study.py --dry-run
python run_final_study.py --output results/final_study_new
```

The first training or model-verification command downloads CoverType into
`data/cache/`. A new output directory keeps the included results unchanged.
The full study has 1,458 seconds of training budgets, plus process startup,
evaluation, and artifact-writing time. Do not run other tests or plotting jobs
alongside the timed experiment. Run times and asynchronous arrival order depend
on hardware and operating-system scheduling.

## Experiment settings

| Setting | Value |
| --- | --- |
| Dataset | CoverType: 581,012 records, 54 features; original class 2 versus the rest |
| Training / validation / test | 406,708 / 87,152 / 87,152; stratified, split seeds 2027 and 2028 |
| Preprocessing | Standardization fitted on training data; appended intercept |
| Objective | Logistic loss with L2 regularization 0.001; intercept unregularized |
| Primary comparisons | 120 runs; seeds 101–105; learning rate 0.05; 10 seconds per run |
| Additional scaling | 15 runs; 1, 2, and 4 workers; seeds 101–105; 10 seconds per run |
| Sensitivity | 36 validation-only runs; seeds 201/202; rates 0.01/0.05/0.1; 3 seconds per run |
| Delay conditions | Natural execution and a 25-ms requested sleep in the last two of eight workers |
| Update policies | Sync, vanilla async, inclusive thresholds 2/5/10, fixed four-gradient mini-batch with threshold 5 |
| Batching | Native: 1,024 examples per worker gradient; matched: 1,024 examples per applied update |

The exact configurations and shuffled order are in
`results/final_study/experiment_config.json`.

## Package contents

| Folder or file | Contents |
| --- | --- |
| `real_workers/` | Worker processes, parameter server, dataset loader and final-study protocol |
| `src/` | Objective and update rules, plus earlier simulation modules |
| `scripts/` | Analysis, model verification, artifact checks and packaging |
| `tests/` | Software tests |
| `results/final_study/` | Seed-level results, aggregates, histories, final models and saved audits |
| `paper/` | LaTeX source, bibliography, tables, figures and compiled PDF |
| `verification/` | Additional check records and the environment used for verification |
| `docs/` | Step-by-step reproduction instructions |

The ZIP includes compact evidence and one representative run. It omits 556 raw
compressed event parts (about 3.4 GiB) and the other per-run checkpoint arrays.
The complete historical event audit requires the omitted archive, for which no
external download link is provided. A fresh experiment generates complete new
artifacts. The omission does not prevent regenerating the reported tables and
figures or checking all saved final models.

The methods use simplified policies inspired by the cited papers. They do not
implement the full adaptive algorithms or establish their theoretical guarantees.
Data, library and algorithm attribution is in [paper/README.md](paper/README.md).
