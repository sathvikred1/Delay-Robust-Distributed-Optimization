# Paper source and references

The paper is an eight-page IEEE conference-style report by Surya Teja Pulletikurthy
and Sathvik Reddy Musuku, University of Georgia. Both authors contributed equally.

- `main.tex`: manuscript.
- `references.bib`: references.
- `generated/`: numerical LaTeX inputs.
- `figures/` and `tables/`: outputs generated from the final-study results.
- `output/delay_robust_sgd_paper.pdf`: compiled report.
- `build_provenance.json`: input hashes and run selections for tables and figures.

## Compile

From the project root, with Tectonic installed:

```bash
tectonic --keep-logs --outdir paper/output paper/main.tex
cp paper/output/main.pdf paper/output/delay_robust_sgd_paper.pdf
```

The first compilation may download standard TeX resources, including IEEEtran.
For Overleaf, upload the entire `paper/` folder and choose `main.tex` as the main
file. Keep `generated/` and `figures/` in place; `main.tex` alone is insufficient.

See [the reproduction guide](../docs/reproducibility.md) for data preparation,
experiment commands, model verification and table/figure generation.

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

The table below maps the cited algorithms and software libraries to the project
files and documents the implementation choices.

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
