# Final measured study

This report is generated from the completed, verified 171-run study. It supersedes the historical short-run comparison for the new paper. Historical artifacts remain separate.

## Protocol

Apple M4 Pro; 14 logical CPUs; 48 GiB RAM. Full CoverType binary classification, fixed 70/15/15 stratified splits, 55 parameters including intercept. Primary/scaling seeds 101–105; sensitivity seeds 201/202. Primary learning rate 0.05, L2 0.001. Five seeds per primary configuration; SD is descriptive, not a confidence interval.

120 primary runs (2 batch regimes × 2 delays × 6 variants × 5 seeds), 15 scaling runs (1/2/4 added workers), and 36 validation-only sensitivity runs. Main budgets are 10 seconds; sensitivity budgets are 3 seconds. The exact shuffled order is frozen in `experiment_config.json`. Native batch = 1024 per worker. Matched effective batch = 1024 examples per applied update. Checkpoints are copied about every 50 ms and scored after timing ends. No plots, tests, or PDF compilation ran alongside the timed suite. Other desktop/background load remains uncontrolled.

## Eight workers with severe delays

| Regime | Method | Train_loss | Validation_accuracy | Test_accuracy | Gradients_per_s | Stale_discard_pct |
| --- | --- | --- | --- | --- | --- | --- |
| native | Synchronous | 0.53586 ± 0.001157 | 73.197% | 73.161% ± 0.104 pp | 230 ± 13 | 0.00 ± 0.00 |
| native | Vanilla async | 0.51596 ± 1.6692e-05 | 75.695% | 75.685% ± 0.062 pp | 16800 ± 86 | 0.00 ± 0.00 |
| native | Filtered (tau=2) | 0.51597 ± 4.7309e-05 | 75.675% | 75.677% ± 0.041 pp | 17704 ± 239 | 48.92 ± 0.03 |
| native | Filtered (tau=5) | 0.51596 ± 2.7588e-05 | 75.656% | 75.643% ± 0.052 pp | 17149 ± 332 | 15.49 ± 0.09 |
| native | Filtered (tau=10) | 0.51595 ± 1.4286e-05 | 75.667% | 75.648% ± 0.041 pp | 16829 ± 231 | 0.75 ± 0.03 |
| native | Async-MB (B=4, tau=5) | 0.51588 ± 6.6174e-06 | 75.653% | 75.643% ± 0.024 pp | 18086 ± 44 | 0.35 ± 0.02 |
| matched | Synchronous | 0.53614 ± 0.0012648 | 73.205% | 73.136% ± 0.232 pp | 228 ± 14 | 0.00 ± 0.00 |
| matched | Vanilla async | 0.51595 ± 1.5802e-05 | 75.654% | 75.633% ± 0.048 pp | 16868 ± 228 | 0.00 ± 0.00 |
| matched | Filtered (tau=2) | 0.51596 ± 3.5015e-05 | 75.692% | 75.698% ± 0.064 pp | 17638 ± 79 | 48.94 ± 0.03 |
| matched | Filtered (tau=5) | 0.51593 ± 2.3998e-05 | 75.642% | 75.644% ± 0.054 pp | 16999 ± 68 | 15.47 ± 0.05 |
| matched | Filtered (tau=10) | 0.51594 ± 1.5057e-05 | 75.638% | 75.624% ± 0.032 pp | 16727 ± 77 | 0.76 ± 0.02 |
| matched | Async-MB (B=4, tau=5) | 0.51596 ± 2.1308e-05 | 75.602% | 75.623% ± 0.045 pp | 19375 ± 123 | 0.33 ± 0.02 |

Sync waits for each full round; its matched severe-delay mean update count is 284.2, versus 25792.0 without injected delay. This limits progress during the fixed budget. Stale gradients are applied to the server's current weights by async methods, but were computed at old weights. Matched severe async has mean staleness 7.00 and mean run maximum 598.8 updates. An ordinary mean hides the long tail.

For matched filtering: tau=2 rejected 48.94% and ended at loss 0.51596; tau=5 rejected 15.47% and ended at loss 0.51593; tau=10 rejected 0.76% and ended at loss 0.51594. These outcomes do not establish a universal threshold ranking.

## Scaling and sensitivity

Natural native async throughput (mean ± sample SD): 1 workers: 5160 ± 46 gradients/s, 2 workers: 9191 ± 43 gradients/s, 4 workers: 15301 ± 210 gradients/s, 8 workers: 16805 ± 230 gradients/s. Only the native primary eight-worker baseline is reused. Identical async settings in the separate matched block are not added as extra seeds.

Sensitivity validation-loss means by learning rate:

- Sync: 0.01 → 0.63812, 0.05 → 0.57012, 0.1 → 0.54862
- Vanilla async: 0.01 → 0.51638, 0.05 → 0.51653, 0.1 → 0.51656
- Filtered tau=2: 0.01 → 0.51639, 0.05 → 0.51647, 0.1 → 0.51662
- Filtered tau=5: 0.01 → 0.51641, 0.05 → 0.51643, 0.1 → 0.51666
- Filtered tau=10: 0.01 → 0.51643, 0.05 → 0.51648, 0.1 → 0.51663
- Async-MB: 0.01 → 0.51641, 0.05 → 0.51639, 0.1 → 0.51648

Sensitivity is exploratory and validation-only. It does not change the primary rate or trigger a new test-set selection.

## Verification

Saved historical audit records (preserved, not rerun by this generator): 171 runs; 22,519,464 events; 14,698,351 snapshot-version fingerprints audited. The saved model audit reports 171 final models independently rescored; 135 primary/scaling models include test scores. The saved software record reports 49 passing tests. See `docs/reproducibility.md` for verification commands and artifact coverage. The compact publication omits 556 raw event parts (about 3.4 GiB); repeating the full historical event/all-file audit requires that original archive, for which no download link is provided, or a fresh experiment. Dataset SHA256: `8650e26a1d6811c2188929ff9cbfef3234c7600c4223966c48c0e873c234b929`.

## Interpretation and limits

The project is a single-machine multiprocessing empirical study, with shared-memory data and actual queue/scheduling overhead. It does not reproduce cluster networking, arbitrary objective classes, or either paper's theoretical guarantees. Ringmaster Algorithm 4 acceptance maps via strict R = inclusive tau + 1; cancellation is not implemented. Mini-batching is a fixed B=4, tau=5 variant; it is not Attia Algorithm 1's strict freshness, its experimental age-two policy, or Algorithm 2's adaptive sweep. Test data was already inspected in historical project work. Random row splits, short horizons, one hardware platform, and common untuned rates limit generalization. Historical online-evaluation timings are not pooled with deferred-evaluation timings.

## Reproduction

See `paper/README.md`. Generate results with `python run_final_study.py --output results/final_study_new`; use `--resume` only with unchanged frozen sources/configurations. Independently audit logs/models, run tests, then execute `python scripts/build_final_paper.py --results results/final_study_new`. Compile `paper/main.tex` using Tectonic or a complete IEEEtran LaTeX installation.
