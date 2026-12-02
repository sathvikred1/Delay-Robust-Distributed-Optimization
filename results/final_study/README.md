# Final-study artifact coverage

All 171 runs completed locally. Their saved audits cover 22,519,464 returned
gradient events, 171 final models, and 28,673 checkpoint states. The software
suite passed 49 tests. Those audit reports describe the full local experiment.

This branch publishes the code, paper, editable source package, individual and
aggregate metrics, global histories, per-run models/checkpoints, worker timings,
frozen configurations, measurement-source snapshots, completion markers, event
indices, and audit reports.

The **556 raw compressed event parts (about 3.4 GiB) remain local and are not
included in this compact publication**. Their checksums and expected paths are
retained in the indices and completion markers. Consequently, the event audit and
the all-file checkpoint audit need those parts before they can be repeated from a
fresh clone. The included successful audit reports are retained evidence, not a
claim that the omitted event bytes can be verified from this branch alone.

Final-model scoring and manuscript regeneration use the included compact data:

```bash
python scripts/verify_real_worker_models.py --results results/final_study
python scripts/build_final_paper.py --results results/final_study
```

To produce a new complete artifact set, run the frozen protocol in a new output
directory:

```bash
python run_final_study.py --output results/final_study_new
```

See [the paper instructions](../../paper/README.md) for dependencies, the exact
protocol, full verification commands, compilation, and interpretation limits.
Existing local raw parts are preserved under each run's `gradient_event_parts/`
directory and can be published separately without rerunning training.
