# Final submission review — December 2, 2026

Submit `paper/output/delay_robust_sgd_paper.pdf` and
`paper/output/delay_robust_sgd_source.zip`. Both team members should individually
submit the same files by December 3, 2026, 11:59 PM Eastern Time, as specified in
the supplied handoff. No additional presentation requirement is inferred.

Review base: latest fetched `origin/main`,
`a24bafa25c021532a92d5e5e513618a5f2bc1d94`.
Working branch: `final-submission-verification`. The final commit and PR are
reported in the delivery message; this document avoids a self-referential commit
hash. No experiments were rerun and no algorithm, configuration, random seed,
hardware record, raw numerical result, final model, or checkpoint was modified.

## Requirements and evidence

| Requirement | Status | Evidence and remaining action |
| --- | --- | --- |
| IEEE report of at least six pages | Pass | Eight US Letter pages; all fonts embedded; no Type 3 fonts or unresolved references. `paper/output/pdf_verification.json`. |
| Correct title, author order, supplied affiliation | Pass | Both names and University of Georgia verified in PDF; no unverified contact details added. |
| Individual contributions | Pass | Exact requested first-person equal-contribution statement, once, immediately before references. |
| Background, formulation, methods, baselines | Pass | Sections I–IV; logistic objective, three equations, all six policy variants preserved. |
| Critical literature survey | Pass | Section II states the focused selection rationale and taxonomy; Table I compares assumptions, theoretical targets, original empirical settings and implementation deviations. Analytical storage/payload costs are explicitly unmeasured. |
| Setup and experimental protocol | Pass | Loader, frozen configuration grid/order, source hashes and 171 recorded rows agree. 120 primary, 15 scaling, 36 sensitivity; no sensitivity test scores. |
| Results, comparisons and lessons | Pass | Sections V and VII compare endpoints and work axes, discuss published motivations without claiming theoretical replication, and explicitly identify incomplete reproduction. |
| Limitations and future work | Pass | Local processes, short budgets, one task, descriptive seed statistics, unequal work, test reuse and adaptive-algorithm gaps disclosed. |
| Figures, tables, equations and references | Pass | Every rendered page inspected; all five manuscript figures, three original tables, equations and six references retained, plus a new literature-comparison table. Full-horizon supplementary figure also retained. |
| Numerical aggregation and units | Pass | All 45 saved aggregate strata independently recomputed from 171 rows; sample SD uses ddof=1. `submission_checks/numerical_evidence.json`. |
| Current software suite | Pass | `python -m pytest -q`: 49 passed in 30.83s in the final repository run. `submission_checks/pytest_final.txt`. |
| Independent dataset/final-model scoring | Pass | Exact prepared-data fingerprint; 171 final models, including 135 test-scored primary/scaling models, match saved metrics. `submission_checks/model_verification.json`. |
| Available checkpoint evidence | Pass within stated scope | 1,026 available per-run file hashes, 28,673 checkpoint structures, first/middle/final state rescoring for all 171 runs; no errors. `submission_checks/compact_checkpoints.json`. |
| Complete historical raw-event audit | Partial | Saved success covers 22,519,464 events and 14,698,351 snapshot fingerprints. Not repeated: 556 event parts, approximately 3.4 GiB, are absent. Original archive required; no external download link is published. |
| Reproducibility ZIP contents | Pass for compact reproduction | Actual implementation, tests, dependency versions, data acquisition, frozen configurations/seeds, final models, histories, tables/figures, representative run, logs, source snapshot and explicit omission notes. |
| Clean ZIP extraction and source/PDF synchronization | Pass | Every inventory hash verified; extracted LaTeX compiles to eight pages, with text and page renders identical to the delivered PDF. `paper/output/source_build_verification.json`. |

## Recomputed primary comparison

Eight workers, severe delay, matched effective batches, seeds 101–105. Values are
means ± sample SD; accuracy and its SD are in percent and percentage points.
These agree with the manuscript at its displayed precision. No scientific
numerical discrepancy was found.

| Method | Training loss | Test accuracy (%) | Returned gradients/s | Stale rejection (%) |
| --- | --- | --- | --- | --- |
| Sync | 0.53614 ± 0.00126 | 73.14 ± 0.23 | 228 ± 14 | 0.00 ± 0.00 |
| Vanilla async | 0.51595 ± 0.00002 | 75.63 ± 0.05 | 16868 ± 228 | 0.00 ± 0.00 |
| Filter tau=2 | 0.51596 ± 0.00004 | 75.70 ± 0.06 | 17638 ± 79 | 48.94 ± 0.03 |
| Filter tau=5 | 0.51593 ± 0.00002 | 75.64 ± 0.05 | 16999 ± 68 | 15.47 ± 0.05 |
| Filter tau=10 | 0.51594 ± 0.00002 | 75.62 ± 0.03 | 16727 ± 77 | 0.76 ± 0.02 |
| Fixed async mini-batch | 0.51596 ± 0.00002 | 75.62 ± 0.05 | 19375 ± 123 | 0.33 ± 0.02 |

Throughput is the count of in-budget returned gradients divided by the actual
measured training-clock duration, which may slightly exceed the admission budget.
It is not optimizer updates/s. Rejection is the per-run ratio of stale rejections
to in-budget returned gradients, then averaged over seeds; late draining is
excluded. Raw example counts include repeated sampling and drained work; progress
histories count work returned by that checkpoint. See
`submission_checks/matched_severe_recomputed.csv` for unrounded recomputation.

## Independently executed checks

The clean extracted ZIP test suite passed 48 tests with one expected skip: the
optional historical quick-dashboard fixture is not included. The final-study
dashboard check and all implementation tests pass in the package. Logs are in
`submission_checks/extracted_package_pytest.txt`.

The current frozen grid, order, batch arithmetic, source snapshots and measurement
sources were compared with the saved protocol. `run_final_study.py --dry-run`
confirmed 171 runs and 1,458 nominal training seconds. All historical audit JSONs
remain unchanged. The 39-test result in `reports/test_results.txt` is an older
record; the current suite has 49 tests and passed independently.

The first restricted test attempt had 31 passes and 18 failures because POSIX
shared-memory creation was blocked by the sandbox. With that access enabled, the
same suite passed 49 tests, then passed again after the verification edits.
Dataset acquisition initially failed under restricted networking, then succeeded
with network access. Tectonic likewise required cache/network access. Original
failure logs are retained alongside successful final logs; none is marked passed.
Review package versions are in `submission_checks/environment.json`, separate
from the unchanged measurement environment in the experiment artifacts.

Model verification ran against temporary copies of the manifest, CSV and final
models, so it did not replace `results/final_study/model_verification.json`.
The new `verify_final_study.py --compact --report ...` mode checks available
per-run artifacts and explicitly lists omitted event parts. Default full-audit
behavior is preserved. This scoped success is not a full event-audit success.

Manuscript generation used only `results/final_study`; figure/table run selections
and SHA256s are checked in `build_provenance.json`. Regenerated derived CSVs have
equivalent individual-run values and at most approximately 3.9e-12 variation in
aggregate floating-point serialization/calculation with the review library
versions, with no displayed table change. Original measured CSVs are unchanged.
`submission_checks/experimental_preservation.json` compares all tracked final-
study files against the base, excluding regenerated summary prose.

## Package boundary and remaining limitations

The ZIP supports source compilation, table/figure regeneration, final-model
rescoring, software tests and running a new complete experiment in a new output
directory. It includes one representative run's model/checkpoint arrays, history,
timings, configuration, completion marker and event index. Global histories and
all final models are included. The representative completion marker still
references omitted event bytes; it is not a complete event-log sample.

All original per-run checkpoints are present in the repository checkout, while
the ZIP omits them except for that representative run. Repeating the 171-run
scoped checkpoint review requires a checkout or newly generated results. Repeating
the full historical audit additionally requires the missing original event archive.
A fresh run regenerates new complete artifacts; it cannot reconstruct the old
nondeterministic event stream. Dependency installation and initial dataset/TeX
resource acquisition require network access or prepopulated caches.

The missing archive is a limit on retrospective verification, not a missing
implementation or a barrier to running fresh experiments. Publishing it separately
is an optional improvement under the supplied requirements. There is no remaining
scientific-content blocker identified by this review. The files still need to be
submitted individually by both authors. No automatic merge or professor submission
is performed.

## Changes

The manuscript adds contributions, critical comparison and reproduction outcomes,
and qualifies historical audit coverage. Documentation explains package omissions,
Overleaf directory structure, acquisition, attribution and independent review.
The generator preserves these corrections and now hashes manuscript inputs.
Packaging includes the review, coverage notes, indices and a representative run,
and rejects stale verified manuscript hashes. PDF verification checks contributions.
The scoped checkpoint mode and compact numerical checker provide separate evidence.
Generated figures/tables, reports, provenance, PDF and ZIP are refreshed from the
same unchanged experiment. Detailed command outputs and the full modified-file list are under
`reports/submission_checks/` (including `changed_files.json`); the final Git change
inventory is also in the PR.

## Final editorial alignment with the professor's full instructions

The follow-up revision adds an explicit non-exhaustive survey scope and taxonomy,
a source-checked literature comparison table, analytical memory/payload discussion,
and the deadline debugging example with expected behavior, cause, correction and
regression evidence. The paper is now eight pages. The README maps algorithmic
adaptations and external library/data uses to actual project files; it does not
infer independent code authorship from a missing upstream attribution. Source
locations and original-paper PDF hashes are in
`submission_checks/literature_review.json`.

The two existing deadline regression tests were rerun for this editorial review:
2 passed in 4.88s (`submission_checks/deadline_regressions.txt`). The earlier
49-pass repository suite and 48-pass/one-skip extracted-package suite remain
applicable evidence for unchanged software; they are not presented as newly rerun
full suites. No Python implementation or test files, experimental artifacts,
generated numerical tables, or figure bytes changed in this editorial revision.
Only manuscript/README input hashes were refreshed in build provenance after
checking that all existing measurement, generated-file and analysis-source hashes
still match. The independent compact numerical checker was rerun successfully
on all 171 runs and 45 strata (`submission_checks/editorial_numerical_evidence.json`).

The current PDF and ZIP receive fresh mechanical, visual and clean-extraction
checks; their exact hashes are in `paper/output/source_build_verification.json`.

## Submission package documentation cleanup

The root README now centers on the final 171-run study. Detailed setup, data
preparation, saved-result reproduction, new training and verification commands
are in `docs/reproducibility.md`. The ZIP has one `delay_robust_sgd_source/` root
folder and includes selected technical checks under `verification/`. Auxiliary
project notes and submission-preparation reports remain in the repository and
are excluded from the submission ZIP. Local Markdown links were checked.

The model scorer now accepts `--report` so the documented verification command
preserves the saved historical audit. Fresh tests passed: 49 in the repository,
48 with one expected historical-fixture skip in the extracted ZIP. All 171 final
models were rescored successfully, including 135 test-scored models, with an exact
dataset fingerprint match. The documented generation command recreated all six
PNG figures byte-for-byte and matched every table value. The extracted manuscript
compiled to eight pages with identical page renders. The final PDF itself was
not changed by this packaging/documentation cleanup.
