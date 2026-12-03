"""Generate the final report, tables, and LaTeX inputs from verified measurements.

Run only after the timed suite, independent scoring, and tests have finished.
No optimizer runs or hyperparameter selection happen in this script.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from real_workers.final_analysis import step_estimates, protocol_selection

LABELS = ["Synchronous", "Vanilla async", "Filtered (tau=2)", "Filtered (tau=5)",
          "Filtered (tau=10)", "Async-MB (B=4, tau=5)"]
SHORT = ["Sync", "Async", r"Filter $\tau=2$", r"Filter $\tau=5$", r"Filter $\tau=10$", "Async-MB"]
TEX = ["Sync", "Vanilla async", r"Filtered $\tau=2$", r"Filtered $\tau=5$",
       r"Filtered $\tau=10$", "Async-MB"]
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#555555"]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def number(value, digits=5):
    """Keep small nonzero deviations visible instead of rounding them to zero."""
    if value != 0 and abs(value) < 10**(-digits):
        mantissa, exponent = f"{value:.1e}".split("e")
        return rf"{mantissa}\!\times\!10^{{{int(exponent)}}}"
    return f"{value:.{digits}f}"


def pm(frame, field, digits=5, scale=1):
    values = frame[field]*scale
    return f"${number(values.mean(), digits)} \\pm {number(values.std(ddof=1), digits)}$"


def md_table(frame):
    return "\n".join(["| " + " | ".join(map(str, frame.columns)) + " |",
                     "| " + " | ".join("---" for _ in frame.columns) + " |"] +
                    ["| " + " | ".join(map(str, row)) + " |" for row in frame.itertuples(index=False, name=None)])


def build(results, paper):
    results, paper = Path(results).resolve(), Path(paper).resolve()
    generated, figures, tables = paper/"generated", paper/"figures", paper/"tables"
    for path in (generated, figures, tables):
        path.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((results/"experiment_config.json").read_text())
    audit = json.loads((results/"artifact_verification.json").read_text())
    models = json.loads((results/"model_verification.json").read_text())
    checkpoints = json.loads((results/"checkpoint_verification.json").read_text())
    tests = json.loads((results/"software_verification.json").read_text())
    hardware = json.loads((results/"hardware_info.json").read_text())
    if not (manifest["complete"] and audit["passed"] and models["passed"] and checkpoints["passed"] and tests["passed"]):
        raise ValueError("Finish the suite, artifact/model audits, and software checks before reporting")
    raw = pd.read_csv(results/"raw_results.csv")
    history = pd.read_csv(results/"training_history.csv")
    if len(raw) != 171 or raw.run_id.duplicated().any():
        raise ValueError("Expected the exact 171-run final-study grid")
    if raw.groupby("study_phase").size().to_dict() != {"primary":120,"scaling":15,"sensitivity":36}:
        raise ValueError("Unexpected phase allocation")
    if raw.loc[raw.study_phase.eq("sensitivity"), ["test_loss","test_accuracy"]].notna().any().any():
        raise ValueError("Sensitivity must remain validation-only")
    primary = raw[raw.study_phase.eq("primary")].copy()
    primary["stale_percent"] = 100*primary.gradients_stale/primary.gradients_computed_in_budget
    focus = primary[primary.scenario.eq("severe")]
    matched = focus[focus.batch_regime.eq("matched")]
    native = focus[focus.batch_regime.eq("native")]
    strata = ["study_phase", "batch_regime", "scenario", "workers", "method_label", "learning_rate"]
    metrics = ["training_loss","validation_loss","validation_accuracy","test_loss","test_accuracy",
               "worker_throughput","optimizer_updates","mean_staleness","p95_staleness","max_staleness",
               "gradients_after_budget","effective_batch_size","checkpoint_seconds","deferred_evaluation_seconds",
               "startup_seconds","drain_seconds","shutdown_seconds","end_to_end_seconds"]
    summary = raw.groupby(strata, dropna=False)[metrics].agg(["mean","std","count"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.reset_index().to_csv(tables/"all_strata_summary.csv", index=False)
    raw.to_csv(tables/"individual_runs.csv", index=False)
    figure_runs = {}
    table_runs = {}
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":8,
                         "axes.titlesize":9,"axes.labelsize":8,"legend.fontsize":7,
                         "figure.constrained_layout.use":True,"pdf.fonttype":42})

    def save(fig, name, frame):
        fig.savefig(figures/f"{name}.pdf", bbox_inches="tight")
        fig.savefig(figures/f"{name}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        figure_runs[name] = sorted(frame.run_id.unique())

    def curves(ax, frame, x="elapsed_seconds", horizon=None):
        for label, short, color in zip(LABELS, SHORT, COLORS):
            selected = frame[frame.method_label.eq(label)]
            estimate = step_estimates(selected, x, "training_loss", points=None)
            if estimate is None:
                continue
            grid, mean, sd = estimate
            keep = grid <= horizon if horizon is not None else np.ones(len(grid),dtype=bool)
            ax.step(grid[keep], mean[keep], where="post", label=short, color=color, lw=1.1)
            if sd is not None:
                ax.fill_between(grid[keep], (mean-sd)[keep], (mean+sd)[keep], step="post", color=color, alpha=.14)
        ax.grid(alpha=.2)
        ax.set_ylabel("Training logistic loss")

    severe_history = history[history.run_id.isin(focus.run_id)]
    fig, axes = plt.subplots(1,2,figsize=(7.05,2.45),sharey=True)
    for ax, regime in zip(axes,("native","matched")):
        curves(ax,severe_history[severe_history.batch_regime.eq(regime)],horizon=1.0)
        ax.set(title=f"{regime.capitalize()} batches",xlabel="Training time (s)",xlim=(0,1))
    axes[1].legend(ncol=2,loc="upper right")
    save(fig,"early_progress",focus)

    fig, axes = plt.subplots(1,2,figsize=(7.05,2.45),sharey=True)
    matched_history = severe_history[severe_history.batch_regime.eq("matched")]
    for ax, x, xlabel in zip(axes,("optimizer_updates","training_examples_processed"),
                             ("Applied optimizer updates","Examples processed (with repetition)")):
        curves(ax,matched_history,x)
        ax.set_xlabel(xlabel)
        ax.set_xscale("symlog",linthresh=100 if x=="optimizer_updates" else 100000)
    axes[1].legend(ncol=2,loc="upper right")
    save(fig,"matched_work",matched)

    scaling = raw[((raw.study_phase.eq("scaling")) | (raw.study_phase.eq("primary") & raw.batch_regime.eq("native") & raw.workers.eq(8)))
                  & raw.method.eq("async") & raw.scenario.eq("natural")].copy()
    scale_stats = scaling.groupby("workers").worker_throughput.agg(["mean","std"])
    fig,ax = plt.subplots(figsize=(3.42,2.25))
    ax.errorbar(scale_stats.index,scale_stats["mean"],yerr=scale_stats["std"],capsize=3,marker="o",color=COLORS[1])
    ax.set(xlabel="OS worker processes",ylabel="In-budget gradients / s",xticks=[1,2,4,8])
    ax.grid(alpha=.2)
    save(fig,"worker_scaling",scaling)

    fig,axes = plt.subplots(1,2,figsize=(7.05,2.55))
    for ax, field, title in zip(axes,("mean_staleness","max_staleness"),("Mean age","Mean of run-maximum ages")):
        for offset,regime,color in ((-.18,"native",COLORS[0]),(.18,"matched",COLORS[1])):
            stats=focus[focus.batch_regime.eq(regime)].groupby("method_label")[field].agg(["mean","std"]).reindex(LABELS)
            ax.bar(np.arange(6)+offset,stats["mean"],width=.36,yerr=stats["std"],capsize=2,label=regime,color=color)
        ax.set_xticks(np.arange(6),["Sync","Async","F2","F5","F10","MB"])
        ax.set(title=title,ylabel="Applied updates since snapshot")
        ax.set_yscale("symlog",linthresh=1)
        ax.grid(axis="y",alpha=.2)
    axes[0].legend()
    save(fig,"staleness",focus)

    all_sensitivity = raw[raw.study_phase.eq("sensitivity")]
    fig,ax=plt.subplots(figsize=(3.42,2.65))
    for label,short,color in zip(LABELS,SHORT,COLORS):
        stats=all_sensitivity[all_sensitivity.method_label.eq(label)].groupby("learning_rate").validation_loss.agg(["mean","std"])
        ax.errorbar(stats.index,stats["mean"],yerr=stats["std"],marker="o",capsize=2,label=short,color=color,lw=1)
    ax.set(xlabel="Learning rate",ylabel="Final validation loss",xscale="log",xticks=[.01,.05,.1])
    ax.set_xticklabels(["0.01","0.05","0.1"])
    ax.legend(ncol=2,fontsize=6.7)
    ax.grid(alpha=.2)
    save(fig,"sensitivity",all_sensitivity)

    # A reproducible, full-horizon view is retained as a supplementary view.
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.45),sharey=True)
    for ax,regime in zip(axes,("native","matched")):
        curves(ax,severe_history[severe_history.batch_regime.eq(regime)])
        ax.set(title=regime.capitalize(),xlabel="Training time (s)")
    axes[1].legend(ncol=2)
    save(fig,"full_progress",focus)

    # Wide primary table retains all six policies and both batch regimes.
    rows=[]
    plain=[]
    for regime in ("native","matched"):
        for label,tex in zip(LABELS,TEX):
            f=focus[focus.batch_regime.eq(regime)&focus.method_label.eq(label)]
            if len(f)!=5:
                raise ValueError("Primary comparison needs exactly five seeds per configuration")
            rows.append(" & ".join([regime.capitalize(),tex,pm(f,"training_loss"),pm(f,"test_accuracy",2,100),
                                    pm(f,"worker_throughput",0),pm(f,"stale_percent",2)])+r" \\")
            plain.append(dict(Regime=regime,Method=label,Train_loss=f"{f.training_loss.mean():.5f} ± {f.training_loss.std():.5g}",
                              Validation_accuracy=f"{100*f.validation_accuracy.mean():.3f}%",
                              Test_accuracy=f"{100*f.test_accuracy.mean():.3f}% ± {100*f.test_accuracy.std():.3f} pp",
                              Gradients_per_s=f"{f.worker_throughput.mean():.0f} ± {f.worker_throughput.std():.0f}",
                              Stale_discard_pct=f"{f.stale_percent.mean():.2f} ± {f.stale_percent.std():.2f}"))
    quality_table = r"""\begin{table*}[t]
\caption{Eight workers under severe delay; mean $\pm$ sample SD over five seeds. Stale rejection excludes late draining. Test accuracy is a percentage; its SD is in percentage points.}
\label{tab:primary}\centering\footnotesize
\begin{tabular}{llrrrr}\toprule
Batch regime & Method & Training loss & Test accuracy (\%) & Gradients/s & Stale rejection (\%)\\\midrule
"""+"\n".join(rows[:6])+"\n\\midrule\n"+"\n".join(rows[6:])+r"""
\bottomrule\end{tabular}
\end{table*}
"""
    (generated/"primary_table.tex").write_text(quality_table)
    pd.DataFrame(plain).to_csv(tables/"severe_primary.csv",index=False)
    table_runs["primary"] = sorted(focus.run_id)
    scale_rows=[]
    for count,f in scaling.groupby("workers"):
        scale_rows.append(f"{count} & {pm(f,'worker_throughput',0)} & {f.worker_throughput.mean()/scale_stats.loc[1,'mean']:.2f} & {pm(f,'training_loss')}"+r" \\")
    (generated/"scaling_table.tex").write_text(r"""\begin{table}[t]
\caption{Natural-execution vanilla async, native batches, five seeds. Ratios use the one-worker mean; they are local throughput ratios.}
\label{tab:scaling}\centering\footnotesize
\begin{tabular}{rrrr}\toprule
Workers & Gradients/s & Ratio & Training loss\\\midrule
"""+"\n".join(scale_rows)+r"""
\bottomrule\end{tabular}\end{table}
""")
    table_runs["scaling"] = sorted(scaling.run_id)
    (generated/"protocol_table.tex").write_text(r"""\begin{table}[t]
\caption{Prespecified final-study allocation. All runs use deferred evaluation.}
\label{tab:protocol}\centering\footnotesize
\begin{tabular}{lrrp{1.65in}}\toprule
Phase & Runs & Budget & Factors\\\midrule
Primary & 120 & 10 s & 2 regimes, 2 delays, 6 policies, 5 seeds\\
Scaling & 15 & 10 s & 3 added worker counts, 5 seeds\\
Sensitivity & 36 & 3 s & 3 rates, 6 policies, 2 seeds\\\bottomrule
\end{tabular}\end{table}
""")
    def selection(regime,method,scenario="severe"):
        return primary[primary.batch_regime.eq(regime)&primary.method.eq(method)&primary.scenario.eq(scenario)]
    ms,ma,mm=selection("matched","sync"),selection("matched","async"),selection("matched","minibatch")
    ns,na=selection("native","sync"),selection("native","async")
    natural_sync=selection("matched","sync","natural")
    natural_async=selection("matched","async","natural")
    natural_means=primary[primary.scenario.eq("natural")].groupby(["batch_regime","method_label"]).training_loss.mean()
    best_worker=int(scale_stats["mean"].idxmax())
    filt=matched[matched.method.eq("filtered")].groupby("threshold")
    filter_text=[]
    for threshold,f in filt:
        filter_text.append(f"$\\tau={int(threshold)}$ rejected {f.stale_percent.mean():.2f}\\% and ended at loss {f.training_loss.mean():.5f}")
    filtered_range=matched[matched.method.eq("filtered")].groupby("threshold").training_loss.mean()
    below_initial=int(raw.training_loss.lt(np.log(2)).sum())
    sensitivity_rows=[]
    for label,tex in zip(LABELS,TEX):
        vals=all_sensitivity[all_sensitivity.method_label.eq(label)].groupby("learning_rate").validation_loss.mean()
        sensitivity_rows.append(f"{tex}: "+", ".join(f"{rate:g} → {loss:.5f}" for rate,loss in vals.items()))
    # Generated prose reports observed quantities without selecting a winner.
    result_text = rf"""
\subsection{{Fixed-Budget Quality and Progress}}
Table~\ref{{tab:primary}} reports severe-delay endpoints separately for native and matched batches. The zero-model training loss is $\log 2\approx0.69315$; {below_initial} of {len(raw)} final-study runs finish below it. In the native comparison, sync ends at mean loss {ns.training_loss.mean():.5f}, versus {na.training_loss.mean():.5f} for vanilla async. The corresponding matched values are {ms.training_loss.mean():.5f} and {ma.training_loss.mean():.5f}. Matching examples per update therefore does not remove the observed endpoint difference under this budget, although it changes gradient variance and message cost.

Matched sync completes {ms.optimizer_updates.mean():.1f} updates on average under severe delay, compared with {natural_sync.optimizer_updates.mean():.1f} under natural execution. Its in-budget throughput changes from {natural_sync.worker_throughput.mean():.0f} to {ms.worker_throughput.mean():.0f} gradients/s. Matched vanilla async changes from {natural_async.worker_throughput.mean():.0f} to {ma.worker_throughput.mean():.0f} gradients/s. These numbers describe the specified server and delay pattern; a larger update count is not itself a quality guarantee.

\input{{generated/primary_table.tex}}
\begin{{figure*}}[t]\centering
\includegraphics[width=\textwidth]{{figures/early_progress.pdf}}
\caption{{First second of severe-delay training, eight workers. Curves carry the last recorded state; bands show sample SD over five seeds. Checkpoints are approximately 50 ms apart. Native and matched batches are separate experiments.}}
\label{{fig:early}}\end{{figure*}}

Figure~\ref{{fig:early}} shows early recorded progress, where the timing policy matters most. Much of the decrease occurs before the ten-second endpoint. Exact sub-checkpoint convergence times are not identified. Across matched severe-delay policies, mean test accuracy spans {100*matched.groupby('method_label').test_accuracy.mean().min():.2f}--{100*matched.groupby('method_label').test_accuracy.mean().max():.2f}\%. Under natural execution, the twelve method/regime mean training losses range from {natural_means.min():.5f} to {natural_means.max():.5f}. Complete natural-execution strata and all seed-level validation/test metrics are supplied with the paper. These endpoint scores complement training loss, rather than providing a second opportunity to tune the configuration.

\subsection{{Filtering, Aggregation, and Work}}
In matched severe-delay runs, {('; '.join(filter_text))}. The spread between those threshold-level mean losses is {filtered_range.max()-filtered_range.min():.6f}. Loss, rejection, and seed variability should be read together: discarding more stale gradients need not improve this objective's final loss. Rejected work still occupies worker and server resources.

Matched fixed mini-batching finishes at mean loss {mm.training_loss.mean():.5f}, with {mm.optimizer_updates.mean():.0f} applied updates and {mm.stale_percent.mean():.2f}\% stale rejection. Its four accepted vectors may come from repeated contributions by a fast worker. Matching its effective batch to vanilla async does not turn it into the fresh-query algorithm of Attia et al. Figure~\ref{{fig:work}} compares the same matched runs against both applied updates and sampled-example work. The example axis includes repeated sampling and work later rejected; pending accepted vectors have not yet affected the model. Different methods can occupy different horizontal ranges, which limits comparisons beyond shared support.

\begin{{figure*}}[t]\centering
\includegraphics[width=\textwidth]{{figures/matched_work.pdf}}
\caption{{Severe-delay matched-batch progress against updates and example work, eight workers and five seeds. Symmetric-log axes retain the zero state. Each policy is drawn only over its seeds' common support. These are last-observed checkpoint displays, not fitted convergence rates.}}
\label{{fig:work}}\end{{figure*}}

\subsection{{Worker Scaling}}
Table~\ref{{tab:scaling}} and Fig.~\ref{{fig:scaling}} isolate natural-execution vanilla async with native batches. The highest observed mean throughput occurs at {best_worker} workers. Eight workers achieve a {scale_stats.loc[8,'mean']/scale_stats.loc[1,'mean']:.2f} ratio relative to one worker, and a {scale_stats.loc[8,'mean']/scale_stats.loc[4,'mean']:.2f} ratio relative to four. These are measured ratios, not extrapolated speedups. Only the native primary eight-worker rows are reused; the separate matched async block is not added as extra seeds. More processes increase parallel gradient capacity while also sharing the parent, memory system, and queues.
\input{{generated/scaling_table.tex}}
\begin{{figure}}[t]\centering
\includegraphics[width=\columnwidth]{{figures/worker_scaling.pdf}}
\caption{{Natural-execution vanilla-async throughput. Points are five-seed means; bars are sample SD. Batches contain 1024 examples per worker result.}}
\label{{fig:scaling}}\end{{figure}}

\subsection{{Staleness and Learning-Rate Sensitivity}}
For matched vanilla async, mean arrival age is {ma.mean_staleness.mean():.2f} updates and the mean of run maxima is {ma.max_staleness.mean():.1f} under severe delay. Natural execution gives {natural_async.mean_staleness.mean():.2f} and {natural_async.max_staleness.mean():.1f}, respectively. An ordinary mean can therefore hide a long tail. Figure~\ref{{fig:stale}} reports arrival ages before filtering: it describes what reaches the server, not only what is accepted. Accepted filtered results remain bounded by their declared cutoff. Sync's accepted age is zero by construction. Mini-batch ages count its own applied aggregate updates and should not be equated with the elapsed time or update size of another method.

\begin{{figure*}}[t]\centering
\includegraphics[width=\textwidth]{{figures/staleness.pdf}}
\caption{{In-budget arrival staleness under severe delay. F2/F5/F10 denote inclusive thresholds; MB denotes fixed mini-batching. Bars show five-seed means with sample SD, using a symmetric-log vertical scale. Right: mean of per-run maxima.}}
\label{{fig:stale}}\end{{figure*}}

Figure~\ref{{fig:sensitivity}} gives a separate three-second, two-seed sensitivity check. Across the six policies and three rates, mean final validation loss ranges from {all_sensitivity.groupby(['method_label','learning_rate']).validation_loss.mean().min():.5f} to {all_sensitivity.groupby(['method_label','learning_rate']).validation_loss.mean().max():.5f}. Budgets and seeds differ from the main comparison, so these endpoints are not pooled with it. The primary rate remains 0.05. Two seeds and three rates provide exploratory evidence of parameter dependence, not method-specific optimal tuning. No sensitivity test scores are produced.
\begin{{figure}}[t]\centering
\includegraphics[width=\columnwidth]{{figures/sensitivity.pdf}}
\caption{{Validation-only sensitivity: eight workers, severe delay, matched batches, three-second budgets. Each point is the mean of seeds 201 and 202; bars show sample SD. The main learning rate is unchanged.}}
\label{{fig:sensitivity}}\end{{figure}}

\subsection{{Measurement Costs}}
Across the 135 ten-second primary/scaling runs, mean process startup is {raw.loc[raw.study_phase.ne('sensitivity'),'startup_seconds'].mean():.3f} s and deferred checkpoint scoring is {raw.loc[raw.study_phase.ne('sensitivity'),'deferred_evaluation_seconds'].mean():.3f} s per run. Snapshot collection itself takes {1000*raw.loc[raw.study_phase.ne('sensitivity'),'checkpoint_seconds'].mean():.3f} ms on average in aggregate per run, inside the training clock. Mean end-to-end run time is {raw.loc[raw.study_phase.ne('sensitivity'),'end_to_end_seconds'].mean():.3f} s; artifact writing adds suite-level time. Deferred scoring avoids repeatedly blocking training on a full-data evaluation, but still has a real execution cost outside it. The hardware load average before runs ranges from {raw.host_load_1m_before.min():.2f} to {raw.host_load_1m_before.max():.2f}; background activity was not experimentally controlled.
"""
    (generated/"results.tex").write_text(result_text)
    (generated/"macros.tex").write_text(r"\newcommand{\HardwareSummary}{"+f"{hardware['cpu_model']}, {hardware['logical_cpus']} logical CPUs, {int(hardware['memory_bytes'])/2**30:.0f} GiB RAM, Python {hardware['python'].split(' (')[0]}, macOS"+"}\n")
    (generated/"abstract.tex").write_text(rf"""We study how worker delays, gradient staleness, and aggregation affect stochastic gradient descent on a single-machine parameter server. Real spawned processes train binary logistic regression on the full CoverType dataset. A frozen 171-run protocol separates native worker batches from comparisons matched on examples per optimizer update, uses five primary seeds, and adds worker-scaling and validation-only learning-rate checks. Deferred checkpoint scoring removes full-data evaluation from the timed training loop. Under severe delay with matched batches, synchronous SGD ends at mean training loss {ms.training_loss.mean():.5f}, compared with {ma.training_loss.mean():.5f} for vanilla async; this descriptive difference is specific to the tested budget and step size. Eight-worker natural async throughput is {scale_stats.loc[8,'mean']/scale_stats.loc[1,'mean']:.2f} times the one-worker mean. Saved historical event audits and independently repeatable model scoring support the measurements. The filtered rule maps to the non-cancelling Ringmaster acceptance mechanism, while fixed mini-batching differs from the adaptive motivating algorithm. We claim neither optimal-time theory nor multi-machine performance.
""")
    (generated/"verification.tex").write_text(rf"""The saved historical artifact audit reports success for all {audit['runs_checked']} runs and {audit['events_checked']:,} returned-gradient records, including {audit['snapshot_versions_checked']:,} checked model-version fingerprints. A separate scorer can rebuild the prepared dataset fingerprint and reproduce final training/validation metrics for {models['models_checked']} saved models, plus test metrics for {models['test_models_checked']} primary/scaling models, within relative tolerance $10^{{-10}}$ and absolute tolerance $10^{{-12}}$. Sensitivity test metrics remain absent. The saved software record reports {tests['passed_tests']} passing tests; the submission review independently repeats the suite. Deliberate handler pauses exercise the repaired admission boundary; empty-run and partial-group cases are also covered.

The saved checkpoint audit reports {checkpoints['files_checksummed']:,} per-run file checksums and {checkpoints['checkpoint_states_checked']:,} stored checkpoint states, with first, middle, and final states independently rescored in that historical audit. The source package contains the manuscript, bibliography, generated figure data, protocol, analysis code, and reproducibility instructions. Per-run completion records retain checksums for models, histories, and compressed event parts. The compact package contains the exact measurement-source snapshot but omits 556 raw event parts (about 3.4 GiB) and most per-run checkpoint arrays (one representative run is included). The original event audit and all-file checkpoint audit require those omitted events and cannot be rerun from this package alone. No external archive download is provided. A fresh experiment in a new output directory regenerates complete events and checkpoints. Submission checks are recorded separately from the historical audits in the accompanying review. The prepared CoverType array fingerprint is \texttt{{{manifest['dataset']['sha256'][:16]}}} (full SHA256 in the manifests). A frozen shuffled run order and fixed sampling seeds improve traceability, while the numerical results remain timing-dependent.
""")
    (generated/"conclusion.tex").write_text(rf"""This study connects delay-aware update rules to the behavior of a real local parameter server. In the tested ten-second severe-delay setting, matched-batch sync and vanilla async finish at mean losses {ms.training_loss.mean():.5f} and {ma.training_loss.mean():.5f}; the comparison reflects progress under a fixed admission budget, rather than a claim that synchronization intrinsically worsens gradients. Filtering trades accepted work for a bounded accepted age, and fixed aggregation changes both update frequency and sample grouping. Local scaling reaches its highest observed mean throughput at {best_worker} workers among the tested counts. The contribution is a measured, reproducible implementation study with explicit algorithm scope. Further work should test longer horizons, additional tasks and hardware, isolated system load, networked workers, and the motivating papers' adaptive parameter rules before making broader claims.
""")

    # Prepare escaped summaries outside f-strings for Python 3.10 compatibility.
    filter_markdown='; '.join(filter_text).replace('\\%','%').replace('$','').replace('\\tau=','tau=')
    sensitivity_markdown='\n'.join('- '+s.replace('$','').replace('\\tau','tau') for s in sensitivity_rows)
    # A concise report for the dashboard and repository.
    report=f"""# Final measured study

This report is generated from the completed, verified 171-run study. It supersedes the historical short-run comparison for the new paper. Historical artifacts remain separate.

## Protocol

Apple M4 Pro; {hardware['logical_cpus']} logical CPUs; {int(hardware['memory_bytes'])/2**30:.0f} GiB RAM. Full CoverType binary classification, fixed 70/15/15 stratified splits, 55 parameters including intercept. Primary/scaling seeds 101–105; sensitivity seeds 201/202. Primary learning rate 0.05, L2 0.001. Five seeds per primary configuration; SD is descriptive, not a confidence interval.

120 primary runs (2 batch regimes × 2 delays × 6 variants × 5 seeds), 15 scaling runs (1/2/4 added workers), and 36 validation-only sensitivity runs. Main budgets are 10 seconds; sensitivity budgets are 3 seconds. The exact shuffled order is frozen in `experiment_config.json`. Native batch = 1024 per worker. Matched effective batch = 1024 examples per applied update. Checkpoints are copied about every 50 ms and scored after timing ends. No plots, tests, or PDF compilation ran alongside the timed suite. Other desktop/background load remains uncontrolled.

## Eight workers with severe delays

{md_table(pd.DataFrame(plain))}

Sync waits for each full round; its matched severe-delay mean update count is {ms.optimizer_updates.mean():.1f}, versus {natural_sync.optimizer_updates.mean():.1f} without injected delay. This limits progress during the fixed budget. Stale gradients are applied to the server's current weights by async methods, but were computed at old weights. Matched severe async has mean staleness {ma.mean_staleness.mean():.2f} and mean run maximum {ma.max_staleness.mean():.1f} updates. An ordinary mean hides the long tail.

For matched filtering: {filter_markdown}. These outcomes do not establish a universal threshold ranking.

## Scaling and sensitivity

Natural native async throughput (mean ± sample SD): {', '.join(f'{w} workers: {s["mean"]:.0f} ± {s["std"]:.0f} gradients/s' for w,s in scale_stats.iterrows())}. Only the native primary eight-worker baseline is reused. Identical async settings in the separate matched block are not added as extra seeds.

Sensitivity validation-loss means by learning rate:

{sensitivity_markdown}

Sensitivity is exploratory and validation-only. It does not change the primary rate or trigger a new test-set selection.

## Verification

Saved historical audit records (preserved, not rerun by this generator): {audit['runs_checked']} runs; {audit['events_checked']:,} events; {audit['snapshot_versions_checked']:,} snapshot-version fingerprints audited. The saved model audit reports {models['models_checked']} final models independently rescored; {models['test_models_checked']} primary/scaling models include test scores. The saved software record reports {tests['passed_tests']} passing tests. See `docs/reproducibility.md` for verification commands and artifact coverage. The compact publication omits 556 raw event parts (about 3.4 GiB); repeating the full historical event/all-file audit requires that original archive, for which no download link is provided, or a fresh experiment. Dataset SHA256: `{manifest['dataset']['sha256']}`.

## Interpretation and limits

The project is a single-machine multiprocessing empirical study, with shared-memory data and actual queue/scheduling overhead. It does not reproduce cluster networking, arbitrary objective classes, or either paper's theoretical guarantees. Ringmaster Algorithm 4 acceptance maps via strict R = inclusive tau + 1; cancellation is not implemented. Mini-batching is a fixed B=4, tau=5 variant; it is not Attia Algorithm 1's strict freshness, its experimental age-two policy, or Algorithm 2's adaptive sweep. Test data was already inspected in historical project work. Random row splits, short horizons, one hardware platform, and common untuned rates limit generalization. Historical online-evaluation timings are not pooled with deferred-evaluation timings.

## Reproduction

See `paper/README.md`. Generate results with `python run_final_study.py --output results/final_study_new`; use `--resume` only with unchanged frozen sources/configurations. Independently audit logs/models, run tests, then execute `python scripts/build_final_paper.py --results results/final_study_new`. Compile `paper/main.tex` using Tectonic or a complete IEEEtran LaTeX installation.
"""
    (results/"experiment_summary.md").write_text(report)
    (ROOT/"reports/final_study_report.md").write_text(report)
    table_runs["all_strata"] = sorted(raw.run_id)
    input_names=["experiment_config.json","raw_results.csv","training_history.csv","hardware_info.json",
                 "artifact_verification.json","model_verification.json","checkpoint_verification.json","software_verification.json"]
    provenance=dict(dataset_sha256=manifest["dataset"]["sha256"],
        inputs={n:digest(results/n) for n in input_names},
        manuscript_sources={n:digest(paper/n) for n in ["main.tex","references.bib","README.md"]},
        analysis_sources={n:digest(ROOT/n) for n in ["scripts/build_final_paper.py","real_workers/final_analysis.py"]},
        curves="Last observed checkpoint at union of actual recorded coordinates; common seed support; sample SD; approximately 50-ms recording",
        primary_seeds=[101,102,103,104,105],sensitivity_seeds=[201,202],
        figure_run_ids=figure_runs,table_run_ids=table_runs,
        generated_files={str(p.relative_to(paper)):digest(p) for folder in (generated,figures,tables)
                         for p in sorted(folder.glob("*")) if p.is_file()})
    (paper/"build_provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
    print(f"Generated paper inputs and six PDF/PNG figures from {len(raw)} verified runs")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",default="results/final_study")
    parser.add_argument("--paper",default="paper")
    args=parser.parse_args()
    build(args.results,args.paper)
