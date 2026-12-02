from dataclasses import replace
import json
import time

import numpy as np
import pandas as pd
import pytest

from real_workers import engine, final_study
from real_workers.config import WorkerConfig
from real_workers.data import load_dataset
from src.objective import LogisticProblem


def problem():
    x,y=np.ones((16,2)),np.ones(16)
    return LogisticProblem(x,y,x.copy(),y.copy(),l2=0)


def test_final_grid_is_prespecified_and_groups_are_not_pooled():
    configs=final_study.configuration_grid()
    assert len(configs)==171
    assert len({c.run_id for c in configs})==171
    assert [c.run_id for c in configs]==[c.run_id for c in final_study.configuration_grid()]
    assert sum(c.study_phase=='primary' for c in configs)==120
    assert sum(c.study_phase=='scaling' for c in configs)==15
    assert sum(c.study_phase=='sensitivity' for c in configs)==36
    for c in configs:
        if c.batch_regime=='matched':
            assert c.metadata()['effective_batch_size']==1024
        if c.study_phase!='sensitivity':
            assert c.learning_rate==0.05
            assert c.seed in range(101,106)
    assert WorkerConfig('async').run_id=='async_tauNone_w2_natural_s11'
    from real_workers.experiments import aggregate
    base=dict(dataset='fixture',training_loss=0.5)
    c=next(c for c in configs if c.method=='async' and c.study_phase=='primary')
    frame=pd.DataFrame([{**base,**c.metadata()},
                        {**base,**replace(c,batch_regime='matched' if c.batch_regime=='native' else 'native').metadata()},
                        {**base,**replace(c,learning_rate=0.1).metadata()}])
    assert len(aggregate(frame))==3


def test_handler_pause_cannot_admit_or_dispatch_after_cutoff(monkeypatch):
    original=engine._admission_time
    paused=False
    def delayed():
        nonlocal paused
        if not paused:
            paused=True
            time.sleep(0.08)
        return original()
    monkeypatch.setattr(engine,'_admission_time',delayed)
    result=engine.run(problem(),WorkerConfig('async',workers=1,time_budget=0.05))
    assert paused
    assert not result.events.accepted.any()
    assert result.summary['optimizer_updates']==0
    assert result.summary['gradients_started']==1
    assert result.events.arrival_seconds.ge(0.05).all()


def test_exact_deadline_is_excluded_with_controlled_clock(monkeypatch):
    class Clock:
        now=0.0
        def __call__(self): return self.now
    clock=Clock()
    class Process:
        exitcode=0
    class Pool:
        def __init__(self,*args):
            self.ready={0:123}; self.processes=[Process()]; self.message=None
        def submit(self,worker,task,version,parameters):
            self.message=dict(kind='gradient',worker_id=worker,pid=123,task_id=task,
                snapshot_version=version,snapshot_sha256=engine.array_hash(parameters),
                gradient=np.array([-0.5,-0.5]),gradient_sha256='',start=0.0,finish=0.0,
                compute_seconds=0.0,injected_delay_seconds=0.0,requested_delay_seconds=0.0,batch_size=128)
        def receive(self,*args):
            value=self.message; self.message=None; return value
        def close(self,*args,**kwargs): pass
    def admission():
        clock.now=0.05
        return clock.now
    monkeypatch.setattr(engine,'WorkerPool',Pool)
    monkeypatch.setattr(engine.time,'perf_counter',clock)
    monkeypatch.setattr(engine,'_admission_time',admission)
    result=engine.run(problem(),WorkerConfig('async',workers=1,time_budget=0.05))
    assert result.events.iloc[0].arrival_seconds==0.05
    assert not result.events.iloc[0].accepted
    assert result.summary['gradients_started']==1


def test_zero_dispatched_tasks_have_valid_empty_artifacts():
    result=engine.run(problem(),WorkerConfig('async',workers=1,time_budget=1e-12))
    assert result.events.empty
    assert result.summary['gradients_computed']==0
    assert result.summary['optimizer_updates']==0
    np.testing.assert_array_equal(result.final_parameters,[0,0])
    assert result.summary['clean_shutdown']


def test_deferred_snapshots_match_independent_scores():
    p=problem()
    result=engine.run(p,WorkerConfig('async',workers=1,time_budget=0.1,max_updates=3,
        evaluation_mode='deferred',evaluation_interval=1e-6))
    assert result.summary['evaluation_seconds']==0
    assert result.summary['deferred_evaluation_seconds']>0
    assert len(result.history)==len(result.parameter_history)
    for row,w in zip(result.history.itertuples(),result.parameter_history):
        expected=np.logaddexp(0,w.sum())-w.sum()
        assert row.training_loss==pytest.approx(expected)
    np.testing.assert_array_equal(result.parameter_history[-1],result.final_parameters)


def test_resume_checks_complete_run_and_detects_tampering(tmp_path,monkeypatch):
    c=WorkerConfig('async',workers=1,time_budget=0.03,evaluation_mode='deferred',
                   evaluation_interval=0.01,study_phase='primary',batch_regime='native')
    monkeypatch.setattr(final_study,'configuration_grid',lambda:[c])
    data=load_dataset('breast_cancer')
    monkeypatch.setattr(final_study,'load_dataset',lambda *args,**kwargs:data)
    folder=final_study.run_study(tmp_path/'study')
    before=(folder/'runs'/c.run_id/'summary.json').read_bytes()
    monkeypatch.setattr(final_study,'run',lambda *args:pytest.fail('Completed measurement reran'))
    final_study.run_study(folder,resume=True)
    assert (folder/'runs'/c.run_id/'summary.json').read_bytes()==before
    with pytest.raises(FileExistsError): final_study.run_study(folder)
    path=folder/'runs'/c.run_id/'training_history.csv'
    path.write_text(path.read_text()+'\n')
    with pytest.raises(ValueError,match='checksum'):
        final_study.run_study(folder,resume=True)
