"""Prevent artificial curve interpolation and accidental protocol pooling."""
import numpy as np
import pandas as pd

from real_workers.final_analysis import step_estimates,protocol_selection


def test_deferred_curves_use_last_state_and_common_support():
    frame=pd.DataFrame(dict(run_id=["a","a","a","b","b","b"],
        elapsed_seconds=[0,1,2,0,.5,1.5],training_loss=[10,6,2,8,4,0]))
    grid,mean,sd=step_estimates(frame,"elapsed_seconds","training_loss",points=4)
    np.testing.assert_allclose(grid,[0,.5,1,1.5])
    np.testing.assert_allclose(mean,[9,7,5,3])
    np.testing.assert_allclose(sd,np.std([[10,10,6,6],[8,4,4,0]],axis=0,ddof=1))
    # Publication plots keep observed jump locations instead of moving them to a
    # coarser display grid. The dashboard can still request a bounded grid.
    observed,observed_mean,_=step_estimates(frame,"elapsed_seconds","training_loss",points=None)
    np.testing.assert_array_equal(observed,[0,.5,1,1.5])
    np.testing.assert_array_equal(observed_mean,[9,7,5,3])


def test_protocol_filter_preserves_separate_phase_regime_and_rate():
    frame=pd.DataFrame(dict(study_phase=["primary","primary","sensitivity","primary"],
        batch_regime=["matched","native","matched","matched"],
        learning_rate=[.05,.05,.05,.1],run_id=["keep","native","sensitivity","rate"]))
    assert protocol_selection(frame).run_id.tolist()==["keep"]


def test_independent_sensitivity_verification_never_accesses_test_split(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    from scripts import verify_real_worker_models as scorer

    class ValidationOnly:
        metadata={"sha256":"fixture"}
        problem=SimpleNamespace(x_train=np.ones((2,2)),y_train=np.array([0.,1.]),
            x_validation=np.ones((2,2)),y_validation=np.array([0.,1.]),l2=.001)

        @property
        def x_test(self):
            raise AssertionError("Sensitivity must not access test data")

    monkeypatch.setattr(scorer,"load_dataset",lambda *args:ValidationOnly())
    (tmp_path/"experiment_config.json").write_text(json.dumps(dict(complete=True,
        dataset=dict(name="fixture",selected_samples=4,source_samples=4,sha256="fixture"))))
    pd.DataFrame([dict(run_id="sensitivity",study_phase="sensitivity",training_loss=np.log(2),
        validation_loss=np.log(2),training_accuracy=.5,validation_accuracy=.5)]).to_csv(tmp_path/"raw_results.csv",index=False)
    np.savez(tmp_path/"final_models.npz",sensitivity=np.zeros(2))
    report=scorer.verify_models(tmp_path,tmp_path)
    assert report["passed"] and report["models_checked"]==1 and report["test_models_checked"]==0
