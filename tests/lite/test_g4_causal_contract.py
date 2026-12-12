import pytest
from experiments.lite_g4_contrastive_projected import causal_prediction_slice

def test_prediction_slice_excludes_candidate_exposure():
    s = causal_prediction_slice(10, 2)
    assert list(range(*s.indices(10))) == [7, 8]
    assert 9 not in range(*s.indices(10))

def test_prediction_slice_rejects_invalid_candidate():
    with pytest.raises(ValueError):
        causal_prediction_slice(2, 2)