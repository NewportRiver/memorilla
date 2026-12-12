from experiments.lite_g4_forward_ad import synthetic_forward_ad_regression

def test_native_forward_ad_synthetic():
    assert synthetic_forward_ad_regression()["passed"]
