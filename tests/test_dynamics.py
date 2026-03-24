from plasma.state import PlasmaState
from plasma.dynamics import clip, structural_alpha, structural_dynamics_score, predict_candidate


def make_params():
    return {
        "A": 10.0,
        "k": 8.0,
        "Ncrit": 0.5,
        "p": 2.0,
        "eps": 0.01,
        "beta": 0.8,
        "gamma": 0.7,
        "cN": 0.16,
        "cD": 0.11,
        "cu": 0.22,
        "du": 0.12,
        "da": 0.05,
        "dloss": 0.04,
        "eu": 0.03,
        "ea": 0.02,
        "sigma_a": 0.015,
        "sigma_n": 0.01,
        "pulse_amp": 0.01,
        "pulse_freq": 0.25,
        "a_crit": 1.0,
        "a_safe": 0.35,
        "D_safe": 0.40,
        "E_min": 0.15,
        "N_max": 1.2,
        "a_max": 2.0,
        "D_max": 1.5,
        "E_max": 2.0,
    }


def test_clip_bounds():
    assert clip(5.0, 0.0, 1.0) == 1.0
    assert clip(-2.0, 0.0, 1.0) == 0.0
    assert clip(0.5, 0.0, 1.0) == 0.5


def test_structural_alpha_positive():
    params = make_params()
    alpha = structural_alpha(0.6, 0.4, params)
    assert alpha > 0


def test_structural_dynamics_score_returns_float():
    params = make_params()
    score = structural_dynamics_score(0.6, 0.4, params)
    assert isinstance(score, float)


def test_predict_candidate_returns_expected_keys():
    params = make_params()
    state = PlasmaState(E=1.0, a=0.28, D=0.42, N=0.58, t=0)

    pred = predict_candidate(state, control=0.3, params=params)

    assert "state" in pred
    assert "meltdown" in pred
    assert "stabilized" in pred
    assert "dSdt" in pred


def test_predict_candidate_returns_next_state_object():
    params = make_params()
    state = PlasmaState(E=1.0, a=0.28, D=0.42, N=0.58, t=0)

    pred = predict_candidate(state, control=0.3, params=params)

    assert isinstance(pred["state"], PlasmaState)
    assert pred["state"].t == 1