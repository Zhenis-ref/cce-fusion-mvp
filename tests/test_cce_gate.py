from plasma.state import PlasmaState
from plasma.controller import generate_candidate_actions
from cce.cce_gate import candidate_score, filter_actions_with_cce, select_action_cce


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
        "u_min": -0.2,
        "u_max": 1.0,
        "num_actions": 21,
        "fallback_action": 0.0,
        "w_s": 1.0,
        "w_a": 1.8,
        "w_d": 0.8,
        "w_e": 0.15,
        "score_threshold": -0.2,
        "meltdown_penalty": 1000.0,
        "keep_top_cce": 8,
        "max_evals_cce": 10,
    }


def test_generate_candidate_actions_count():
    params = make_params()
    actions = generate_candidate_actions(params)
    assert len(actions) == 21


def test_filter_actions_with_cce_returns_list():
    params = make_params()
    state = PlasmaState(E=1.0, a=0.28, D=0.42, N=0.58, t=0)
    actions = generate_candidate_actions(params)

    filtered = filter_actions_with_cce(state, actions, params)

    assert isinstance(filtered, list)


def test_select_action_cce_returns_action_and_metrics():
    params = make_params()
    state = PlasmaState(E=1.0, a=0.28, D=0.42, N=0.58, t=0)
    actions = generate_candidate_actions(params)

    action, metrics = select_action_cce(state, actions, params)

    assert isinstance(action, float)
    assert isinstance(metrics, dict)
    assert "nodes_evaluated" in metrics


def test_candidate_score_returns_float():
    params = make_params()
    state = PlasmaState(E=1.0, a=0.28, D=0.42, N=0.58, t=0)
    actions = generate_candidate_actions(params)

    filtered = filter_actions_with_cce(state, actions, params)

    if filtered:
        _, pred, _ = filtered[0]
        score = candidate_score(pred, 0.2, params)
        assert isinstance(score, float)