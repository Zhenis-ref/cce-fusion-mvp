from plasma.dynamics import predict_candidate
from cce.cce_gate import immediate_candidate_score


def select_action_bruteforce(state, candidate_actions: list[float], params: dict):
    best_u = params["fallback_action"]
    best_score = -float("inf")

    eval_budget = params["max_evals_bruteforce"]
    nodes = 0

    for i, u in enumerate(candidate_actions):
        if i >= eval_budget:
            break

        pred = predict_candidate(state, u, params)
        score = immediate_candidate_score(pred, u, params)
        nodes += 1

        if score > best_score:
            best_score = score
            best_u = u

    metrics = {
        "nodes_evaluated": nodes,
        "filtered_ratio": 0.0,
        "raw_info_failure": float(len(candidate_actions) > eval_budget),
        "best_score": best_score,
    }

    return best_u, metrics