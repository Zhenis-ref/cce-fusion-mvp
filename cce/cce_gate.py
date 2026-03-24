from plasma.dynamics import predict_candidate, effective_connectivity


def immediate_candidate_score(pred: dict, control: float, params: dict) -> float:
    next_state = pred["state"]
    control_cost = abs(control)

    a_crit = params["a_crit"]
    margin = max(0.0, a_crit - next_state.a)
    risk_ratio = next_state.a / a_crit if a_crit > 0 else 1.0

    risk_penalty = params["w_risk"] * (risk_ratio ** 2)
    margin_bonus = params["w_margin"] * margin

    score = (
        params["w_s"] * pred["dSdt"]
        - params["w_a"] * next_state.a
        + params["w_d"] * next_state.D
        - params["w_e"] * control_cost
        - risk_penalty
        + margin_bonus
    )

    if pred["meltdown"]:
        score -= params["meltdown_penalty"]

    return score


def is_threat_state(state, params: dict) -> bool:
    a_crit = params["a_crit"]
    d_eff = effective_connectivity(state.D, state.a, params)
    return (state.a > a_crit * 0.7) or (state.N > d_eff)


def prioritize_candidate_actions(candidate_actions: list[float], params: dict) -> list[float]:
    if not candidate_actions:
        return []

    u_min = params["u_min"]
    u_max = params["u_max"]

    # Ищем действие, ближайшее к нулю, чтобы всегда иметь "ничего не делать / почти ничего"
    u_zero = min(candidate_actions, key=lambda x: abs(x))

    anchors = [u_min, u_zero, u_max]

    prioritized = []
    seen = set()

    for u in anchors + candidate_actions:
        if u not in seen:
            prioritized.append(u)
            seen.add(u)

    return prioritized


def top_branch_actions(state, candidate_actions: list[float], params: dict) -> list[float]:
    branch_width = params.get("branch_width", 3)
    if not candidate_actions:
        return []

    prioritized_actions = prioritize_candidate_actions(candidate_actions, params)

    quick_scored = []
    for u in prioritized_actions:
        pred = predict_candidate(state, u, params)
        score = immediate_candidate_score(pred, u, params)
        quick_scored.append((u, score))

    quick_scored.sort(key=lambda x: x[1], reverse=True)
    branch_actions = [u for u, _ in quick_scored[: min(branch_width, len(quick_scored))]]

    # Rescue injection: если уже опасно, принудительно добавляем максимальное управление
    u_max = params["u_max"]
    if is_threat_state(state, params) and u_max not in branch_actions:
        branch_actions.append(u_max)

    return branch_actions


def branching_rollout_score(
    state,
    control: float,
    candidate_actions: list[float],
    params: dict,
    depth: int,
) -> tuple[dict, float]:
    pred = predict_candidate(state, control, params)
    score_now = immediate_candidate_score(pred, control, params)

    if depth <= 1 or pred["meltdown"]:
        return pred, score_now

    next_state = pred["state"]
    discount = params.get("lookahead_discount", 0.90)

    best_future = -float("inf")
    branch_actions = top_branch_actions(next_state, candidate_actions, params)

    for u2 in branch_actions:
        _, future_score = branching_rollout_score(
            next_state, u2, candidate_actions, params, depth - 1
        )
        if future_score > best_future:
            best_future = future_score

    total_score = score_now + discount * best_future
    return pred, total_score


def candidate_score(state, control: float, candidate_actions: list[float], params: dict) -> tuple[dict, float]:
    depth = params.get("lookahead_depth", 1)

    if depth <= 1:
        pred = predict_candidate(state, control, params)
        score = immediate_candidate_score(pred, control, params)
        return pred, score

    return branching_rollout_score(state, control, candidate_actions, params, depth)


def filter_actions_with_cce(state, candidate_actions: list[float], params: dict) -> list[tuple]:
    scored = []
    evaluated_candidates = []

    eval_budget = params["max_evals_cce"]
    prioritized_actions = prioritize_candidate_actions(candidate_actions, params)

    for i, u in enumerate(prioritized_actions):
        if i >= eval_budget:
            break

        pred, score = candidate_score(state, u, prioritized_actions, params)
        evaluated_candidates.append((u, pred, score))

        if score >= params["score_threshold"]:
            scored.append((u, pred, score))

    scored.sort(key=lambda x: x[2], reverse=True)
    evaluated_candidates.sort(key=lambda x: x[2], reverse=True)

    keep_top = params["keep_top_cce"]

    return scored[:keep_top], evaluated_candidates


def select_action_cce(state, candidate_actions: list[float], params: dict):
    filtered, evaluated_candidates = filter_actions_with_cce(state, candidate_actions, params)

    evaluated = min(len(prioritize_candidate_actions(candidate_actions, params)), params["max_evals_cce"])

    metrics = {
        "nodes_evaluated": evaluated,
        "filtered_ratio": 1.0 - (len(filtered) / max(1, evaluated)),
        "raw_info_failure": float(len(candidate_actions) > params["max_evals_cce"] and len(filtered) == 0),
    }

    # Нормальный случай: есть прошедшие фильтр действия
    if filtered:
        best_u, best_pred, best_score = filtered[0]
        metrics["best_score"] = best_score
        metrics["margin_time"] = max(0.0, params["a_crit"] - best_pred["state"].a)
        metrics["used_fallback"] = False
        return best_u, metrics

    # Если фильтр пуст, но мы что-то уже оценили — берём лучшее из просмотренного
    if evaluated_candidates:
        if is_threat_state(state, params):
            best_u = params["u_max"]
            best_pred = predict_candidate(state, best_u, params)
            best_score = immediate_candidate_score(best_pred, best_u, params)
            metrics["used_fallback"] = False
            metrics["forced_rescue"] = True
        else:
            best_u, best_pred, best_score = evaluated_candidates[0]
            metrics["used_fallback"] = False
            metrics["forced_rescue"] = False

        metrics["best_score"] = best_score
        metrics["margin_time"] = max(0.0, params["a_crit"] - best_pred["state"].a)
        return best_u, metrics

    # Совсем крайний случай
    best_u = params["u_max"] if is_threat_state(state, params) else params["fallback_action"]
    metrics["best_score"] = None
    metrics["margin_time"] = 0.0
    metrics["used_fallback"] = True
    metrics["forced_rescue"] = is_threat_state(state, params)
    return best_u, metrics