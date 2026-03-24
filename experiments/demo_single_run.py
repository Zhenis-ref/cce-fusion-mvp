from plasma import make_initial_state, simulate_plasma_step, generate_candidate_actions
from cce import select_action_cce, select_action_bruteforce, summarize_run


def run_episode(method: str, params: dict):
    state = make_initial_state(params)

    history = {
        "t": [],
        "a": [],
        "D": [],
        "E": [],
        "N": [],
        "u": [],
        "dSdt": [],
        "risk": [],
        "margin": [],
    }

    meltdown = False
    stabilized_steps = 0
    total_nodes = 0
    control_cost_sum = 0.0
    integral_risk = 0.0
    margin_sum = 0.0

    for _ in range(params["T"]):
        candidate_actions = generate_candidate_actions(params)

        if method == "cce":
            u, info = select_action_cce(state, candidate_actions, params)
        elif method == "bruteforce":
            u, info = select_action_bruteforce(state, candidate_actions, params)
        else:
            raise ValueError(f"Unknown method: {method}")

        total_nodes += info["nodes_evaluated"]

        result = simulate_plasma_step(state, u, params)
        state = result["state"]

        a_crit = params["a_crit"]
        risk = state.a / a_crit if a_crit > 0 else 0.0
        margin = max(0.0, a_crit - state.a)

        control_cost_sum += abs(u)
        integral_risk += risk
        margin_sum += margin

        history["t"].append(state.t)
        history["a"].append(state.a)
        history["D"].append(state.D)
        history["E"].append(state.E)
        history["N"].append(state.N)
        history["u"].append(u)
        history["dSdt"].append(result["dSdt"])
        history["risk"].append(risk)
        history["margin"].append(margin)

        if result["meltdown"]:
            meltdown = True
            break

        if result["stabilized"]:
            stabilized_steps += 1
        else:
            stabilized_steps = 0

        if stabilized_steps >= params["K_stable"]:
            break

    steps = len(history["t"])
    avg_margin = margin_sum / steps if steps > 0 else 0.0

    summary = summarize_run(
        method=method,
        meltdown=meltdown,
        stabilized=(stabilized_steps >= params["K_stable"]),
        steps=steps,
        total_nodes=total_nodes,
    )

    summary["integral_risk"] = integral_risk
    summary["control_cost"] = control_cost_sum
    summary["avg_margin"] = avg_margin

    return history, summary