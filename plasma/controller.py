def generate_candidate_actions(params: dict) -> list[float]:
    n = params["num_actions"]
    umin = params["u_min"]
    umax = params["u_max"]

    if n == 1:
        return [0.0]

    step = (umax - umin) / (n - 1)
    return [umin + i * step for i in range(n)]