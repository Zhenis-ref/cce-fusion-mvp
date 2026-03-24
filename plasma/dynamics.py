import math
import random
from plasma.state import PlasmaState


def clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def structural_alpha(N: float, D_eff: float, params: dict) -> float:
    A = params["A"]
    k_a = params["k_a"]
    Ncrit = params["Ncrit"]
    p = params["p"]
    eps = params["eps"]

    return A / ((1.0 + math.exp(-k_a * (N - Ncrit))) * (D_eff**p + eps))


def effective_connectivity(D: float, a: float, params: dict) -> float:
    # Деградация связности под действием уже выросшей опасной моды
    lambda_deg = params["lambda_deg"]
    D_eff = D * max(0.0, 1.0 - lambda_deg * a)
    return clip(D_eff, 0.0, params["D_max"])


def structural_dynamics_score(N: float, D_eff: float, params: dict) -> float:
    alpha = structural_alpha(N, D_eff, params)
    beta = params["beta"]
    return alpha * N + beta * D_eff


def effective_control(u_hist: list[float], control: float) -> float:
    # Инерция отклика: реальный эффект контроля собирается за несколько шагов
    u0, u1, u2 = u_hist
    return 0.20 * control + 0.30 * u0 + 0.50 * u1


def next_u_hist(u_hist: list[float], control: float) -> list[float]:
    return [control, u_hist[0], u_hist[1]]


def simulate_plasma_step(state: PlasmaState, control: float, params: dict) -> dict:
    a = state.a
    D = state.D
    E = state.E
    N = state.N
    t = state.t
    u_hist = state.u_hist

    noise_a = random.gauss(0.0, params["sigma_a"])
    noise_n = random.gauss(0.0, params["sigma_n"])
    pulse = params["pulse_amp"] * math.sin(params["pulse_freq"] * t)

    u_eff = effective_control(u_hist, control)
    D_eff = effective_connectivity(D, a, params)
    alpha = structural_alpha(N, D_eff, params)

    imbalance = max(0.0, N - D_eff)
    shield = max(0.0, D_eff - N)

    # Канонический рост: мода растёт только если N пробивает эффективную связность
    growth_term = params["c_balance"] * alpha * imbalance

    # Дополнительный турбулентный взрыв при нарушении баланса
    burst_term = params["cN2"] * (imbalance ** 2)

    # Если щит сильнее давления, мода не растёт и частично расслабляется
    shield_damping = params["c_shield"] * shield
    natural_relax = params["c_relax"] * a
    control_damping = params["cu"] * u_eff

    a_next = (
        a
        + growth_term
        + burst_term
        - shield_damping
        - control_damping
        - natural_relax
        + noise_a
    )

    # Связность наращивается контролем, но деградирует от моды и перегруза дисбалансом
    D_next = (
        D
        + params["du"] * u_eff
        - params["da"] * a
        - params["dloss"] * D
        - params["d_overN"] * imbalance
    )

    # Паническое управление энергетически дорого
    E_next = (
        E
        - params["eu"] * abs(control)
        - params["eu2"] * (abs(control) ** 2)
        - params["ea"] * a
    )

    N_next = clip(N + pulse + noise_n, 0.0, params["N_max"])

    a_next = clip(a_next, 0.0, params["a_max"])
    D_next = clip(D_next, 0.0, params["D_max"])
    E_next = clip(E_next, -1e9, params["E_max"])

    meltdown = (a_next >= params["a_crit"]) or (E_next <= params["E_min"])
    stabilized = (a_next <= params["a_safe"]) and (D_next >= params["D_safe"])

    D_eff_next = effective_connectivity(D_next, a_next, params)
    dSdt = structural_dynamics_score(N_next, D_eff_next, params)

    return {
        "state": PlasmaState(
            E=E_next,
            a=a_next,
            D=D_next,
            N=N_next,
            t=t + 1,
            u_hist=next_u_hist(u_hist, control),
        ),
        "meltdown": meltdown,
        "stabilized": stabilized,
        "dSdt": dSdt,
    }


def predict_candidate(state: PlasmaState, control: float, params: dict) -> dict:
    a = state.a
    D = state.D
    E = state.E
    N = state.N
    t = state.t
    u_hist = state.u_hist

    pulse = params["pulse_amp"] * math.sin(params["pulse_freq"] * t)

    u_eff = effective_control(u_hist, control)
    D_eff = effective_connectivity(D, a, params)
    alpha = structural_alpha(N, D_eff, params)

    imbalance = max(0.0, N - D_eff)
    shield = max(0.0, D_eff - N)

    growth_term = params["c_balance"] * alpha * imbalance
    burst_term = params["cN2"] * (imbalance ** 2)
    shield_damping = params["c_shield"] * shield
    natural_relax = params["c_relax"] * a
    control_damping = params["cu"] * u_eff

    a_next = (
        a
        + growth_term
        + burst_term
        - shield_damping
        - control_damping
        - natural_relax
    )

    D_next = (
        D
        + params["du"] * u_eff
        - params["da"] * a
        - params["dloss"] * D
        - params["d_overN"] * imbalance
    )

    E_next = (
        E
        - params["eu"] * abs(control)
        - params["eu2"] * (abs(control) ** 2)
        - params["ea"] * a
    )

    N_next = clip(N + pulse, 0.0, params["N_max"])

    a_next = clip(a_next, 0.0, params["a_max"])
    D_next = clip(D_next, 0.0, params["D_max"])
    E_next = clip(E_next, -1e9, params["E_max"])

    meltdown = (a_next >= params["a_crit"]) or (E_next <= params["E_min"])
    stabilized = (a_next <= params["a_safe"]) and (D_next >= params["D_safe"])

    D_eff_next = effective_connectivity(D_next, a_next, params)
    dSdt = structural_dynamics_score(N_next, D_eff_next, params)

    return {
        "state": PlasmaState(
            E=E_next,
            a=a_next,
            D=D_next,
            N=N_next,
            t=t + 1,
            u_hist=next_u_hist(u_hist, control),
        ),
        "meltdown": meltdown,
        "stabilized": stabilized,
        "dSdt": dSdt,
    }