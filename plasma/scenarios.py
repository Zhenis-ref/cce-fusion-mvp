from plasma.state import PlasmaState


def make_initial_state(params: dict) -> PlasmaState:
    return PlasmaState(
        E=params["E0"],
        a=params["a0"],
        D=params["D0"],
        N=params["N0"],
        t=0,
        u_hist=[0.0, 0.0, 0.0],
    )