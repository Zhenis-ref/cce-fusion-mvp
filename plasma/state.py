from dataclasses import dataclass, field


@dataclass
class PlasmaState:
    E: float
    a: float
    D: float
    N: float
    t: int = 0
    u_hist: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])

    def to_dict(self) -> dict:
        return {
            "E": self.E,
            "a": self.a,
            "D": self.D,
            "N": self.N,
            "t": self.t,
            "u_hist": self.u_hist,
        }