import yaml

from run_demo import flatten_config
from experiments.stress_scaling import run_stress_scaling


def main():
    with open("config/base.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    params = flatten_config(cfg)
    results = run_stress_scaling(params)

    print("STRESS TEST RESULTS (AVERAGED OVER 5 SEEDS)")
    print("-" * 186)
    print(
        f"{'actions':>8} | {'Q_steps':>8} | {'Q_risk':>8} | {'Q_cost':>8} | {'Q_margin':>9} | "
        f"{'bf_nodes':>10} | {'cce_nodes':>10} | {'bf_melt':>7} | {'cce_melt':>8} | {'CR':>7}"
    )
    print("-" * 186)

    for row in results:
        q_steps = row["cce_steps_avg"] / row["bf_steps_avg"] if row["bf_steps_avg"] > 0 else 0.0
        q_risk = row["cce_risk_avg"] / row["bf_risk_avg"] if row["bf_risk_avg"] > 0 else 0.0
        q_cost = row["cce_cost_avg"] / row["bf_cost_avg"] if row["bf_cost_avg"] > 0 else 0.0
        q_margin = row["cce_margin_avg"] / row["bf_margin_avg"] if row["bf_margin_avg"] > 0 else 0.0

        print(
            f"{row['num_actions']:>8} | "
            f"{q_steps:>8.3f} | "
            f"{q_risk:>8.3f} | "
            f"{q_cost:>8.3f} | "
            f"{q_margin:>9.3f} | "
            f"{row['bf_nodes_avg']:>10.2f} | "
            f"{row['cce_nodes_avg']:>10.2f} | "
            f"{row['bf_meltdowns']:>7} | "
            f"{row['cce_meltdowns']:>8} | "
            f"{row['compression_ratio']:>7.3f}"
        )

    print("-" * 186)
    print("Q_steps  = cce_steps_avg / bf_steps_avg")
    print("Q_risk   = cce_integral_risk / bf_integral_risk   (меньше 1.0 — лучше)")
    print("Q_cost   = cce_control_cost / bf_control_cost     (меньше 1.0 — лучше)")
    print("Q_margin = cce_avg_margin / bf_avg_margin         (больше 1.0 — лучше)")


if __name__ == "__main__":
    main()