import random

from experiments.demo_single_run import run_episode
from cce.metrics import compression_ratio


def run_stress_scaling(params: dict) -> list[dict]:
    results = []
    action_grid = [21, 41, 61, 81, 101]
    seeds = [1, 2, 3, 4, 5]

    for n in action_grid:
        bf_steps_all = []
        cce_steps_all = []
        bf_nodes_all = []
        cce_nodes_all = []

        bf_risk_all = []
        cce_risk_all = []
        bf_cost_all = []
        cce_cost_all = []
        bf_margin_all = []
        cce_margin_all = []

        bf_melts = 0
        cce_melts = 0

        for seed in seeds:
            p = params.copy()

            # Меняем только размер пространства действий и baseline-бюджет
            p["num_actions"] = n
            p["max_evals_bruteforce"] = n

            # ВАЖНО: НЕ ПЕРЕЗАТИРАЕМ max_evals_cce и keep_top_cce из base.yaml

            random.seed(seed)
            _, sum_bf = run_episode("bruteforce", p)

            random.seed(seed)
            _, sum_cce = run_episode("cce", p)

            bf_steps_all.append(sum_bf["steps"])
            cce_steps_all.append(sum_cce["steps"])
            bf_nodes_all.append(sum_bf["nodes_evaluated"])
            cce_nodes_all.append(sum_cce["nodes_evaluated"])

            bf_risk_all.append(sum_bf["integral_risk"])
            cce_risk_all.append(sum_cce["integral_risk"])
            bf_cost_all.append(sum_bf["control_cost"])
            cce_cost_all.append(sum_cce["control_cost"])
            bf_margin_all.append(sum_bf["avg_margin"])
            cce_margin_all.append(sum_cce["avg_margin"])

            if sum_bf["meltdown"]:
                bf_melts += 1
            if sum_cce["meltdown"]:
                cce_melts += 1

        bf_steps_avg = sum(bf_steps_all) / len(bf_steps_all)
        cce_steps_avg = sum(cce_steps_all) / len(cce_steps_all)
        bf_nodes_avg = sum(bf_nodes_all) / len(bf_nodes_all)
        cce_nodes_avg = sum(cce_nodes_all) / len(cce_nodes_all)

        bf_risk_avg = sum(bf_risk_all) / len(bf_risk_all)
        cce_risk_avg = sum(cce_risk_all) / len(cce_risk_all)
        bf_cost_avg = sum(bf_cost_all) / len(bf_cost_all)
        cce_cost_avg = sum(cce_cost_all) / len(cce_cost_all)
        bf_margin_avg = sum(bf_margin_all) / len(bf_margin_all)
        cce_margin_avg = sum(cce_margin_all) / len(cce_margin_all)

        row = {
            "num_actions": n,
            "bf_steps_avg": bf_steps_avg,
            "cce_steps_avg": cce_steps_avg,
            "bf_nodes_avg": bf_nodes_avg,
            "cce_nodes_avg": cce_nodes_avg,
            "bf_risk_avg": bf_risk_avg,
            "cce_risk_avg": cce_risk_avg,
            "bf_cost_avg": bf_cost_avg,
            "cce_cost_avg": cce_cost_avg,
            "bf_margin_avg": bf_margin_avg,
            "cce_margin_avg": cce_margin_avg,
            "bf_meltdowns": bf_melts,
            "cce_meltdowns": cce_melts,
            "compression_ratio": compression_ratio(bf_nodes_avg, cce_nodes_avg),
        }

        results.append(row)

        print(
            f"DONE actions={n} | "
            f"bf_melt={bf_melts} | cce_melt={cce_melts} | "
            f"bf_nodes={bf_nodes_avg:.1f} | cce_nodes={cce_nodes_avg:.1f}",
            flush=True,
        )

    return results