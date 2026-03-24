from experiments.demo_single_run import run_episode
from cce.metrics import compression_ratio


def compare_methods(params: dict) -> dict:
    hist_bf, sum_bf = run_episode("bruteforce", params)
    hist_cce, sum_cce = run_episode("cce", params)

    return {
        "bruteforce": sum_bf,
        "cce": sum_cce,
        "compression_ratio": compression_ratio(
            sum_bf["nodes_evaluated"],
            sum_cce["nodes_evaluated"],
        ),
        "histories": {
            "bruteforce": hist_bf,
            "cce": hist_cce,
        },
    }