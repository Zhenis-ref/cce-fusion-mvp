import random
import yaml
import matplotlib.pyplot as plt

from experiments.demo_single_run import run_episode
from cce.metrics import compression_ratio


def flatten_config(cfg: dict) -> dict:
    flat = {}
    for key, section in cfg.items():
        if isinstance(section, dict):
            flat.update(section)
        else:
            flat[key] = section
    return flat


def plot_compare(hist_bf: dict, hist_cce: dict, params: dict):
    plt.figure(figsize=(10, 5))
    plt.plot(hist_bf["t"], hist_bf["a"], label="a(t) brute-force")
    plt.plot(hist_cce["t"], hist_cce["a"], label="a(t) CCE")
    plt.axhline(params["a_crit"], linestyle="--", label="a_crit")
    plt.axhline(params["a_safe"], linestyle=":", label="a_safe")
    plt.xlabel("t")
    plt.ylabel("mode amplitude a")
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    random.seed(42)

    with open("config/base.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    params = flatten_config(cfg)

    hist_bf, sum_bf = run_episode("bruteforce", params)
    random.seed(42)
    hist_cce, sum_cce = run_episode("cce", params)

    print("BRUTEFORCE:", sum_bf)
    print("CCE       :", sum_cce)

    cr = compression_ratio(sum_bf["nodes_evaluated"], sum_cce["nodes_evaluated"])
    print(f"Compression ratio: {cr:.3f}")

    plot_compare(hist_bf, hist_cce, params)


if __name__ == "__main__":
    main()