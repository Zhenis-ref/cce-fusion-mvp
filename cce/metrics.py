def summarize_run(method: str, meltdown: bool, stabilized: bool, steps: int, total_nodes: int) -> dict:
    return {
        "method": method,
        "meltdown": meltdown,
        "stabilized": stabilized,
        "steps": steps,
        "nodes_evaluated": total_nodes,
    }


def compression_ratio(bruteforce_nodes: int, cce_nodes: int) -> float:
    if cce_nodes == 0:
        return 0.0
    return bruteforce_nodes / cce_nodes