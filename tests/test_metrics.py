from cce.metrics import summarize_run, compression_ratio


def test_summarize_run_fields():
    summary = summarize_run(
        method="cce",
        meltdown=False,
        stabilized=True,
        steps=12,
        total_nodes=88,
    )

    assert summary["method"] == "cce"
    assert summary["meltdown"] is False
    assert summary["stabilized"] is True
    assert summary["steps"] == 12
    assert summary["nodes_evaluated"] == 88


def test_compression_ratio_normal():
    cr = compression_ratio(100, 20)
    assert cr == 5.0


def test_compression_ratio_zero_guard():
    cr = compression_ratio(100, 0)
    assert cr == 0.0