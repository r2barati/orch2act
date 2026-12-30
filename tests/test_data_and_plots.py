import runpy
from pathlib import Path

import numpy as np
import pytest

from orch2act import audit, audit_schedules, datasets


@pytest.mark.parametrize(
    "weight, margin, headroom, fixed",
    [  # frozen S5 results of the paper
        (0.0, 0.045625, 0.065, "Qwen2.5-3B"),
        (1.0, 0.038689825000000004, 0.16311050000000002, "Qwen2.5-3B"),
    ],
)
def test_llm_routing_reproduces_the_paper(weight, margin, headroom, fixed):
    d = datasets.load_llm_routing()
    V = d.utility(weight)
    r = audit_schedules(
        V[d.split == "evaluation"], V[d.split == "selection"], n_experts=3, experts=d.models, margin=margin
    )
    assert r.fixed == fixed and set(r.schedule) == {fixed}
    assert r.headroom.value == pytest.approx(headroom, abs=1e-9)
    assert 0.05 * r.fixed_value == pytest.approx(margin, abs=1e-9)


def test_one_model_table():
    d = datasets.load_llm_routing()
    rewards, costs = d.one_model("fresh")
    assert rewards.shape == costs.shape == (600, 3)
    assert rewards[:, 2].mean() == pytest.approx(0.8516666666666667)
    assert (rewards - costs)[:, 2].mean() == pytest.approx(0.7056036666666667)


def test_plots():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    R = np.random.default_rng(0).normal(size=(100, 3))
    for margin in (None, 0.1):
        ax = audit(R, margin=margin, routers={"zero": np.zeros(100, int)}).plot()
        ax.figure.canvas.draw()
    _, mine = plt.subplots()
    assert audit(R).plot(ax=mine) is mine
    plt.close("all")


def test_example_runs(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["llm_routing.py"])
    example = Path(__file__).resolve().parents[1] / "examples" / "llm_routing.py"
    runpy.run_path(str(example), run_name="__main__")
    assert "Deploy the fixed expert Qwen2.5-3B" in capsys.readouterr().out
