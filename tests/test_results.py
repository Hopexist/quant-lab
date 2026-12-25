"""Checks on the committed result files themselves."""

import pytest

from quantlab import results

FILES = [results.read(p.stem) for p in sorted(results.RESULTS.glob("*.json"))]
QUANTIZED = [r for r in FILES if r["kind"] == "quantized"]


@pytest.mark.parametrize("r", QUANTIZED, ids=lambda r: r["name"])
def test_integer_engine_agreed_with_fake_quant(r):
    check = r["integer_engine"]
    assert check["n_images"] >= 500 and check["agreement"] >= 0.995
    assert check["max_layer_error_lsb"] <= 1


@pytest.mark.parametrize("r", FILES, ids=lambda r: r["name"])
def test_every_file_came_from_committed_code(r):
    assert not r["git_sha"].endswith("-dirty")
    assert {"seed", "model", "timestamp"} <= r.keys()
