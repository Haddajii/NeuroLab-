import pytest

pytest.importorskip("torch")


@pytest.mark.parametrize("optimizer", ["sgd", "momentum", "rmsprop", "adam"])
def test_numpy_matches_pytorch(optimizer):
    from app.torch_compare import compare
    result = compare("moons", [4, 4], "tanh", optimizer, 0.01, 10, 0)
    assert result["maxWeightDifference"] < 1e-6
