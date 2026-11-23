import random

import numpy as np
import pytest

from src.evaluation.registry import get_evaluator, register_evaluator
from src.utils.seed import set_seed


def test_set_seed_makes_python_and_numpy_reproducible():
    set_seed(7)
    a = (random.random(), np.random.rand())
    set_seed(7)
    b = (random.random(), np.random.rand())
    assert a == b


def test_registry_returns_registered_and_explains_unknown():
    @register_evaluator("dummy-test-model")
    def _eval(path, split, subset):
        return {"ok": 1}

    assert get_evaluator("dummy-test-model")(None, "val", None) == {"ok": 1}
    with pytest.raises(KeyError, match="no evaluator registered"):
        get_evaluator("not-a-model")
