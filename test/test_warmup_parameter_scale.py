"""Warmup must use the same parameter scale as the simulation."""

import numpy as np
import pytest

from hydromodel.models.gr3j import gr3j
from hydromodel.models.hymod import hymod
from hydromodel.models.model_config import MODEL_PARAM_DICT


@pytest.mark.parametrize(
    "model, physical",
    [
        (gr3j, [0.1, 0.75, 0.6]),
        (hymod, [1.0, 0.8, 0.5, 0.05, 0.5]),
    ],
)
@pytest.mark.parametrize("warmup_length", [0, 4])
def test_warmup_respects_parameter_scale(model, physical, warmup_length):
    """Physical values in [0, 1] need not be normalized coordinates."""
    forcing = np.array(
        [[1, 0], [8, 1], [2, 1], [4, 0], [0, 1], [1, 1], [5, 0], [0, 0]],
        dtype=float,
    )[:, None, :]
    bounds = MODEL_PARAM_DICT[model.__name__]["param_range"]
    lower, upper = np.array(list(bounds.values())).T
    physical = np.array([physical])
    normalized = (physical - lower) / (upper - lower)
    assert np.all((0 <= normalized) & (normalized <= 1))

    def runoff(values, mode):
        flow, _ = model(
            forcing,
            values,
            warmup_length=warmup_length,
            normalized_params=mode,
            param_config=MODEL_PARAM_DICT,
        )
        assert flow.shape == (len(forcing) - warmup_length, 1, 1)
        assert np.isfinite(flow).all()
        return flow

    expected = runoff(normalized, True)
    np.testing.assert_array_equal(runoff(normalized, "auto"), expected)
    np.testing.assert_array_equal(
        runoff(physical, "auto"), runoff(physical, True)
    )
    np.testing.assert_allclose(
        runoff(physical, False), expected, rtol=1e-8, atol=1e-10
    )
