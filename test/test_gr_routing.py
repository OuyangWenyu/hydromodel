"""Numerical checks at the public daily GR model boundary."""

import numpy as np
import pytest

from hydromodel.models.gr3j import gr3j
from hydromodel.models.gr5j import gr5j
from hydromodel.models.gr6j import gr6j
from hydromodel.models.model_config import MODEL_PARAM_DICT


@pytest.mark.parametrize(
    "model, params",
    [
        (gr3j, [[0.0, 120.0, 2.0], [-0.5, 90.0, 1.6]]),
        (gr5j, [[400, 0, 120, 2, 0.5], [300, -1, 90, 1.6, 0.3]]),
        (gr6j, [[400, 0, 120, 2, 0.5, 10], [300, -1, 90, 1.6, 0.3, 8]]),
    ],
)
def test_gr_warmup_retains_all_delayed_runoff(model, params):
    """A last-day storm still contributes after warmup in both basins."""
    forcing = np.zeros((8, 2, 2))
    forcing[1, :, 0] = [80.0, 40.0]
    forcing[4, :, 1] = 2.0

    def run(n):
        return model(
            forcing,
            np.array(params, dtype=float),
            warmup_length=n,
            normalized_params=False,
            return_state=True,
            param_config=MODEL_PARAM_DICT,
        )

    q, et, *states = run(0)
    for n in (2, 7, 8):
        scored, evaporation, *final = run(n)
        np.testing.assert_allclose(scored, q[n:], rtol=0, atol=1e-12)
        np.testing.assert_allclose(evaporation, et[n:], rtol=0, atol=1e-12)
        np.testing.assert_allclose(final, states, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "model, params, routed_weight, direct_weight",
    [
        (gr3j, [0, 120, 2], 0.5**3, 0.5**3 / 2),
        (gr5j, [400, 0, 120, 2, 0.5], 0.5**2.5 / 2, 0.5**2.5 / 2),
        (gr6j, [400, 0, 120, 2, 0.5, 10], 0.5**2.5, 0.5**2.5 / 2),
    ],
)
def test_gr_first_day_water_balance(
    model, params, routed_weight, direct_weight
):
    """Check the two fractions without groundwater exchange or evaporation."""
    rain = 80.0
    flow, _, s, r, *_ = model(
        np.array([[[rain, 0.0]]]),
        np.array([params], dtype=float),
        warmup_length=0,
        normalized_params=False,
        return_state=True,
        param_config=MODEL_PARAM_DICT,
    )
    if model is gr3j:
        offset = 0.2 * np.sin(4 * np.pi / 6)
        s0, r0 = 330 * (0.65 + offset), 120 * (0.4 + offset)
    else:
        s0, r0 = 200, 60
    pr = rain + s0 - s.item()
    # Invert the reservoir release law for a 120 mm routing store.
    before = r.item() / (1 - (r.item() / 120) ** 4) ** 0.25
    to_store = before - r0
    direct = flow.item() - (before - r.item())
    if model is gr6j:
        # UH1 feeds two reservoirs. Remove exponential release from total Q.
        to_store /= 0.6
        inflow = pr * 0.9 * routed_weight * 0.4
        direct -= 10 * np.log1p(np.exp((36 + inflow) / 10))
    shares = [to_store / (pr * routed_weight), direct / (pr * direct_weight)]
    np.testing.assert_allclose(shares, [0.9, 0.1], rtol=0, atol=1e-12)


def test_gr6j_exponential_storage_keeps_exchange_and_signed_state():
    """The exponential reservoir shares exchange and keeps a deficit."""
    # Initial R / X3 = 0.5. With X2 = 2 and X5 = 0.25, F = +0.5.
    _, _, s, _, exp_level = gr6j(
        np.array([[[80.0, 0.0]]]),
        np.array([[400.0, 2.0, 120.0, 2.0, 0.25, 10.0]]),
        warmup_length=0,
        normalized_params=False,
        return_state=True,
        param_config=MODEL_PARAM_DICT,
    )
    pr = 200.0 + 80.0 - s.item()
    before = 36.0 + 0.4 * 0.9 * 0.5**2.5 * pr + 0.5
    expected = before - 10.0 * np.log1p(np.exp(before / 10.0))
    assert expected < 0.0
    assert exp_level.item() == pytest.approx(expected, abs=1e-12)


def test_gr3j_exchange_uses_x1_and_handles_an_empty_store():
    from hydromodel.models.gr3j import routing

    # No input, storage ratio 1/2, then a loss that empties a small store.
    with np.errstate(divide="raise", invalid="raise"):
        q, r = routing(
            np.zeros(2),
            np.zeros(2),
            np.array([2.0, -5.0]),
            np.array([100.0, 0.5]),
            np.array([50.0, 0.5]),
        )
    assert q[0] + r[0] == pytest.approx(50.0 + 2 * 2.0 * 0.5**4)
    assert q[1] == r[1] == 0.0
