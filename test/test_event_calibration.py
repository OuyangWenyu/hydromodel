"""Exercise independent daily floods without an external data catalog."""

import json

import numpy as np
import pytest
import yaml

from hydromodel import calibrate_events, prepare_event_batch, simulate_event
from hydromodel.models.gr4j import gr4j
from hydromodel.models.model_config import MODEL_PARAM_DICT
from hydromodel.trainers.unified_calibrate import UnifiedCalibrator


@pytest.fixture
def daily():
    dates = np.arange("2000-02-14", "2000-03-20", dtype="datetime64[D]")
    day = np.arange(len(dates))
    # Adjacent floods, deliberately supplied out of chronological order.
    events = [
        dict(event_id="B", start_date=dates[15], end_date=dates[21]),
        dict(event_id="A", start_date=dates[10], end_date=dates[14]),
    ]
    return dict(
        basin_id="001",
        time=dates,
        events=events,
        precipitation=(day % 4 + 1.0) * 2,
        pet=day % 2 + 0.5,
        qobs=day % 3 + 4.0,
        warmup_length=10,
    )


def test_shared_history_is_packed_twice_and_never_scored(daily):
    daily["qobs"][:10] = np.nan
    batch = prepare_event_batch(**daily)
    assert batch.event_ids == ("B", "A")
    assert batch.segments == ((0, 16, 10, 16), (17, 31, 27, 31))
    np.testing.assert_array_equal(batch.time[:17], daily["time"][5:22])
    np.testing.assert_array_equal(batch.time[17:], daily["time"][:15])
    q = batch.observations[:, 0, 0]
    np.testing.assert_array_equal(np.isfinite(q), batch.scoring_mask)
    np.testing.assert_array_equal(q[-5:], daily["qobs"][10:15])


@pytest.mark.parametrize(
    "start, end", [(14, 15), (16, 18), (15, 21), (12, 23)]
)
def test_scoring_days_cannot_be_reused(daily, start, end):
    # B spans days 15..21. IDs alone cannot detect shared observations.
    daily["events"][1].update(
        start_date=daily["time"][start], end_date=daily["time"][end]
    )
    with pytest.raises(ValueError, match="A.*overlap"):
        prepare_event_batch(**daily)


def test_event_parameters_are_always_normalized(daily):
    batch = prepare_event_batch(**daily)
    with pytest.raises(ValueError, match="normalized_params"):
        calibrate_events(
            batch, "hymod", rep=24, model_options={"normalized_params": False}
        )
    fit = calibrate_events(
        batch, "hymod", rep=24, model_options={"normalized_params": "auto"}
    )
    model = fit["model_config"]
    assert model["model_params"]["normalized_params"] is True
    model["model_params"]["normalized_params"] = False
    with pytest.raises(ValueError, match="normalized_params"):
        simulate_event(batch, "B", model)


@pytest.mark.parametrize(
    "issue", ["gap", "early", "negative", "nan", "duplicate", "basin"]
)
def test_reject_bad_segments(daily, issue):
    flood = daily["events"][0]
    if issue == "gap":
        for name in ("time", "precipitation", "pet", "qobs"):
            daily[name] = np.delete(daily[name], 12)
    elif issue == "early":
        flood["start_date"] = daily["time"][8]
    elif issue == "negative":
        daily["precipitation"][6] = -1
    elif issue == "nan":
        daily["pet"][15] = np.nan
    elif issue == "duplicate":
        daily["events"].append(flood)
    else:
        flood["basin_id"] = "002"
    with pytest.raises(ValueError, match="B"):
        prepare_event_batch(**daily)


@pytest.mark.parametrize("bad", [np.nan, 4.0, -1.0])
def test_invalid_event_never_dropped(daily, bad):
    daily["qobs"][15:22] = bad
    calls = []
    with pytest.raises(ValueError, match="B: NSE"):
        calibrate_events(
            prepare_event_batch(**daily),
            "hymod",
            rep=24,
            on_evaluation=lambda i, p: calls.append(i),
        )
    assert not calls


@pytest.mark.parametrize("warmup", [0, 10])
def test_fit_and_replay_unequal_floods(daily, warmup):
    daily["warmup_length"] = warmup
    batch = prepare_event_batch(**daily)
    calls = []
    fit = calibrate_events(
        batch,
        "hymod",
        rep=32,
        random_seed=101,
        on_evaluation=lambda i, p: calls.append((i, p)),
    )
    assert [i for i, p in calls] == list(range(1, 33))
    assert fit["evaluations"] == len(fit["scores"]) == 32
    assert fit["stop_reason"] == "budget_exhausted"
    best = int(np.argmax(fit["scores"]))
    assert fit["best_evaluation"] == best + 1
    assert calls[best][1] == fit["best_params_normalized"]["hymod"]
    assert fit["event_ids"].tolist() == ["B"] * 7 + ["A"] * 5
    assert len(fit["time"]) == 12

    # Sorted JSON keys must not affect the model's native parameter order.
    model = json.loads(json.dumps(fit["model_config"], sort_keys=True))
    for key in batch.event_ids:
        result = simulate_event(batch, key, model)
        select = fit["event_ids"] == key
        np.testing.assert_array_equal(result["time"], fit["time"][select])
        np.testing.assert_array_equal(result["qsim"], fit["qsim"][select])
        obs = fit["qobs"][select]
        residuals = obs - result["qsim"]
        nse = 1 - (residuals**2).sum() / ((obs - obs.mean()) ** 2).sum()
        assert nse == pytest.approx(fit["event_nse"][key])
    assert min(fit["event_nse"].values()) < 0
    assert fit["objective_value"] == np.median(list(fit["event_nse"].values()))
    assert fit["objective_value"] == max(fit["scores"])


def test_scenario_replaces_only_event_rain_and_preserves_ranges(
    daily, tmp_path
):
    contract = MODEL_PARAM_DICT["gr4j"]
    bounds = dict(contract["param_range"], x1=[500.0, 550.0])
    ranges = tmp_path / "ranges.yml"
    ranges.write_text(
        yaml.safe_dump(
            {
                "gr4j": dict(
                    param_name=contract["param_name"], param_range=bounds
                )
            }
        ),
        encoding="utf-8",
    )
    fit = calibrate_events(
        prepare_event_batch(**daily), "gr4j", rep=21, param_range_file=ranges
    )
    assert 500 <= fit["best_params_denormalized"]["gr4j"]["x1"] <= 550
    model = fit["model_config"]
    daily.pop("qobs")
    source = prepare_event_batch(**daily)
    before = source.inputs.copy()
    rain = 1.5 * daily["precipitation"][15:22]
    aug = simulate_event(source, "B", model, rainfall=rain)
    control = simulate_event(source, "B", model)
    np.testing.assert_array_equal(source.inputs, before)
    np.testing.assert_array_equal(control["qsim"], fit["qsim"][:7])
    # Independently replay the reported physical values, including the
    # custom x1 range and the same ten pre-event days.
    physical = fit["best_params_denormalized"]["gr4j"]
    params = np.array([[physical[name] for name in contract["param_name"]]])
    runoff, _ = gr4j(
        source.inputs[:17, :, :2],
        params,
        warmup_length=source.warmup_length,
        normalized_params=False,
    )
    np.testing.assert_allclose(runoff[:, 0, 0], control["qsim"], rtol=1e-12)
    np.testing.assert_array_equal(aug["pet"], daily["pet"][15:22])
    np.testing.assert_array_equal(aug["time"], control["time"])
    np.testing.assert_array_equal(aug["precipitation"], rain)
    assert not np.array_equal(control["qsim"], aug["qsim"])
    daily["precipitation"][15:22] = rain
    rebuilt = simulate_event(prepare_event_batch(**daily), "B", model)
    np.testing.assert_array_equal(aug["qsim"], rebuilt["qsim"])
    for bad in (rain[:-1], -rain, [np.nan] * 7, np.ones(17)):
        with pytest.raises(ValueError, match="rainfall"):
            simulate_event(source, "B", model, rainfall=bad)
    with pytest.raises(ValueError, match="qobs"):
        calibrate_events(source, "gr4j", rep=21)


def test_budget_and_cancellation(daily):
    batch = prepare_event_batch(**daily)
    with pytest.raises(ValueError, match="rep >= 23"):
        calibrate_events(batch, "hymod", rep=22)
    seen = []

    def cancel(number, params):
        seen.append(number)
        if number == 3:
            raise InterruptedError("stopped")

    with pytest.raises(InterruptedError, match="stopped"):
        calibrate_events(batch, "hymod", rep=32, on_evaluation=cancel)
    assert seen == [1, 2, 3]


def test_marker_based_unified_loss_preserves_negative_scores(
    daily, monkeypatch
):
    # Existing loader-based unified calibration also accepts the named loss.
    batch = prepare_event_batch(**daily)
    monkeypatch.setattr(
        "hydromodel.trainers.unified_calibrate.UnifiedDataLoader",
        lambda config: batch,
    )
    setup = UnifiedCalibrator(
        dict(is_event_data=True, warmup_length=10),
        dict(name="hymod"),
        dict(type="event", obj_func="NSE"),
    )
    setup.set_basin_index(0)
    runoff = setup.simulate(np.full(5, 0.5))
    assert runoff.shape == batch.observations.shape
    runoff = batch.observations.copy()
    runoff[10:17] += 10
    q = batch.observations[10:17, 0, 0]
    expected = 1 - 700 / np.square(q - q.mean()).sum()
    # NSE for B is negative and A is a perfect match. The loss is minimized.
    assert setup.calculate_objective(runoff, setup.true_obs) == pytest.approx(
        -np.median([expected, 1.0])
    )
