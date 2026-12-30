"""Single-basin daily floods, independent warmups and runoff calibration."""

from dataclasses import dataclass
from operator import index

import numpy as np

from hydromodel.models.model_config import (
    attach_parameter_contract,
    get_model_param_config,
)
from hydromodel.trainers.unified_calibrate import (
    UnifiedCalibrator,
    _calibrate_with_sceua,
)
from hydromodel.trainers.unified_simulate import UnifiedSimulator


@dataclass(frozen=True)
class EventBatch:
    """Packed floods with HydroUtils' inclusive segment indices."""

    basin_id: str
    basin_config: dict
    warmup_length: int
    event_ids: tuple[str, ...]
    segments: tuple[tuple[int, int, int, int], ...]
    time: np.ndarray
    inputs: np.ndarray
    observations: np.ndarray | None

    @property
    def basin_ids(self):
        return [self.basin_id]

    def get_basin_configs(self):
        return {self.basin_id: self.basin_config}

    def load_data(self):
        """Provide the same array contract as UnifiedDataLoader."""
        if self.observations is None:
            raise ValueError("Calibration requires observed runoff (qobs)")
        return self.inputs, self.observations

    @property
    def scoring_mask(self):
        return self.inputs[:, 0, 2] == 1


def prepare_event_batch(
    time,
    precipitation,
    pet,
    events,
    *,
    basin_id,
    qobs=None,
    warmup_length=365,
    basin_config=None,
):
    """Pack selected floods in order, including independent history.

    Supply one-dimensional daily arrays in mm/day. Each event mapping has
    event_id, start_date and end_date (both inclusive). Scored days must be
    disjoint, but warmup may reuse any earlier days. Historical observations
    are never used. Omit qobs for simulation without fitting.
    """
    warmup = index(warmup_length)
    if warmup < 0:
        raise ValueError("warmup_length cannot be negative")
    dates = np.asarray(time, dtype="datetime64[D]")
    if (
        dates.ndim != 1
        or np.isnat(dates).any()
        or (dates[1:] <= dates[:-1]).any()
    ):
        raise ValueError("Daily dates must be unique and increasing")
    rain = np.asarray(precipitation, dtype=float)
    evap = np.asarray(pet, dtype=float)
    obs = None if qobs is None else np.asarray(qobs, dtype=float)
    if any(
        v is not None and v.shape != dates.shape for v in (rain, evap, obs)
    ):
        raise ValueError("All daily series must match time")

    segments, blocks = [], {}
    scored = np.zeros(dates.size, dtype=bool)
    offset = 0
    for event in events:
        key = event["event_id"]
        if not isinstance(key, str) or not key or key in blocks:
            raise ValueError(f"Missing or duplicate event ID: {key!r}")
        if str(event.get("basin_id", basin_id)) != str(basin_id):
            raise ValueError(f"{key}: different basin")
        first, last = np.asarray(
            [event["start_date"], event["end_date"]], dtype="datetime64[D]"
        )
        start, end = dates.searchsorted([first, last])
        left = start - warmup
        if (
            left < 0
            or np.isnat(first)
            or first > last
            or end >= len(dates)
            or dates[start] != first
            or dates[end] != last
            or dates[left] != first - warmup
            or (np.diff(dates[left : end + 1]) != np.timedelta64(1, "D")).any()
        ):
            raise ValueError(f"{key}: incomplete daily flood or warmup")
        if scored[start : end + 1].any():
            raise ValueError(f"{key}: scoring dates overlap another flood")
        scored[start : end + 1] = True
        indices = np.arange(left, end + 1)
        for values in (rain, evap):
            block = values[indices]
            if not np.isfinite(block).all() or (block < 0).any():
                raise ValueError(f"{key}: missing or negative P/PET")
        stop = offset + len(indices) - 1
        blocks[key] = indices
        segments.append((offset, stop, offset + warmup, stop))
        offset = stop + 1

    if not blocks:
        raise ValueError("Select at least one flood")
    rows = np.concatenate(list(blocks.values()))
    inputs = np.zeros((len(rows), 1, 3))
    inputs[:, 0, 0] = rain[rows]
    inputs[:, 0, 1] = evap[rows]
    for _, _, first, last in segments:
        inputs[first : last + 1, 0, 2] = 1
    if obs is not None:
        obs = obs[rows, None, None]
        obs[inputs[:, 0, 2] == 0] = np.nan
    return EventBatch(
        str(basin_id),
        dict(basin_config or {}, basin_id=str(basin_id)),
        warmup,
        tuple(blocks),
        tuple(segments),
        dates[rows],
        inputs,
        obs,
    )


class _EvaluationLimit(Exception):
    """SCE-UA may try more candidates than rep within a complex."""


class _EventCalibrator(UnifiedCalibrator):
    """Count simulations, including rejected proposals, once per candidate."""

    def __init__(self, batch, model, param_range_file, rep, on_evaluation):
        super().__init__(
            dict(
                basin_ids=batch.basin_ids,
                warmup_length=batch.warmup_length,
                is_event_data=True,
            ),
            model,
            dict(type="event", obj_func="NSE", aggregation="median_per_event"),
            training_config=dict(param_range_file=param_range_file),
            event_batch=batch,
        )
        # SpotPy otherwise infers bounds from samples before it sets the seed.
        for param, (lo, hi) in zip(
            self.params, self.parameter_bounds, strict=True
        ):
            param.minbound, param.maxbound = lo, hi
        self.limit = rep
        self.on_evaluation = on_evaluation
        self.history = []
        self.pending = None
        self.best_score = -np.inf

    def simulate(self, params):
        if len(self.history) >= self.limit:
            raise _EvaluationLimit
        simulation = super().simulate(params)
        normalized = dict(
            zip(self.parameter_names, params.tolist(), strict=True)
        )
        number = len(self.history) + 1
        if self.on_evaluation is not None:
            self.on_evaluation(number, normalized.copy())
        self.pending = normalized
        return simulation

    def calculate_objective(self, simulation, observation):
        loss = super().calculate_objective(simulation, observation)
        # SCE-UA also postprocesses previously scored complex proposals.
        if self.pending is None:
            return loss
        score = -loss
        self.history.append(score)
        if score > self.best_score:
            self.best_score = score
            self.best_index = len(self.history)
            self.best_params = self.pending
            self.best_simulation = simulation
        self.pending = None
        return loss


def _normalized_options(options):
    """The search and event replay both supply values in [0, 1]."""
    options = dict(options or {})
    mode = options.get("normalized_params", True)
    if mode is not True and mode != "auto":
        raise ValueError("Event parameters require normalized_params=True")
    options["normalized_params"] = True
    return options


def calibrate_events(
    batch,
    model_name,
    *,
    rep,
    ngs=2,
    random_seed=1234,
    kstop=3,
    peps=1e-7,
    pcento=1e-7,
    param_range_file=None,
    model_options=None,
    on_evaluation=None,
):
    """Fit one normalized parameter set by maximizing median event NSE.

    rep limits completed parameter evaluations, not individual events. Optional
    on_evaluation(number, normalized_parameters) runs after each complete
    simulation and before scoring. Exceptions from the callback stop the fit.
    The returned model_config can be passed directly to simulate_event.
    """
    rep, ngs = index(rep), index(ngs)
    model = _normalized_options(model_options)
    model["name"] = model_name
    setup = _EventCalibrator(
        batch, model, param_range_file, rep, on_evaluation
    )
    minimum = (2 * len(setup.params) + 1) * ngs + 1
    if ngs < 1 or rep < minimum:
        raise ValueError(f"SCE-UA requires ngs >= 1 and rep >= {minimum}")
    algorithm = dict(
        rep=rep,
        ngs=ngs,
        random_seed=random_seed,
        kstop=kstop,
        peps=peps,
        pcento=pcento,
    )
    try:
        _calibrate_with_sceua(setup, algorithm, None, batch.basin_id)
    except _EvaluationLimit:
        pass
    scores = setup.event_objective.score(setup.best_simulation)
    mask = batch.scoring_mask
    lengths = [last - first + 1 for _, _, first, last in batch.segments]
    return attach_parameter_contract(
        dict(
            model_config=dict(
                setup.base_model_config, parameters=setup.best_params
            ),
            best_params={model_name: setup.best_params},
            objective_value=setup.best_score,
            best_evaluation=setup.best_index,
            evaluations=len(setup.history),
            stop_reason=(
                "budget_exhausted"
                if len(setup.history) == rep
                else "optimizer_stopped"
            ),
            scores=setup.history,
            algorithm_info=algorithm,
            event_nse=dict(zip(batch.event_ids, scores.tolist(), strict=True)),
            event_ids=np.repeat(batch.event_ids, lengths),
            time=batch.time[mask],
            qobs=batch.observations[mask, 0, 0],
            qsim=setup.best_simulation[mask, 0, 0],
        ),
        setup,
    )


def simulate_event(batch, event_id, model_config, *, rainfall=None):
    """Replay historical warmup, optionally replacing flood rainfall in mm/day.

    model_config is a UnifiedSimulator configuration with normalized values.
    rainfall must cover the entire flood and exclude the warmup. Only the
    scored days are returned. Neither observed flow nor a fit is required.
    """
    try:
        position = batch.event_ids.index(event_id)
    except ValueError as exc:
        raise ValueError(f"Unknown event ID: {event_id}") from exc
    left, right, first, last = batch.segments[position]
    inputs = batch.inputs[left : right + 1].copy()
    warmup = batch.warmup_length
    if rainfall is not None:
        rain = np.asarray(rainfall, dtype=float)
        if (
            rain.shape != (last - first + 1,)
            or not np.isfinite(rain).all()
            or (rain < 0).any()
        ):
            raise ValueError(f"{event_id}: invalid flood rainfall")
        inputs[warmup:, 0, 0] = rain
    options = _normalized_options(model_config.get("model_params"))
    spec = get_model_param_config(model_config["model_name"], options)
    params = model_config["parameters"]
    names = spec["param_name"]
    if set(params) != set(names):
        raise ValueError("Parameters must match the model parameter names")
    ordered = {name: float(params[name]) for name in names}
    if not all(0 <= value <= 1 for value in ordered.values()):
        raise ValueError("Expected finite normalized parameters in [0, 1]")
    simulator = UnifiedSimulator(
        dict(model_config, parameters=ordered, model_params=options),
        batch.basin_config,
    )
    result = simulator.simulate(
        inputs,
        warmup_length=warmup,
        return_intermediate=False,
    )
    runoff = np.asarray(result["qsim"]).reshape(-1)
    if runoff.size != last - first + 1 or not np.isfinite(runoff).all():
        raise ValueError(f"{event_id}: invalid simulated runoff")
    return dict(
        event_id=event_id,
        time=batch.time[first : last + 1].copy(),
        precipitation=inputs[warmup:, 0, 0],
        pet=inputs[warmup:, 0, 1],
        qsim=runoff,
    )
