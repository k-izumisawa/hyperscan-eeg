"""Game-state and controller metrics derived from a LabRecorder XDF file."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

import numpy as np
import pandas as pd

from .xdf import XDFRecording, XDFStream


DEFAULT_STATE_LABELS = {
    1: "neither_team_fused",
    2: "own_team_only_fused",
    3: "both_teams_fused",
    4: "opponent_team_only_fused",
}
DEFAULT_EVENT_LABELS = {5: "own_special", 6: "opponent_special"}


@dataclass(frozen=True)
class GameMetricConfig:
    """Definitions and numerical choices used by the game metric analysis."""

    state_labels: dict[int, str] = field(
        default_factory=lambda: dict(DEFAULT_STATE_LABELS)
    )
    event_labels: dict[int, str] = field(
        default_factory=lambda: dict(DEFAULT_EVENT_LABELS)
    )
    start_marker: int = 1
    end_event_markers: tuple[int, ...] = (5, 6)
    seconds_after_end_event: float = 8.0
    end_at_first_event: bool = True
    stick_deadzone: float = 0.10
    alignment_hz: float = 20.0
    expected_player_count: int = 3
    fusion_state_markers: tuple[int, ...] = (2, 3)
    fusion_window_seconds: float = 5.0
    joystick_match_tolerance: float = 0.25
    joystick_angle_tolerance_degrees: float = 30.0
    joystick_window_seconds: float = 1.0
    joystick_window_step_seconds: float = 0.25
    joystick_window_min_valid_fraction: float = 0.5

    def __post_init__(self) -> None:
        if self.start_marker not in self.state_labels:
            raise ValueError("start_marker must be one of the state markers")
        if set(self.state_labels).intersection(self.event_labels):
            raise ValueError("state markers and event markers must not overlap")
        if self.seconds_after_end_event < 0:
            raise ValueError("seconds_after_end_event must be non-negative")
        if self.stick_deadzone < 0:
            raise ValueError("stick_deadzone must be non-negative")
        if self.alignment_hz <= 0:
            raise ValueError("alignment_hz must be positive")
        if self.expected_player_count <= 0:
            raise ValueError("expected_player_count must be positive")
        if not self.fusion_state_markers:
            raise ValueError("fusion_state_markers must not be empty")
        if not set(self.fusion_state_markers).issubset(self.state_labels):
            raise ValueError("fusion_state_markers must be state markers")
        if self.fusion_window_seconds <= 0:
            raise ValueError("fusion_window_seconds must be positive")
        if self.joystick_match_tolerance < 0:
            raise ValueError("joystick_match_tolerance must be non-negative")
        if not 0 <= self.joystick_angle_tolerance_degrees <= 180:
            raise ValueError(
                "joystick_angle_tolerance_degrees must be between 0 and 180"
            )
        if self.joystick_window_seconds <= 0:
            raise ValueError("joystick_window_seconds must be positive")
        if self.joystick_window_step_seconds <= 0:
            raise ValueError("joystick_window_step_seconds must be positive")
        if not 0 <= self.joystick_window_min_valid_fraction <= 1:
            raise ValueError(
                "joystick_window_min_valid_fraction must be between 0 and 1"
            )


@dataclass(frozen=True)
class AnalysisWindow:
    label: str
    start: float
    end: float
    state_marker: int | None = None
    occurrence: int | None = None
    window_type: str = "state"

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass(frozen=True)
class GameMetricResult:
    summary: dict[str, Any]
    marker_events: pd.DataFrame
    state_intervals: pd.DataFrame
    state_summary: pd.DataFrame
    controller_metrics: pd.DataFrame
    button_press_counts: pd.DataFrame
    controller_pair_metrics: pd.DataFrame
    three_player_joystick_metrics: pd.DataFrame
    joystick_cosine_window_metrics: pd.DataFrame


def _controller_id(stream: XDFStream) -> str:
    for text in (stream.name, stream.source_id):
        match = re.search(r"(?:controller|player)[_ -]?(\d+)", text, re.IGNORECASE)
        if match:
            return f"P{int(match.group(1))}"
    return stream.name or stream.source_id or "unknown_controller"


def _numeric_stream(stream: XDFStream) -> tuple[np.ndarray, list[str]]:
    values = np.asarray(stream.time_series)
    if values.ndim == 1:
        values = values[:, np.newaxis]
    numeric = np.column_stack(
        [pd.to_numeric(values[:, index], errors="coerce") for index in range(values.shape[1])]
    ).astype(float)
    return numeric, list(stream.channel_labels)


def _controller_columns(stream: XDFStream) -> tuple[int, int, tuple[int, ...]]:
    """Find two stick axes and button columns, with legacy positional fallback."""

    labels = [label.casefold().replace(" ", "_") for label in stream.channel_labels]
    x_index = next(
        (
            index
            for index, label in enumerate(labels)
            if label in {"axis_0", "axis0", "left_x", "stick_x", "x"}
        ),
        0,
    )
    y_index = next(
        (
            index
            for index, label in enumerate(labels)
            if label in {"axis_1", "axis1", "left_y", "stick_y", "y"}
        ),
        1 if stream.channel_count > 1 else 0,
    )
    named_buttons = tuple(
        index for index, label in enumerate(labels) if "button" in label
    )
    button_indices = named_buttons or tuple(
        index for index in range(stream.channel_count) if index not in {x_index, y_index}
    )
    return x_index, y_index, button_indices


def _analysis_bounds(
    recording: XDFRecording,
    markers: pd.DataFrame,
    config: GameMetricConfig,
) -> tuple[float, float, str, str]:
    nonempty_controllers = [
        stream for stream in recording.controller_streams if stream.sample_count
    ]
    if nonempty_controllers:
        common_start = max(float(stream.timestamps[0]) for stream in nonempty_controllers)
        common_end = min(float(stream.timestamps[-1]) for stream in nonempty_controllers)
    else:
        if recording.start_timestamp is None or recording.end_timestamp is None:
            raise ValueError("The XDF file contains no timestamped samples")
        common_start = recording.start_timestamp
        common_end = recording.end_timestamp

    starts = markers.loc[markers["marker_value"] == config.start_marker]
    if starts.empty:
        start = common_start
        start_source = "controller_common_start_marker_missing"
    else:
        start = max(common_start, float(starts.iloc[0]["lsl_timestamp"]))
        start_source = f"marker_{config.start_marker}"

    end = common_end
    end_source = "controller_common_end"
    if config.end_at_first_event:
        end_events = markers.loc[
            markers["marker_value"].isin(config.end_event_markers)
            & (markers["lsl_timestamp"] >= start)
        ]
        if not end_events.empty:
            event = end_events.iloc[0]
            event_end = float(event["lsl_timestamp"]) + config.seconds_after_end_event
            if event_end <= common_end:
                end = event_end
                end_source = (
                    f"marker_{int(event['marker_value'])}_plus_"
                    f"{config.seconds_after_end_event:g}s"
                )

    if end <= start:
        raise ValueError(
            f"Invalid common analysis interval: start={start:.6f}, end={end:.6f}"
        )
    return start, end, start_source, end_source


def _state_windows(
    markers: pd.DataFrame,
    start: float,
    end: float,
    config: GameMetricConfig,
) -> tuple[list[AnalysisWindow], pd.DataFrame]:
    states = markers.loc[
        markers["marker_value"].isin(config.state_labels)
        & (markers["lsl_timestamp"] <= end)
    ].sort_values("lsl_timestamp")

    before_or_at_start = states.loc[states["lsl_timestamp"] <= start]
    after_start = states.loc[states["lsl_timestamp"] > start]
    transitions: list[tuple[float, int]] = []
    if not before_or_at_start.empty:
        row = before_or_at_start.iloc[-1]
        transitions.append((start, int(row["marker_value"])))
    elif not after_start.empty:
        row = after_start.iloc[0]
        transitions.append((float(row["lsl_timestamp"]), int(row["marker_value"])))

    for row in after_start.itertuples(index=False):
        timestamp = float(row.lsl_timestamp)
        marker = int(row.marker_value)
        if timestamp >= end:
            break
        if transitions and timestamp == transitions[-1][0]:
            transitions[-1] = (timestamp, marker)
        elif not transitions or marker != transitions[-1][1]:
            transitions.append((timestamp, marker))

    occurrence_counts: dict[int, int] = {}
    windows: list[AnalysisWindow] = []
    rows: list[dict[str, Any]] = []
    for index, (window_start, marker) in enumerate(transitions):
        window_end = transitions[index + 1][0] if index + 1 < len(transitions) else end
        if window_end <= window_start:
            continue
        occurrence_counts[marker] = occurrence_counts.get(marker, 0) + 1
        occurrence = occurrence_counts[marker]
        label = config.state_labels[marker]
        window = AnalysisWindow(
            label=f"{label}_{occurrence:03d}",
            start=window_start,
            end=window_end,
            state_marker=marker,
            occurrence=occurrence,
        )
        windows.append(window)
        rows.append(
            {
                "state_marker": marker,
                "state_label": label,
                "occurrence": occurrence,
                "window_label": window.label,
                "start_lsl_timestamp": window_start,
                "end_lsl_timestamp": window_end,
                "duration_seconds": window.duration_seconds,
            }
        )
    columns = [
        "state_marker",
        "state_label",
        "occurrence",
        "window_label",
        "start_lsl_timestamp",
        "end_lsl_timestamp",
        "duration_seconds",
    ]
    return windows, pd.DataFrame(rows, columns=columns)


def _fusion_onset_windows(
    state_windows: list[AnalysisWindow],
    analysis_end: float,
    config: GameMetricConfig,
) -> list[AnalysisWindow]:
    """Create fixed windows when the own team changes from unfused to fused."""

    fusion_markers = set(config.fusion_state_markers)
    previous_marker: int | None = None
    occurrence = 0
    windows: list[AnalysisWindow] = []
    for state_window in state_windows:
        marker = state_window.state_marker
        enters_fusion = marker in fusion_markers and previous_marker not in fusion_markers
        if enters_fusion:
            occurrence += 1
            window_end = min(
                state_window.start + config.fusion_window_seconds,
                analysis_end,
            )
            if window_end > state_window.start:
                windows.append(
                    AnalysisWindow(
                        label=f"fusion_onset_{occurrence:03d}",
                        start=state_window.start,
                        end=window_end,
                        state_marker=marker,
                        occurrence=occurrence,
                        window_type="fusion_onset",
                    )
                )
        previous_marker = marker
    return windows


def _window_samples(
    stream: XDFStream, window: AnalysisWindow
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    values, labels = _numeric_stream(stream)
    include_end = window.label == "overall"
    if include_end:
        mask = (stream.timestamps >= window.start) & (stream.timestamps <= window.end)
    else:
        mask = (stream.timestamps >= window.start) & (stream.timestamps < window.end)
    return stream.timestamps[mask], values[mask], labels


def _controller_window_metrics(
    stream: XDFStream,
    window: AnalysisWindow,
    config: GameMetricConfig,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    timestamps, values, labels = _window_samples(stream, window)
    x_index, y_index, button_indices = _controller_columns(stream)
    player = _controller_id(stream)
    base: dict[str, Any] = {
        "player": player,
        "stream_name": stream.name,
        "source_id": stream.source_id,
        "hostname": stream.hostname,
        "window_label": window.label,
        "window_type": window.window_type,
        "state_marker": window.state_marker,
        "state_occurrence": window.occurrence,
        "window_duration_seconds": window.duration_seconds,
        "sample_count": len(timestamps),
    }
    button_rows: list[dict[str, Any]] = []
    if len(timestamps) == 0:
        base.update(
            {
                "observed_duration_seconds": 0.0,
                "effective_srate": np.nan,
                "mean_stick_magnitude": np.nan,
                "median_stick_magnitude": np.nan,
                "max_stick_magnitude": np.nan,
                "stick_active_fraction": np.nan,
                "stick_active_seconds": 0.0,
                "stick_path_length": 0.0,
                "total_button_presses": 0,
                "button_presses_per_second": np.nan,
                "any_button_active_fraction": np.nan,
            }
        )
        return base, button_rows

    x = values[:, x_index]
    y = values[:, y_index]
    magnitude = np.hypot(x, y)
    active = magnitude > config.stick_deadzone
    observed_duration = float(timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else 0.0
    sample_period = (
        float(np.median(np.diff(timestamps)))
        if len(timestamps) > 1
        else 0.0
    )
    path_length = float(np.nansum(np.hypot(np.diff(x), np.diff(y))))

    if button_indices:
        button_values = values[:, button_indices]
        # Count edges in the complete stream and only then restrict them to the
        # window.  Otherwise a button held across a state boundary would be
        # incorrectly counted as a new press in the next state.
        full_values, _ = _numeric_stream(stream)
        full_pressed = np.nan_to_num(full_values[:, button_indices], nan=0.0) > 0.5
        full_previous = np.vstack(
            [
                np.zeros((1, full_pressed.shape[1]), dtype=bool),
                full_pressed[:-1],
            ]
        )
        rising_edges = full_pressed & ~full_previous
        if window.label == "overall":
            window_mask = (
                (stream.timestamps >= window.start) & (stream.timestamps <= window.end)
            )
        else:
            window_mask = (
                (stream.timestamps >= window.start) & (stream.timestamps < window.end)
            )
        presses = np.sum(rising_edges[window_mask], axis=0).astype(int)
        any_button = np.any(np.nan_to_num(button_values, nan=0.0) > 0.5, axis=1)
    else:
        presses = np.zeros(0, dtype=int)
        any_button = np.zeros(len(timestamps), dtype=bool)

    base.update(
        {
            "observed_duration_seconds": observed_duration,
            "effective_srate": (
                (len(timestamps) - 1) / observed_duration
                if observed_duration > 0 and len(timestamps) > 1
                else np.nan
            ),
            "mean_axis_x": float(np.nanmean(x)),
            "mean_axis_y": float(np.nanmean(y)),
            "std_axis_x": float(np.nanstd(x)),
            "std_axis_y": float(np.nanstd(y)),
            "mean_stick_magnitude": float(np.nanmean(magnitude)),
            "median_stick_magnitude": float(np.nanmedian(magnitude)),
            "max_stick_magnitude": float(np.nanmax(magnitude)),
            "stick_active_fraction": float(np.nanmean(active)),
            "stick_active_seconds": float(np.sum(active) * sample_period),
            "stick_path_length": path_length,
            "total_button_presses": int(np.sum(presses)),
            "button_presses_per_second": (
                float(np.sum(presses) / window.duration_seconds)
                if window.duration_seconds > 0
                else np.nan
            ),
            "any_button_active_fraction": float(np.mean(any_button)),
        }
    )
    for index, press_count in zip(button_indices, presses):
        button_rows.append(
            {
                "player": player,
                "stream_name": stream.name,
                "window_label": window.label,
                "window_type": window.window_type,
                "state_marker": window.state_marker,
                "state_occurrence": window.occurrence,
                "window_duration_seconds": window.duration_seconds,
                "button_index": index,
                "button_label": labels[index],
                "press_count": int(press_count),
                "presses_per_second": (
                    float(press_count / window.duration_seconds)
                    if window.duration_seconds > 0
                    else np.nan
                ),
            }
        )
    return base, button_rows


def _safe_corr(left: np.ndarray, right: np.ndarray) -> float:
    valid = np.isfinite(left) & np.isfinite(right)
    if valid.sum() < 3 or np.std(left[valid]) == 0 or np.std(right[valid]) == 0:
        return np.nan
    return float(np.corrcoef(left[valid], right[valid])[0, 1])


def _controller_pair_metrics(
    left: XDFStream,
    right: XDFStream,
    window: AnalysisWindow,
    config: GameMetricConfig,
) -> dict[str, Any]:
    start = max(window.start, float(left.timestamps[0]), float(right.timestamps[0]))
    end = min(window.end, float(left.timestamps[-1]), float(right.timestamps[-1]))
    row: dict[str, Any] = {
        "player_pair": f"{_controller_id(left)}-{_controller_id(right)}",
        "player_1": _controller_id(left),
        "player_2": _controller_id(right),
        "window_label": window.label,
        "window_type": window.window_type,
        "state_marker": window.state_marker,
        "state_occurrence": window.occurrence,
        "overlap_duration_seconds": max(0.0, end - start),
    }
    if end <= start:
        row.update(
            {
                "axis_x_correlation": np.nan,
                "axis_y_correlation": np.nan,
                "magnitude_correlation": np.nan,
                "both_sticks_active_fraction": np.nan,
            }
        )
        return row

    grid = np.arange(start, end, 1.0 / config.alignment_hz)
    left_values, _ = _numeric_stream(left)
    right_values, _ = _numeric_stream(right)
    left_x, left_y, _ = _controller_columns(left)
    right_x, right_y, _ = _controller_columns(right)
    lx = np.interp(grid, left.timestamps, left_values[:, left_x])
    ly = np.interp(grid, left.timestamps, left_values[:, left_y])
    rx = np.interp(grid, right.timestamps, right_values[:, right_x])
    ry = np.interp(grid, right.timestamps, right_values[:, right_y])
    lm = np.hypot(lx, ly)
    rm = np.hypot(rx, ry)
    row.update(
        {
            "axis_x_correlation": _safe_corr(lx, rx),
            "axis_y_correlation": _safe_corr(ly, ry),
            "magnitude_correlation": _safe_corr(lm, rm),
            "both_sticks_active_fraction": float(
                np.mean((lm > config.stick_deadzone) & (rm > config.stick_deadzone))
            ),
        }
    )
    return row


def _three_player_joystick_metrics(
    streams: tuple[XDFStream, ...],
    window: AnalysisWindow,
    config: GameMetricConfig,
) -> dict[str, Any]:
    """Measure simultaneous agreement of three 2-D joystick vectors.

    Idle samples are excluded from the denominator.  A sample matches when all
    three players are active and all three pairwise vector distances are at or
    below ``joystick_match_tolerance``.
    """

    row: dict[str, Any] = {
        "window_label": window.label,
        "window_type": window.window_type,
        "state_marker": window.state_marker,
        "state_occurrence": window.occurrence,
        "own_team_fused": window.state_marker in config.fusion_state_markers,
        "window_duration_seconds": window.duration_seconds,
        "player_count": len(streams),
        "players": "|".join(_controller_id(stream) for stream in streams),
        "alignment_hz": config.alignment_hz,
        "stick_deadzone": config.stick_deadzone,
        "match_tolerance": config.joystick_match_tolerance,
        "angle_tolerance_degrees": config.joystick_angle_tolerance_degrees,
        "cosine_similarity_threshold": float(
            np.cos(np.deg2rad(config.joystick_angle_tolerance_degrees))
        ),
    }
    empty_metrics = {
        "aligned_sample_count": 0,
        "any_active_sample_count": 0,
        "all_three_active_sample_count": 0,
        "direction_matched_sample_count": 0,
        "direction_match_rate_over_any_active": np.nan,
        "direction_match_rate_when_all_active": np.nan,
        "mean_pairwise_cosine_when_all_active": np.nan,
        "mean_min_pairwise_cosine_when_all_active": np.nan,
        "mean_max_pairwise_angle_degrees": np.nan,
        "matched_sample_count": 0,
        "joystick_match_rate": np.nan,
        "match_rate_when_all_active": np.nan,
        "all_three_active_rate": np.nan,
        "mean_max_pairwise_distance": np.nan,
        "mean_directional_resultant": np.nan,
    }
    if len(streams) != 3:
        row.update(empty_metrics)
        return row

    start = max(window.start, *(float(stream.timestamps[0]) for stream in streams))
    end = min(window.end, *(float(stream.timestamps[-1]) for stream in streams))
    if end <= start:
        row.update(empty_metrics)
        return row

    grid = np.arange(start, end, 1.0 / config.alignment_hz)
    if len(grid) == 0:
        row.update(empty_metrics)
        return row

    vectors: list[np.ndarray] = []
    for stream in streams:
        values, _ = _numeric_stream(stream)
        x_index, y_index, _ = _controller_columns(stream)
        vectors.append(
            np.column_stack(
                [
                    np.interp(grid, stream.timestamps, values[:, x_index]),
                    np.interp(grid, stream.timestamps, values[:, y_index]),
                ]
            )
        )
    vector_array = np.stack(vectors, axis=1)  # samples x players x xy
    magnitude = np.linalg.norm(vector_array, axis=2)
    active = magnitude > config.stick_deadzone
    any_active = np.any(active, axis=1)
    all_active = np.all(active, axis=1)

    pairwise_distances = np.column_stack(
        [
            np.linalg.norm(vector_array[:, 0] - vector_array[:, 1], axis=1),
            np.linalg.norm(vector_array[:, 0] - vector_array[:, 2], axis=1),
            np.linalg.norm(vector_array[:, 1] - vector_array[:, 2], axis=1),
        ]
    )
    maximum_distance = np.max(pairwise_distances, axis=1)
    matched = (
        all_active & (maximum_distance <= config.joystick_match_tolerance)
    )

    # Direction agreement is assessed independently of stick magnitude using
    # normalized dot products.  Requiring the minimum of the three pairwise
    # cosines to pass the threshold guarantees that every player pair is within
    # the configured angular tolerance.
    unit_vectors = np.zeros_like(vector_array)
    np.divide(
        vector_array,
        magnitude[:, :, np.newaxis],
        out=unit_vectors,
        where=magnitude[:, :, np.newaxis] > 0,
    )
    pairwise_cosines = np.column_stack(
        [
            np.sum(unit_vectors[:, 0] * unit_vectors[:, 1], axis=1),
            np.sum(unit_vectors[:, 0] * unit_vectors[:, 2], axis=1),
            np.sum(unit_vectors[:, 1] * unit_vectors[:, 2], axis=1),
        ]
    )
    pairwise_cosines = np.clip(pairwise_cosines, -1.0, 1.0)
    minimum_cosine = np.min(pairwise_cosines, axis=1)
    cosine_threshold = float(
        np.cos(np.deg2rad(config.joystick_angle_tolerance_degrees))
    )
    direction_matched = all_active & (minimum_cosine >= cosine_threshold)

    any_count = int(np.sum(any_active))
    all_count = int(np.sum(all_active))
    match_count = int(np.sum(matched))
    direction_match_count = int(np.sum(direction_matched))
    if all_count:
        active_vectors = vector_array[all_active]
        active_magnitudes = magnitude[all_active]
        active_unit_vectors = active_vectors / active_magnitudes[:, :, np.newaxis]
        directional_resultant = np.linalg.norm(
            np.mean(active_unit_vectors, axis=1), axis=1
        )
        mean_directional_resultant = float(np.mean(directional_resultant))
        active_cosines = pairwise_cosines[all_active]
        active_minimum_cosine = minimum_cosine[all_active]
        mean_pairwise_cosine = float(np.mean(active_cosines))
        mean_minimum_cosine = float(np.mean(active_minimum_cosine))
        max_pairwise_angle = np.rad2deg(np.arccos(active_minimum_cosine))
        mean_max_pairwise_angle = float(np.mean(max_pairwise_angle))
    else:
        mean_directional_resultant = np.nan
        mean_pairwise_cosine = np.nan
        mean_minimum_cosine = np.nan
        mean_max_pairwise_angle = np.nan

    row.update(
        {
            "aligned_sample_count": len(grid),
            "any_active_sample_count": any_count,
            "all_three_active_sample_count": all_count,
            "direction_matched_sample_count": direction_match_count,
            "direction_match_rate_over_any_active": (
                direction_match_count / any_count if any_count else np.nan
            ),
            "direction_match_rate_when_all_active": (
                direction_match_count / all_count if all_count else np.nan
            ),
            "mean_pairwise_cosine_when_all_active": mean_pairwise_cosine,
            "mean_min_pairwise_cosine_when_all_active": mean_minimum_cosine,
            "mean_max_pairwise_angle_degrees": mean_max_pairwise_angle,
            "matched_sample_count": match_count,
            "joystick_match_rate": match_count / any_count if any_count else np.nan,
            "match_rate_when_all_active": (
                match_count / all_count if all_count else np.nan
            ),
            "all_three_active_rate": all_count / any_count if any_count else np.nan,
            "mean_max_pairwise_distance": (
                float(np.mean(maximum_distance[any_active])) if any_count else np.nan
            ),
            "mean_directional_resultant": mean_directional_resultant,
        }
    )
    return row


def _joystick_cosine_window_metrics(
    streams: tuple[XDFStream, ...],
    state_windows: list[AnalysisWindow],
    analysis_start: float,
    config: GameMetricConfig,
) -> pd.DataFrame:
    """Return state-bounded sliding-window direction similarity.

    Every output row represents one complete time window and is located at its
    center.  Only samples where all three sticks are outside the deadzone enter
    the cosine average.  A value is reported only when those valid samples meet
    the configured fraction of the complete window.
    """

    columns = [
        "state_marker",
        "state_label",
        "state_occurrence",
        "window_start_lsl_timestamp",
        "window_center_lsl_timestamp",
        "window_end_lsl_timestamp",
        "seconds_from_analysis_start",
        "seconds_from_state_onset",
        "window_duration_seconds",
        "alignment_hz",
        "total_sample_count",
        "any_active_sample_count",
        "all_three_active_sample_count",
        "all_three_active_fraction",
        "all_three_active_fraction_of_any_active",
        "minimum_valid_fraction",
        "quality_pass",
        "mean_cosine_p1_p2",
        "mean_cosine_p1_p3",
        "mean_cosine_p2_p3",
        "mean_pairwise_cosine",
        "std_pairwise_cosine",
        "mean_min_pairwise_cosine",
        "mean_directional_resultant",
    ]
    if len(streams) != 3:
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, Any]] = []
    half_width = config.joystick_window_seconds / 2.0
    sample_period = 1.0 / config.alignment_hz
    for state_window in state_windows:
        first_center = state_window.start + half_width
        last_center = state_window.end - half_width
        if last_center < first_center:
            continue

        grid = np.arange(state_window.start, state_window.end, sample_period)
        if len(grid) == 0:
            continue
        vectors: list[np.ndarray] = []
        for stream in streams:
            values, _ = _numeric_stream(stream)
            x_index, y_index, _ = _controller_columns(stream)
            vectors.append(
                np.column_stack(
                    [
                        np.interp(grid, stream.timestamps, values[:, x_index]),
                        np.interp(grid, stream.timestamps, values[:, y_index]),
                    ]
                )
            )
        vector_array = np.stack(vectors, axis=1)
        magnitude = np.linalg.norm(vector_array, axis=2)
        active = magnitude > config.stick_deadzone
        any_active = np.any(active, axis=1)
        all_active = np.all(active, axis=1)
        unit_vectors = np.zeros_like(vector_array)
        np.divide(
            vector_array,
            magnitude[:, :, np.newaxis],
            out=unit_vectors,
            where=magnitude[:, :, np.newaxis] > 0,
        )
        pairwise_cosines = np.clip(
            np.column_stack(
                [
                    np.sum(unit_vectors[:, 0] * unit_vectors[:, 1], axis=1),
                    np.sum(unit_vectors[:, 0] * unit_vectors[:, 2], axis=1),
                    np.sum(unit_vectors[:, 1] * unit_vectors[:, 2], axis=1),
                ]
            ),
            -1.0,
            1.0,
        )
        directional_resultant = np.linalg.norm(np.mean(unit_vectors, axis=1), axis=1)

        centers = np.arange(
            first_center,
            last_center + config.joystick_window_step_seconds * 0.5,
            config.joystick_window_step_seconds,
        )
        for center in centers:
            window_start = center - half_width
            window_end = center + half_width
            in_window = (grid >= window_start) & (grid < window_end)
            total_count = int(np.sum(in_window))
            valid = in_window & all_active
            valid_count = int(np.sum(valid))
            any_count = int(np.sum(in_window & any_active))
            valid_fraction = valid_count / total_count if total_count else 0.0
            quality_pass = (
                total_count > 0
                and valid_count > 0
                and valid_fraction >= config.joystick_window_min_valid_fraction
            )
            if quality_pass:
                valid_cosines = pairwise_cosines[valid]
                pair_means = np.mean(valid_cosines, axis=0)
                mean_pairwise = float(np.mean(valid_cosines))
                std_pairwise = float(np.std(valid_cosines))
                mean_min_pairwise = float(np.mean(np.min(valid_cosines, axis=1)))
                mean_resultant = float(np.mean(directional_resultant[valid]))
            else:
                pair_means = np.full(3, np.nan)
                mean_pairwise = np.nan
                std_pairwise = np.nan
                mean_min_pairwise = np.nan
                mean_resultant = np.nan
            rows.append(
                {
                    "state_marker": state_window.state_marker,
                    "state_label": state_window.label,
                    "state_occurrence": state_window.occurrence,
                    "window_start_lsl_timestamp": window_start,
                    "window_center_lsl_timestamp": center,
                    "window_end_lsl_timestamp": window_end,
                    "seconds_from_analysis_start": center - analysis_start,
                    "seconds_from_state_onset": center - state_window.start,
                    "window_duration_seconds": config.joystick_window_seconds,
                    "alignment_hz": config.alignment_hz,
                    "total_sample_count": total_count,
                    "any_active_sample_count": any_count,
                    "all_three_active_sample_count": valid_count,
                    "all_three_active_fraction": valid_fraction,
                    "all_three_active_fraction_of_any_active": (
                        valid_count / any_count if any_count else np.nan
                    ),
                    "minimum_valid_fraction": (
                        config.joystick_window_min_valid_fraction
                    ),
                    "quality_pass": quality_pass,
                    "mean_cosine_p1_p2": float(pair_means[0]),
                    "mean_cosine_p1_p3": float(pair_means[1]),
                    "mean_cosine_p2_p3": float(pair_means[2]),
                    "mean_pairwise_cosine": mean_pairwise,
                    "std_pairwise_cosine": std_pairwise,
                    "mean_min_pairwise_cosine": mean_min_pairwise,
                    "mean_directional_resultant": mean_resultant,
                }
            )
    return pd.DataFrame(rows, columns=columns)


def save_joystick_cosine_plot(
    result: GameMetricResult,
    path: str | Any,
) -> None:
    """Save the sliding-window cosine series and simultaneous-use coverage."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = result.joystick_cosine_window_metrics
    if table.empty:
        return
    figure, (axis, coverage_axis) = plt.subplots(
        2,
        1,
        figsize=(11, 6),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
        constrained_layout=True,
    )
    for state_label, group in table.groupby("state_label", sort=False):
        x = group["seconds_from_analysis_start"]
        axis.plot(x, group["mean_pairwise_cosine"], linewidth=1.8, label=state_label)
        failed = group.loc[~group["quality_pass"].astype(bool)]
        if not failed.empty:
            axis.scatter(
                failed["seconds_from_analysis_start"],
                np.zeros(len(failed)),
                marker="x",
                color="0.65",
                s=18,
            )
        coverage_axis.plot(
            x,
            group["all_three_active_fraction"],
            linewidth=1.4,
        )

    if not result.state_intervals.empty:
        analysis_start = float(result.summary["analysis_start_lsl_timestamp"])
        for row in result.state_intervals.iloc[1:].itertuples(index=False):
            relative = float(row.start_lsl_timestamp) - analysis_start
            axis.axvline(relative, color="0.4", linestyle="--", linewidth=1)
            coverage_axis.axvline(relative, color="0.4", linestyle="--", linewidth=1)
    axis.axhline(0.0, color="0.4", linewidth=0.8)
    axis.set_ylim(-1.05, 1.05)
    axis.set_ylabel("Mean pairwise cosine")
    axis.set_title("Three-player joystick direction similarity")
    axis.legend(loc="best", fontsize=8)
    coverage_axis.axhline(
        float(table["minimum_valid_fraction"].iloc[0]),
        color="0.5",
        linestyle=":",
        linewidth=1,
        label="minimum valid fraction",
    )
    coverage_axis.set_ylim(-0.05, 1.05)
    coverage_axis.set_ylabel("All active")
    coverage_axis.set_xlabel("Seconds from analysis start")
    coverage_axis.legend(loc="best", fontsize=8)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def analyze_game_metrics(
    recording: XDFRecording,
    config: GameMetricConfig | None = None,
) -> GameMetricResult:
    """Calculate marker/state and controller-derived metrics for one XDF file."""

    config = config or GameMetricConfig()
    markers = recording.marker_events()
    marker_labels = {**config.state_labels, **config.event_labels}
    markers.insert(
        4,
        "marker_label",
        markers["marker_value"].map(marker_labels).fillna("unknown"),
    )
    start, end, start_source, end_source = _analysis_bounds(recording, markers, config)
    state_windows, state_intervals = _state_windows(markers, start, end, config)
    overall = AnalysisWindow(
        label="overall",
        start=start,
        end=end,
        window_type="overall",
    )
    fusion_windows = _fusion_onset_windows(state_windows, end, config)
    windows = [overall, *state_windows, *fusion_windows]

    controller_rows: list[dict[str, Any]] = []
    button_rows: list[dict[str, Any]] = []
    controller_streams = tuple(
        sorted(
            (stream for stream in recording.controller_streams if stream.sample_count),
            key=_controller_id,
        )
    )
    player_ids = [_controller_id(stream) for stream in controller_streams]
    duplicate_players = sorted(
        player for player in set(player_ids) if player_ids.count(player) > 1
    )
    if duplicate_players:
        raise ValueError(
            "Duplicate controller stream(s) for player ID: "
            + ", ".join(duplicate_players)
        )
    for window in windows:
        for stream in controller_streams:
            metrics, buttons = _controller_window_metrics(stream, window, config)
            controller_rows.append(metrics)
            button_rows.extend(buttons)

    pair_rows: list[dict[str, Any]] = []
    for window in windows:
        for left_index, left in enumerate(controller_streams):
            for right in controller_streams[left_index + 1 :]:
                pair_rows.append(_controller_pair_metrics(left, right, window, config))

    three_player_rows = [
        _three_player_joystick_metrics(controller_streams, window, config)
        for window in windows
    ]
    cosine_window_metrics = _joystick_cosine_window_metrics(
        controller_streams,
        state_windows,
        start,
        config,
    )

    if state_intervals.empty:
        state_summary = pd.DataFrame(
            columns=["state_marker", "state_label", "occurrence_count", "duration_seconds"]
        )
    else:
        state_summary = (
            state_intervals.groupby(["state_marker", "state_label"], as_index=False)
            .agg(
                occurrence_count=("occurrence", "count"),
                duration_seconds=("duration_seconds", "sum"),
            )
            .sort_values("state_marker")
            .reset_index(drop=True)
        )

    in_window_markers = markers.loc[
        (markers["lsl_timestamp"] >= start) & (markers["lsl_timestamp"] <= end)
    ]
    validation_issues = list(recording.validation_issues())
    if len(controller_streams) != config.expected_player_count:
        validation_issues.append(
            f"Expected {config.expected_player_count} controller streams, "
            f"found {len(controller_streams)}"
        )
    controller_metrics = pd.DataFrame(controller_rows)
    if not controller_metrics.empty:
        overall_metrics = controller_metrics.loc[
            controller_metrics["window_label"] == "overall"
        ]
        for row in overall_metrics.itertuples(index=False):
            if row.stick_active_fraction == 0 and row.total_button_presses == 0:
                validation_issues.append(
                    f"{row.player}: no stick or button activity in the analysis window"
                )

    summary: dict[str, Any] = {
        "xdf_path": str(recording.path),
        "analysis_start_lsl_timestamp": start,
        "analysis_end_lsl_timestamp": end,
        "analysis_duration_seconds": end - start,
        "analysis_start_source": start_source,
        "analysis_end_source": end_source,
        "controller_stream_count": len(controller_streams),
        "controller_players": player_ids,
        "marker_count": int(len(in_window_markers)),
        "state_transition_count": max(0, len(state_windows) - 1),
        "start_marker_present": bool(
            (markers["marker_value"] == config.start_marker).any()
        ),
        "validation_issues": validation_issues,
        "parameters": {
            "state_labels": config.state_labels,
            "event_labels": config.event_labels,
            "end_event_markers": list(config.end_event_markers),
            "seconds_after_end_event": config.seconds_after_end_event,
            "end_at_first_event": config.end_at_first_event,
            "stick_deadzone": config.stick_deadzone,
            "alignment_hz": config.alignment_hz,
            "expected_player_count": config.expected_player_count,
            "fusion_state_markers": list(config.fusion_state_markers),
            "fusion_window_seconds": config.fusion_window_seconds,
            "joystick_match_tolerance": config.joystick_match_tolerance,
            "joystick_angle_tolerance_degrees": (
                config.joystick_angle_tolerance_degrees
            ),
            "cosine_similarity_threshold": float(
                np.cos(np.deg2rad(config.joystick_angle_tolerance_degrees))
            ),
            "joystick_window_seconds": config.joystick_window_seconds,
            "joystick_window_step_seconds": config.joystick_window_step_seconds,
            "joystick_window_min_valid_fraction": (
                config.joystick_window_min_valid_fraction
            ),
        },
    }
    return GameMetricResult(
        summary=summary,
        marker_events=markers,
        state_intervals=state_intervals,
        state_summary=state_summary,
        controller_metrics=controller_metrics,
        button_press_counts=pd.DataFrame(button_rows),
        controller_pair_metrics=pd.DataFrame(pair_rows),
        three_player_joystick_metrics=pd.DataFrame(three_player_rows),
        joystick_cosine_window_metrics=cosine_window_metrics,
    )
