"""Load the pre-XDF combined controller/event CSV format.

The legacy receiver wrote timestamps from four different LSL clocks directly
to one CSV.  Controller timestamps are therefore mapped onto the marker clock
using their positions around each event row.  This preserves the original
samples while making cross-player interpolation possible.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from .xdf import XDFRecording, XDFStream


REQUIRED_COLUMNS = {
    "lsl_timestamp",
    "data_type",
    "player",
    "stick_x",
    "stick_y",
    "marker_time",
    "marker_value",
    "current_time",
}


@dataclass(frozen=True)
class LegacyCSVLoadResult:
    recording: XDFRecording
    clock_alignment: pd.DataFrame


def _stream_info(
    *,
    name: str,
    stream_type: str,
    source_id: str,
    labels: list[str],
    nominal_srate: float,
) -> dict:
    return {
        "name": [name],
        "type": [stream_type],
        "source_id": [source_id],
        "hostname": ["legacy_csv"],
        "uid": [source_id],
        "nominal_srate": [str(nominal_srate)],
        "effective_srate": [str(nominal_srate)],
        "desc": [
            {"channels": [{"channel": [{"label": [label]} for label in labels]}]}
        ],
    }


def _fit_clock_map(
    controller_rows: pd.DataFrame,
    event_rows: pd.DataFrame,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Fit marker_clock = slope * controller_clock + intercept."""

    controller_positions = controller_rows["_row_index"].to_numpy(dtype=float)
    controller_times = controller_rows["lsl_timestamp"].to_numpy(dtype=float)
    event_positions = event_rows["_row_index"].to_numpy(dtype=float)
    event_times = event_rows["lsl_timestamp"].to_numpy(dtype=float)
    if len(event_times) == 0:
        raise ValueError("Legacy CSV contains no event rows for clock alignment")

    # The receiver polled every controller and then the marker stream in one
    # loop.  Interpolating by CSV row position estimates each controller clock
    # at the exact loop in which an event was received.
    controller_at_event = np.interp(
        event_positions,
        controller_positions,
        controller_times,
    )
    if len(event_times) == 1:
        slope = 1.0
        intercept = float(event_times[0] - controller_at_event[0])
    else:
        centered_x = controller_at_event - np.mean(controller_at_event)
        centered_y = event_times - np.mean(event_times)
        denominator = float(np.dot(centered_x, centered_x))
        slope = (
            float(np.dot(centered_x, centered_y) / denominator)
            if denominator > 0
            else 1.0
        )
        intercept = float(np.mean(event_times) - slope * np.mean(controller_at_event))
    return slope, intercept, controller_at_event, event_times


def load_legacy_game_csv(
    path: str | Path,
    *,
    player_map: Mapping[str, str] | None = None,
) -> LegacyCSVLoadResult:
    """Convert one combined legacy CSV to the common recording representation.

    ``player_map`` renames the player labels after loading, for example
    ``{"P1": "P2", "P2": "P3", "P3": "P1"}`` for the 2026-10-14 data.
    """

    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Legacy game CSV was not found: {csv_path}")
    frame = pd.read_csv(csv_path, low_memory=False)
    missing = sorted(REQUIRED_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError("Legacy game CSV is missing columns: " + ", ".join(missing))

    frame = frame.copy()
    frame["_row_index"] = np.arange(len(frame), dtype=float)
    frame["lsl_timestamp"] = pd.to_numeric(frame["lsl_timestamp"], errors="coerce")
    event_rows = frame.loc[frame["data_type"].astype(str).str.casefold() == "event"].copy()
    event_rows["marker_value"] = pd.to_numeric(
        event_rows["marker_value"], errors="coerce"
    )
    event_rows = event_rows.loc[
        event_rows["lsl_timestamp"].notna() & event_rows["marker_value"].notna()
    ]
    if event_rows.empty:
        raise ValueError("Legacy game CSV contains no valid event rows")

    button_columns = sorted(
        (column for column in frame.columns if column.startswith("button_")),
        key=lambda column: int(column.split("_", 1)[1]),
    )
    sample_columns = ["stick_x", "stick_y", *button_columns]
    labels = ["Stick_X", "Stick_Y", *[column.title() for column in button_columns]]
    rename = {str(key).upper(): str(value).upper() for key, value in (player_map or {}).items()}

    streams: list[XDFStream] = []
    alignment_rows: list[dict[str, float | int | str]] = []
    controller_frame = frame.loc[
        frame["data_type"].astype(str).str.casefold() == "controller"
    ]
    players = sorted(controller_frame["player"].dropna().astype(str).unique())
    for original_player in players:
        rows = controller_frame.loc[
            controller_frame["player"].astype(str) == original_player
        ].copy()
        rows = rows.loc[rows["lsl_timestamp"].notna()].sort_values("_row_index")
        if rows.empty:
            continue
        target_player = rename.get(original_player.upper(), original_player.upper())
        slope, intercept, controller_anchors, marker_anchors = _fit_clock_map(
            rows, event_rows
        )
        corrected = rows["lsl_timestamp"].to_numpy(dtype=float) * slope + intercept
        values = rows[sample_columns].apply(pd.to_numeric, errors="coerce").to_numpy()
        duration = float(corrected[-1] - corrected[0]) if len(corrected) > 1 else 0.0
        effective_srate = (len(corrected) - 1) / duration if duration > 0 else 0.0
        predicted_anchors = controller_anchors * slope + intercept
        residuals = marker_anchors - predicted_anchors

        streams.append(
            XDFStream(
                info=_stream_info(
                    name=f"ControllerStream{target_player.removeprefix('P')}",
                    stream_type="Controller",
                    source_id=(
                        "legacy_controller_player_"
                        f"{target_player.removeprefix('P') or target_player.lower()}"
                    ),
                    labels=labels,
                    nominal_srate=effective_srate,
                ),
                time_series=values,
                timestamps=corrected,
            )
        )
        alignment_rows.append(
            {
                "original_player": original_player,
                "output_player": target_player,
                "anchor_count": len(marker_anchors),
                "clock_slope": slope,
                "clock_intercept_seconds": intercept,
                "anchor_rmse_seconds": float(np.sqrt(np.mean(residuals**2))),
                "anchor_max_abs_error_seconds": float(np.max(np.abs(residuals))),
                "sample_count": len(corrected),
                "effective_srate": effective_srate,
            }
        )

    if len({row["output_player"] for row in alignment_rows}) != len(alignment_rows):
        raise ValueError("player_map produces duplicate output player labels")

    marker_values = event_rows[["marker_time", "marker_value", "current_time"]].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy()
    streams.insert(
        0,
        XDFStream(
            info=_stream_info(
                name="GlobalMarkers",
                stream_type="Markers",
                source_id="legacy_global_markers",
                labels=["UnixTime", "MarkerValue", "SenderUnixTime"],
                nominal_srate=0.0,
            ),
            time_series=marker_values,
            timestamps=event_rows["lsl_timestamp"].to_numpy(dtype=float),
        ),
    )
    alignment = pd.DataFrame(alignment_rows).sort_values("output_player").reset_index(
        drop=True
    )
    recording = XDFRecording(
        path=csv_path,
        streams=tuple(streams),
        header={
            "format": "legacy_combined_csv",
            "clock_alignment": "event-row anchored affine mapping",
        },
    )
    return LegacyCSVLoadResult(recording=recording, clock_alignment=alignment)
