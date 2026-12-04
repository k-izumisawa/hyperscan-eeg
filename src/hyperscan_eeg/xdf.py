"""Utilities for loading and inspecting LabRecorder XDF recordings.

The loader intentionally keeps every stream instead of making assumptions about
which of the three EMOTIV or controller streams belongs to a participant.  The
stream metadata (name, type, source ID and host name) is therefore available to
downstream code and is also included in the inventory table.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


def _scalar(value: Any, default: str = "") -> str:
    """Return the first scalar from pyxdf's nested-list metadata format."""

    while isinstance(value, (list, tuple)):
        if not value:
            return default
        value = value[0]
    return default if value is None else str(value)


def _float(value: Any, default: float = 0.0) -> float:
    try:
        return float(_scalar(value))
    except (TypeError, ValueError):
        return default


def _channel_labels(info: dict[str, Any], channel_count: int) -> tuple[str, ...]:
    labels: list[str] = []
    try:
        channels = info["desc"][0]["channels"][0]["channel"]
        labels = [_scalar(channel.get("label"), "") for channel in channels]
    except (KeyError, IndexError, TypeError):
        pass

    if len(labels) != channel_count or any(not label for label in labels):
        labels = [f"channel_{index + 1}" for index in range(channel_count)]

    # DataFrame columns must be unique even when a sender duplicated labels.
    counts: dict[str, int] = {}
    unique: list[str] = []
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
        suffix = "" if counts[label] == 1 else f"_{counts[label]}"
        unique.append(f"{label}{suffix}")
    return tuple(unique)


@dataclass(frozen=True)
class XDFStream:
    """One XDF stream with normalized metadata and clock-corrected timestamps."""

    info: dict[str, Any]
    time_series: np.ndarray
    timestamps: np.ndarray
    clock_times: np.ndarray | None = None
    clock_values: np.ndarray | None = None

    @property
    def name(self) -> str:
        return _scalar(self.info.get("name"))

    @property
    def stream_type(self) -> str:
        return _scalar(self.info.get("type"))

    @property
    def source_id(self) -> str:
        return _scalar(self.info.get("source_id"))

    @property
    def hostname(self) -> str:
        return _scalar(self.info.get("hostname"))

    @property
    def uid(self) -> str:
        return _scalar(self.info.get("uid"))

    @property
    def nominal_srate(self) -> float:
        return _float(self.info.get("nominal_srate"))

    @property
    def effective_srate(self) -> float:
        return _float(self.info.get("effective_srate"))

    @property
    def channel_count(self) -> int:
        if self.time_series.ndim == 1:
            return 1
        return int(self.time_series.shape[1])

    @property
    def sample_count(self) -> int:
        return int(len(self.timestamps))

    @property
    def channel_labels(self) -> tuple[str, ...]:
        return _channel_labels(self.info, self.channel_count)

    @property
    def first_timestamp(self) -> float | None:
        return float(self.timestamps[0]) if self.sample_count else None

    @property
    def last_timestamp(self) -> float | None:
        return float(self.timestamps[-1]) if self.sample_count else None

    @property
    def duration_seconds(self) -> float:
        if self.sample_count < 2:
            return 0.0
        return float(self.timestamps[-1] - self.timestamps[0])

    def to_dataframe(self, *, relative_to: float | None = None) -> pd.DataFrame:
        """Convert samples to a table while retaining the LSL timestamp."""

        values = np.asarray(self.time_series)
        if values.ndim == 1:
            values = values[:, np.newaxis]
        frame = pd.DataFrame(values, columns=self.channel_labels)
        frame.insert(0, "lsl_timestamp", self.timestamps.astype(float))
        if relative_to is not None:
            frame.insert(1, "relative_seconds", self.timestamps - relative_to)
        return frame


@dataclass(frozen=True)
class XDFRecording:
    """All streams and file-level metadata from one XDF recording."""

    path: Path
    streams: tuple[XDFStream, ...]
    header: dict[str, Any]

    def select(
        self,
        *,
        name: str | None = None,
        stream_type: str | None = None,
        source_id: str | None = None,
    ) -> tuple[XDFStream, ...]:
        """Select streams using case-insensitive exact metadata matches."""

        def matches(actual: str, expected: str | None) -> bool:
            return expected is None or actual.casefold() == expected.casefold()

        return tuple(
            stream
            for stream in self.streams
            if matches(stream.name, name)
            and matches(stream.stream_type, stream_type)
            and matches(stream.source_id, source_id)
        )

    def require_one(self, **selectors: str) -> XDFStream:
        """Return exactly one matching stream or raise an informative error."""

        matches = self.select(**selectors)
        if len(matches) != 1:
            detail = ", ".join(f"{key}={value!r}" for key, value in selectors.items())
            raise ValueError(f"Expected one XDF stream ({detail}), found {len(matches)}")
        return matches[0]

    @property
    def eeg_streams(self) -> tuple[XDFStream, ...]:
        return self.select(stream_type="EEG")

    @property
    def controller_streams(self) -> tuple[XDFStream, ...]:
        return self.select(stream_type="Controller")

    @property
    def marker_streams(self) -> tuple[XDFStream, ...]:
        return self.select(stream_type="Markers")

    @property
    def start_timestamp(self) -> float | None:
        starts = [stream.first_timestamp for stream in self.streams]
        valid = [timestamp for timestamp in starts if timestamp is not None]
        return min(valid) if valid else None

    @property
    def end_timestamp(self) -> float | None:
        ends = [stream.last_timestamp for stream in self.streams]
        valid = [timestamp for timestamp in ends if timestamp is not None]
        return max(valid) if valid else None

    def inventory(self) -> pd.DataFrame:
        """Return one QC/inventory row per stream."""

        rows = []
        for stream in self.streams:
            rows.append(
                {
                    "name": stream.name,
                    "type": stream.stream_type,
                    "source_id": stream.source_id,
                    "hostname": stream.hostname,
                    "uid": stream.uid,
                    "channel_count": stream.channel_count,
                    "sample_count": stream.sample_count,
                    "nominal_srate": stream.nominal_srate,
                    "effective_srate": stream.effective_srate,
                    "first_timestamp": stream.first_timestamp,
                    "last_timestamp": stream.last_timestamp,
                    "duration_seconds": stream.duration_seconds,
                    "channel_labels": "|".join(stream.channel_labels),
                }
            )
        return pd.DataFrame(rows)

    def marker_events(self, marker_stream: XDFStream | None = None) -> pd.DataFrame:
        """Extract marker values from a GlobalMarkers-compatible stream.

        The current sender stores ``[unix_time, marker_value, unix_time]``.  A
        future one-channel marker stream is also supported.  Named marker/unix
        columns are preferred when channel metadata is present.
        """

        if marker_stream is None:
            if len(self.marker_streams) != 1:
                raise ValueError(
                    f"Expected one marker stream, found {len(self.marker_streams)}"
                )
            marker_stream = self.marker_streams[0]

        values = np.asarray(marker_stream.time_series)
        if values.ndim == 1:
            values = values[:, np.newaxis]
        labels = [label.casefold() for label in marker_stream.channel_labels]

        marker_index = next(
            (
                index
                for index, label in enumerate(labels)
                if "marker" in label or label in {"event", "value"}
            ),
            1 if values.shape[1] >= 2 else 0,
        )
        unix_index = next(
            (index for index, label in enumerate(labels) if "unix" in label),
            0 if values.shape[1] >= 3 else None,
        )

        marker_numeric = pd.to_numeric(values[:, marker_index], errors="coerce")
        valid = np.isfinite(marker_numeric)
        unix_values = (
            pd.to_numeric(values[:, unix_index], errors="coerce")
            if unix_index is not None
            else np.full(len(values), np.nan)
        )
        first = float(marker_stream.timestamps[0]) if marker_stream.sample_count else 0.0
        return pd.DataFrame(
            {
                "lsl_timestamp": marker_stream.timestamps[valid].astype(float),
                "relative_seconds": marker_stream.timestamps[valid].astype(float) - first,
                "unix_time": np.asarray(unix_values)[valid],
                "marker_value": np.asarray(marker_numeric)[valid].astype(int),
                "stream_name": marker_stream.name,
                "source_id": marker_stream.source_id,
            }
        ).reset_index(drop=True)

    def validation_issues(self) -> tuple[str, ...]:
        """Return non-destructive structural QC warnings for all streams."""

        issues: list[str] = []
        identities: dict[tuple[str, str], int] = {}
        for stream in self.streams:
            identity = (stream.name, stream.source_id)
            identities[identity] = identities.get(identity, 0) + 1
            prefix = f"{stream.name!r} ({stream.source_id!r})"
            if stream.sample_count == 0:
                issues.append(f"{prefix}: stream contains no samples")
                continue
            if len(stream.time_series) != stream.sample_count:
                issues.append(f"{prefix}: sample and timestamp counts differ")
            if np.any(~np.isfinite(stream.timestamps)):
                issues.append(f"{prefix}: non-finite timestamps detected")
            if np.any(np.diff(stream.timestamps) <= 0):
                issues.append(f"{prefix}: timestamps are not strictly increasing")
            if stream.nominal_srate > 0 and stream.effective_srate > 0:
                relative_error = abs(stream.effective_srate / stream.nominal_srate - 1.0)
                if relative_error > 0.05:
                    issues.append(
                        f"{prefix}: effective rate differs from nominal by "
                        f"{relative_error:.1%}"
                    )
        for identity, count in identities.items():
            if count > 1:
                issues.append(
                    f"Duplicate stream identity name={identity[0]!r}, "
                    f"source_id={identity[1]!r} ({count} streams)"
                )
        return tuple(issues)


def load_xdf(
    path: str | Path,
    *,
    synchronize_clocks: bool = True,
    dejitter_timestamps: bool = True,
    select_streams: Iterable[dict[str, str]] | None = None,
) -> XDFRecording:
    """Load an XDF file using pyxdf and normalize its stream objects."""

    xdf_path = Path(path)
    if not xdf_path.exists():
        raise FileNotFoundError(f"XDF file was not found: {xdf_path}")
    try:
        import pyxdf
    except ImportError as exc:  # pragma: no cover - environment-specific
        raise ImportError(
            "Reading XDF requires pyxdf. Install the project dependencies or run "
            "`pip install pyxdf`."
        ) from exc

    stream_dicts, header = pyxdf.load_xdf(
        str(xdf_path),
        synchronize_clocks=synchronize_clocks,
        dejitter_timestamps=dejitter_timestamps,
        select_streams=list(select_streams) if select_streams is not None else None,
        verbose=False,
    )
    streams = []
    for stream in stream_dicts:
        series = np.asarray(stream["time_series"])
        if series.ndim == 1:
            series = series[:, np.newaxis]
        streams.append(
            XDFStream(
                info=stream["info"],
                time_series=series,
                timestamps=np.asarray(stream["time_stamps"], dtype=float),
                clock_times=(
                    np.asarray(stream["clock_times"], dtype=float)
                    if "clock_times" in stream
                    else None
                ),
                clock_values=(
                    np.asarray(stream["clock_values"], dtype=float)
                    if "clock_values" in stream
                    else None
                ),
            )
        )
    return XDFRecording(path=xdf_path, streams=tuple(streams), header=header)
