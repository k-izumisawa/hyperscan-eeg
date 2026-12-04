"""Small, dependency-light helpers shared by LSL sender programs."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np


@dataclass(frozen=True)
class MarkerColor:
    name: str
    rgb: tuple[int, int, int]
    marker: int

    def __post_init__(self) -> None:
        if len(self.rgb) != 3 or any(value < 0 or value > 255 for value in self.rgb):
            raise ValueError(f"Invalid RGB value for {self.name}: {self.rgb}")
        if self.marker <= 0:
            raise ValueError("Marker values must be positive integers")


DEFAULT_MARKER_COLORS = (
    MarkerColor("RED", (255, 0, 0), 1),
    MarkerColor("BLUE", (68, 114, 196), 2),
    MarkerColor("GREEN", (112, 173, 71), 3),
    MarkerColor("YELLOW", (255, 192, 0), 4),
    MarkerColor("PURPLE", (112, 48, 160), 5),
)


class CsvAuditLogger:
    """Append rows to a CSV and flush regularly for crash-resistant evidence."""

    def __init__(
        self,
        path: str | Path,
        fieldnames: Iterable[str],
        *,
        flush_every: int = 1,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = tuple(fieldnames)
        self.flush_every = max(1, int(flush_every))
        self._file = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(
            self._file, fieldnames=self.fieldnames, extrasaction="raise"
        )
        self._writer.writeheader()
        self._file.flush()
        self._rows_since_flush = 0

    def write(self, **values: Any) -> None:
        row = {field: values.get(field, "") for field in self.fieldnames}
        self._writer.writerow(row)
        self._rows_since_flush += 1
        if self._rows_since_flush >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        self._file.flush()
        self._rows_since_flush = 0

    def close(self) -> None:
        if not self._file.closed:
            self.flush()
            self._file.close()

    def __enter__(self) -> CsvAuditLogger:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def utc_iso(unix_time: float | None = None) -> str:
    """Return an unambiguous UTC timestamp for an audit row."""

    if unix_time is None:
        return datetime.now(timezone.utc).isoformat()
    return datetime.fromtimestamp(unix_time, tz=timezone.utc).isoformat()


def nearest_marker_color(
    rgb: Iterable[float],
    colors: Iterable[MarkerColor],
    threshold: float,
) -> tuple[MarkerColor | None, float]:
    """Return the nearest configured color when within the Euclidean threshold."""

    observed = np.asarray(tuple(rgb), dtype=float)
    definitions = tuple(colors)
    if observed.shape != (3,) or not definitions:
        raise ValueError("rgb must contain three values and colors must not be empty")
    distances = np.asarray(
        [np.linalg.norm(observed - np.asarray(color.rgb, dtype=float)) for color in definitions]
    )
    closest = int(np.argmin(distances))
    distance = float(distances[closest])
    return (definitions[closest] if distance <= threshold else None), distance


def load_marker_color_config(path: str | Path | None) -> tuple[MarkerColor, ...]:
    """Load ``[{name, rgb, marker}, ...]`` or use the documented defaults."""

    if path is None:
        return DEFAULT_MARKER_COLORS
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as file:
        document = json.load(file)
    entries = document["colors"] if isinstance(document, dict) else document
    colors = tuple(
        MarkerColor(
            name=str(entry["name"]),
            rgb=tuple(int(value) for value in entry["rgb"]),
            marker=int(entry["marker"]),
        )
        for entry in entries
    )
    markers = [color.marker for color in colors]
    if len(markers) != len(set(markers)):
        raise ValueError("Marker color configuration contains duplicate marker values")
    return colors


def write_json(path: str | Path, document: dict[str, Any]) -> None:
    """Write acquisition metadata as readable UTF-8 JSON."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        json.dump(document, file, ensure_ascii=False, indent=2, default=str)
        file.write("\n")


def marker_colors_as_dicts(colors: Iterable[MarkerColor]) -> list[dict[str, Any]]:
    return [asdict(color) for color in colors]
