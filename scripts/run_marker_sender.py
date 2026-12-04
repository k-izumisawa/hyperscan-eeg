"""Send screen-color game markers over LSL and preserve a forensic sidecar log."""

from __future__ import annotations

import argparse
from datetime import datetime
import platform
from pathlib import Path
import socket
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hyperscan_eeg.acquisition import (  # noqa: E402
    CsvAuditLogger,
    load_marker_color_config,
    marker_colors_as_dicts,
    nearest_marker_color,
    utc_iso,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-id", required=True, help="Unique session label, e.g. P001_S01")
    parser.add_argument("--output-dir", type=Path, default=Path("logs/acquisition"))
    parser.add_argument("--color-config", type=Path)
    parser.add_argument("--left", type=int, default=1801)
    parser.add_argument("--top", type=int, default=82)
    parser.add_argument("--width", type=int, default=99)
    parser.add_argument("--height", type=int, default=97)
    parser.add_argument("--threshold", type=float, default=100.0)
    parser.add_argument("--interval", type=float, default=0.01)
    parser.add_argument(
        "--confirm-samples",
        type=int,
        default=1,
        help="Consecutive detections required before a new marker is sent",
    )
    parser.add_argument("--heartbeat-seconds", type=float, default=1.0)
    parser.add_argument("--stream-name", default="GlobalMarkers")
    parser.add_argument("--source-id", default="emotiv_sync_001")
    return parser.parse_args()


def _reserve_single_instance() -> socket.socket:
    guard = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        guard.bind(("127.0.0.1", 19399))
    except OSError as exc:
        guard.close()
        raise RuntimeError("A marker sender already appears to be running on this PC") from exc
    return guard


def main() -> int:
    args = parse_args()
    if args.interval <= 0 or args.heartbeat_seconds <= 0 or args.confirm_samples <= 0:
        raise ValueError("interval, heartbeat-seconds and confirm-samples must be positive")

    try:
        import mss
        from pylsl import StreamInfo, StreamOutlet, local_clock
    except ImportError as exc:
        raise SystemExit(
            "Marker sending requires the acquisition extras: "
            "pip install -e .[acquisition]"
        ) from exc

    colors = load_marker_color_config(args.color_config)
    if 6 not in {color.marker for color in colors}:
        print(
            "WARNING: marker 6 has no configured screen color and cannot be sent. "
            "Supply --color-config after its RGB value is confirmed.",
            file=sys.stderr,
        )

    guard = _reserve_single_instance()
    started = datetime.now().astimezone()
    stem = f"{args.session_id}_markers_{started:%Y%m%d_%H%M%S}"
    csv_path = args.output_dir / f"{stem}.csv"
    metadata_path = args.output_dir / f"{stem}.json"
    roi = {
        "left": args.left,
        "top": args.top,
        "width": args.width,
        "height": args.height,
    }

    info = StreamInfo(
        args.stream_name,
        "Markers",
        3,
        0,
        "double64",
        args.source_id,
    )
    channels = info.desc().append_child("channels")
    for label, unit, data_type in (
        ("UnixTime", "seconds", "timestamp"),
        ("MarkerValue", "code", "marker"),
        ("SenderUnixTime", "seconds", "timestamp"),
    ):
        channel = channels.append_child("channel")
        channel.append_child_value("label", label)
        channel.append_child_value("unit", unit)
        channel.append_child_value("type", data_type)
    acquisition = info.desc().append_child("acquisition")
    acquisition.append_child_value("session_id", args.session_id)
    acquisition.append_child_value("sender_hostname", platform.node())
    outlet = StreamOutlet(info)

    fieldnames = (
        "sequence",
        "iso_time_utc",
        "unix_time",
        "lsl_time",
        "event",
        "previous_color",
        "detected_color",
        "marker_value",
        "red",
        "green",
        "blue",
        "distance",
        "stable_count",
        "sent",
        "error",
    )
    try:
        with mss.mss() as capture, CsvAuditLogger(csv_path, fieldnames) as audit:
            write_json(
                metadata_path,
                {
                    "program": "run_marker_sender.py",
                    "session_id": args.session_id,
                    "started_at": started.isoformat(),
                    "hostname": platform.node(),
                    "python": sys.version,
                    "stream": {
                        "name": args.stream_name,
                        "type": "Markers",
                        "source_id": args.source_id,
                        "channel_count": 3,
                    },
                    "roi": roi,
                    "screen_bounds": capture.monitors[0],
                    "threshold": args.threshold,
                    "interval_seconds": args.interval,
                    "confirm_samples": args.confirm_samples,
                    "heartbeat_seconds": args.heartbeat_seconds,
                    "colors": marker_colors_as_dicts(colors),
                },
            )
            print(f"Marker stream started: {args.stream_name} ({args.source_id})")
            print(f"Audit log: {csv_path}")

            sequence = 0
            previous_sent_color: str | None = None
            last_observed_color: str | None = None
            candidate_color: str | None = None
            stable_count = 0
            last_heartbeat = 0.0
            while True:
                loop_started = time.perf_counter()
                unix_time = time.time()
                lsl_time = float(local_clock())
                error = ""
                sent = False
                event = ""
                marker_value: int | str = ""
                try:
                    bgra = np.asarray(capture.grab(roi))
                    rgb_image = bgra[:, :, :3][:, :, ::-1]
                    rgb = np.median(rgb_image.reshape(-1, 3), axis=0)
                    color, distance = nearest_marker_color(rgb, colors, args.threshold)
                    observed = color.name if color is not None else "UNKNOWN"

                    if observed == candidate_color:
                        stable_count += 1
                    else:
                        candidate_color = observed
                        stable_count = 1

                    transitioned = observed != last_observed_color
                    if transitioned:
                        event = "DETECTION_CHANGE"
                        last_observed_color = observed

                    if (
                        color is not None
                        and stable_count >= args.confirm_samples
                        and color.name != previous_sent_color
                    ):
                        outlet.push_sample(
                            [unix_time, float(color.marker), unix_time],
                            timestamp=lsl_time,
                        )
                        marker_value = color.marker
                        sent = True
                        event = "MARKER_SENT"
                        previous_sent_color = color.name

                    heartbeat = loop_started - last_heartbeat >= args.heartbeat_seconds
                    if event or heartbeat:
                        if not event:
                            event = "HEARTBEAT"
                        sequence += 1
                        audit.write(
                            sequence=sequence,
                            iso_time_utc=utc_iso(unix_time),
                            unix_time=f"{unix_time:.9f}",
                            lsl_time=f"{lsl_time:.9f}",
                            event=event,
                            previous_color=previous_sent_color or "",
                            detected_color=observed,
                            marker_value=marker_value,
                            red=f"{rgb[0]:.3f}",
                            green=f"{rgb[1]:.3f}",
                            blue=f"{rgb[2]:.3f}",
                            distance=f"{distance:.3f}",
                            stable_count=stable_count,
                            sent=int(sent),
                            error=error,
                        )
                        if heartbeat:
                            last_heartbeat = loop_started
                        if sent:
                            print(
                                f"{utc_iso(unix_time)} marker={marker_value} "
                                f"color={observed} rgb={rgb.round(1).tolist()}"
                            )
                except Exception as exc:  # keep the audit trail before stopping
                    sequence += 1
                    audit.write(
                        sequence=sequence,
                        iso_time_utc=utc_iso(unix_time),
                        unix_time=f"{unix_time:.9f}",
                        lsl_time=f"{lsl_time:.9f}",
                        event="ERROR",
                        previous_color=previous_sent_color or "",
                        detected_color=last_observed_color or "",
                        sent=0,
                        error=repr(exc),
                    )
                    raise

                remaining = args.interval - (time.perf_counter() - loop_started)
                if remaining > 0:
                    time.sleep(remaining)
    except KeyboardInterrupt:
        print("Marker sender stopped by user")
        return 0
    finally:
        guard.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
