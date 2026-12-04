"""Send one controller over LSL with an auditable local CSV sidecar."""

from __future__ import annotations

import argparse
from datetime import datetime
import platform
from pathlib import Path
import socket
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hyperscan_eeg.acquisition import CsvAuditLogger, utc_iso, write_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player-id", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--session-id", required=True, help="Unique session label, e.g. P001_S01")
    parser.add_argument("--joystick-index", type=int, default=0)
    parser.add_argument("--sample-rate", type=float, default=100.0)
    parser.add_argument("--output-dir", type=Path, default=Path("logs/acquisition"))
    parser.add_argument("--flush-seconds", type=float, default=1.0)
    return parser.parse_args()


def _reserve_player(player_id: int) -> socket.socket:
    """Prevent accidentally starting the same player twice on one PC."""

    guard = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        guard.bind(("127.0.0.1", 19400 + player_id))
    except OSError as exc:
        guard.close()
        raise RuntimeError(
            f"Controller sender for Player {player_id} already appears to be running on this PC"
        ) from exc
    return guard


def main() -> int:
    args = parse_args()
    if args.sample_rate <= 0 or args.flush_seconds <= 0:
        raise ValueError("sample-rate and flush-seconds must be positive")
    try:
        import pygame
        from pylsl import StreamInfo, StreamOutlet, local_clock
    except ImportError as exc:
        raise SystemExit(
            "Controller sending requires the acquisition extras: "
            "pip install -e .[acquisition]"
        ) from exc

    guard = _reserve_player(args.player_id)
    pygame.init()
    pygame.joystick.init()
    try:
        device_count = pygame.joystick.get_count()
        devices = []
        for index in range(device_count):
            device = pygame.joystick.Joystick(index)
            device.init()
            devices.append(
                {
                    "index": index,
                    "name": device.get_name(),
                    "guid": device.get_guid() if hasattr(device, "get_guid") else "",
                    "axes": device.get_numaxes(),
                    "buttons": device.get_numbuttons(),
                    "hats": device.get_numhats(),
                }
            )
        if args.joystick_index < 0 or args.joystick_index >= device_count:
            raise RuntimeError(
                f"Joystick index {args.joystick_index} is unavailable; "
                f"detected {device_count} device(s)"
            )

        joystick = pygame.joystick.Joystick(args.joystick_index)
        joystick.init()
        if joystick.get_numaxes() < 2:
            raise RuntimeError("The selected controller exposes fewer than two axes")

        button_count = joystick.get_numbuttons()
        labels = [
            "Stick_X",
            "Stick_Y",
            *[f"Button_{index}" for index in range(button_count)],
        ]
        # Keep the existing receiver/LabRecorder stream naming convention.
        stream_name = f"ControllerStream{args.player_id}"
        source_id = f"controller_player_{args.player_id}"
        info = StreamInfo(
            stream_name,
            "Controller",
            len(labels),
            args.sample_rate,
            "float32",
            source_id,
        )
        channels = info.desc().append_child("channels")
        for index, label in enumerate(labels):
            channel = channels.append_child("channel")
            channel.append_child_value("label", label)
            unit = "normalized" if index < 2 else "boolean"
            channel.append_child_value("unit", unit)
            channel.append_child_value("type", "axis" if index < 2 else "button")
        acquisition = info.desc().append_child("acquisition")
        acquisition.append_child_value("session_id", args.session_id)
        acquisition.append_child_value("player_id", str(args.player_id))
        acquisition.append_child_value("sender_hostname", platform.node())
        acquisition.append_child_value("controller_name", joystick.get_name())
        outlet = StreamOutlet(info)

        started = datetime.now().astimezone()
        stem = (
            f"{args.session_id}_controller{args.player_id}_"
            f"{started:%Y%m%d_%H%M%S}"
        )
        csv_path = args.output_dir / f"{stem}.csv"
        metadata_path = args.output_dir / f"{stem}.json"
        write_json(
            metadata_path,
            {
                "program": "run_controller_sender.py",
                "session_id": args.session_id,
                "player_id": args.player_id,
                "started_at": started.isoformat(),
                "hostname": platform.node(),
                "python": sys.version,
                "joystick_index": args.joystick_index,
                "selected_controller": devices[args.joystick_index],
                "all_detected_controllers": devices,
                "stream": {
                    "name": stream_name,
                    "type": "Controller",
                    "source_id": source_id,
                    "sample_rate": args.sample_rate,
                    "channel_labels": labels,
                },
            },
        )
        fieldnames = (
            "sequence",
            "iso_time_utc",
            "unix_time",
            "lsl_time",
            "send_status",
            "error",
            *labels,
        )
        flush_rows = max(1, round(args.sample_rate * args.flush_seconds))
        print(
            f"Controller stream started: player={args.player_id}, "
            f"device={joystick.get_name()!r}, index={args.joystick_index}"
        )
        print(f"Audit log: {csv_path}")

        period = 1.0 / args.sample_rate
        sequence = 0
        next_sample = time.perf_counter()
        with CsvAuditLogger(csv_path, fieldnames, flush_every=flush_rows) as audit:
            while True:
                pygame.event.pump()
                unix_time = time.time()
                lsl_time = float(local_clock())
                sample = [
                    float(joystick.get_axis(0)),
                    float(joystick.get_axis(1)),
                    *[float(joystick.get_button(index)) for index in range(button_count)],
                ]
                sequence += 1
                try:
                    outlet.push_sample(sample, timestamp=lsl_time)
                    status = "sent"
                    error = ""
                except Exception as exc:
                    status = "error"
                    error = repr(exc)
                    audit.write(
                        sequence=sequence,
                        iso_time_utc=utc_iso(unix_time),
                        unix_time=f"{unix_time:.9f}",
                        lsl_time=f"{lsl_time:.9f}",
                        send_status=status,
                        error=error,
                        **dict(zip(labels, sample)),
                    )
                    raise
                audit.write(
                    sequence=sequence,
                    iso_time_utc=utc_iso(unix_time),
                    unix_time=f"{unix_time:.9f}",
                    lsl_time=f"{lsl_time:.9f}",
                    send_status=status,
                    error=error,
                    **dict(zip(labels, sample)),
                )

                next_sample += period
                remaining = next_sample - time.perf_counter()
                if remaining > 0:
                    time.sleep(remaining)
                elif remaining < -period:
                    # Do not burst-send samples after a long OS scheduling pause.
                    next_sample = time.perf_counter()
    except KeyboardInterrupt:
        print(f"Controller sender for Player {args.player_id} stopped by user")
        return 0
    finally:
        pygame.joystick.quit()
        pygame.quit()
        guard.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
