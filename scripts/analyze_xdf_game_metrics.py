"""Load LabRecorder XDF files and export marker/controller game metrics."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hyperscan_eeg.game_metrics import (  # noqa: E402
    GameMetricConfig,
    analyze_game_metrics,
    save_joystick_cosine_plot,
)
from hyperscan_eeg.xdf import load_xdf  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xdf", type=Path, nargs="+", help="One or more LabRecorder XDF files")
    parser.add_argument("--output-dir", type=Path, default=Path("data/xdf_metrics"))
    parser.add_argument("--stick-deadzone", type=float, default=0.10)
    parser.add_argument("--alignment-hz", type=float, default=20.0)
    parser.add_argument("--post-event-seconds", type=float, default=8.0)
    parser.add_argument(
        "--fusion-window-seconds",
        type=float,
        default=5.0,
        help="Seconds after an own-team fusion transition used for fusion-onset metrics",
    )
    parser.add_argument(
        "--joystick-match-tolerance",
        type=float,
        default=0.25,
        help="Maximum pairwise 2-D joystick-vector distance counted as a match",
    )
    parser.add_argument(
        "--joystick-angle-tolerance-degrees",
        type=float,
        default=30.0,
        help="Maximum pairwise joystick direction difference counted as a match",
    )
    parser.add_argument("--joystick-window-seconds", type=float, default=1.0)
    parser.add_argument("--joystick-window-step-seconds", type=float, default=0.25)
    parser.add_argument(
        "--joystick-window-min-valid-fraction", type=float, default=0.5
    )
    parser.add_argument(
        "--full-recording",
        action="store_true",
        help="Do not stop the analysis at the first marker 5/6 plus the event window",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if structural XDF validation reports any issue",
    )
    return parser.parse_args()


def analyze_one(path: Path, output_root: Path, args: argparse.Namespace) -> Path:
    output_dir = output_root / path.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "analysis_run.log"
    started = datetime.now().astimezone()
    command = subprocess.list2cmdline([sys.executable, *sys.argv])

    try:
        recording = load_xdf(path)
        config = GameMetricConfig(
            seconds_after_end_event=args.post_event_seconds,
            end_at_first_event=not args.full_recording,
            stick_deadzone=args.stick_deadzone,
            alignment_hz=args.alignment_hz,
            fusion_window_seconds=args.fusion_window_seconds,
            joystick_match_tolerance=args.joystick_match_tolerance,
            joystick_angle_tolerance_degrees=(
                args.joystick_angle_tolerance_degrees
            ),
            joystick_window_seconds=args.joystick_window_seconds,
            joystick_window_step_seconds=args.joystick_window_step_seconds,
            joystick_window_min_valid_fraction=(
                args.joystick_window_min_valid_fraction
            ),
        )
        result = analyze_game_metrics(recording, config)
        issues = result.summary["validation_issues"]
        if args.strict and issues:
            raise ValueError("XDF validation failed:\n- " + "\n- ".join(issues))

        recording.inventory().to_csv(output_dir / "stream_inventory.csv", index=False)
        result.marker_events.to_csv(output_dir / "marker_events.csv", index=False)
        result.state_intervals.to_csv(output_dir / "state_intervals.csv", index=False)
        result.state_summary.to_csv(output_dir / "state_summary.csv", index=False)
        result.controller_metrics.to_csv(output_dir / "controller_metrics.csv", index=False)
        result.button_press_counts.to_csv(
            output_dir / "button_press_counts.csv", index=False
        )
        # Descriptive alias for new analyses; retain the old name for compatibility.
        result.button_press_counts.to_csv(
            output_dir / "button_press_metrics.csv", index=False
        )
        result.controller_pair_metrics.to_csv(
            output_dir / "controller_pair_metrics.csv", index=False
        )
        result.three_player_joystick_metrics.to_csv(
            output_dir / "three_player_joystick_metrics.csv", index=False
        )
        result.joystick_cosine_window_metrics.to_csv(
            output_dir / "joystick_cosine_window_metrics.csv", index=False
        )
        save_joystick_cosine_plot(
            result, output_dir / "joystick_cosine_window_metrics.png"
        )
        with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
            json.dump(result.summary, file, ensure_ascii=False, indent=2)
            file.write("\n")

        finished = datetime.now().astimezone()
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"[{started.isoformat()}] START\n")
            log.write(f"command={command}\n")
            log.write(f"xdf={path.resolve()}\n")
            log.write(f"output_dir={output_dir.resolve()}\n")
            log.write(f"parameters={json.dumps(result.summary['parameters'])}\n")
            for issue in issues:
                log.write(f"warning={issue}\n")
            log.write(f"status=success\nfinished={finished.isoformat()}\n\n")
        return output_dir
    except Exception:
        finished = datetime.now().astimezone()
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"[{started.isoformat()}] START\n")
            log.write(f"command={command}\n")
            log.write(f"xdf={path.resolve()}\n")
            log.write("status=error\n")
            log.write(traceback.format_exc())
            log.write(f"finished={finished.isoformat()}\n\n")
        raise


def main() -> int:
    args = parse_args()
    failures = 0
    for path in args.xdf:
        try:
            output = analyze_one(path, args.output_dir, args)
            print(f"[OK] {path} -> {output}")
            print(f"[LOG] {output / 'analysis_run.log'}")
        except Exception as exc:
            failures += 1
            print(f"[ERROR] {path}: {exc}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
