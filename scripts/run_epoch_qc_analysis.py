"""Report triad epoch QC, optionally interpolate/drop and compute PLV matrices."""
from __future__ import annotations

import argparse
import importlib
from dataclasses import asdict
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import mne  # noqa: E402
import mne_connectivity  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from configs.gattai_hyperscan_study import DESIGN, FREQ_BANDS, PATHS  # noqa: E402
from hyperscan_eeg import connectivity, phase, pipeline  # noqa: E402
from hyperscan_eeg.epoch_qc import EpochQCConfig, assess_triad_epochs  # noqa: E402


def main() -> None:
    preliminary = argparse.ArgumentParser(add_help=False)
    preliminary.add_argument("--config-module", default=None)
    known, _ = preliminary.parse_known_args()
    custom = importlib.import_module(known.config_module) if known.config_module else None
    design = custom.DESIGN if custom else DESIGN
    bands = custom.FREQ_BANDS if custom else FREQ_BANDS
    base_paths = custom.PATHS if custom else PATHS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-module", default=None, help="Importable experiment configuration module")
    parser.add_argument("--subjects", type=int, nargs=3, required=True)
    parser.add_argument("--session", type=int, required=True)
    parser.add_argument("--condition", default=design.conditions[0], choices=design.conditions)
    parser.add_argument("--apply", action="store_true", help="Interpolate/drop and calculate PLV; default: report only")
    parser.add_argument("--output-dir", type=Path, help="New directory, must not already exist")
    parser.add_argument("--preprocessed-dir", type=Path, help="Input directory for preprocessed FIF files")
    parser.add_argument("--rms-uv", type=float, default=50.0)
    parser.add_argument("--peak-to-peak-uv", type=float, default=150.0)
    parser.add_argument("--max-abs-uv", type=float, default=100.0)
    parser.add_argument("--max-step-uv", type=float, default=50.0)
    parser.add_argument("--max-bad-channels", type=int, default=2)
    parser.add_argument("--min-epochs", type=int, default=3)
    args = parser.parse_args()
    paths = replace(base_paths, preprocessed_dir=args.preprocessed_dir) if args.preprocessed_dir else base_paths
    subjects = sorted(args.subjects)
    if len(set(subjects)) != 3:
        parser.error("--subjects requires three distinct subjects")
    config = EpochQCConfig(args.rms_uv, args.peak_to_peak_uv, args.max_abs_uv,
                           args.max_step_uv, args.max_bad_channels, args.min_epochs)
    output = args.output_dir or Path("data/qc_runs") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    plan = design.state_event_plans.get(args.condition)
    segments = []
    permanent_bads = {}
    for subject in subjects:
        source = paths.preprocessed_file(subject, args.condition, args.session)
        metadata = source.with_name(source.name.replace("_raw.fif", "_qc.json"))
        if metadata.exists():
            permanent_bads[subject] = json.loads(metadata.read_text(encoding="utf-8"))["permanent_bad_channels_interpolated"]
        else:
            print(f"[WARNING] No preprocessing QC metadata for {source}; prior interpolation history unknown")
            permanent_bads[subject] = []
        segments.append(pipeline._load_segments(source, design.condition_segments.get(args.condition), plan))
    if any(set(s) != set(segments[0]) for s in segments[1:]):
        raise ValueError("Segment labels differ across participants; check markers and alignment")
    manifest = {"subjects": subjects, "session": args.session, "condition": args.condition,
                "apply": args.apply, "config": asdict(config), "permanent_bads": permanent_bads,
                "input_files": {str(s): str(paths.preprocessed_file(s, args.condition, args.session)) for s in subjects},
                "versions": {"mne": mne.__version__, "mne_connectivity": mne_connectivity.__version__, "numpy": np.__version__},
                "warning": "Relative segment starts assumed aligned; no clock offset/drift correction is performed."}
    (output / "run_config.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    summaries = []
    for label in segments[0]:
        raws = [s[label] for s in segments]
        sfreq = raws[0].info["sfreq"]
        duration = (min(r.n_times for r in raws) - 1) / sfreq
        for band in bands:
            freqs = band.freqs()
            cycles = np.clip(freqs / 2, connectivity._MIN_CYCLES, connectivity._MAX_CYCLES)
            summary = {"segment": label, "band": band.name, "duration_seconds": duration}
            try:
                length = connectivity._determine_epoch_length(freqs, cycles, duration,
                    connectivity._CORE_SECONDS, connectivity._MIN_EPOCHS, "plv")
                cleaned, report = assess_triad_epochs(raws, subjects, length, config, permanent_bads, apply=args.apply)
                report_dir = output / "qc" / label
                report_dir.mkdir(parents=True, exist_ok=True)
                report.to_csv(report_dir / f"{band.name}_channel_epoch.csv", index=False)
                decisions = report.drop_duplicates("epoch")
                kept = decisions[decisions["decision"] != "drop"]
                summary.update(epoch_seconds=length, epochs_total=len(decisions), epochs_retained=len(kept),
                               epochs_dropped=int((decisions["decision"] == "drop").sum()),
                               epochs_interpolated=int((decisions["decision"] == "interpolate").sum()))
                if args.apply and cleaned is not None:
                    matrices = {}
                    for a in range(3):
                        for b in range(a + 1, 3):
                            combined, _ = phase.combine_dyad_raw(raws[a], raws[b])
                            combined.crop(tmin=0, tmax=duration)
                            combined_epochs = mne.EpochsArray(np.concatenate([cleaned[a].get_data(copy=True),
                                cleaned[b].get_data(copy=True)], axis=1), combined.info.copy(),
                                events=cleaned[a].events, event_id=cleaned[a].event_id,
                                tmin=cleaned[a].tmin, baseline=None, verbose=False)
                            matrix = connectivity.compute_band_connectivity(combined, sfreq, freqs,
                                min_epochs=config.min_epochs, prepared_epochs=combined_epochs)
                            matrices[(a, b)] = matrix
                    target = output / "results" / args.condition / f"session{args.session:02d}" / label
                    target.mkdir(parents=True, exist_ok=True)
                    for (a, b), matrix in matrices.items():
                        matrix.to_csv(target / f"pair_{subjects[a]:02d}_{subjects[b]:02d}_plv_{band.name}.csv")
                    summary["status"] = "plv_saved"
                elif args.apply:
                    summary["status"] = "insufficient_epochs"
                else:
                    summary["status"] = "report_only"
            except (ValueError, RuntimeError) as exc:
                summary["status"] = "error"
                summary["error"] = str(exc)
                print(f"[ERROR] {label} / {band.name}: {exc}")
            summaries.append(summary)
            print(f"[{summary['status']}] {label} / {band.name}: {summary.get('epochs_retained', '?')} retained")
    pd.DataFrame(summaries).to_csv(output / "qc_summary.csv", index=False)
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
