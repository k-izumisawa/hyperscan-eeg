"""Compute existing pairwise PLV into a new run directory without epoch QC."""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
import json
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from configs.gattai_hyperscan_study import DESIGN, FREQ_BANDS, PATHS  # noqa: E402
from hyperscan_eeg import connectivity, phase, pipeline  # noqa: E402
from hyperscan_eeg.logging_utils import setup_logging  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preprocessed-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New run directory")
    parser.add_argument("--session", type=int, nargs="+", required=True)
    parser.add_argument("--subjects", type=int, nargs="+", default=list(DESIGN.subjects))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    setup_logging(log_file=args.output_dir / "analysis.log")
    logger = logging.getLogger(__name__)
    paths = replace(PATHS, preprocessed_dir=args.preprocessed_dir)
    config = {"input_dir": str(args.preprocessed_dir), "sessions": args.session,
              "subjects": args.subjects, "method": "plv", "epoch_qc_applied": False,
              "created": datetime.now().isoformat(),
              "alignment": "segment starts assumed aligned; no clock drift correction"}
    (args.output_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    summaries = []
    for session in args.session:
        for pair in DESIGN.pairs:
            if not set(pair).issubset(args.subjects):
                continue
            files = [paths.preprocessed_file(s, "speaking", session) for s in pair]
            if not all(f.exists() for f in files):
                logger.info("Skipping %s session %s: missing FIF", pair, session)
                continue
            try:
                segments = [pipeline._load_segments(f, None, DESIGN.state_event_plans["speaking"]) for f in files]
                if set(segments[0]) != set(segments[1]):
                    raise ValueError(f"Segment labels differ: {list(segments[0])} vs {list(segments[1])}")
            except (ValueError, OSError) as exc:
                logger.exception("Cannot load pair %s session %s", pair, session)
                summaries.append({"pair": str(pair), "session": session, "status": "load_error", "error": str(exc)})
                continue
            for label in segments[0]:
                try:
                    combined, sfreq = phase.combine_dyad_raw(segments[0][label], segments[1][label])
                except ValueError as exc:
                    logger.exception("Cannot align pair %s session %s segment %s", pair, session, label)
                    summaries.append({"pair": str(pair), "session": session, "segment": label,
                                      "status": "alignment_error", "error": str(exc)})
                    continue
                for band in FREQ_BANDS:
                    row = {"pair": f"{pair[0]:02d}_{pair[1]:02d}", "session": session,
                           "segment": label, "band": band.name, "duration_seconds": combined.times[-1]}
                    try:
                        freqs = band.freqs()
                        cycles = np.clip(freqs / 2, connectivity._MIN_CYCLES, connectivity._MAX_CYCLES)
                        length = connectivity._determine_epoch_length(freqs, cycles, combined.times[-1],
                            connectivity._CORE_SECONDS, connectivity._MIN_EPOCHS, "plv")
                        epochs = phase.make_pseudo_trial_epochs(combined, length)
                        row.update(epoch_seconds=length, epoch_count=len(epochs))
                        logger.info("PLV pair %s session %s %s %s: %d epochs", pair, session, label, band.name, len(epochs))
                        matrix = connectivity.compute_band_connectivity(combined, sfreq, freqs, method="plv")
                        if not np.isfinite(matrix.to_numpy()).all():
                            raise ValueError("PLV matrix contains non-finite values")
                        target = args.output_dir / "results" / "speaking" / f"session{session:02d}" / label
                        target.mkdir(parents=True, exist_ok=True)
                        matrix.to_csv(target / f"pair_{pair[0]:02d}_{pair[1]:02d}_plv_{band.name}.csv")
                        row["status"] = "ok"
                    except (ValueError, RuntimeError) as exc:
                        logger.exception("PLV failed pair %s session %s %s %s", pair, session, label, band.name)
                        row.update(status="error", error=str(exc))
                    summaries.append(row)
                    pd.DataFrame(summaries).to_csv(args.output_dir / "plv_summary.csv", index=False)
    logger.info("Done. PLV results: %s", args.output_dir / "results")


if __name__ == "__main__":
    main()
