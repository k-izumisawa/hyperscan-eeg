"""前処理の実行スクリプト。

実験固有パラメータは `configs/gattai_hyperscan_study.py` を編集する。
被験者・条件・ICAの対話確認有無など、実行そのものに関わる制御のみ
このファイル内で調整する。
    python scripts/run_preprocessing.py
"""

from __future__ import annotations

import logging
import argparse
import importlib
import json
from dataclasses import replace
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from hyperscan_eeg.config import FilterConfig, ICAConfig  # noqa: E402
from hyperscan_eeg.logging_utils import setup_logging  # noqa: E402
from hyperscan_eeg.pipeline import run_subject_preprocessing  # noqa: E402

logger = logging.getLogger(__name__)

# ============================== 実行制御パラメータ ==============================
FILTER_CFG = FilterConfig(l_freq=1.0, h_freq=60.0, notch_freqs=(50.0, 100.0))
ICA_CFG = ICAConfig(interactive=True)  # バッチ実行時は False にして目視確認を省略
APPLY_AVERAGE_REFERENCE = True  # ICLabelの使用有無とは独立した解析用参照設定
SAVE_MONTAGE_FIGURES = False  # Trueにした場合のみ3D・topomapの確認図を保存
# ICLabelは成分の分類を補助するが、ノイズ成分は自動除外しない。
# interactive=True のGUIで実際の除外成分を手動選択する。
# ==================================================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="Review all EEG channels, then preprocess EEG and ICA.")
    parser.add_argument("--config-module", default="configs.gattai_hyperscan_study", help="Importable experiment configuration module")
    parser.add_argument("--bad-channels-file", type=Path, help="JSON mapping subXX_sessionXX to channel lists")
    parser.add_argument("--subjects", type=int, nargs="+", help="Process only these subjects")
    parser.add_argument("--sessions", type=int, nargs="+", help="Process only these sessions")
    parser.add_argument("--output-dir", type=Path, help="Save preprocessed FIF and metadata in this directory")
    review_group = parser.add_mutually_exclusive_group()
    review_group.add_argument("--review-bad-channels", dest="review_bad_channels", action="store_true", help="Review all channels before reference and ICA (default)")
    review_group.add_argument("--skip-bad-channel-review", dest="review_bad_channels", action="store_false", help="Skip the interactive bad-channel review")
    parser.set_defaults(review_bad_channels=True)
    args = parser.parse_args()
    config = importlib.import_module(args.config_module)
    DESIGN, MARKER_CFG, MONTAGE_CFG, PATHS = (
        config.DESIGN, config.MARKER_CFG, config.MONTAGE_CFG, config.PATHS
    )
    paths = replace(PATHS, preprocessed_dir=args.output_dir) if args.output_dir else PATHS
    bad_channels = json.loads(args.bad_channels_file.read_text(encoding="utf-8")) if args.bad_channels_file else {}
    setup_logging(log_file=Path("logs/preprocessing.log"))

    for condition in DESIGN.conditions:
        for subject in DESIGN.subjects:
            if args.subjects and subject not in args.subjects:
                continue
            state_event_plan = DESIGN.state_event_plans.get(condition)
            sessions: tuple[int | None, ...]
            if state_event_plan is not None:
                discovered = PATHS.raw_sessions(subject, condition)
                if not discovered:
                    logger.warning(
                        "subject%02d / %s: subXX_sessionXX.bdf がないためスキップします",
                        subject,
                        condition,
                    )
                    continue
                sessions = discovered
            else:
                sessions = (None,)

            for session in sessions:
                if args.sessions and session not in args.sessions:
                    continue
                try:
                    run_subject_preprocessing(
                        subject=subject,
                        condition=condition,
                        paths=paths,
                        marker_cfg=MARKER_CFG,
                        montage_cfg=MONTAGE_CFG,
                        segment_plan=DESIGN.condition_segments.get(condition),
                        filter_cfg=FILTER_CFG,
                        ica_cfg=ICA_CFG,
                        apply_average_reference=APPLY_AVERAGE_REFERENCE,
                        save_montage_figures=SAVE_MONTAGE_FIGURES,
                        session=session,
                        state_event_plan=state_event_plan,
                        bad_channels=tuple(bad_channels.get(f"sub{subject:02d}_session{session:02d}" if session is not None else f"sub{subject:02d}", [])),
                        review_bad_channels=args.review_bad_channels,
                    )
                except (FileNotFoundError, ValueError) as exc:
                    logger.error(
                        "subject%d / %s / session%s の前処理に失敗しました: %s",
                        subject,
                        condition,
                        session,
                        exc,
                    )
                    continue

    logger.info("すべての前処理が完了しました。")


if __name__ == "__main__":
    main()
