# スクリプト整理一覧

用途と公開時の注意を示す一覧。解析・計測の候補は削除せず残している。以下の分類は利用目的を説明するものであり、採用・不要を確定したものではない。前処理済みデータ、計測データ、解析結果は移動・削除していない。基本的な入出力と実行手順は [scripts/README.md](../scripts/README.md) を参照。

## 現行の基本フロー

| スクリプト | 役割 |
| --- | --- |
| `scripts/run_preprocessing.py` | BDFから前処理済みFIFを作成。目視やICAを含む |
| `scripts/review_preprocessed.py` | 前処理済みFIFの波形を確認 |
| `scripts/run_analysis.py` | 設定に従ってPLVなどを算出 |
| `scripts/run_network_analysis.py` | 保存済みPLV行列からネットワーク・指標を算出 |
| `scripts/visualization/run_network_report.py` | 既存PLV結果のネットワーク図・指標レポートを作成 |

## 採用・不要を判断する候補：すべて残存

| スクリプト | 役割・判断材料 |
| --- | --- |
| `run_controller_sender.py` | コントローラーLSL送信と送信ログ |
| `run_marker_sender.py` | 画面色由来のゲームマーカー送信とログ |
| `analyze_xdf_game_metrics.py` | LabRecorderのXDFからゲーム指標を算出 |
| `run_connectivity_batch.py` | 追加エポックQCなしで既存PLVを別出力先に一括算出 |
| `run_epoch_qc_analysis.py` | エポックごとのQCと、指定時の補間・除外・PLV |
| `run_dynamic_network_analysis.py` | 固定長窓の脳間ネットワーク指標 |
| `run_pair_temporal_analysis.py` | ペアごとの時系列ネットワークと行動指標 |
| `run_temporal_plv_window_comparison.py` | Hilbert位相を使う時間平均PLV・窓長比較 |
| `summarize_pair_temporal_analysis.py` | ペア時系列結果の集計 |
| `summarize_temporal_plv_window_comparison.py` | 時間平均PLVの窓長比較結果の集計 |
| `run_intra_brain_exploratory.py` | 個人内PLVネットワークの探索的な状態比較 |
| `summarize_intra_brain.py` | 個人内ネットワークの状態差を集計 |
| `analyze_intra_inter_dynamics.py` | 既存の5秒窓脳間結果と個人内ネットワークの比較 |
| `analyze_button_network_dynamics.py` | ボタン入力回数と上記ネットワークの比較 |
| `align_temporal_plv_joystick.py` | 旧形式のジョイスティック記録と5秒窓PLVを対応づけ |
| `run_fake_pair_plv.py` | チームをまたいだ偽ペアのPLVを算出 |
| `run_matched_pair_plv.py` | 実ペア・偽ペアのエポック数を合わせてPLV比較 |
| `compare_matched_plv_edges.py` | 実ペアと偽ペアをエッジごとに比較 |
| `compare_temporal_plv_fake_pairs.py` | 5秒窓の実ペア・偽ペア比較 |

上の表のパスは、`scripts/` を先頭に付ける。複数の探索スクリプトは予備実験の被験者・セッション・既存出力パスを固定しており、汎用の本実験スクリプトとは限らない。`run_temporal_plv_window_comparison.py` などの時間平均PLVと、既存のエポック間Morlet PLVは別の計算方法。

特に `run_fake_pair_plv.py`、`run_matched_pair_plv.py`、`run_intra_brain_exploratory.py`、`run_pair_temporal_analysis.py` とその比較・集計・可視化コマンドは、特定の参加者IDや条件、旧記録の対応を含む。未検証のID置換や異なる記録形式への適用は行わず、研究デザイン・同期・QC・算出方法を確認する。各ファイルは採用判断のため保持しており、一般化済み機能として扱わない。

## 可視化

可視化専用のコマンドは `scripts/visualization/` に集約した。

| スクリプト | 役割 |
| --- | --- |
| `run_network_report.py` | ネットワーク図・指標レポート |
| `run_plv_boxplot_report.py` | 電極ペアPLVの箱ひげ図 |
| `run_plv_summary_report.py` | プレイヤーペアごとのPLV要約と棒グラフ |
| `plot_edge_comparison_local.py` | 実・偽ペアのエッジ差ヒートマップ |
| `plot_matched_plv_differences.py` | エポック数を合わせた実・偽ペア差の図 |
| `plot_eeg_behavior_network_four_panel.py` | 行動・PLV・ネットワーク変化の4段図 |
| `plot_intra_subject_reports.py` | 個人内ネットワークの被験者別図 |
| `plot_qc_waveform_examples.py` | QCで検出された波形例 |
| `render_temporal_plv_snapshots.py` | 時系列ネットワークの代表窓を図示 |

実行パスは従来から変わる。例: `python scripts/visualization/run_network_report.py --condition speaking --session 1`。前処理時の波形目視は処理フローに密接に関わるため、`review_preprocessed.py` と前処理本体に残している。解析スクリプト内に含まれる補助的な描画関数は移動していない。

## Git管理外のローカル検証

`.gitignore` で `scripts/audit_plv_matrix_spread.py`、`scripts/audit_plv_surrogates.py`、`scripts/audit_plv_window_lengths.py`、`scripts/simulate_plv_phase_noise.py` を除外。ファイルはローカルに残る。時系列解析に共通で必要な位相処理は `src/hyperscan_eeg/temporal_phase.py` に切り出し、除外した監査スクリプトに依存しないようにした。

`scripts/report_epoch_counts.py`（エポック数の集計）と `scripts/analyze_legacy_game_csv.py`（旧形式CSVのゲーム指標解析）もユーザーの指定によりGit管理外とした。ローカルには残る。旧形式データを参照する他の解析候補は、この指定だけでは対象を確定できないため残している。

`tests/test_*.py` は新たな未追跡ファイルを除外する。**既にGit管理されている `tests/test_network.py`、`tests/test_pipeline.py`、`tests/test_preprocessing.py` は追跡されたまま**であり、今回追跡解除や削除はしていない。Gitは未追跡の解析・可視化候補を自動でコミットしないため、共有するものを選んでステージする必要がある。
