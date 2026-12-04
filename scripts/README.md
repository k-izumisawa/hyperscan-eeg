# スクリプトの使い分け

コマンドはリポジトリのルートから実行します。入力データや設定を変更する前に、
各コマンドの `--help` と [全スクリプト一覧](../docs/SCRIPT_INVENTORY.md) を確認してください。

| 用途 | 入口 | 入力 → 主な出力 | 公開利用時の注意 |
| --- | --- | --- | --- |
| BDF前処理 | `run_preprocessing.py` | BDF・イベント → FIF・QC情報 | GUIで不良電極とICAを確認。同名出力は上書きされ得る |
| 前処理確認 | `review_preprocessed.py` | FIF → 波形表示 | 検査用GUI |
| 脳間PLV | `run_analysis.py` | FIF → ペア・帯域・区間ごとのCSV | 同期とマーカーを事前に検証。エポックQCは適用しない |
| エポックQC | `run_epoch_qc_analysis.py` | 三者FIF → QC表。`--apply` 指定時はPLV CSVも出力 | 候補閾値は暫定、三者の区間を一致させる |
| 脳間ネットワーク | `run_network_analysis.py` | ペアPLV CSV → 閾値済み行列・指標・図 | 既定p90、3ペアが揃う必要がある |
| 図表 | `visualization/run_network_report.py` | ペアPLV CSV → 図・指標CSV | 既定は図p98、指標p90 |
| ゲームマーカー送信 | `run_marker_sender.py` | 画面上の色 → LSL・CSVログ | ROI、色とマーカーの対応を確認。既定でマーカー6の色は未設定 |
| 操作送信 | `run_controller_sender.py` | コントローラ → LSL・CSVログ | PCごとのPlayer IDと実機対応を確認 |
| 行動指標 | `analyze_xdf_game_metrics.py` | LabRecorder XDF → イベント・操作指標CSV | 対象ゲームのマーカー定義と入力名を前提とする |

基本の前処理、脳間PLV、エポックQC、ネットワーク、ネットワークレポートは
`--config-module configs.my_other_study` で設定を切り替えられます。
例やXDF・QCの詳細はリポジトリの [README](../README.md) と `docs/` を参照してください。

偽ペア、個人内、時間窓、行動との関連や図表の各スクリプトも残しています。
**これらには予備実験の被験者ID・セッション・状態名・旧形式の操作ログを固定したものが
あり、汎用コマンドとしてそのまま他データに使えるわけではありません。** 採用する機能は
一覧とコードを確認して判断してください。ローカル監査や旧形式データ用の一部は
`.gitignore` の対象で、公開版からは利用できません。
