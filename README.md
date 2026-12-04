# hyperscan_eeg

3名同時計測を含むEEGハイパースキャニング実験の前処理、ペア間PLV、
ネットワーク解析とゲーム行動の解析ツールです。

`src/hyperscan_eeg/` は特定の実験デザインに依存しない汎用ライブラリ、
`configs/` が被験者・ペア・条件・マーカーコード等を定義します。基本解析は
設定モジュールを切り替えられますが、探索用スクリプトや計測・ゲーム指標の一部は
予備実験の構造に依存しており、別の実験へ転用する前に設定・実装の確認が必要です。

> データ間の同期は自動保証されません。BDF由来の脳間解析は対応する区間の先頭が
> 同期していると仮定し、機器間の遅延・ドリフトを補正しません。XDFの読み込みと
> BDFの前処理は別経路です。XDFのEEGから前処理・PLVまで一括実行する機能はありません。
> 公開データ、記録済み電極の品質・マーカー、参照、計測時刻を各自で確認してください。

## セットアップ

```bash
python -m pip install -e .
# 計測用LSL送信も行う場合
python -m pip install -e ".[acquisition]"
```

## ディレクトリ構成

```
src/hyperscan_eeg/   汎用ライブラリ本体（実験固有の値を持たない）
  config.py            設定スキーマ（データクラス定義のみ）
  presets.py           ハードウェア／一般的なEEG研究慣習に基づく再利用可能な値
                        （EMOTIV Flex Saline 32ch電極配置、標準5周波数帯域 等）
  io.py                生EEG(BDF)読込・デジタイザモンタージュ生成・マーカー抽出
  preprocessing.py     区間切り出し・区間分割(SegmentPlan)・フィルタ・ICA
  phase.py             2者間エポック結合（位相計算の前段）
  connectivity.py      帯域別の脳間同期指標（PLV/PSI等）算出
  network.py           ペア別行列からhyperbrain構築・閾値処理・グラフ指標算出
  visualization.py     ヒートマップ・棒グラフ
  pipeline.py          上記を束ねる高水準オーケストレーション関数
  cli.py               CLIエントリポイント（--config-module で実験設定を切替可能）

configs/              実験固有の設定（ここが「各自で用意する」部分）
  gattai_hyperscan_study.py   本実験（合体ゲーム課題）の具体的な値
                               （被験者・ペア対応・条件・マーカーコード・
                                 ゲーム状態の区間分割定義 等）

scripts/
  run_preprocessing.py  前処理実行スクリプト（configsを読み込んで実行）
  run_analysis.py       同期指標算出実行スクリプト（同上）
  run_network_analysis.py  保存済みconnectivity CSVのネットワーク解析
  visualization/       保存済み結果の図表・レポート作成

data/                 raw / digitizer / preprocessed / results / figures
markerdata/           補正イベントCSV（例: sub07_session01_speaking.csv）
```

必ずリポジトリルートから実行してください。参加者データと結果は含まれていません。
基本機能と実験固有の探索機能の区別、必要な入力と出力は
[スクリプト一覧](docs/SCRIPT_INVENTORY.md)、[前処理とQC](docs/epoch_qc_workflow.md)、
[XDF計測とゲーム指標](docs/XDF_ACQUISITION_AND_GAME_METRICS.md)を参照してください。

## 補正イベントCSV

イベントに異常があるBDFだけ、`markerdata/subNN_sessionNN_condition.csv` を配置する。
CSVが存在すれば `latency`（BDF開始からの秒）と `marker_value`（イベントID）
からイベントを作成し、存在しなければBDF内Annotationsを使用する。補正イベントは
前処理済みFIFのAnnotationsにも保存される。

現行ゲームでは、生データを
`data/raw/speaking/subNN_sessionNN.bdf` の形式で保存する。同じsubjectの複数sessionは
ファイル名から自動検出され、前処理・PLV・network解析の出力もsession別に保存される。
入力BDFは`sub7_session1.bdf`のようなゼロ埋めなしの名前も認識し、出力名は
`sub07_session01_...`へ統一する。

状態マーカーは、1=両チーム未合体、2=自チームのみ合体、3=両チーム合体、
4=相手チームのみ合体である。各状態は次の状態マーカーまで継続する。現行設定では
最初の5または6から8秒後を状態解析全体の終端とする。5（自チーム必殺技）と
6（相手必殺技）は状態を変更せず、マーカー時刻から8秒間（3秒のカウントダウン＋
結果決定後5秒）を重複可能なevent窓として抽出する。
元のFIFが開始マーカーで切り出し済みという前提で、分割時にマーカー1が
見つからない場合はFIF先頭を開始と仮定する。別由来のFIFには安易に適用せず、
マーカーと切り出し時刻を検証すること。

## 実行

```bash
python scripts/run_preprocessing.py
python scripts/run_analysis.py
```

前処理時のmontage確認図は既定では生成しない。必要な場合のみ
`scripts/run_preprocessing.py` の `SAVE_MONTAGE_FIGURES = True`、またはCLIの
`--save-montage-figures` を指定する。ICAの対話確認では全component topomapを
開いたまま波形ウィンドウを表示し、波形ウィンドウを閉じるとtopomapも自動的に閉じる。
不良電極の目視とICAは対話的であり、ICLabelによる分類だけではICA成分は自動除外されない。
前処理先の同名FIFは上書きされ得るため、新規出力先を指定するかバックアップを取る。
エポックQCは基本の `run_analysis.py` には自動適用されない。

3名の全ペアについて保存済みconnectivity CSVから96ノードのhyperbrain
ネットワークを構築し、上位10%の結合に対する二値グラフ指標を算出する場合:

```bash
python scripts/run_network_analysis.py --condition speaking --session 1 --band alpha
```

引数をすべて省略すると、実験設定にある全条件・全セグメント・全周波数帯域を
自動巡回する。connectivity CSVが存在しない組合せは `[SKIP]` として続行する。
不足をエラーとして扱いたい場合は `--strict` を付ける。

```bash
python scripts/run_network_analysis.py
```

設定に複数の独立したtriad（例: Pilot 1のsub01–03とPilot 2のsub04–06）が
含まれる場合は、設定済みpairの連結成分から各triadを自動検出する。
sessionとセグメントは `data/results/<condition>/sessionNN/` から検出し、
各triadで3ペア分のCSVが揃う組合せだけを解析する。

`data/network_results/<condition>/sessionNN/<segment>/` に、完全隣接行列、閾値後隣接行列、
ネットワーク指標CSV、ネットワーク図PNGを保存する。既定の閾値は絶対強度の
90パーセンタイルであり、PLVのような非負指標に加えて符号付きPSIにも対応する。
Global/local efficiency、clustering、path lengthは閾値後の**二値トポロジー**に
対して算出し、path lengthは非連結時に最大連結成分を対象とする。
ファイル名には対象被験者を
`hyperbrain_sub04_sub05_sub06_...` の形式で記録する。

既存PLV結果から発表向けに、状態・帯域別のchannel-level network、
3名をノードとしたparticipant-level network、network metrics比較図を一括生成する場合:

```bash
python scripts/visualization/run_network_report.py --condition speaking --session 1
```

引数なしの `python scripts/visualization/run_network_report.py` では、検出された全triad・
全条件・全セグメント・全帯域についてレポートを作成する。

`data/network_reports/<subject-group>/<condition>/sessionNN/` に図と集計CSVを保存する。channel-level図は
既定で上位2%のedgeに絞り、participant-level図は被験者ペア間の全channel pair
平均PLVをedge weightとして状態間で同一尺度・同一node配置により描画する。
network metricsは過度に疎な図示用graphとは分け、既存解析と同じ上位10%
（p90）の二値トポロジーから算出する。

前処理済み波形を全被験者・全条件について順番に確認する場合:

```bash
python scripts/review_preprocessed.py
```

表示ウィンドウを閉じると次の被験者へ進む。被験者・条件や表示時間幅を
限定する場合は、例えば
`python scripts/review_preprocessed.py --subjects 4 5 6 --conditions silent --duration 30`
のように指定する。

実験固有パラメータ（被験者・ペア対応・条件・マーカーコード・ゲーム状態の
区間分割）は `configs/gattai_hyperscan_study.py` を編集する。
同期指標の種類（PLV/PSI等）や区間分割の有無など、実行そのものに関わる
制御パラメータは各スクリプト冒頭の `# ==== 実行制御パラメータ ====`
ブロックを編集する。
前処理の平均参照は `APPLY_AVERAGE_REFERENCE` で制御し、ICLabelの使用有無とは
独立して設定する。ICLabelを使用する場合は、その前提に合わせて平均参照を有効にする。
個人別digitizerファイルがない場合は、電極名に基づいてMNEの`standard_1020`
モンタージュを自動適用する。

## 別の実験への転用

1. `configs/gattai_hyperscan_study.py` を複製し、新しいファイル名で保存する
   （例: `configs/my_other_study.py`）。
2. `ExperimentDesign`（被験者・実施したペア・条件・ゲーム状態の区間分割）、
   `StateEventPlan`または`MarkerConfig`（マーカーコード）、`MontageConfig`（電極配置）を
   自分の実験の値に書き換える。
   - `pairs` は総当たりを仮定せず、実際に実施したペアを列挙する
     （総当たりの場合のみ `all_subject_pairs()` を利用してよい）。
   - `condition_segments` は `SegmentPlan(labels=..., boundary_markers=...)` で
     境界マーカーとラベルを対応付ける。状態数が増減しても、この定義を
     差し替えるだけで対応できる。
   - 状態遷移型の課題は `state_event_plans` に `StateEventPlan` を設定する。
     `end_at_first_event_window=True` の場合、最初のevent markerから
     `event_window_seconds` 後を状態解析の終端とする。
3. 基本コマンドに `--config-module configs.my_other_study` を指定する。
   このオプションは `run_preprocessing.py`、`run_analysis.py`、
   `run_epoch_qc_analysis.py`、`run_network_analysis.py`、
   `visualization/run_network_report.py` で利用できる。
   その他のスクリプトは既定の実験設定や予備実験のIDを直接参照するものがあるため、
   [スクリプト一覧](docs/SCRIPT_INVENTORY.md)と各ファイルを確認する。

```bash
python scripts/run_preprocessing.py --config-module configs.my_other_study
python scripts/run_analysis.py --config-module configs.my_other_study
python scripts/run_network_analysis.py --config-module configs.my_other_study
python scripts/visualization/run_network_report.py --config-module configs.my_other_study
```

インポート可能な設定モジュールが必要。既定の `configs/` はリポジトリルートにあり、
上記コマンドはリポジトリのチェックアウトから実行する想定。

## テスト

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

ユーザー指定によりローカルの追加テストはGit管理外であり、公開版に含まれるテストは
追跡済みのものに限られる。合成データによるテストの成功は、実験機器の同期、
電極品質や解析結果の妥当性の保証ではない。
