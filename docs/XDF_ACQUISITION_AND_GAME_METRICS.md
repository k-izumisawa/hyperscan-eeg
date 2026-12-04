# XDF収録・送信ログ・ゲーム内指標

## セットアップ

XDFの読込は通常の依存関係に含まれる。

```powershell
pip install -e .
```

LSL送信PCには、送信用の追加依存関係も導入する。

```powershell
pip install -e ".[acquisition]"
```

## Joystick送信

各PCでPlayer IDを明示して起動する。Player IDは必須なので、同じ内容のスクリプトを
コピーした結果、全PCがPlayer 1として送信されることを防げる。同じPCで同じPlayerを
二重起動した場合も起動時に停止する。

```powershell
python scripts/run_controller_sender.py --player-id 1 --session-id P001_S01
python scripts/run_controller_sender.py --player-id 2 --session-id P001_S01
python scripts/run_controller_sender.py --player-id 3 --session-id P001_S01
```

必要な場合だけ `--joystick-index 1` のように接続機器を選ぶ。起動時に次をJSONへ保存し、
全送信サンプルをCSVへ保存する。

- PC名、Session ID、Player ID
- 検出された全コントローラーと、実際に選択した機器
- LSL stream name、source ID、サンプリング周波数、チャンネル名
- 各サンプルのUnix時刻、LSL時刻、Axis 0/1、全Button、送信成否

ログは既定で `logs/acquisition/` に保存される。このディレクトリはGit管理外である。

## ゲームマーカー送信

```powershell
python scripts/run_marker_sender.py --session-id P001_S01
```

既定のROIと色は旧 `colorblock_supervisor_v2.0.py` を引き継いでいる。ROIが異なる場合は
`--left`、`--top`、`--width`、`--height` を指定する。色の対応はJSONで差し替えられる。

```powershell
python scripts/run_marker_sender.py `
  --session-id P001_S01 `
  --color-config configs/marker_colors.json
```

JSONの書式は `configs/marker_colors.example.json` を参照する。現在確認できている旧設定には
Marker 6の色がないため、Marker 6は既定値に含めていない。RGB確認後に設定へ追加する。

マーカーログには以下を記録する。

- PC名、Session ID、LSL stream情報、ROI、画面範囲、色テーブル
- 色の変化（`UNKNOWN`への変化も含む）
- 1秒ごとのheartbeat
- 観測RGB、最短色距離、直前に送った色、Marker値、送信成否
- Unix時刻とLSL時刻

このログにより「送信プログラムがMarker 2を判定してpushしたか」を確認できる。ただし、
LabRecorderが受信・保存したことの証明はXDF側のGlobalMarkersとの照合が必要である。

## XDFデータロード

`hyperscan_eeg.xdf.load_xdf()` はLabRecorderの全streamを保持したまま読み込む。pyxdfによる
clock synchronizationとtimestamp dejitterは既定で有効である。

```python
from hyperscan_eeg.xdf import load_xdf

recording = load_xdf("recording.xdf")
print(recording.inventory())

for stream in recording.eeg_streams:
    eeg = stream.to_dataframe()

for stream in recording.controller_streams:
    controller = stream.to_dataframe()

markers = recording.marker_events()
issues = recording.validation_issues()
```

streamはnameだけで決め打ちせず、name、type、source ID、hostname、uidを保持する。これにより、
3台のEMOTIVと3台のControllerの送信元を後から追跡できる。

## ゲーム内指標の出力

```powershell
python scripts/analyze_xdf_game_metrics.py "C:\path\to\recording.xdf"
```

秒間当たりのボタン押下回数と、合体時の3人Joystick合致率も同じコマンドで出力される。
既定値を変更する場合の例は次のとおり。

```powershell
python scripts/analyze_xdf_game_metrics.py `
  "C:\path\to\recording.xdf" `
  --stick-deadzone 0.10 `
  --fusion-window-seconds 5 `
  --joystick-match-tolerance 0.25
```

複数XDFも一度に指定できる。既定の解析範囲は次のとおりである。

- 開始: Marker 1。ただし欠損時は3つのControllerに共通する開始時刻
- 終了: 最初のMarker 5または6から8秒後
- Marker 5/6から8秒後が収録外なら、3つのControllerに共通する終了時刻
- Joystick deadzone: 0.10
- Controller間比較の補間周波数: 20 Hz
- 合体開始窓: 自チーム未合体（Marker 1/4）から合体（Marker 2/3）へ変わった後5秒
- 3人Joystick合致: 少なくとも1人が操作しているサンプルを分母とし、3人全員がactiveかつ
  3組すべての2次元Joystickベクトル間距離が0.25以下のサンプルを分子とする
- ボタン連打率: Buttonの0から1への立上り回数を区間秒数で割った値（回/秒）

収録全体を対象にする場合は `--full-recording` を付ける。結果は既定で
`data/xdf_metrics/<XDFファイル名>/` に保存される。

| 出力 | 内容 |
|---|---|
| `summary.json` | 解析範囲、終了根拠、Player一覧、設定、QC警告 |
| `stream_inventory.csv` | 全streamの送信元、チャンネル数、sample数、実効周波数、時間範囲 |
| `marker_events.csv` | Marker値、LSL時刻、相対時刻、送信側Unix時刻 |
| `state_intervals.csv` | Marker 1〜4で定義された各状態区間と継続時間 |
| `state_summary.csv` | 状態別の出現回数と総滞在時間 |
| `controller_metrics.csv` | 全体・各状態区間の操作量、stick移動量、active率、button回数 |
| `button_press_counts.csv` | Player・区間・button別の押下開始回数と回/秒（旧名互換） |
| `button_press_metrics.csv` | 上と同じ内容を説明的なファイル名でも出力 |
| `controller_pair_metrics.csv` | Player pair別のX/Y/操作量相関、同時操作率 |
| `three_player_joystick_metrics.csv` | 全体・状態別・合体開始直後の3人Joystick合致率 |
| `analysis_run.log` | 実行コマンド、入力XDF、パラメータ、警告、成功・失敗 |

解析ログは既定で
`data/xdf_metrics/<XDFファイル名>/analysis_run.log` に追記保存される。送信側ログは
`logs/acquisition/` にあり、Controllerは全送信サンプルのCSVと起動情報JSON、Markerは
色変化・RGB・送信結果のCSVと設定JSONを保存する。

Controller由来の指標は操作ログの要約であり、勝敗、得点、被弾数などゲーム本体の内部状態は
XDFに記録されていない。これらを「team performance」として解析する場合は、ゲーム本体から
別途イベントまたはCSV/JSONログを出力する必要がある。
