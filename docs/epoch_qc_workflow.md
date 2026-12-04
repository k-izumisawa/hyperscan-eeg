# EEG 前処理・エポック QC の実行例

この手順の閾値と補間上限は暫定値であり、妥当性の検証が必要。元データと既存解析結果を変更せずに比較できるよう、以下では別ディレクトリに保存する。PowerShell でリポジトリのルートから実行する。

## 1. 常時不良電極の確認と ICA

```powershell
.\.venv\Scripts\python.exe scripts/run_preprocessing.py --subjects 7 8 9 --sessions 1 --output-dir data/preprocessed_qc
```

モンタージュ登録後、全EEGチャンネルの波形画面が表示される。常時不良と判断したチャンネルの波形をクリックして不良に指定し、画面を閉じると次へ進む。その電極は平均参照と ICA フィットから除外される。ICA は対話画面で成分を確認して手動で除外する。ICA・フィルタ後に常時不良電極を球面スプラインで補間して保存する。`data/preprocessed_qc/*_qc.json` に常時不良電極と除外 ICA 成分等を記録する。`--skip-bad-channel-review` を指定すると全チャンネル画面は表示しない。前処理は指定先の同名 FIF を上書きする。`--output-dir` を省くと従来の保存先を使用するため、特に注意する。

画面選択の代わりに `configs/bad_channels.example.json` を別名でコピー・編集し、`--bad-channels-file` で渡せる。例の空リストは良否の判定結果ではない。悪い電極を補間しても元の実測値が復元されるわけではない。

## 2. QC のみ（PLV は計算しない）

```powershell
.\.venv\Scripts\python.exe scripts/run_epoch_qc_analysis.py --subjects 7 8 9 --session 1 --preprocessed-dir data/preprocessed_qc --output-dir data/qc_runs/sub07_09_s01_preview
```

`qc_summary.csv` に区間・帯域別の候補数、各 `qc/<segment>/<band>_channel_epoch.csv` に全チャンネルの数値・理由・予想判定を保存する。閾値は RMS（平均を引かない）50、peak-to-peak 150、絶対最大 100、隣接差 50 µV 以上。各参加者で 2 チャンネル以下なら補間、それを超えた参加者が 1 人でもいれば三者のその時間窓を除外する。`--rms-uv`、`--peak-to-peak-uv`、`--max-abs-uv`、`--max-step-uv`、`--max-bad-channels` で変更できる。既存の前処理済み FIF を使用する場合は `--preprocessed-dir` を省く。ただし、過去の常時不良電極の補間記録が存在しない場合はその履歴は不明。

## 3. QC を適用して PLV を計算

```powershell
.\.venv\Scripts\python.exe scripts/run_epoch_qc_analysis.py --subjects 7 8 9 --session 1 --preprocessed-dir data/preprocessed_qc --apply --output-dir data/qc_runs/sub07_09_s01_apply
```

補間・除外後のエポックから三者の各ペアの PLV CSV を `data/qc_runs/sub07_09_s01_apply/results/speaking/session01/<区間>/` に出力する。出力先は新規ディレクトリに限る。エポック数が `--min-epochs`（既定 3）未満の区間・帯域には PLV を出さない。3 は計算継続の最低条件であり統計的十分性の保証ではない。周波数帯域ごとに元のエポック長が変わるため、QC と残存数も帯域ごとに異なる。計算に失敗した帯域は `qc_summary.csv` に記録される。

## 4. ネットワーク解析

```powershell
.\.venv\Scripts\python.exe scripts/run_network_analysis.py --session 1 --results-dir data/qc_runs/sub07_09_s01_apply/results --output-dir data/qc_runs/sub07_09_s01_apply/network_results
```

他チームや不足した区間・帯域はスキップされる。ネットワークは既存実装と同じ脳間ネットワーク。

## 注意

- この実装は、三者のセグメント先頭が時間的に対応していることを仮定する。機器間の遅延・クロックドリフトは補正しない。
- 現行の区間切り出しと帯域ごとに異なる擬似エポックを引き継ぐ。イベント窓と状態窓が重複することもある。
- QC は対象エポック全体について行う。補間は空間的依存を生み、PLV やネットワークにも影響し得る。補間・除外率や元データ、閾値変更時の感度を確認し、条件間で残存エポック数を比較する。
- 元データの注釈による自動除外は行わない。時間窓生成時は現行実装と同じ `reject_by_annotation=False`。
- ICA は手動選択が前提。ICLabel の分類結果だけで成分が自動除去されるわけではない。
