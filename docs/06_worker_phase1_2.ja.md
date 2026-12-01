# 独立Worker化 Phase 1/2 — SO3LR Tauri 暫定版

## 目的と範囲

現行のStreamlit・DB・キュー・成果物管理と科学計算ワークフローを維持し、ジョブ単位で独立コンテナを起動する。従来のOrbMol/PET/PySCF環境は `legacy` Workerとして残す。Tauriは独立したPython 3.12/JAX環境を用い、Primary Methodの既定値を `so3lr-tauri`、サイズの既定値を L とする。S/M/LはSubmitおよびConcatenationのMethod欄で選択可能。Tauri 2606、FP64、長距離cutoff 100 Åを暫定既定値とした。既存の保存済み設定は強制変更しない。CLIの既定のDFT refinementも無効に変更した（GUIでは既存のworkflow選択を維持）。

### Phase 1: ジョブ契約

各ジョブディレクトリに、従来の入力、設定、`run_output/`、`stdout.log` に加えて以下を保存する。

| ファイル | 内容 |
|---|---|
| `execution_request.json` | schema_version=1、request_id、session_id、job_id、worker、arguments（パスはジョブルート相対）、outputs |
| `execution_status.json` | request_id、phase、container、image_id、exit_code、更新・終了日時 |
| `execution_cancel.json` | キャンセル要求。対象request_idで識別 |
| `worker_environment.json` | Python、科学計算ライブラリのバージョン、Tauriモデル名・SO3LR commit・upstream lock SHA256等 |
| `worker_config.json` | 必要時のみ、PySCFプロファイルのパスをWorker用に設定した実行用コピー |

既存のJSON submission、resolved_config.json、結果CSV、軌道、artifact catalog、ZIP出力を使い続ける。ジョブ契約と計算条件は別レイヤー。Phase 3ではこれを子ジョブの単位として利用できるが、子ジョブ管理・横断比較は未実装。

### Phase 2: 実行環境

`molscout` (既存UI・DBキュー) → filesystem request → `dispatcher` → 一つの計算コンテナ → 結果。

- `molscout-legacy:local`: 現行Dockerfile。UIと同じイメージを使うが、計算は別コンテナで起動する。OrbMol/ALPB/PET、PySCF、既存MF-SCANを維持。UIイメージ軽量化は未実施。
- `molscout-tauri:local`: SO3LR公式リポジトリのuv.lockを使うJAX CUDA 12環境。Sella/PyDMF等を追加し、upstreamの既存バージョンを制約に使う。PySCF CPUは熱化学等の既存処理用。GPU4PySCFやOrbMolを導入しない。
- DispatcherだけがDocker socketを使用。Workerは対象ジョブのディレクトリだけをbind mountし、ネットワークなし、固定イメージ/entrypointで実行。既存の直列キューを維持し、終了・停止をDocker inspectで確認してから次に進む。停止確認が不確実な場合はキューを保持する。
- Docker socketはホスト管理権限に相当する。信頼できる専用ホスト・信頼できる利用者でのみ検証すること。強いマルチテナント分離を保証する構成ではない。

## 試験導入 (Docker + NVIDIA GPU、Linux/WSL2を想定)

旧版の実行中ジョブを終了させ、データとPostgreSQLをバックアップしてから移行する。既存のデータディレクトリやDB volumeは消去しない。Docker Compose v2、NVIDIA Container Toolkitが必要。

```bash
mkdir -p data
export MOLSCOUT_HOST_DATA_DIR="$(realpath ./data)"
# 再現性のため、確認済みのSO3LR commit SHAを設定すること。
# 未指定の場合は main (暫定)。
# export SO3LR_REF=<tested-commit-sha>
docker compose --profile worker-images build tauri-worker
docker run --rm --gpus all --network none --entrypoint python3 \
  molscout-tauri:local /opt/MolScout/scripts/check_tauri.py --sizes s m l
docker compose up -d --build
```

`MOLSCOUT_HOST_DATA_DIR` はDockerデーモンから見える絶対パス。SO3LRはビルド時に公式リポジトリから取得し、チェックアウトしたcommitのuv.lockを使う（添付のuv.lockをそのまま固定してはいない）。モデル重みの公式SHA256SUMSも検証する。既定mainは更新され得るため、動作確認後にSHAへ固定する。Tauri重みはZIPには同梱しない。CC BY-NC 4.0の利用条件に適合する範囲でのみビルド・利用する。

まずLite workflow、Tauri-Lで小分子の単点評価、TSopt、IRCを確認する。旧版のWorkerには明示的にMethod=orbmol等を選択する。Composeを使わない従来のローカル実行モードでは、選択した計算機の依存ライブラリを自分で準備する必要がある。

## Tauri追加出力

Output SettingsのTauri auxiliary output (既定ON) により、Primary workflowの完了後、別パス `run_output/tauri_aux/` に以下を出力する。元の軌道は変更しない。

- 構造系列別 `.extxyz`: 元の原子順、座標、0始まりの source_frame、source_trajectory、geometry_sha256を持つ。Chemiscope向けの原子配列として `tauri_partial_charges`、`tauri_a0_ratios`、`tauri_c6_ratios`、`tauri_nn_energy`、`tauri_electrostatic_energy`、`tauri_dispersion_energy`、`tauri_nlh_repulsion`、減衰前の静電/分散項を保存。
- `tauri_aux_summary.csv`: 同一フレームID、全エネルギー、各成分の原子和、双極子ベクトルとノルム、電荷和、エネルギー分解の残差。エネルギーはeV、電荷はe、分極率比・C6比は無次元。
- `tauri_aux_manifest.json`: 各系列の対応ファイル、成功フレーム数、エラー。部分的な失敗は警告とmanifestに記録し、Primaryの結果を破棄しない。

対象は初期/入力経路、optpoints、各IRC、成功したTSopt/CAT最終フレーム。全optimizer履歴ではない。付加情報取得のための再評価が発生する。モデルの部分電荷やエネルギー成分をDFT部分電荷・SAPT成分と同一視しない。原子埋め込み、電荷Jacobian、各成分の勾配、自動微分Hessianの独自利用は今回は未実装。VIBは既存ASE方式。

## 制約と検証状態

- Tauriは今回、非周期分子のみ。ALPB、MF-SCAN、同一ジョブ内DFT refinement、コンテナ横断比較は未対応。Tauriと組み合わせて不可能な設定は明示的に拒否する。既存のOrbMol/PETのΔE比較はlegacy Worker内で維持する。従来からの保存済みジョブや出力を上書きしない。
- Phase 1/2では固定イメージで直列実行する。GPU個別割り当て、分散実行、Tauriの個々の微分出力、子ジョブの自動連携は対象外。
- Docker接続断などで実行状態が不明の場合は自動再投入しない。DBへの実行状態保存とrequest公開の間に障害が発生した場合は、キューを保持するのでログ・request・Dockerコンテナを照合して管理者が復旧する。
- 静的コンパイル、既存CPUテスト、新規契約/モックDocker/フレーム同定テストを実行した。Dockerビルド、CUDA実推論、実ジョブの一連の動作はこの作業環境では未検証。`scripts/check_tauri.py` は実機試験用であり、この時点で通過したという意味ではない。

公式資料: <https://github.com/general-molecular-simulations/so3lr> / <https://so3lr.github.io/>。
