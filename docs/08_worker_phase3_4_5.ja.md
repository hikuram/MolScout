# Phase 3.4 / 3.5: 成果物評価とDFT精密化

## 設計

- Primaryの経路探索は従来どおり独立したMLIPジョブ。複数Methodの投入は複数ジョブとして実行する。
- SubmitのCross-backend予約は1モデル。Primaryの正常終了後、`optpoints/optpoints.traj` を固定構造のSPCで評価する別ジョブを生成する。非最適化CATでは `init_path.traj` を評価する。対象がない場合はスキップを表示する。
- ResultsのAdditional calculationでは、完了済みジョブの `.traj` または `.extxyz` から1つの成果物と1モデルを選ぶ。Single-point Evaluation（SPC）とEnergy Refinement（ER）を用意。いずれも元の成果物を上書きしない。
- SubmitのEnergy Refinement（E）は同一論理ジョブ内のDFT工程。MLIPコンテナの停止確認後、本体環境の子プロセスでPySCFを起動する。元の振動解析と同じ構造を使用する。EとCross-backend予約は併用可。
- GPUの排他利用を維持する。DFTへの引き渡し、停止要求、キュー更新は共通のキューロックを使用する。DFT起動状態が不明な場合は安全側にキューを保持する（重複起動しない）。
- ジョブ一覧はフラットなまま。Source列で追加計算元を表示。自動追加のIDは `<primary-id>-cross` として重複生成を避ける。
- DFT本体のNGC/CUDA/CuPy/cuTENSOR/GPU4PySCFのビルド条件は維持。MF-SCAN、旧インラインMLIP比較などの互換経路は残す。

## 更新手順

実行中・待機中のジョブを終了してから、DBとdataをバックアップする。動作確認済みのモデルリビジョン、環境変数を維持する。実行契約がv3になるため本体、Dispatcher、各Workerを揃えて更新する。

```bash
export MOLSCOUT_HOST_DATA_DIR="$(realpath ./data)"
docker compose --progress plain --profile worker-images build tauri-worker orbmol-worker upet-worker
docker compose up -d --build molscout dispatcher postgres
```

既定では互換性のため本体の従来MLIP依存関係を維持する。下記は任意の軽量化試験であり、通常の更新に必須ではない。

```bash
docker compose --profile legacy-image build legacy-worker
export MOLSCOUT_APP_IMAGE=molscout-main:local
export INSTALL_LEGACY_MLIP=0
docker compose up -d --build molscout dispatcher postgres
```

軽量化を試す場合は必ず別の本体イメージ名を使う。Legacyイメージを保持し、MF-SCANなどの旧ジョブはDispatcherから従来の互換イメージへ送る。戻すときは両変数をunsetして再構築する。本体をGPU4PySCF専用の構成にする試験と、Phase 3.5の機能試験は分けることを推奨する。

## 出力

- `run_output/refinement_targets/targets.traj` と `targets.json`：振動解析または精密化の対象構造、座標ハッシュ、対応CSV行、電子状態、熱補正、温度、低レベル計算方法。
- 同一ジョブのE：`run_output/energy_refinement/` にDFT結果と設定を保存し、元の結果CSVの対応行に従来の `energy_refine` / `G_refine` 列を追記する。構造自体は変更しない。
- 別ジョブのSPC/ER：入力成果物をジョブ内にコピーし、`evaluated.traj`、`result.csv`、設定と出典を保存する。Tauriの付加情報指定時は `observables.extxyz` と成分別の集計列を保存する。通常の成果物整理でCSVはTablesへ移動する。
- ERでは同一構造・電荷・スピンの熱補正のみ再利用する。一致しない、重複して曖昧、または旧ジョブに補正の対応記録がない場合、DFTエネルギーのみ出力する。元の `refinement_targets/targets.traj` を選ぶと振動解析の構造との対応を厳密に保持できる。
- ΔEは同じ原子配列の系列で第1フレームを参照する。ALPBと真空の差を同条件の誤差として出力しない。Tauri固有の付加情報は既存の取得APIを使用し、DFTの付加情報は既存のpopulation exporterを利用する。OrbMol latent chargeは未実装。
- PET-OMolは中性一重項・真空のみ。Tauriモデル重みの非商用制限は従来どおり。

## 実機確認

1. Tauri-LまたはOrbMol-v2の短いワークフローをE付きで実行し、ジョブIDが1つのままでMLIP→DFTに移行すること、`refinement_targets`、精密化CSV、HL//LLの熱補正統合を確認する。
2. EとCross-backendを同時指定し、Primary完了後にSPCが1件だけ追加されることを確認する。対象がない場合は明示的にスキップされる。
3. ResultsからTauri SPC、PySCF ERを追加し、元ジョブのファイルが変化しないこと、Source列と結果比較が機能することを確認する。熱補正のない構造ではGを生成しないことも確認する。
4. MLIP実行中、DFT精密化中のStopを試し、プロセス停止確認後にのみ次のGPUジョブが始まることを確認する。nvidia-smiで使用前後のVRAM水準を確認する。起動ジャーナルにPIDが残らない異常中断時は自動再起動せずキューが保持されるので、GPUプロセスの停止を確認してから運用者が復旧する。
5. 旧ジョブ、JSON投入、MF-SCANの互換経路を確認する。任意の軽量本体は通常構成の検証後に試す。

## 検証範囲

133件のCPUテスト（既存124件＋新規9件）とPython構文チェック。Worker振り分け、停止確認後のDFT引き渡しと重複起動防止、熱補正の座標対応、CSVの行対応、自動追加ジョブの入力スナップショットをテストした。既存テストは意図的なv3契約・振り分け変更に合わせて更新した。Docker/GPU/PostgreSQL/Streamlitの統合実機テスト、実際のASE/MLIP推論やDFT数値結果の検証は未実施。SPC/ERの結果は個別の成果物として出力する。全モデルの付加情報を1つのChemiScopeデータセットへ自動統合する機能は対象外。Phase 4（DPA4等）と、IRC自動結合・収束条件変更などの小規模改善も対象外。
