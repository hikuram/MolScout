# MolScout Colab Drive Sync Bridge (v1 — OrbMol + GPU4PySCF)

オンプレの MolScout GUI で作成したジョブ（レシピ＋入力構造＋`pyscf_config.json`）を Google Drive 同期フォルダ経由で Google Colab GPU に投げ、計算完了後に自動でオンプレ側の `data/` と PostgreSQL へ取り込むための導入パッケージです。

## 同梱ファイル

- `app/app_core/colab_bridge.py`: Drive 書き出し・取り込み・`COLAB_READY.json` ガード・取り込み後削除
- `app/app_ui/colab_ui.py`: サイドバーの非永続トグル・同期フォルダ設定・Queue表示
- `scripts/apply_colab_bridge.py`: 既存ファイル（`compose.yaml`, `app_main.py`, `queue_manager.py`, `badges.py`, `queue.py`, `submit.py`, `submit_json.py`, `ja.json`）への安全な自動パッチスクリプト
- `tests/test_colab_bridge.py`: 純CPU単体テスト（オンプレ書き出し → Colab ランナー実行 → オンプレ取り込み＆Drive削除のE2E含む）
- `colab/molscout_colab_worker.ipynb`: Google Colab 用ワーカーノートブック（`OrbMol` + `GPU4PySCF`、`uv` 環境の `.tar.zst` キャッシュ対応）
- `colab/colab_runner.py`: ノートブックから呼び出すジョブ実行ランナー

## オンプレ側の導入手順

1. この ZIP の中身を MolScout リポジトリ直下へ展開・上書きコピーします。
2. 変更差分をプレビューします。
   ```bash
   python3 scripts/apply_colab_bridge.py --dry-run
   ```
3. 問題なければ適用します（元ファイルは `.colab_bridge_backup/` へ退避されます）。
   ```bash
   python3 scripts/apply_colab_bridge.py
   ```
4. 単体テストを実行します。
   ```bash
   python3 -m unittest discover -s tests -p "test_colab_bridge.py" -v
   # または pytest tests/test_colab_bridge.py
   ```
5. ホスト側の Google Drive 同期フォルダを環境変数で指定し、`molscout` コンテナを再ビルド・起動します。
   ```bash
   export MOLSCOUT_COLAB_DIR="/path/to/GoogleDrive/MolScout_Colab"
   docker compose up -d --build molscout
   # Podman の場合: podman compose up -d --build molscout
   ```

## Colab 側の準備と実行手順

1. Google Drive に `MyDrive/MolScout_Colab/scripts/` を作成し、同梱の `colab/colab_runner.py` をアップロードします（リポジトリへ push 済みなら不要）。
2. 同梱の `colab/molscout_colab_worker.ipynb` を Google Colab で開き、ランタイムを **GPU（L4 / A100 等）** に設定します。
3. セル 1〜3 を実行します。
   - 初回のみ `uv` で Python 3.12 + PyTorch(cu124) + `orb-models` + `tblite` + `gpu4pyscf-cuda12x` 環境を構築し、`MyDrive/MolScout_Colab/envs/orbmol_gpu4pyscf.tar.zst` に保存します。
   - 2回目以降は `.tar.zst` をローカル SSD へ解凍するだけで約30〜60秒で復帰します。
4. 初回はセル 4（スモークテスト）で OrbMol と GPU4PySCF の CUDA 動作を確認します。
5. セル 5 を実行してワーカーを起動します。

## 普段の使い方

1. オンプレ GUI のサイドバーで **「Colab連携モード」** を ON にします（リロードすると自動で OFF に戻る非永続スイッチです）。
2. `Submit` / `Submit (JSON)` / `Concatenation` / `Follow-up` から `orbmol`、`orbmol+alpb`、`pyscf`、`pyscf_high`、`MF-SCAN` のジョブを通常どおり投入すると、ローカルキューではなく `queue/pending/` へ書き出されます。
3. Colab ワーカーが処理して `queue/done/` へ書き戻します。
4. オンプレ GUI で `Results` / `Chemiscope` / `Queue` を開く（またはサイドバーの **「今すぐColab結果を同期」** を押す）と、自動で `data/` と PostgreSQL へ取り込まれ、Drive 側の完了フォルダは容量節約のため削除されます。
