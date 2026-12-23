# MolScout Colab 3-Mode Build & Compact Queue Table UI (v2)

## 主な変更点

### 1. コンテナビルド／起動の 3 パターン対応（`MOLSCOUT_COLAB_MODE`）

| パターン | ビルド・起動コマンド | イメージサイズ感 / 構成 |
| :--- | :--- | :--- |
| **Colab のみ（超軽量・GPU不要）** | `export MOLSCOUT_COLAB_DIR="/path/to/Drive/MolScout_Colab"`<br>`docker compose -f compose.colab-only.yaml up -d --build` | `Dockerfile.colab-ui`（`python:3.12-slim` ベース・CUDA/PyTorch/PySCF/MLIP すべて除外）。`postgres` + `molscout` のみ起動し、ローカルワーカーや GPU 予約なし |
| **選択式（オンプレ＋Colab）** | `export MOLSCOUT_COLAB_DIR="/path/to/Drive/MolScout_Colab"`<br>`MOLSCOUT_COLAB_MODE=optional docker compose up -d --build` | 現行 `Dockerfile`（NGC）。サイドバーに非永続トグルを表示 |
| **オンプレのみ（Colab なし）** | `MOLSCOUT_COLAB_MODE=off docker compose up -d --build` | 現行 `Dockerfile`（NGC）。Colab UI・同期処理・Exec 列をすべて非表示 |

※ ビルド時にイメージへモードを焼き込むことも可能です（`docker build --build-arg MOLSCOUT_COLAB_MODE=off -t molscout .`）。

### 2. サイドバーのコンパクト化
- **選択式（`optional`）OFF 時**：トグル 1 行のみ。
- **ON 時 / `only` 時**：件数 1 行＋同期ボタン 1 行を表示し、普段触らない同期フォルダパス入力欄は `st.expander("Sync folder", expanded=False)` に収納（マウントエラー時のみ自動展開）。

### 3. Queue / Recently Finished のコンパクト表形式化（Streamlit 公式スキル準拠）
- カード展開（`_render_job_row_card`）を廃止し、ネイティブ **`st.dataframe` + `st.column_config`** に統一（1 行 ≈ 35px、5 件で約 213px）。
- `Status` / `Exec (Local/Colab)` / `Method` / `Workflow (I T R V E / CAT / SPC / ER / FIG)` を **`MultiselectColumn` のカラーバッジ**で表示。
- `Results` / `Chemiscope` 遷移は **`ButtonColumn`**（同一タブ即時遷移、未対応バージョンでは **`LinkColumn`** へ自動フォールバック）を採用。
- 実行中・待機中の Colab ジョブも `Shared queue` の同じ表に統合（`Exec = Colab`）。
- Stop / Cancel / 並び替え / Delete ボタンは追加せず一覧性を優先。

## 適用手順

1. リポジトリ直下にこの ZIP を展開し、新規ファイルおよび `app/app_ui/views.py` を配置します（`views.py` に独自変更がある場合は `patches/views_queue_table_and_colab_modes.patch` を `git apply` してください）。
2. 既存ファイル（`Dockerfile`, `compose.yaml`, `app_main.py`, `queue_manager.py`, `badges.py`, `submit.py`, `submit_json.py`, `ja.json`）へ自動パッチを当てます。
   ```bash
   python3 scripts/apply_colab_bridge.py --dry-run
   python3 scripts/apply_colab_bridge.py
   ```
3. 単体テストを実行します。
   ```bash
   python3 -m unittest discover -s tests -p "test_colab_*.py" -v
   # pytest を使う場合: pytest tests/test_colab_ui_and_modes.py tests/test_population_settings.py
   ```
4. お好みのパターン（`compose.colab-only.yaml` または `MOLSCOUT_COLAB_MODE=optional|off`）でコンテナを再ビルド・起動します。
