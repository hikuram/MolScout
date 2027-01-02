# MolScout Colab Multi-MLIP 動的環境切替パッチ

1本の Colab ノートブック（`colab/molscout_colab_worker.ipynb`）のまま、`execution_request.json` の `worker` 種別を見て隔離 Python 3.12 環境を自動切替・オンデマンド構築して実行できるようにする上書きパッチです。

## 含まれるファイル

| ファイル | 変更内容 |
| :--- | :--- |
| `colab/colab_env_manager.py` | **新規**: 4環境（`orbmol_gpu4pyscf` / `tauri` / `upet` / `hyff`）のビルド・Drive `.tar.zst` キャッシュ復元・重みキャッシュ管理・壊れたPythonシンボリックリンク自動修復 |
| `colab/colab_runner.py` | ジョブの `worker` と `deferred_refine` に応じたステージ単位の動的環境切替、オンデマンド構築、セットアップ中ハートビート送信（`stage: "setup_<env>"`）、後段DFT用 `pyscf_config.json` の事前検証 |
| `colab/molscout_colab_worker.ipynb` | 1ノートブック運用に対応（`PRELOAD_ENVS` で既定は `orbmol_gpu4pyscf` のみ高速復元し、他MLIPはオンデマンド準備） |
| `app/app_core/colab_bridge.py` | `COLAB_SUPPORTED_WORKERS` / `COLAB_SUPPORTED_UI_METHODS` に `so3lr-tauri`, `upet-omol`, `hyff-mol-pro` を追加、独立クロスワーカー評価（`CROSS_WORKER_MODEL`）を全対応MLIPで許可 |
| `app/app_core/container_worker.py` | `deferred_refine=True` 時に、GPU4PySCFを持たない `tauri`/`upet`/`hyff` 環境側で `validate_colab_profiles` が誤爆しないよう検証順序を修正 |
| `app/app_core/refinement_runner.py` | Colab での後段 DFT 精密化（`orbmol_gpu4pyscf` 環境）開始時に `pyscf_config.json` を検証・正規化 |
| `app/app_ui/colab_ui.py` | Submit バナーの対応バックエンド表示を更新 |
| `app/app_ui/views.py` | Colab モード時のデフォルト Method フォールバック調整、および **Additional Primary methods（複数MLIP一括投入）** を解禁 |
| `tests/test_colab_bridge.py` | Multi-MLIP エクスポート・異種環境リレー（MLIP Primary → GPU4PySCF Refinement）・オンデマンド構築のCPU回帰テストを追加 |

## 環境マッピングとキャッシュ構成

| `worker`（リクエスト値） | 隔離環境名 | ローカルSSDパス | Drive キャッシュ | モデル重みキャッシュ |
| :--- | :--- | :--- | :--- | :--- |
| `orbmol`, `main`, `legacy`（および後段 DFT 精密化） | `orbmol_gpu4pyscf` | `/opt/molscout_envs/orbmol_gpu4pyscf` | `envs/orbmol_gpu4pyscf.tar.zst`（既存互換） | `cache/huggingface/` |
| `tauri` | `tauri` | `/opt/so3lr/.venv`（`/opt/so3lr` + `/opt/so3lr-revision.txt`） | `envs/tauri.tar.zst` | `/opt/so3lr/so3lr/models/`（アーカイブ同梱） |
| `upet` | `upet` | `/opt/molscout_envs/upet` | `envs/upet.tar.zst` | `cache/upet_models/models/`（`s`/`l` をオンデマンド取得＋SHA-256検証） |
| `hyff` | `hyff` | `/opt/molscout_envs/hyff` | `envs/hyff.tar.zst` | `cache/hyff/`（SHA-256検証） |

## 適用手順

1. オンプレ側の `MolScout-colab/` ディレクトリに、本ZIPを上書き展開してください（ディレクトリ構造は `MolScout-colab/...` で一致しています）。
2. オンプレ側コンテナ（GUI）を再ビルド／再起動してください（bind mount している場合は再起動のみ）。
3. **パッチ適用後の `MolScout-colab/` 全体を新しく ZIP 化**し、Google Drive の `MyDrive/MolScout_Colab/` へ配置してください。
4. 更新済みの `colab/molscout_colab_worker.ipynb` を Google Colab で開き、セル1の `SOURCE_ZIP` を手順3のZIP名に合わせて実行してください。
   * 既存の `envs/orbmol_gpu4pyscf.tar.zst` はそのまま再利用されます（再ビルド不要）。
   * 初めて `so3lr-tauri` / `upet-omol` / `hyff-mol-pro` のジョブを投げると、初回だけ自動で環境構築＆Drive保存が走り（5〜10分程度）、2回目以降は30〜60秒の解凍のみで切り替わります。
   * 事前に全環境を作っておきたい場合は、セル1で `PRELOAD_ENVS = ['orbmol_gpu4pyscf', 'tauri', 'upet', 'hyff']` に変更してセル3・セル4を実行してください。

## テスト実行（オンプレ / ローカルCPU）

```bash
python3 -m unittest tests/test_colab_bridge.py tests/test_colab_ui_and_modes.py
```

## v3 追加機能（アイドル自動切断・Results→Submit 常時導線・優先XYZ）

1. **Colab 連続アイドル検知＋自動ランタイム切断**
   * `colab/colab_runner.py` に `--idle-timeout-minutes` を追加。未処理・同期中の `pending/` が空の連続時間を計測し、しきい値到達時に終了コード `42` で正常終了します。
   * `colab/molscout_colab_worker.ipynb` セル5に `IDLE_TIMEOUT_MINUTES = 20`（`0` で無効）と `AUTO_DISCONNECT_ON_IDLE = True` を追加。終了コード `42` のときのみ `google.colab.runtime.unassign()` を実行します（エラー時は切断せずログを残します）。
2. **Results → Submit 常時導線と「同じ入力を再装填（Reload same inputs）」**
   * 完了済み以外のジョブ（`queued` / `running` / `colab_pending` / `colab_running` / `failed` / `cancelled`）でも Results 下部の Follow-up パネルを常時表示します。
   * Follow-up 先頭にワンクリックの **「同じ入力でSubmitへ」** ボタン、および `Next calculation` リストに **`Reload same inputs`（同じ入力を再装填）** を追加しました。元ジョブの入力ファイル（Reactant+Product / SCAN単体 / 単一構造 / CAT複数）と設定をそのまま Submit へ装填して即遷移します。
3. **Follow-up 全体で優先選択される `.xyz` の統一**
   * デフォルトの候補順を「収束TS (`*_tsopt.xyz`) → IRC端点 (`*_forward/reverse.xyz`) → 最適化構造 (`*_opt.xyz`) → `optpoints.xyz` → 未収束TS (`*_tsopt_unconverged.xyz`) → `init_path.xyz` → その他 `.xyz` → `.traj` → 振動アニメーション (`*_vib_*.xyz`)」に整理し、プリセット別の最適順も適用します。
   * Results の Follow-up 上部に **`Preferred .xyz (shared across follow-up)`（優先選択するXYZ）** を追加。1つ指定すると配下の全フォローアップ種別でその構造が優先選択されます。

## v5 UI・テーマ刷新（Streamlit 標準準拠・Light/Dark ユーザー切替・省スペース化）

1. **テーマの Streamlit 標準化（Light / Dark ユーザー選択対応）**
   * `views.py` の `inject_css()` から背景色・枠色・プライマリボタン色・`stMetric` ボックスシャドウ等のハードコード CSS を撤去し、Streamlit ネイティブの CSS 変数（`var(--background-color)`, `var(--secondary-background-color)`, `var(--text-color)`, `var(--primary-color)`）のみに整理しました。
   * `.streamlit/config.toml` / `app/.streamlit/config.toml` は背景色・`base` を指定しない標準構成とし、ブラウザ右上の Settings → Theme からユーザーが自由に Light / Dark / System を切り替えられます。
   * サイドバーの Monitor を手製 HTML カードから Streamlit 標準の `st.metric(..., border=True, chart_data=..., chart_type="area")`（2×2 グリッド）へ移行しました。
2. **Submit 画面の順序入れ替えと入れ子・縦間延びの整理**
   * `Path / TS` の構成を **`1. Preset & Steps`**（Preset の直下に Steps）→ **`2. Input files`** → **`3. Method Settings`** → **`4. Calculation Parameters / 5. Output Settings / 6. Extra Options`（Form）** に統一しました。
   * `Method Settings` と `Calculation Parameters` にあった二重 `border=True` 入れ子を解消し、`Charge / Multiplicity / Temperature / TBLITE` を横1行5カラムに配置、DMF/NEB 設定とサンプル詳細を折りたたみ（ラベルに現在値表示）にして縦スクロールを大幅に削減しました。
3. **サイドバー「Session Jobs」一覧の列幅最適化（3桁数字 ID 対応）**
   * `sidebar.py` の `_session_jobs_column_config()` で、3桁数字 ID（`001`〜`999`）のセッションでは `Job` 列をコンパクト幅（58px・ピン留め）にし、旧形式の長い ID が混在するセッションでは自動で幅を拡張します。
   * あわせてサイドバーの Session 概要・Target Summary・Share URL をコンパクト化し、一覧性を改善しました。

## v6 高密度レイアウト＆軽量モニター刷新

1. **軽量 2×2 インライン SVG モニター（Option A）**
   * サイドバーの Monitor を重い `st.metric(..., chart_data=...)` 4個から、単一 `st.html` ブロックの 2×2 コンパクト SVG グリッド（`CPU` / `GPU` / `RAM` / `VRAM`、全体高 約135px）へ刷新しました。
   * Streamlit 標準 CSS 変数（`var(--secondary-background-color)` / `var(--text-color)`）を使用するため、5秒ごとの自動更新が極めて軽く、Light / Dark モードにも自動追従します。
2. **Submit 画面の横並び 2 カラム化＆ `6. Extra Options` 解体**
   * `Path / TS` を左右 2 カラムに再構成し、1画面前後で投入ボタンまで収まる密度に調整しました。
     * 左カラム：`1. Preset & Steps`（`Optimize initial structures` / `Extract optimized points` を Steps 直下へ統合）＋ `2. Input files`
     * 右カラム：`3. Method Settings`（`DMF/NEB`・`Module settings` を横並び `st.popover` 化）＋ Form（`4. Calculation Parameters` + `5. Output Settings`、`Save figures` 統合、`Atomic charge`・`Cross-backend ΔE` を横並び `st.popover` 化）
   * `CAT / Batch` 画面も同様に左右 2 カラム＋横並び `st.popover` ツールバーへ統一しました。
3. **アプリ全体の余白圧縮**
   * `inject_css()` で縦ブロック間隔（`gap: 0.45rem`）、枠内パディング、見出し・`hr`・ラベル余白をアプリ全体で引き締めつつ、背景色・文字色の上書きは一切行わない Light / Dark 標準互換を維持しています。

## v7 行間・余白バランス調整＆設定の常時可視化

1. **テキスト行間・余白の自然な回復**
   * キャプション・見出し・チェックボックス・ラベルへの過度な行間／マージン圧縮を撤去し、Streamlit 標準の読みやすい行間を維持しつつ、縦ブロック間隔を `0.72rem`、カード内パディングを `0.85rem 1.0rem` の中間値に調整しました。
2. **DMF / NEB 設定・Module Settings の常時表示**
   * `3. Method Settings`（右カラム上段）に `TBLITE method` / `TBLITE accuracy`（ALPB 有効時）と `DMF` / `NEB` / `SCAN` 設定をインライン常時表示で統合しました。
   * 左カラム下段（`2. Input files` の直下）に **`Module Settings`** カードを常時表示し、`Refine method`（`pyscf_high` / `pyscf`）、`OPT fmax`、`TSOPT fmax`、`Use Sella for optimization`、`Re-optimize optpoints`、`Fixed atoms` を隠さずに確認・変更できるようにしました（左右カラムの高さバランスも揃います）。細かい `SELLA internal` / `IRC dx` のみカード内の `Sella internal & IRC step settings` に収納しています。

## v8 Submit レイアウト整理（2段2カラム・Initial path と Refine method の再配置）

1. **2段2カラム構成（`Path / TS`）**
   * 上段：`1. Preset & Steps`（左）｜`2. Input files`（右）
   * 下段：`Module Settings`（左）｜`3. Method Settings` ＋ Form（`4. Calculation Parameters` / `5. Output Settings`）（右）
2. **項目の再配置**
   * `Initial path method`（DMF / NEB / SCAN）とその設定（`NMOVE` / `DMF convergence` / `UPDATE_TEVAL` 等）を **`Module Settings` の先頭**へ移動しました。
   * `Refine method`（`pyscf_high` / `pyscf`）を **`3. Method Settings` の最後**へ移動しました（`CAT / Batch` 画面でも同様に統一）。
   * 無理な横詰めを避け、`DMF`/`NEB`・`OPT/TSOPT fmax`・`Sella/Re-optimize` は 2 カラム、`UPDATE_TEVAL` / `Fixed atoms` / `Refine method` は単独行で読みやすく配置しています。

## v9 CAT / Batch 画面の 2段2カラム統一

* `CAT / Batch`（`render_concat_submission`）も `Path / TS` と同じ 2 段 2 カラム構成に統一しました。
  * 上段左：`1. Batch processing steps (optional)`／上段右：`2. Input files`（IRC 自動連結・間引きコントロール含む）
  * 下段左：`Module Settings`／下段右：`3. Method Settings`（末尾に `Refine method`）＋ Form（`4. Parameters` / `5. Output Settings`）
* IRC 連結トグル（`{session_id}_irc_chain`）の状態をウィジェット生成前に読み取るようにし、`structure optimization` チェックボックスとの競合（Streamlit のウィジェット生成後状態変更エラー）を防止しています。

## v10 GPU4PySCF 専用環境分離（Plan A）＋ cuTENSOR 確実有効化・CuPy カーネルキャッシュ

1. **`main` ワーカー専用の軽量 `gpu4pyscf` 環境を分離**
   * 単体 `pyscf` / `pyscf_high` および全 MLIP からの後段 DFT 精密化（`deferred_refine`）を、PyTorch 非混載の専用環境 `/opt/molscout_envs/gpu4pyscf`（`envs/gpu4pyscf.tar.zst`）へ分離しました。
   * PyTorch の `--extra-index-url cu126 --index-strategy unsafe-best-match` との干渉を排除し、標準 PyPI から `gpu4pyscf-cuda12x` + `pyscf>=2.13.0` + `cupy-cuda12x` + `cutensor-cu12` を素直に導入します（`orbmol` / `MF-SCAN` 用の `orbmol_gpu4pyscf` 環境でも再ビルド時は同様に PyPI 導入を分離）。
2. **cuTENSOR サイレントフォールバック防止（高速化の要）**
   * ビルド時に `libcutensor.so.2` の `dlopen`（依存する `libcublasLt.so.12` 含む `/usr/local/cuda/lib64` の登録を含む）と `gpu4pyscf.lib.cutensor.contract_engine == 'cutensor'` を実機検証します。
   * wheel で cuTENSOR が効かない場合（CuPy v13 系等）は自動で `python -m cupyx.tools.install_library --cuda 12.x --library cutensor` を実行し、取得物を `<env_dir>/share/cupy_cuda_lib` に格納して `.tar.zst` キャッシュへ同梱します（Colab 再起動後も消失しません）。
   * `CUPY_ACCELERATORS="cutensor,cub,nvmath"` とし、CuPy 13/14 の両方で最適化バックエンドを有効化します。
3. **CuPy JIT カーネルキャッシュのローカルSSD↔Drive 同期**
   * 実行時は高速なローカル SSD（`CUPY_CACHE_DIR`）を使用し、実行前後に `Drive/cache/cupy_cache/` と差分同期することで、Colab 再起動ごとの NVRTC カーネル再コンパイル時間を削減します。

## v11 `gpu4pyscf` 独立環境の CUDA 12 共有ライブラリ自己完結化

* PyTorch 非混載の `gpu4pyscf` 環境に `nvidia-cublas-cu12`（`libcublasLt.so.12` を提供）をはじめとする CUDA 12 ランタイム wheel 群（`cuda-runtime` / `cuda-nvrtc` / `cusolver` / `cusparse` / `cufft` / `curand` / `nvjitlink`）を明示同梱しました。
* `site-packages/nvidia/*/lib` をすべて自動検出して `ldconfig` および `LD_LIBRARY_PATH` に登録するよう拡張し、Colab 側のシステム CUDA 構成に依存せず `libcutensor.so.2` が確実に `dlopen` できるようにしています。
