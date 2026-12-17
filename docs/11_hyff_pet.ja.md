# Phase 6　HyFF-Mol-ProとPET-OMolの検証

## 更新と起動

Phase 4.4～5.1版からの更新では、既存のComposeプロジェクト名、データディレクトリ、DB、環境変数を引き継ぐ。キューを空にしてからデータをバックアップし、以下をプロジェクト直下で実行する。既定のPrimaryはTauri-Lのまま。DB移行は不要。

```bash
mkdir -p data
export MOLSCOUT_HOST_DATA_DIR="$(realpath ./data)"
docker compose --progress plain --profile worker-images build hyff-worker upet-worker
docker compose up -d --build molscout dispatcher postgres
```

HyFFとUPETの依存ライブラリは別イメージに収めた。UPETの再ビルドは診断スクリプトの反映用。初回導入や全Workerを同じソースにそろえる場合は、buildの対象に `orbmol-worker tauri-worker` も加える。以前に確認した各モデルのリビジョン指定を維持する。

HyFFは[上流ソース](https://github.com/Tencent-Hunyuan/Hyra-results/tree/1dda2f365b10283dadb24752941e601a76778c2b/AI4Science/hyff)を固定し、PyTorch 2.7.1のcu128版と組み合わせた。ビルド時に `hyff download mol-pro` で重みを取得し、SHA-256を照合する。ソースZIPに重みは含まない。実行時は他のWorkerと同じくネットワークを切り、ジョブ終了時にコンテナを停止する。

## 6.1　既存構造の追加評価

- Results の Additional calculation で Single-point Evaluation を選び、対象の `.traj` または `.extxyz` と `hyff-mol-pro` を指定する。原子ごとの力を残す場合は Export forces を有効にする。元ジョブの電荷と多重度を使い、座標は固定する。
- Follow-up の Cross-backend evaluation から Queue now でHyFFを選ぶ方法もある。こちらとSubmitの自動予約では力も保存する。予約の対象は通常 `optpoints/optpoints.traj`、非最適化CATでは `init_path.traj`。対象がない場合はResultsから選び直せる。
- 出力は別ジョブの `result.csv` と `evaluated.traj`。フレーム番号は0始まり。`geometry_sha256` と原子順で対応を確認する。エネルギーはeV、力はeV/Å。力を保存するとCSVに各フレームの最大原子力、軌跡に全原子の力が入る。
- 手法間で比較するときは同じフレームを原点とする相対エネルギーを使う。電荷、多重度、溶媒、拘束条件も確認する。溶媒ありDFTと真空中HyFFを比較すると溶媒条件の差も含まれる。固定構造上の最大点からHyFFで最適化したTSの位置や障壁は決められない。

## 6.2　Primary

Submit、追加のPrimary、Concatenation、Follow-up、JSONで利用できる。JSONでは `CALC_TYPE` を `hyff-mol-pro`、`ALPB_SOLVENT` を文字列の `"None"` にする。計算ごとに `CHARGE` と `MULT` を指定する。孤立分子、H～Bi、非周期系が対象。ALPB、MF-SCAN、旧方式の同一プロセス内での比較には対応しない。PySCFによるEnergy Refinementはコンテナ停止確認後に本体側で実行する。

HyFF-Mol-Pro v1.5をFP32で実行する。重みはプロセス内で共有し、ASEの結果キャッシュは経路の各構造で独立させる。HyFFのIRCに限り、Sellaの初期数値Hessianの差分幅 `eta` を `1e-3` とした。NH₃のNEB由来の同一TSから `1e-4` ではIRCの内部反復が収束せず、`1e-3` で両方向が収束したため。経路の刻み、最適化とIRCの収束条件、他手法の設定は変更していない。IRC失敗時に例外のメッセージが空の場合も、例外名をログと `irc_summary.json` に残す。

## 6.3　PET-OMolの電荷と多重度

PET-OMol-S/L v1.0.0とUPET 0.3.1の組み合わせで、モデルの要求入力に `charge` と `spin_multiplicity` があることを確認した。水分子の座標を固定し、電荷だけを変える条件と多重度だけを変える条件を分けて調べた。診断は電子状態の入力と再計算を調べるもので、各状態の化学的妥当性やエネルギーの精度を保証するものではない。

| CPUでの確認項目 | S | L |
| --- | --- | --- |
| reset後、電荷0→+2で応答（ともに一重項） | あり | あり |
| reset後、多重度1→3で応答（ともに中性） | あり | あり |
| 中性一重項に戻したときの再現性 | 一致 | 一致 |
| 座標を変えず電子状態を変更した直後、通常のASE呼び出しとreset後の結果が一致 | 不一致 | 不一致 |

UPET外側のASEキャッシュが電子状態だけの変更を検知せず、前の結果を返した。通常ジョブでは現行の中性一重項制限を維持した。予約したPET評価についても、JSON読込時とWorker振り分け時に制限を確認する。今後の解除には、状態ごとにキャッシュを分離するか明示的に破棄して、電荷・多重度を切り替える往復試験と代表分子の妥当性確認を行う。

## 次の実機確認

まずネットワークなしで以下を実行する。SとLは別プロセスで実行する。

```bash
docker run --rm --network none --gpus all molscout-hyff:local \
  python3 scripts/check_mlip_worker.py --method hyff-mol-pro --variant mol-pro --device cuda
for size in s l
do
  docker run --rm --network none --gpus all molscout-upet:local \
    python3 scripts/check_pet_omol_states.py --size "$size" --device cuda
done
```

PET診断で入力の欠落、再計算後の応答不足、基準状態の再現失敗があれば異常終了する。キャッシュの不一致は別に警告し、JSONの `cache_safe_for_state_changes` に記録する。終了コードだけで制限解除を判断しない。

| 確認順 | 実行内容 | 見るところ |
| --- | --- | --- |
| 1 | 上記の単体試験 | モデル読み込み、力の有限差分、PETのキャッシュ判定 |
| 2 | 既存のDFT経路に対するHyFF追加評価 | フレーム数、原子順、座標、相対エネルギー、力の有限性 |
| 3 | サンプル `002_NH3_ud_inversion` のLite workflow | DMFはNMOVE 8、NEBは5枚で試す。TSの虚振動、IRC両方向の収束と端点対応を確認 |
| 4 | 同じサンプルのFull workflow | `docker ps` と `nvidia-smi` でHyFF停止とGPU解放を確認後、DFTが1回起動し、3構造に結果が反映されるか確認 |
| 5 | PET-OMol-LのTS optimization + IRCとHyFF自動予約 | 1操作でPrimaryが1件、予約分は親の完了後に1件。ID末尾 `-cross` は予約した追加計算。連打・画面再描画・停止後も追跡する |

CPUで公式重みを使用した確認では、水分子の力の1成分は解析値0.260166、中心差分0.260178 eV/Åだった。NH₃反転はDMFとNEBの両方で端点最適化、経路探索、TS最適化、IRC両方向各9ステップ、振動解析を完了した。TSと始点の電子エネルギー差は約4.63 kcal/mol、TSの主な虚振動は約800i cm⁻¹。DMFの3構造は検証時だけCPU用ASEラッパーでPySCF（PBE/STO-3G）に渡し、結果表の更新まで確認した。これらの数値は動作確認用。GPU上の数値一致、コンテナの起動・停止、GPU4PySCFへの切り替えは実機確認が残る。
