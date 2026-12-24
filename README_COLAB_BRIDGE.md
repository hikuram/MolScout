# MolScout Colab 連携 － Phase 6.3

## Phase 6.2 からの更新

GUI、Colab Notebook、使用するローカルWorkerとDispatcherを同じ版にそろえてください。既存のセッション、ジョブID、結果フォルダはそのまま利用できます。初回起動時にPostgreSQLにセッション別の採番テーブルが追加されます。Phase 6.2 からの更新で同期フォルダの形式は変わりません。

## 旧版からの切り替え

1. 旧GUIと旧Runnerで待機中・実行中の依頼を終え、結果を取り込みます。未回収データがあるときは同期フォルダを保管してください。旧形式のフォルダを新形式に自動変換する機能はありません。
2. 旧Runnerを止め、GUIとNotebookを同じ版に更新します。既存のローカル `data/` と PostgreSQL ボリュームはそのまま利用します。今回のZIPには設定変更を適用済みです。
3. 配布ZIP `MolScout-colab-phase6.3.zip` を展開せず、Google Drive の `MyDrive/MolScout_Colab/` 直下にも置きます。名前や保存先を変更する場合はNotebookの `SOURCE_ZIP` と `DRIVE_ROOT` を合わせます。計算対象を含むローカル作業ディレクトリ全体のアップロードは不要です。
4. GUI側では、同じフォルダを読み書きできるローカルパスとしてマウントします。同期の完了を確認してください。Colab専用構成の例を示します。

```bash
export MOLSCOUT_COLAB_DIR="/path/to/Drive/MolScout_Colab"
docker compose -f compose.colab-only.yaml up -d --build
```

オンプレとの選択式は `MOLSCOUT_COLAB_MODE=optional docker compose up -d --build` で起動し、サイドバーでColab連携を有効にします。ローカル限定は `MOLSCOUT_COLAB_MODE=off` を指定します。

5. Colabで [molscout_colab_worker.ipynb](colab/molscout_colab_worker.ipynb) を開き、GPUランタイムでセルを順に実行します。1つの同期フォルダにつきRunnerは1つです。セル2で使用ソースのSHA-256を表示します。Gitを利用する場合は `REPO_BRANCH` にこの変更を含むブランチまたはタグを明示します。旧版の `Drive/scripts/colab_runner.py` は使いません。
6. 初回は依存環境を構築します。既存キャッシュを復元できない場合は `REBUILD_ENV=True` で再構築します。環境確認セルを通過したらRunnerを起動します。既定は継続監視です。`RUN_ONCE=True` では起動時点で転送済みの依頼を確認し、途中の依頼は次回に残します。

## 実機確認の順序

| 操作 | 確認点 |
|---|---|
| 小さな系でOrbMol計算 | QueueにColabと表示され、待機、実行、完了と遷移。ResultsとChemiscopeで同じジョブを開ける |
| PySCF設定の変更・保存、単点評価 | 軽量GUIでは設定の形式を確認。Colabで使用するプロファイルのXC・基底関数・SMDを確認して計算開始 |
| OrbMolからPySCFへの精密化 | stdoutのprimary終了後にrefinementが始まり、同じジョブに結果が戻る。GPUメモリ解放は実機で確認 |
| MF-SCAN、TS最適化＋IRC＋振動解析 | 構造・トラジェクトリ・ログの欠落がないこと。虚振動の方向とIRCの接続先を確認 |
| 固定原子ありの振動解析 | 指定原子が変位しないこと。部分Hessianの振動数と電子エネルギーを保存し、自由分子のTS自動判定・熱化学補正は保留 |
| 同じ結果の再同期 | 親ジョブの重複取り込みや追加評価の二重投入がないこと |
| テスト用ジョブの実行中にランタイムを終了 | 10分経過後に同期し、該当セッションのQueueで手動再投入を確認 |

## 同期と復旧

- 対応する計算は OrbMol v1/v2、OrbMol＋ALPB、PySCF、PySCF High、MF-SCAN です。ALPBにはtbliteを使用します。Colab連携中はTauri、PET、HyFFを候補から外します。複数Primaryはオンプレで使用します。
- GUIは全依頼を事前に検証し、`queue/pending/` に入力ZIPと `COLAB_INPUT.json` を発行します。転送時のI/O障害で一部が発行済みの場合は、そのジョブIDをエラーに表示します。発行済みの分は再送しないでください。
- Runnerは入力のサイズ・SHA-256・IDを確認し、`queue/running/` に移して計算します。約15秒ごとに更新時刻とログを同期します。旧依頼が復活しても再計算しないよう `queue/.claims/` に小さな処理記録を残します。
- 結果は `queue/done/` または `queue/failed/` の `result.zip` と `COLAB_READY.json` です。Queue、Results、Chemiscope、Dataを開いたとき、またはサイドバーで同期したときに取り込みます。同期中は結果と入力が一時的に両方表示されます。転送途中、依頼ID不一致、出力検証エラーの結果はDriveに残ります。計算自体が失敗した場合も、取り込んだログはResultsから参照できます。
- 10分間更新が届かなければ、対象セッションを選んでQueueを開きます。通信遅延でも警告が出るため、旧ランタイムの停止と結果転送の有無を確認してください。確認欄にチェックし「中断したColabジョブを再投入」を押すと、同じジョブのローカル入力から新しい依頼IDで最初から計算します。実行中の続きから再開する機能はありません。
- 古い依頼の結果は新しい計算に混ぜません。同期先の変更や旧版との混在で保留になった場合、結果を手動で消す前に、ローカルの結果・ログと依頼IDを照合してください。同期フォルダには信頼する利用者だけが書き込めるようにしてください。
