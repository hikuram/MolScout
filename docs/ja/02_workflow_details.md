# Workflow Details: MolScout

[English](../02_workflow_details.md)

MolScout は、明示的な workflow flags に基づいて reaction-path generation と後続の molecular analysis を制御します。app wrapper が job ごとに flags を設定し、`core/molscout.py` が選択された stage を実行します。

## 1. Initial path search

initial path stage は、主に `INIT_PATH_SEARCH_ON` と `INIT_PATH_METHOD` で制御します。

- `DMF` は FB-ENM interpolation と DirectMaxFlux optimization により、reactant / product structures から initial path を生成します。
- `NEB` は ASE NEB を用い、final path と optimization history を出力します。
- `SCAN` は指定した bond、angle、dihedral coordinate に沿って constrained optimization を行います。
- `CAT` は user-provided trajectories または coordinate files を連結し、batch-oriented processing に利用します。

SCAN では optional mode として `MF-SCAN` (`SCAN_MF_ON`) を有効化できます。このモードでは各 SCAN 点をまず選択した OrbMol guide で緩和します。guide には必要に応じて ALPB 補正 (`orbmol+alpb`) を有効化できます。その後、DFT anchor step ではその直後に主計算レベル `pyscf` で再最適化します。得られた DFT 構造は次の SCAN 点の初期構造として引き継ぎます。`SCAN_MF_INTERVAL` は中間 anchor の間隔を指定し、最初と最後の SCAN 点は常に anchor です。正本となる `init_path.traj` / `init_path.xyz` には DFT anchor 構造だけを保存し、mixed-fidelity の全実行履歴は `mfscan_trace.csv` に記録します。

生成された path は `init_path.traj` として保存され、必要に応じて coordinate files に変換され、result CSV に要約されます。

## 2. Peak extraction

path が得られた後、MolScout は energy profile を評価し、local maxima を transition-state candidates として抽出します。endpoints と selected frames も保持され、optional optimization、vibrational analysis、plotting に使用できます。

## 3. TS optimization and IRC

有効化されている場合、transition-state optimization は Sella-based routines によって実行します。高対称または線形に近い構造で coordinate-system issue が起きる場合に備え、internal-coordinate setup が不安定なときは Cartesian coordinates に fallback できるようにしています。

`INIT_PATH_SEARCH_ON=False` の入力が1構造で、`TSOPT_ON=True` の場合は、その構造から直接 Sella による TS optimization を行います。収束した構造は `lmax_0_tsopt.xyz` と、1フレームの `optpoints/optpoints.traj` および `optpoints/result_optpoints.csv`（元のフレーム番号0）に保存します。`PICK_OPTPOINTS_ON=False` でも保存し、元の入力と result CSV は別に保持します。単一TSに `OPT_OPTPOINTS_AGAIN_ON` は適用せず、VIB・Refine は最適化後の構造を対象とします。IRC は有効かつTSoptが成功した場合のみ実行します。未収束時は成功扱いのTS座標を保存せず、最適化 trajectory と `*_tsopt_unconverged.xyz` を診断用に残します。2端点のみの入力は、従来どおり内部TS候補とは扱いません。

IRC calculation では `AdaptiveIRC` extension を使用します。step size は動的に調整され、convergence failure により path が不安定になった場合は rollback を用います。

## 4. Vibrational analysis and thermochemistry

vibrational analysis では、selected structures に対して thermal corrections と free-energy terms を計算します。従来の40 cm⁻¹を数値的な選別基準とし、TS指定では絶対値が40 cm⁻¹を超える虚振動が1本、極小構造指定では0本であることを要求します。条件を満たさない場合は警告を出し、熱化学補正（HL//LLのGを含む）は空欄にします。生の振動解析出力と電子エネルギー精密化は維持します。微小な虚振動は警告に記録し、従来どおり正値化とモード選択を行います。40 cm⁻¹は化学的妥当性の保証ではありません。CATでは未最適化構造のTS自動判定を維持し、極小構造最適化を経た構造には極小構造としての判定を適用します。CATはoptpointsの抽出、TSopt、IRCを行いません。

thermochemistry temperature と関連 options は、`core/default_config.py` を編集せずに app job ごとに override できます。

## 5. Energy refinement and export

optional refinement stage では、selected structures をより高精度な settings で評価できます。PySCF-based runs では、選択した backend が対応している場合に molecular orbital information、Mulliken charges、dipole moments、JSON summaries、Molden files を export できます。

## 6. Finalization

run の終了時、MolScout は result CSV を更新し、log と timing information を書き出し、follow-up inspection の候補を記録し、figure が有効な場合は図を生成します。1フレームの系列には反応物基準がないため、反応物基準の相対エネルギー列は空欄にし、有効な絶対値はマーカーで表示します。app は expected output files を検証してから、queued job を complete として扱います。完了表示だけでTSの妥当性を判断せず、最適化や振動解析の警告を確認してください。
