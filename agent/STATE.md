# STATE — so101-imitation

<!-- 作業のたびに更新する。ここが次のセッションの出発点になる。 -->

_last updated: 2026-11-17 (12h Bimanual Jenga Autonomous Training Completed)_

## Current Goal

Ubuntu 24.04 上での SO-101 単腕・双腕（Bimanual Jenga）MuJoCo シミュレーション環境と自律模倣学習・実機連携を進め、高精度な把持・協調マニピュレーションを実現する。

## Current Architecture

- プロジェクト配置（Ubuntu）: `/home/pakku/.gemini/antigravity/scratch/so101-imitation`（`~/so101-imitation` シンボリックリンク）
- `.venv/`: Python 3.12.3 + PyTorch `2.15.0` + `lerobot 0.7.0` + `mujoco 4.0.1`
- 単腕テーブルトップ環境:
  - `sim/SO-ARM100/Simulation/SO101/scene_tabletop.xml` & `so101_tabletop_robot.xml`
  - `sim/so101_mujoco/env.py` (LeRobot `SimRobot` / `envhub` 互換)
  - `sim/so101_mujoco/evaluator.py` (6軸把持評価 `GraspEvaluator`)
  - `scripts/live_train_sim.py` (単腕 6軸監視リアルタイム学習)
- 双腕 SO-101 ジェンガ (Bimanual Jenga) 環境:
  - `scripts/build_jenga_scene.py` -> `sim/SO-ARM100/Simulation/SO101/scene_bimanual_jenga.xml` (12-DoF 双腕 + 5段15本ジェンガタワー)
  - `sim/so101_mujoco/jenga_env.py` (`BimanualSO101JengaEnv`, 5段階カリキュラム・ドメインランダマイゼーション対応)
  - `sim/so101_mujoco/jenga_evaluator.py` (7軸物理評価 `JengaEvaluator`: ①右押出 ②塔安定 ③左把持 ④引抜 ⑤双腕安全 ⑥リフト ⑦最上段積載)
  - `scripts/train_bimanual_jenga.py` (長時間自律カリキュラム学習 + Online DAgger + 3倍弱点軸サンプリング)

## Completed (12-Hour Overnight Run)

- **12.00 時間（720.1 分）連続自律学習完走**:
  - 総学習ステップ: **`2,159,195 steps`**
  - 総ロールアウト数: **`3,058 エピソード`**（累計厳格合格 `2,162 回`）
  - カリキュラム難易度: **`Level 5 / 5`**（最大難易度：位置摂動 `±13mm`・摩擦ランダム化・関節観測ノイズ付与）へ到達
  - 最終 15 エピソード平均スコア: **`98.7 / 100.0 点`**（厳格合格率 **`93.3%`**）
  - 保存済み成果物:
    - 最良重み: `outputs/train/bimanual_jenga/policy_best.pt`
    - 最新重み: `outputs/train/bimanual_jenga/policy_latest.pt`
    - 1時間ごとのチェックポイント: `outputs/train/bimanual_jenga/checkpoints/hour_01..11_step_*.pt`
    - 全エピソード評価ログ: `outputs/train/bimanual_jenga/training_metrics.jsonl`
    - ダッシュボード: `outputs/train/bimanual_jenga/STATUS_DASHBOARD.md`

## Next Best Actions

1. 学習済み最良モデル (`outputs/train/bimanual_jenga/policy_best.pt`) を用いた MuJoCo 3D ビューアでの推論再生確認 (`python scripts/train_bimanual_jenga.py --viewer`)。
2. 実機 `/dev/ttyACM0`, `/dev/ttyACM1` の権限付与 (`sudo usermod -aG dialout $USER`) と NVIDIA ドライバ有効化 (`sudo ubuntu-drivers install`)。
