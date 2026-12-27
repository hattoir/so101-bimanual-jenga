# SO-101 Bimanual Autonomous Jenga (MuJoCo Sim-to-Real & Imitation Learning)

2台の **SO-101（Left / Right 合計 12-DoF、`Feetech STS3215` サーボ）** を用いて、**純木目のジェンガタワーからカメラ映像だけで安全なブロックを自律判断し、崩さずに引き抜いて水平面内で 90° 直交回転させ、最上段（6段目）へ3ターン連続で積み上げる** MuJoCo 物理シミュレーション・自律学習・実機移行（Sim-to-Real）プロジェクトです。

![純木目カメラ自律判断による3ターン連続ジェンガ完走の様子](outputs/share_xml/bimanual_jenga_3turn_showcase.png)

---

## 目次

1. [共有用 XML ファイルの置き場所と使い方](#1-共有用-xml-ファイルの置き場所と使い方)
2. [XML データ構造（タグ仕様）](#2-xml-データ構造タグ仕様)
3. [双腕ジェンガのシステム構成と学習成果](#3-双腕ジェンガのシステム構成と学習成果)
4. [ディレクトリ構成](#4-ディレクトリ構成)
5. [セットアップと実行コマンド](#5-セットアップと実行コマンド)
6. [単腕テレオペレーション・LeRobot データ収集コマンド](#6-単腕テレオペレーションlerobot-データ収集コマンド)

---

## 1. 共有用 XML ファイルの置き場所と使い方

学習データ・実機サーボ軌道・MuJoCo 物理ワールドの各 XML ファイルは **`outputs/share_xml/`** および **`sim/SO-ARM100/Simulation/SO101/`** に配置されています。

| ファイルパス | 種類 | 説明・用途 |
|---|---|---|
| **`outputs/share_xml/so101_jenga_training_data.xml`** | 学習データ & 実演軌道 XML | 36時間（6,624ターン）の時間別学習ログ、実機 `STS3215` キャリブレーション情報、および学習済み最良モデルによる3種類の実演ゲーム（フル3手・相手1手後・相手2手後）の全ステップ12軸軌道（`rad` および実機サーボパルス `0..4095`）・カメラ認識確率・7軸評価スコアを収録した標準 XML ファイル。 |
| **`outputs/share_xml/so101_jenga_mujoco_standalone.xml`** | 単体再生 MuJoCo MJCF XML | **外部 STL メッシュ不要（この XML 1ファイルのみで完結）**。PyTorch 等が無い環境でも、MuJoCo ビューアで開くだけで物理空間と学習済み3ターン完走の22キーフレーム姿勢（`<keyframe>`）をそのまま 3D 確認・操作可能。 |
| **`outputs/share_xml/scene_bimanual_jenga_keyframes.xml`** | フルメッシュ＋キーフレーム MJCF XML | SO-101 の実寸 STL メッシュを使った高精細ビジュアル版 MuJoCo XML に、学習済み3ターン完走キーフレーム（22姿勢）を埋め込んだもの（`sim/SO-ARM100/Simulation/SO101/assets/*.stl` を参照）。 |
| **`outputs/share_xml/so101_jenga_xml_share_package.zip`** | 一括配布用 ZIP パッケージ | 上記3種類の XML ファイル、3ターン完走プレビュー画像、および `assets/*.stl` メッシュ一式を1つにまとめた共有用アーカイブ。 |
| **`sim/SO-ARM100/Simulation/SO101/scene_bimanual_jenga.xml`** | 学習用ベース MJCF XML | `scripts/build_jenga_scene.py` によって自動生成される双腕 SO-101 ＋ 5段15本木製ジェンガタワーのベース物理環境 XML。 |

### MuJoCo XML を単体で開いて 3D 確認する方法

Python に `mujoco` パッケージが入っている環境であれば、以下のコマンドだけで即座に 3D ビューアが開きます（右パネルの `Keyframe` スライダーから `t1_r_push` → `t1_done` → `t2_done` → `t3_done` などの学習済み姿勢をロードできます）：

```bash
# STL不要・単体XMLだけで開く場合（どこにコピーしても単体で動作します）
python -m mujoco.viewer --mjcf=outputs/share_xml/so101_jenga_mujoco_standalone.xml

# フルSTLメッシュ版を開く場合（ZIP解凍先、または sim/SO-ARM100/Simulation/SO101/ にコピーして起動）
cp outputs/share_xml/scene_bimanual_jenga_keyframes.xml sim/SO-ARM100/Simulation/SO101/
python -m mujoco.viewer --mjcf=sim/SO-ARM100/Simulation/SO101/scene_bimanual_jenga_keyframes.xml
```

---

## 2. XML データ構造（タグ仕様）

`outputs/share_xml/so101_jenga_training_data.xml` は標準的な XML パーサ（Python `xml.etree.ElementTree`, C++, C#, JavaScript 等）でそのまま読み込めます。

```xml
<SO101BimanualJengaDataset version="2.0" robot="Bimanual_SO101_12DoF" servo="Feetech_STS3215_12bit" simulator="MuJoCo_4.0">
  <!-- 1. 学習全体のメタデータ（関節順: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper） -->
  <Metadata>...</Metadata>

  <!-- 2. 実機 Feetech STS3215 サーボ（12-bit: 0..4095）のキャリブレーション範囲 -->
  <HardwareCalibration arm="so101_follower" encoder_ticks="4096">
    <Joint name="shoulder_pan" servo_id="1" homing_offset="1900" range_min="811" range_max="3143"/>
    ...
  </HardwareCalibration>

  <!-- 3. 36時間（6,624ターン）の時間別学習推移ログ -->
  <TrainingHistoryByHour total_logged_turns="6624">
    <HourBucket hour="35" turns="210" level_max="5" train_step_end="2660544"
                mean_score="89.79" pass_rate_pct="68.1"
                vision_safe_acc_pct="100.0" vision_exact_acc_pct="100.0" mean_center_err_mm="0.47"/>
  </TrainingHistoryByHour>

  <!-- 4. 学習済み最良モデルによる実演ゲーム軌道（フル3手 / 相手1手後 / 相手2手後） -->
  <TrainedPolicyDemonstrations count="3">
    <Game id="1" seed="1" opponent_pre_moves="0" turns_completed="3" all_turns_passed="true">
      <Turn index="1" selected_block="jenga_0_2" selected_slot="0" strict_success="true" total_score="97.8">
        <!-- カメラによる6候補ブロック安全確率・6段目空き枠確率・タワー中心3D推定 -->
        <CameraPerception pred_tower_center_m="0.24012 0.00031 0.06">...</CameraPerception>
        <!-- 7軸物理評価（①右押出 ②塔安定 ③左把持 ④引抜 ⑤双腕安全 ⑥リフト ⑦最上段90°直交積載） -->
        <SevenAxisEvaluation push_poke="12.8" tower_stability="20.0" bilateral_clamp="15.0" ... />
        <!-- ステップごとの12軸関節角 (rad) ＋ 実機 STS3215 パルス値 (0..4095) ＋ ブロック3D座標・Yaw角 -->
        <Trajectory steps="115" fps="30">
          <Step idx="0" time_s="0.0333" phase="r_pre"
                left_qpos_rad="..." right_qpos_rad="..."
                left_ctrl_rad="..." right_ctrl_rad="..."
                left_sts3215_ticks="2005 2210 1890 2885 3048 2810"
                right_sts3215_ticks="1980 2415 2620 895 1024 2659"
                block_xyz_m="0.2641 -0.0002 0.0279" block_yaw_deg="0.12"/>
        </Trajectory>
      </Turn>
    </Game>
  </TrainedPolicyDemonstrations>
</SO101BimanualJengaDataset>
```

---

## 3. 双腕ジェンガのシステム構成と学習成果

### 主な特徴
1. **双腕 12-DoF 役割分担と完全物理コリジョン（透過ゼロ）**
   - **Right Arm（水色）**: 精密プッシュフィンガーにより、上下の段に触れず対象ブロックを背面から `+3.7〜4.2 cm` 水平に押し出します。
   - **Left Arm（黄色）**: トップダウン垂直把持 IK（`shoulder_lift + elbow_flex + wrist_flex = +90°`）で突出部を上から挟んで水平に引き抜き、タワー上空で `wrist_roll` を `+90° → 0°` へ回転させて**ブロックを水平面内で 90° Yaw 回転（5段目の Y軸向きと直交する X軸向きへ変換）**し、6段目の空きスロットへ静かに積載します。
   - 全15本のジェンガに実寸ハードウッド質量（`24g`）・重力（`9.81 m/s²`）・直方体慣性テンソル・木材摩擦を適用し、左右両アームの全リンク・カメラ・爪最先端まで物理コリジョンを設定しています。

2. **色チート完全ゼロの純木目カメラ判断ネットワーク `JengaVisionBrain`**
   - 全15本すべて同じ天然木目色（ガイド枠も非表示）の2視点カメラ（`tower_face`: 1/3段目の穴認識 ＋ `tower_top`: 6段目の空き枠認識、`6ch × 64 × 64`）から、ジェンガの支持ルールに基づく**全6候補の安全手確率マップ（`BCE 6ch`）・6段目3枠の空き状況（`BCE 3ch`）・タワー中心3D位置**を同時推論します。
   - 毎ターン状況が変わる「フル3手連続プレイ」に加え、相手プレイヤーがランダムに1〜2本抜いて上に積んだ「途中盤面」からも即座に安全手を判断して最後まで完走します。

3. **Sim-to-Real ドメインランダマイゼーション**
   - タワー全体のランダム位置ズレ・手積み微小ズレ・全15本の木材摩擦/質量ばらつきに加え、実機 `Feetech STS3215` の **12-bit 磁気エンコーダ量子化（4096段階）** および PDゲイン・ギア摩擦個体差を学習中に適用しています。

### 学習済みチェックポイントと到達精度
- **12軸制御ポリシー**: `outputs/train/bimanual_jenga/policy_best.pt`
- **純木目カメラ視覚判断モデル**: `outputs/train/bimanual_jenga/vision_wood_best.pt`
- **最新ダッシュボード**: `outputs/train/bimanual_jenga/STATUS_DASHBOARD.md`
- **累計学習規模**: 合計 `60.69 時間`（うち純木目・動的マルチターン学習 `36.00 時間` / `3,334 ゲーム` / `6,624 ターン`）
  - カメラ安全手選択正解率: **`100.0%`** ／ 全6マス安全盤面完全一致率: **`100.0%`**
  - カメラからのタワー中心 3D 推定誤差: **`0.43〜0.68 mm`**

---

## 4. ディレクトリ構成

```text
so101-imitation/
├── README.md
├── calibration/
│   ├── robots/so_follower/so101_follower.json       # 実機 Follower キャリブレーション
│   └── teleoperators/so_leader/so101_leader.json    # 実機 Leader キャリブレーション
├── sim/
│   ├── so101_mujoco/
│   │   ├── jenga_env.py                             # 双腕12-DoFジェンガ物理環境・動的盤面解析・IK
│   │   ├── jenga_evaluator.py                       # 7軸物理評価器 (JengaEvaluator)
│   │   ├── env.py                                   # 単腕テーブルトップ MuJoCo 環境
│   │   └── evaluator.py                             # 単腕把持評価器
│   └── SO-ARM100/Simulation/SO101/
│       ├── assets/                                  # SO-101 実寸 STL メッシュ一式
│       └── scene_bimanual_jenga.xml                 # 双腕ジェンガ ベース MJCF シーン
├── scripts/
│   ├── build_jenga_scene.py                         # 双腕ジェンガ MJCF XML 生成スクリプト
│   ├── train_bimanual_jenga.py                      # カメラ判断＋動的マルチターン自律学習 (Online DAgger)
│   ├── export_jenga_xml.py                          # 共有用 XML & キーフレーム MJCF 出力スクリプト
│   ├── deploy_real_bimanual_jenga.py                # 実機 STS3215 パルス変換・スルーレート検証スクリプト
│   └── so101_cli.py                                 # 実機/Sim 統合 CLI (テレオペ・録画・評価)
└── outputs/
    ├── share_xml/                                   # ★ 共有用 XML ファイル・単体再生 MJCF・ZIP パッケージ
    │   ├── so101_jenga_training_data.xml
    │   ├── so101_jenga_mujoco_standalone.xml
    │   ├── scene_bimanual_jenga_keyframes.xml
    │   ├── bimanual_jenga_3turn_showcase.png
    │   └── so101_jenga_xml_share_package.zip
    └── train/bimanual_jenga/                        # ★ 学習済み最良モデル & 学習ダッシュボード
        ├── policy_best.pt
        ├── vision_wood_best.pt
        └── STATUS_DASHBOARD.md
```

---

## 5. セットアップと実行コマンド

### 環境準備（Python 3.12+）
```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install mujoco torch numpy opencv-python
# 実機 SO-101 接続・LeRobot も使う場合:
# .venv/bin/pip install "lerobot[feetech,dataset,training,viz,diffusion]"
```

### 双腕ジェンガのシミュレーション・学習・XML出力
```bash
# 1. 双腕ジェンガの MuJoCo シーン XML を再生成
.venv/bin/python scripts/build_jenga_scene.py

# 2. 学習済みモデルを引き継いで MuJoCo 3D ビューア付きで動的マルチターン自律プレイ＆継続学習
.venv/bin/python scripts/train_bimanual_jenga.py --viewer --hours 12.0

# 3. 共有用 XML ファイル一式 (outputs/share_xml/) を再エクスポート
.venv/bin/python scripts/export_jenga_xml.py

# 4. 実機 SO-101 (STS3215 4096パルス変換 + 角速度保護リミッタ) の Sim-to-Real 互換検証
.venv/bin/python scripts/deploy_real_bimanual_jenga.py --seed 42
```

---

## 6. 単腕テレオペレーション・LeRobot データ収集コマンド

実機 SO-101（Leader: `5AE7044016` / Follower: `5AE7043971` / Wrist Camera: `Innomaker-U20CAM-1080p-S1`）および単腕シミュレーション用の CLI コマンドも同梱しています：

```bash
# 環境ヘルスチェック
.venv/bin/python scripts/check_env.py

# 実機 Leader → MuJoCo シミュレータ Follower のテレオペレーション
.venv/bin/python scripts/so101_cli.py teleop --sim --display --viewer

# 実機 Leader → 実機 Follower のテレオペレーション
.venv/bin/python scripts/so101_cli.py teleop --display
```
