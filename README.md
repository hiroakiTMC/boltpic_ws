# boltpic_ws

Dobot Magician とオンハンドカメラ・YOLO を用いたボルトピッキングロボットの ROS 2 ワークスペースです。
Gazebo シミュレータ上での開発・検証を行ったのち、実機で評価・テストを行います。

## 動作環境

- OS: Ubuntu 22.04
- ROS 2: Humble
- 言語: Python 3.10

現行コードは Jazzy / Gazebo Harmonic 向けに作成されており、Humble 対応は未完了です。一環境で YOLO 検出画像の保存・配信を確認していますが、Gazebo Fortress との互換性や実機での動作は引き続き検証が必要です。詳細は [AGENTS.md](AGENTS.md) を参照してください。

## ディレクトリ構成

```text
boltpic_ws/
├── AGENTS.md
├── README.md
├── dependencies.repos      # 外部依存リポジトリ定義（vcstool）
└── src/
    ├── bolt_picking_sim/     # Gazebo シミュレーションパッケージ（自作）
    ├── bolt_picking_vision/  # カメラ取得・YOLO 検出・3D 位置推定パッケージ（自作）
    ├── bolt_picking_control/ # ピッキング制御パッケージ（自作）
    └── magician_ros2/        # Dobot Magician パッケージ（vcs import で取得）
```

## セットアップ

### 1. リポジトリのクローンと外部パッケージの取得

外部依存パッケージは [`vcstool`](https://github.com/dirk-thomas/vcstool) を用いて管理しています。

```bash
git clone https://github.com/DaiGuard/boltpic_ws.git
cd boltpic_ws
vcs import src < dependencies.repos
```

> `vcstool` が未インストールの場合は以下で導入してください。
> ```bash
> sudo apt update && sudo apt install -y python3-vcstool
> ```

### 2. 依存関係の導入

ROS 2 Humble を導入したうえで、必要な Gazebo・カメラ関連パッケージなどを導入します。詳細は [AGENTS.md](AGENTS.md) を参照してください。

```bash
sudo apt update
sudo apt install -y \
  python3-pip \
  python3-wheel \
  ros-humble-cv-bridge \
  ros-humble-realsense2-camera \
  ros-humble-realsense2-description \
  ros-humble-ros-gz \
  ros-humble-vision-msgs \
  ros-humble-xacro
```

YOLOE の Python 依存関係と CLIP の導入手順は [AGENTS.md](AGENTS.md) を参照してください。一環境で CLIP のインポートと Humble での検出画像の保存・配信を確認しています。

### 3. 環境読み込みとビルド

新しいターミナルで ROS 2 を読み込み、ビルドが成功してからワークスペースを読み込みます。

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

## 実行例（Gazebo シミュレーション）

現在のワールドと設定は Gazebo Harmonic 向けのため、Humble 標準の Fortress では対応・検証が必要です。

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch bolt_picking_sim dobot_sim.launch.py use_rviz:=true
```

RViz2 のみを別ターミナルから起動する場合（シミュレーション実行中・実機接続・URDF 単体確認）：

```bash
# シミュレーション実行中の RViz2 接続
ros2 launch bolt_picking_sim rviz.launch.py use_sim_time:=true

# 実機環境での RViz2 接続
ros2 launch bolt_picking_sim rviz.launch.py use_sim_time:=false

# Gazebo・実機なしで URDF とカメラ配置を確認
ros2 launch bolt_picking_sim rviz.launch.py \
  launch_robot_description:=true \
  use_joint_state_publisher_gui:=true
```

## 実機（Dobot Magician + RealSense D435）での実行手順

> **注意**: 実機でのボルトピッキング一連動作は引き続き検証が必要です。初回はロボット周囲に障害物がないことを確認し、ホーミングおよび単体動作確認から順に進めてください。  
> 現行の `docker-compose.yml` には USB デバイスのパススルー設定が含まれていないため、実機実行はネイティブの Ubuntu 22.04 / ROS 2 Humble 環境を推奨します。

### 1. 実機制御用の追加依存パッケージ導入

基本セットアップに加えて、`magician_ros2` が実機通信・軌道検証・診断に必要とするパッケージを導入します。

```bash
sudo apt update
sudo apt install -y \
  python3-pykdl \
  ros-humble-diagnostic-aggregator \
  ros-humble-rqt-robot-monitor \
  ros-humble-tf-transformations
```

```bash
/usr/bin/python3 -m pip install --user pyserial transforms3d pybullet
```

> `src/magician_ros2/requirements.txt` をそのまま `pip install -r` で実行すると、`numpy` や `setuptools` がダウングレードされ YOLOE / `colcon` と競合するため、上記のように必要なパッケージのみ個別に導入してください。

### 2. ハードウェア接続とシリアルポート権限設定

1. **初回のみ**: シリアルポートへのアクセス権限を付与するため、ユーザーを `dialout` グループに追加し、再ログイン（または再起動）します。
   ```bash
   sudo usermod -aG dialout "$USER"
   ```
2. Dobot Magician と PC を USB ケーブルで接続し、Dobot 本体の電源を入れます。
3. オンハンドカメラ（RealSense D435）を PC の USB 3.0 ポートへ接続します。
4. Dobot が認識されていることを確認します（`magician_ros2` の起動スクリプトは `Silicon Labs CP210x UART Bridge` の検出と `/dev/ttyUSB0` の接続を前提としています）。
   ```bash
   lsusb | grep "Silicon Labs CP210x UART Bridge"
   ls -l /dev/ttyUSB0
   ```

### 3. Dobot Magician 実機制御スタックとロボット TF の起動（ターミナル 1）

装着しているツールに合わせて環境変数 `MAGICIAN_TOOL` を設定し（2 指グリッパの場合は `gripper`、延長グリッパの場合は `extended_gripper`）、実機制御スタックとロボット・カメラ接続用 `robot_state_publisher` をまとめて起動します（RViz2 も同時に起動する場合は `use_rviz:=true` を指定します）。

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
export MAGICIAN_TOOL=gripper
ros2 launch bolt_picking_sim dobot_real.launch.py
```

起動シーケンスには約 18 秒かかります。ログに `Dobot Magician control stack has been launched correctly` と表示されるまで待ってください。

> `dobot_bringup` の `dobot_magician_control_system.launch.py` を単独起動する場合は、別ターミナルで `ros2 launch bolt_picking_sim dobot_real_tf.launch.py` を起動してロボットおよびカメラ接続 TF を配信してください。

### 4. ホーミング（電源投入後に必須）と単体動作確認（ターミナル 2）

電源投入直後はエンコーダの基準位置が未確定のため、他の制御ノードを動かす前に必ずホーミングを実行します。

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash

# ホーミング実行（必須）
ros2 service call /dobot_homing_service dobot_msgs/srv/ExecuteHomingProcedure
```

必要に応じて、ピッキング制御を始める前に実機の単体動作を確認できます。

```bash
# （任意）アラーム・状態診断ビューアの起動
rqt -s rqt_robot_monitor

# （任意）グリッパ開閉テスト（gripper_state: 'open' または 'close'）
ros2 service call /dobot_gripper_service dobot_msgs/srv/GripperControl \
  "{gripper_state: 'open', keep_compressor_running: false}"

# （任意）単発移動テスト（target_pose は [x_mm, y_mm, z_mm, r_deg]）
ros2 action send_goal /PTP_action dobot_msgs/action/PointToPoint \
  "{motion_type: 1, target_pose: [200.0, 0.0, 100.0, 0.0], velocity_ratio: 0.3, acceleration_ratio: 0.3}" \
  --feedback

# （任意）実行中の移動ゴールをキャンセル
ros2 service call /PTP_action/_action/cancel_goal action_msgs/srv/CancelGoal

# （任意）GUI での手動操作パネル（※自動ピッキングノードとは併用しないこと）
rqt -s dobot_control_panel
```

### 5. 撮影位置への単発移動（ピッキングなし）

実機制御スタックの起動とホーミングが完了した後、ピッキングノードが起動していない状態で別ターミナルから次を実行します。ピッキングやグリッパ制御は行わず、撮影姿勢への移動完了後に終了します。移動目標は `bolt_picker_params.yaml` の `capture.*` 設定を使用します。

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch bolt_picking_control move_to_capture.launch.py
```

ロボット周囲を安全な状態にし、他のノードから同時に移動指令を送っていないことを確認してから実行してください。

### 6. ボルトピッキングノード群の起動（実機）

角度付きボックスを使用する場合は、[yolo_params.yaml](src/bolt_picking_vision/config/yolo_params.yaml)
の `yolo.model_path` に OBB 学習済みモデルを指定してください。通常の検出モデルは使用できません。
推定したボルト長軸をピック時の R 軸に反映するには、
[bolt_picker_params.yaml](src/bolt_picking_control/config/bolt_picker_params.yaml) の
`pick.use_detected_angle` を `true` にします。初期値は `false` で、従来の `pick.r_deg` を使います。
`pick.angle_offset_deg` はグリッパの取付角補正です。
R 軸の指令規約・符号・取付角は実機で未検証のため、有効化する前に安全な高さで低速・単発の確認を行ってください。
OBB には 180 度の向きの曖昧さがあり、ボルトの頭側と先端側は区別できません。

ロボット底面と同じ高さの作業面にボルトケースおよび 3 個の ArUco マーカ（`DICT_4X4_50`、ID: `0, 1, 2`、黒枠 1 辺 `25mm`）を配置し、それぞれ別のターミナルで `source /opt/ros/humble/setup.bash` および `source install/setup.bash` を実行したうえで起動します。実機では各ノードに **`use_sim_time:=false`** を指定してください。

```bash
# ターミナル 2: 実機 RealSense D435 カメラ起動（/camera/color/* と camera_link 以下の静的 TF を配信）
ros2 launch bolt_picking_vision realsense_camera.launch.py
```

カメラ起動後、任意でロボット座標系から RealSense 光学フレームまでの TF が接続されていることを確認できます。

```bash
# （任意）ロボットベース -> RealSense RGB 光学フレームの TF 接続確認
ros2 run tf2_ros tf2_echo magician_root_link camera_color_optical_frame
```

```bash
# ターミナル 3: YOLO ボルト検出ノード起動
ros2 launch bolt_picking_vision bolt_detector.launch.py use_sim_time:=false
```

```bash
# ターミナル 4: ArUco 3 点平面推定・ボルト 3D 位置推定ノード起動
ros2 launch bolt_picking_vision bolt_pose_estimator.launch.py use_sim_time:=false
```

```bash
# ターミナル 5: ピッキング制御ノード起動（安全のため初回は auto_start:=false を推奨）
ros2 launch bolt_picking_control bolt_picker.launch.py \
  use_sim_time:=false \
  auto_start:=false
```

検出・推定結果（`/bolt_detector/debug_image`、`/bolt_pose_estimator/debug_image`、`/bolt_pose_estimator/bolt_poses` など）に異常がないことを確認したうえで、サービス呼び出しによりピッキングを開始・停止します。

```bash
# 連続ピッキング開始
ros2 service call /start_picking std_srvs/srv/Trigger "{}"

# 連続ピッキング停止（緊急・手動停止）
ros2 service call /stop_picking std_srvs/srv/Trigger "{}"
```

### 7. 実機実行前の確認・調整ポイント

- **ロボットモデルとカメラの TF 接続と取付微調整**: `dobot_real.launch.py`（および単体の `dobot_real_tf.launch.py`）は、`dobot_magician_camera.urdf.xacro` を `use_mimic:=true use_realsense_driver:=true` で展開した `robot_state_publisher` を起動します。これにより `dobot_state_updater` が配信する 5 関節の `/joint_states` から平行リンク（`magician_joint_mimic_1` / `magician_joint_mimic_2`）を含めた `magician_root_link` → `magician_link_4` → `camera_mount_link` → `camera_link`（D435 Depth/Left IR 原点）の TF が配信され、`realsense2_camera` が配信する `camera_link` → `camera_color_frame` → `camera_color_optical_frame` と接続されます。実機のカメラブラケット取付位置に微差がある場合は、`dobot_real.launch.py` の引数（`camera_x_m`, `camera_y_m`, `camera_z_m`, `camera_pitch_rad` 等）で調整し、`ros2 run tf2_ros tf2_echo magician_root_link camera_color_optical_frame` で確認してください。
- **ツールオフセット・ピッキング高さ・プレース位置**: 実機のグリッパ治具やケース厚みに合わせて、[bolt_picker_params.yaml](src/bolt_picking_control/config/bolt_picker_params.yaml)（`robot.tool_radial_offset_m`, `robot.tool_z_offset_m`, `pick.fixed_pick_z_m`, `place.*`, `gripper.keep_compressor_running`）および [aruco_plane_params.yaml](src/bolt_picking_vision/config/aruco_plane_params.yaml)（`plane.plane_height_offset_m`, `pick.fixed_pick_z_m`）を確認・調整してください。なお `dobot_magician_control_system.launch.py` は起動時に `set_tool_null` でファームウェア側のエンドエフェクタオフセットを `(0, 0, 0)` に初期化します。

## Docker を使った動作テスト（Ubuntu 22.04 / ROS 2 Humble + GUI 共有）

Ubuntu 24.04 などのホスト環境から Ubuntu 22.04 / ROS 2 Humble 環境でのビルド・単体テスト・Gazebo 等の GUI 実行を行うための Docker 環境を用意しています。
ホスト側の `src/` と `outputs/` のみをコンテナ内（`/ws/src`, `/ws/outputs`）へマウントし、`build/`・`install/`・`log/` は Docker 名前付きボリュームへ分離されるため、ホスト側のビルド成果物と干渉しません。

### 1. イメージのビルド

```bash
./docker/run.sh build
```

### 2. コンテナの起動（ホスト GUI 共有）

NVIDIA Container Runtime が有効なホストでは GPU 描画設定（`docker/compose.nvidia.yml`）を自動で適用し、`xhost +local:docker` によりホスト画面への GUI 共有を有効化します。

```bash
./docker/run.sh up
```

> NVIDIA GPU を使わない場合は `./docker/run.sh --no-gpu up` を指定してください。

### 3. コンテナ内でのビルド・単体テスト

```bash
./docker/run.sh build-ws
./docker/run.sh test
```

### 4. コンテナへ接続して Gazebo / YOLO を実行

複数ターミナルから `./docker/run.sh shell` で同じコンテナへ接続できます。

```bash
# ターミナル 1: Gazebo シミュレータ
./docker/run.sh shell
source /ws/install/setup.bash
ros2 launch bolt_picking_sim dobot_sim.launch.py

# ターミナル 2: YOLO ボルト検出ノード（別ターミナルで実行）
./docker/run.sh shell
source /ws/install/setup.bash
ros2 launch bolt_picking_vision bolt_detector.launch.py \
  use_sim_time:=true \
  save_detection_image:=true \
  save_image_path:="/ws/outputs/bolt_detection_result.png"
```

### 5. コンテナの停止・クリーンアップ

```bash
./docker/run.sh down          # コンテナのみ停止（ビルドキャッシュ保持）
./docker/run.sh down --clean  # ビルド用ボリュームも含めて削除
```
