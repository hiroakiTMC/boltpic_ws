# bolt_picking_manipulation

オンハンドカメラの YOLO 検出結果をロボット座標へ変換し、ボルトを 1 本ずつ把持して置き場所へ運ぶパッケージ。
処理は「YOLO 検出 → 把持姿勢の計算 → ピッキング」の順に行う。

## ノード

| ノード | 役割 | 入力 | 出力 |
| :--- | :--- | :--- | :--- |
| `grasp_pose_estimator` | 検出中心の視線と作業面の交点から把持位置を、マスクの長軸から向きを求める | `/bolt_detector/detections`, `/camera/color/camera_info`, TF | `/grasp_pose_estimator/grasp_candidates`（`vision_msgs/Detection3DArray`, `magician_base_link`, m） |
| `pick_executor` | `START` 入力後、観測 → 選択 → 下降・把持 → 搬送を、作業範囲内のボルトがなくなるまで繰り返す | 把持候補, `/joint_states` | `/PTP_action`, `/dobot_gripper_service` |

### 座標変換（`grasp_pose_estimator`）

1. 画像の撮影時刻における `magician_base_link` → `camera_optical_frame` の TF を取得する。カメラは手先とともに動く。
2. 検出中心の画素を、カメラ内部パラメータで視線ベクトルに変換する。
3. 視線と水平面 `z = work_surface_z_mm + projection_height_mm` の交点を把持位置とする。ワークの高さは固定とみなす。
4. 画像上の長軸角は、軸上の 2 点を同じ平面へ射影してロボット基準の向きに変換する。向きが不明な短いボルトは放射方向（r = 0）で掴む。

カメラは傾けて取り付けているため、単純な XY スケール変換ではなく視線と平面の交点を使う。

### 把持姿勢（`pick_executor`）

- グリッパ中心軸は TCP（link_4 原点）から半径方向に `tool_offset_mm`（60 mm）先にある。TCP の目標はこれを差し引いて求める。
- 指はグリッパ Y 方向に閉じる。グリッパの向き `j1 + r` がボルト長軸に一致するように `r` を決める（180° 対称で回転量が最小になる側）。
- 指先が作業面から `grasp_tip_height_mm` の高さに来るように下降する（TCP から指先まで `finger_tip_offset_z_mm` = 82.5 mm）。
- 候補は次の手順で選ぶ。
  - 作業範囲（ケース内）の外の検出は無視する。置いたボルトや指の誤検出もこれで除かれる。
  - 到達できる半径の外にあるもの、開いた指（四隅）が壁にかかるものは除外する。
  - 壁際のボルトは、把持点を指の開閉方向へ最大 `max_grasp_shift_mm` ずらして掴む。
  - 隣のボルトから離れた候補を優先し、その中で信頼度が最も高いものを選ぶ。
- 閉じた指が `min_grasped_jaw_opening_mm` 以上開いたまま止まっていれば、把持成功とみなす。失敗した場合は再観測し、連続で失敗したら停止する。

## 実行手順（シミュレータ）

指先を作業面まで下ろせるのは、グリッパ中心がロボットから約 208〜335 mm の範囲に限られる（関節制限による）。
そのため、ケースを奥に置く把持用のスポーン設定 `bolt_spawner_pick.yaml` を使う。

```bash
# 端末 1: シミュレータ（ケース中心 x = 0.26 m）
ros2 launch bolt_picking_sim dobot_sim.launch.py \
  spawner_config:="$(ros2 pkg prefix bolt_picking_sim)/share/bolt_picking_sim/config/bolt_spawner_pick.yaml"

# 端末 2: YOLO 検出
ros2 launch bolt_picking_vision bolt_detector.launch.py use_sim_time:=true

# 端末 3: 把持姿勢推定
ros2 launch bolt_picking_manipulation grasp_pose_estimator.launch.py

# 端末 4: ピッキング実行（START と入力して開始）
ros2 run bolt_picking_manipulation pick_executor --ros-args \
  --params-file "$PWD/src/bolt_picking_manipulation/config/pick_executor.yaml"
```

候補は `ros2 topic echo /grasp_pose_estimator/grasp_candidates` で確認できる。

## 実機での手順

実機用のノードと設定は次のとおり。

| 種類 | 名前 | 内容 |
| :--- | :--- | :--- |
| ノード | `camera_tf_publisher` | `/dobot_TCP` から `magician_base_link → onhand_link_4 → onhand_camera_optical_frame` の TF を配信する |
| ノード | `camera_extrinsic_calibration` | チェッカーボード（マス 25 mm）を撮影し、写っている部分の格子を検出する。その四隅の角（A〜D）のうち 2 か所以上に指先で触れた位置と対応付けて、カメラの取付姿勢を求める。ボード全体が画角に入らなくてもよい |
| 設定 | `camera_tf_real.yaml`, `grasp_pose_estimator_real.yaml`, `pick_executor_real.yaml` | 実機用の設定。`【要実測】` の項目を実測値に置き換える |

`pick_executor_real.yaml` の動作:

- 開始時に `REAL` の入力を求める。
- 把持の成否は、次の観測で元の位置にボルトが残っていないかで判定する（`grasp_check_mode: vision`）。
- 最初は把持せず、対象の真上 20 mm で止まる確認モード（`hover_only: true`）になっている。

```bash
# 1. Dobot と RealSense を起動（magician_ros2 の手順と bolt_picking_vision の realsense_camera.launch.py）
# 2. 高さと寸法を実測し、yaml の【要実測】を設定する（work_surface_z_mm は 2 つの yaml で同じ値）
# 3. カメラ取付姿勢の校正（結果を camera_tf_real.yaml へ保存）
#    ボードが広く写る姿勢で撮影 → 表示された A〜D のうち届く角に指先で触れる → ケースの底に触れて作業面の高さを測る
#    マスの大きさが異なる場合は -p square_size_mm:= で指定する
ros2 run bolt_picking_manipulation camera_extrinsic_calibration --ros-args \
  -p output_path:="$PWD/src/bolt_picking_manipulation/config/camera_tf_real.yaml"
# 4. 検出・TF・把持姿勢推定
ros2 launch bolt_picking_vision bolt_detector.launch.py use_sim_time:=false
ros2 launch bolt_picking_manipulation grasp_pose_estimator_real.launch.py
# 5. 確認モードで真上に止まる位置を確認し、問題なければ hover_only: false にして把持する
ros2 run bolt_picking_manipulation pick_executor --ros-args \
  --params-file "$PWD/src/bolt_picking_manipulation/config/pick_executor_real.yaml"
```

## 安全上の注意・制限

- `require_simulator: true`（既定）の間は、移動 Action の提供元が `dobot_sim_controller` だけでなければ動作しない。また `use_sim_time:=true` が必要である。
- ボルト未検出、可動範囲外、把持できないボルトの残存、Action や Service のタイムアウトが起きた場合は、エラーを出力して停止する。
- 実機で使う場合は、次の確認と変更が必要である。
  - 作業面の高さ、`tool_offset_mm`、`finger_tip_offset_z_mm`、`grip_axis_offset_deg`、置き場所、作業範囲を実測値に合わせる。
  - 実機の TF（`camera_optical_frame`）を用意する。
  - `require_simulator` を変更する前に、低速で十分に確認する。
- YOLOE の信頼度は低い（0.03〜0.3）。誤検出は範囲判定で除いているが、追加学習で改善できる。

## 検証結果（シミュレータ、隔離環境）

| シード | 結果 |
| :--- | :--- |
| 3 | 5 本すべてを把持して置き場所へ搬送し、正常終了 |
| 7 | 5 本すべてを把持して置き場所へ搬送し、正常終了（壁際の 1 本は把持点をずらして把持） |

推定した把持位置は、正解位置と約 1〜2 mm、向きは数度以内で一致した。
