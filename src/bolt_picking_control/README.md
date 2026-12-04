# 画像によるボルト位置合わせ（試作）

`visual_alignment` はボルト検出画像を使って、１本のボルト中心を画像上の指定位置へ近づけ、指の向きをボルトの長軸に合わせる実験用ノードです。**下降・把持・持ち上げは行いません。実機では使用しないでください。**

## 処理の流れ

1. `START` の入力後、`/dobot_gripper_service` でグリッパを開きます（`open_gripper`）。閉じた指がボルトを隠して検出できなくなるのを防ぐためです。
2. 目標画素に最も近いボルトを 1 本選び、前後左右へ `calibration_step_mm` ずつ動かします。往復した差分から、画像の動き（画像ヤコビ行列）を校正します。
3. 校正結果を使い、高さと手先角を固定したまま XY を少しずつ動かして、ボルト中心を目標画素へ寄せます。
4. `align_rotation` が有効な場合は、その場で再校正します。そのうえで、検出器が出力した長軸角を作業面上の向きへ変換し、指の向き（グリッパ X 軸）が長軸と平行になるよう手先 r を 1 回回転します。180 度対称なので、可動範囲内で回転量が最小になる向きを選びます。
5. 回転後に XY の誤差を再確認し、必要なら追加で XY を調整します。

## 動作と制限

- カメラは `link_4` に固定されており、手先回転では動きません。そのため回転後に角度を測り直すことはしません（回転した指がマスクに重なり、角度が乱れるため）。
- 長軸角は検出器のセグメンテーションマスクの主軸から求め、`Detection2D.bbox.center.theta`（画像座標系 [rad]、不明時は NaN）として受け取ります。頭部しか見えない短いボルトなど、細長くないマスクは向き不明として中断します。
- カメラが傾いているため、画像ヤコビ行列は位置によって大きく変わります。校正した位置から離れた場所の値を使うと、向きの変換に約 10 度の誤差が出たため、回転の直前に再校正しています。
- 検出のぶれを抑えるため、静止後に `observation_samples` フレームを平均します。移動後の静止は、直近 `settle_time_s` 秒間の関節位置の変動幅（`still_joint_range_rad`）で判定します。
- **対象の追跡:** 最初は信頼度 `min_confidence`（0.10）以上の検出から、目標画素に最も近い 1 本を選びます。その後は、移動量と校正結果から次の画像位置を予測し、その近く（`tracking_radius_px`）に限って `tracking_min_confidence`（0.03）以上の検出も受け入れます。白いボルトは信頼度が 0.05 前後に落ちて検出から外れることがあるためです。そのため検出器 `bolt_picking_vision` の `confidence_threshold` も 0.03 に下げています。
- **見失い:** 検出が途切れたフレームは読み飛ばします。最後に見つけてから `lost_target_timeout_s` 秒見つからない場合に見失いと判断します。XY 追従中に見失った場合は、最後に見えていた位置へ戻り、1 回の移動量を半分にして再試行します（最大 `max_lost_recoveries` 回）。
- **確認用画像:** `rqt_image_view` で `/visual_alignment/debug_image` を表示すると、目標画素（赤い十字）、追跡中のボルト（マゼンタの円）、予測位置の探索範囲（黄色の円）、状態を確認できます。`/bolt_detector/debug_image` の `#1` などの番号は信頼度の順位で、毎フレーム入れ替わります。追跡対象とは関係ありません。
- 予測位置の近くに別の候補がある場合は、取り違えを防ぐため中断します。見失い、校正失敗、姿勢・時計・関節状態の異常、移動失敗の場合も中断します。移動中の中断時は Action のキャンセルを試みますが、停止は保証されません。Gazebo の状態を必ず確認してください。
- `use_sim_time`、`/clock`、Action・サービス提供元の確認だけでは、実機への誤送信を完全には防げません。実機を切り離し、他の制御ノードを同時に動かさないでください。
- `target_x_px: 320`、`target_y_px: 240` は、閉じた指先が写る画素です。カメラが傾いているため、この画素に写る作業面上の点は指先の真下ではなく、視線の先になります。把持の前に別途補正が必要です。
- `grip_axis_offset_deg` は、指の向きとボルト長軸のずれを補正する値です。シミュレータでは 0 を使用しています。シミュレータの手先 r は `joint_4` の角度で、グリッパの向きは j1 + r です。実機の r の定義は確認が必要です。

**検証結果（Gazebo Fortress、実際の YOLOE 検出）:** ボルト乱数シード 10 と 3 で、グリッパを開く → 校正 → XY 追従 → 回転直前の再校正 → 回転の順で完了しました。最終的な画像誤差は 10.9 px と 4.9 px でした。ボルト長軸の推定誤差は約 1°（真値 63.0°、推定 64.0°）と約 6°でした。他の配置や実機での確認は未実施です。

## ビルド

新しいパッケージのため、ワークスペースのビルドと再読み込みが必要です。ビルド前に同じワークスペースの overlay を読み込まないでください。

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select bolt_picking_control
source ./install/setup.bash
```

`dobot_msgs` は先にビルドされている必要があります。

## シミュレータでの実験手順

実機を切り離した状態で実施してください。`bolt_picking_sim` のモデル（関節ゲイン）を変更した場合は、シミュレータを再起動してください。

1. Gazebo のシミュレータを起動します。
   ```bash
   ros2 launch bolt_picking_sim dobot_sim.launch.py
   ```
2. 別ターミナルで検出ノードを起動します。RealSense は起動しません。検出器を更新した場合は再起動してください。
   ```bash
   source /opt/ros/humble/setup.bash
   source ./install/setup.bash
   ros2 launch bolt_picking_vision bolt_detector.launch.py use_sim_time:=true
   ```
3. `rqt_image_view` の `/bolt_detector/debug_image` で画像と対象を確認し、`config/visual_alignment.yaml` の目標画素・作業範囲などを実験条件に合わせます。変更した設定がインストール先に反映されていることも確認してください。
4. 別ターミナルでノードを起動し、安全確認後に `START` と入力します。ほかの入力では移動しません。
   ```bash
   source /opt/ros/humble/setup.bash
   source ./install/setup.bash
   ros2 run bolt_picking_control visual_alignment --ros-args \
     --params-file "$PWD/src/bolt_picking_control/config/visual_alignment.yaml"
   ```
5. 中断は `Ctrl+C` です。エラー時は自動再試行せず、シミュレータの停止状態、検出結果、手先姿勢を確認してください。
