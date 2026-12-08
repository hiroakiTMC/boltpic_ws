"""ボルト 3D 位置を受信し、Dobot Magician で連続ピッキングを制御する ROS 2 ノード."""

import threading
import time

from action_msgs.msg import GoalStatus
from bolt_picking_control.bolt_picker_utils import (
    BoltTargetRootM,
    build_capture_step,
    build_pick_and_place_steps,
    compute_pick_rotation_deg,
    MOTION_TYPE_MOVJ_ANGLE,
    MOTION_TYPE_MOVJ_XYZ,
    MOTION_TYPE_MOVL_XYZ,
    PickAndPlaceConfig,
    PickStep,
    RobotKinematicsConfig,
    select_target_bolt,
    VALID_SELECTION_STRATEGIES,
    WorkspaceLimitsConfig,
)
from dobot_msgs.action import PointToPoint
from dobot_msgs.srv import GripperControl
from geometry_msgs.msg import PoseArray
import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger


class BoltPickerNode(Node):
    """ボルトが見つからなくなるまで連続ピッキングを実行し、異常時に停止する制御ノード."""

    def __init__(self) -> None:
        """パラメータ読み込み・ROS 2 通信インターフェース・実行管理を初期化する."""
        super().__init__('bolt_picker')
        self._callback_group = ReentrantCallbackGroup()
        self._declare_parameters()
        self._load_parameters()

        # 最新のボルト 3D 位置トピック受信状態
        self._pose_lock = threading.Lock()
        self._pose_event = threading.Event()
        self._latest_pose_msg: PoseArray | None = None
        self._pose_seq: int = 0

        # ピッキングワーカースレッド管理
        self._worker_lock = threading.Lock()
        self._worker_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._active_goal_lock = threading.Lock()
        self._active_goal_handle = None
        self._status_text: str = 'IDLE'

        self._status_pub = self.create_publisher(String, self._status_topic, 10)
        self._bolt_poses_sub = self.create_subscription(
            PoseArray,
            self._bolt_poses_topic,
            self._on_bolt_poses,
            10,
            callback_group=self._callback_group,
        )

        self._ptp_client = ActionClient(
            self,
            PointToPoint,
            self._ptp_action_name,
            callback_group=self._callback_group,
        )
        self._gripper_client = self.create_client(
            GripperControl,
            self._gripper_service_name,
            callback_group=self._callback_group,
        )

        self._start_srv = self.create_service(
            Trigger,
            self._start_service_name,
            self._on_start_picking,
            callback_group=self._callback_group,
        )
        self._stop_srv = self.create_service(
            Trigger,
            self._stop_service_name,
            self._on_stop_picking,
            callback_group=self._callback_group,
        )

        self._auto_start_timer = None
        if self._auto_start:
            self._auto_start_timer = self.create_timer(
                self._auto_start_delay_s,
                self._on_auto_start_timer,
                callback_group=self._callback_group,
            )

        self._publish_status('IDLE')
        self.get_logger().info(
            f'ボルトピッキング制御ノードを起動しました '
            f'(poses={self._bolt_poses_topic}, ptp={self._ptp_action_name}, '
            f'gripper={self._gripper_service_name}, auto_start={self._auto_start})'
        )

    def _declare_parameters(self) -> None:
        """ROS パラメータのデフォルト値を宣言する."""
        self.declare_parameter('bolt_poses_topic', '/bolt_pose_estimator/bolt_poses')
        self.declare_parameter('status_topic', '/bolt_picker/status')
        self.declare_parameter('ptp_action_name', '/PTP_action')
        self.declare_parameter('gripper_service_name', '/dobot_gripper_service')
        self.declare_parameter('start_service_name', '/start_picking')
        self.declare_parameter('stop_service_name', '/stop_picking')
        self.declare_parameter('expected_frame_id', 'magician_root_link')

        self.declare_parameter('control.auto_start', True)
        self.declare_parameter('control.auto_start_delay_s', 1.0)
        self.declare_parameter('control.selection_strategy', 'nearest_to_base')
        self.declare_parameter('control.no_bolt_confirm_count', 3)
        self.declare_parameter('control.max_pick_count', 0)

        self.declare_parameter('timing.server_wait_timeout_s', 15.0)
        self.declare_parameter('timing.detection_timeout_s', 10.0)
        self.declare_parameter('timing.capture_settle_s', 1.0)
        self.declare_parameter('timing.ptp_timeout_s', 20.0)
        self.declare_parameter('timing.gripper_timeout_s', 5.0)
        self.declare_parameter('timing.grasp_settle_s', 0.3)
        self.declare_parameter('timing.release_settle_s', 0.2)

        self.declare_parameter('robot.base_height_m', 0.131305)
        self.declare_parameter('robot.rear_arm_length_mm', 135.0)
        self.declare_parameter('robot.forearm_length_mm', 147.0)
        self.declare_parameter('robot.tool_radial_offset_m', 0.060)
        self.declare_parameter('robot.tool_z_offset_m', -0.105)
        self.declare_parameter('robot.axis_1_min_deg', -125.0)
        self.declare_parameter('robot.axis_1_max_deg', 125.0)
        self.declare_parameter('robot.axis_2_min_deg', -5.0)
        self.declare_parameter('robot.axis_2_max_deg', 90.0)
        self.declare_parameter('robot.axis_3_min_deg', -15.0)
        self.declare_parameter('robot.axis_3_max_deg', 70.0)
        self.declare_parameter('robot.axis_4_min_deg', -150.0)
        self.declare_parameter('robot.axis_4_max_deg', 150.0)

        self.declare_parameter('workspace.enable_check', True)
        self.declare_parameter('workspace.min_radius_m', 0.180)
        self.declare_parameter('workspace.max_radius_m', 0.320)
        self.declare_parameter('workspace.min_yaw_deg', -125.0)
        self.declare_parameter('workspace.max_yaw_deg', 125.0)
        self.declare_parameter('workspace.min_z_root_m', 0.0)
        self.declare_parameter('workspace.max_z_root_m', 0.300)

        self.declare_parameter('capture.motion_type', MOTION_TYPE_MOVJ_ANGLE)
        self.declare_parameter('capture.target_pose', [0.0, 25.0, -5.0, 0.0])

        self.declare_parameter('pick.use_fixed_pick_z', True)
        self.declare_parameter('pick.fixed_pick_z_m', 0.004)
        self.declare_parameter('pick.approach_offset_z_m', 0.060)
        self.declare_parameter('pick.r_deg', 0.0)
        self.declare_parameter('pick.use_detected_angle', False)
        self.declare_parameter('pick.angle_offset_deg', 0.0)

        self.declare_parameter('place.x_root_m', 0.120)
        self.declare_parameter('place.y_root_m', -0.180)
        self.declare_parameter('place.z_root_m', 0.020)
        self.declare_parameter('place.approach_offset_z_m', 0.060)
        self.declare_parameter('place.r_deg', 0.0)

        self.declare_parameter('motion.transit_motion_type', MOTION_TYPE_MOVJ_XYZ)
        self.declare_parameter('motion.linear_motion_type', MOTION_TYPE_MOVL_XYZ)
        self.declare_parameter('motion.transit_velocity_ratio', 0.5)
        self.declare_parameter('motion.transit_acceleration_ratio', 0.5)
        self.declare_parameter('motion.approach_velocity_ratio', 0.3)
        self.declare_parameter('motion.approach_acceleration_ratio', 0.3)

        self.declare_parameter('gripper.keep_compressor_running', False)

    def _load_parameters(self) -> None:
        """宣言済み ROS パラメータを読み込み、設定データクラスを構築する."""
        self._bolt_poses_topic = str(self.get_parameter('bolt_poses_topic').value)
        self._status_topic = str(self.get_parameter('status_topic').value)
        self._ptp_action_name = str(self.get_parameter('ptp_action_name').value)
        self._gripper_service_name = str(self.get_parameter('gripper_service_name').value)
        self._start_service_name = str(self.get_parameter('start_service_name').value)
        self._stop_service_name = str(self.get_parameter('stop_service_name').value)
        self._expected_frame_id = str(self.get_parameter('expected_frame_id').value).strip()

        self._auto_start = bool(self.get_parameter('control.auto_start').value)
        self._auto_start_delay_s = max(
            0.1, float(self.get_parameter('control.auto_start_delay_s').value)
        )
        strategy = str(self.get_parameter('control.selection_strategy').value).strip()
        if strategy not in VALID_SELECTION_STRATEGIES:
            self.get_logger().warning(
                f'未対応の selection_strategy ({strategy}) のため nearest_to_base を使用します'
            )
            strategy = 'nearest_to_base'
        self._selection_strategy = strategy
        self._no_bolt_confirm_count = max(
            1, int(self.get_parameter('control.no_bolt_confirm_count').value)
        )
        self._max_pick_count = max(0, int(self.get_parameter('control.max_pick_count').value))

        self._server_wait_timeout_s = float(
            self.get_parameter('timing.server_wait_timeout_s').value
        )
        self._detection_timeout_s = float(self.get_parameter('timing.detection_timeout_s').value)
        self._capture_settle_s = max(
            0.0, float(self.get_parameter('timing.capture_settle_s').value)
        )
        self._ptp_timeout_s = float(self.get_parameter('timing.ptp_timeout_s').value)
        self._gripper_timeout_s = float(self.get_parameter('timing.gripper_timeout_s').value)

        self._kinematics = RobotKinematicsConfig(
            base_height_m=float(self.get_parameter('robot.base_height_m').value),
            rear_arm_length_mm=float(self.get_parameter('robot.rear_arm_length_mm').value),
            forearm_length_mm=float(self.get_parameter('robot.forearm_length_mm').value),
            tool_radial_offset_m=float(self.get_parameter('robot.tool_radial_offset_m').value),
            tool_z_offset_m=float(self.get_parameter('robot.tool_z_offset_m').value),
            axis_1_min_deg=float(self.get_parameter('robot.axis_1_min_deg').value),
            axis_1_max_deg=float(self.get_parameter('robot.axis_1_max_deg').value),
            axis_2_min_deg=float(self.get_parameter('robot.axis_2_min_deg').value),
            axis_2_max_deg=float(self.get_parameter('robot.axis_2_max_deg').value),
            axis_3_min_deg=float(self.get_parameter('robot.axis_3_min_deg').value),
            axis_3_max_deg=float(self.get_parameter('robot.axis_3_max_deg').value),
            axis_4_min_deg=float(self.get_parameter('robot.axis_4_min_deg').value),
            axis_4_max_deg=float(self.get_parameter('robot.axis_4_max_deg').value),
        )
        self._workspace = WorkspaceLimitsConfig(
            enable_check=bool(self.get_parameter('workspace.enable_check').value),
            min_radius_m=float(self.get_parameter('workspace.min_radius_m').value),
            max_radius_m=float(self.get_parameter('workspace.max_radius_m').value),
            min_yaw_deg=float(self.get_parameter('workspace.min_yaw_deg').value),
            max_yaw_deg=float(self.get_parameter('workspace.max_yaw_deg').value),
            min_z_root_m=float(self.get_parameter('workspace.min_z_root_m').value),
            max_z_root_m=float(self.get_parameter('workspace.max_z_root_m').value),
        )

        capture_raw = [float(v) for v in list(self.get_parameter('capture.target_pose').value)]
        if len(capture_raw) != 4:
            self.get_logger().error(
                'capture.target_pose は 4 要素で指定してください。既定値 [0, 0, 0, 0] を使用します'
            )
            capture_target = (0.0, 0.0, 0.0, 0.0)
        else:
            capture_target = (capture_raw[0], capture_raw[1], capture_raw[2], capture_raw[3])

        self._pick_config = PickAndPlaceConfig(
            capture_motion_type=int(self.get_parameter('capture.motion_type').value),
            capture_target=capture_target,
            use_fixed_pick_z=bool(self.get_parameter('pick.use_fixed_pick_z').value),
            fixed_pick_z_m=float(self.get_parameter('pick.fixed_pick_z_m').value),
            pick_approach_offset_z_m=float(self.get_parameter('pick.approach_offset_z_m').value),
            pick_r_deg=float(self.get_parameter('pick.r_deg').value),
            use_detected_angle=bool(self.get_parameter('pick.use_detected_angle').value),
            pick_angle_offset_deg=float(self.get_parameter('pick.angle_offset_deg').value),
            place_x_root_m=float(self.get_parameter('place.x_root_m').value),
            place_y_root_m=float(self.get_parameter('place.y_root_m').value),
            place_z_root_m=float(self.get_parameter('place.z_root_m').value),
            place_approach_offset_z_m=float(self.get_parameter('place.approach_offset_z_m').value),
            place_r_deg=float(self.get_parameter('place.r_deg').value),
            transit_motion_type=int(self.get_parameter('motion.transit_motion_type').value),
            linear_motion_type=int(self.get_parameter('motion.linear_motion_type').value),
            transit_velocity_ratio=float(
                self.get_parameter('motion.transit_velocity_ratio').value
            ),
            transit_acceleration_ratio=float(
                self.get_parameter('motion.transit_acceleration_ratio').value
            ),
            approach_velocity_ratio=float(
                self.get_parameter('motion.approach_velocity_ratio').value
            ),
            approach_acceleration_ratio=float(
                self.get_parameter('motion.approach_acceleration_ratio').value
            ),
            gripper_keep_compressor_running=bool(
                self.get_parameter('gripper.keep_compressor_running').value
            ),
            grasp_settle_s=max(0.0, float(self.get_parameter('timing.grasp_settle_s').value)),
            release_settle_s=max(0.0, float(self.get_parameter('timing.release_settle_s').value)),
        )

    def _publish_status(self, status_text: str) -> None:
        """現在の制御ステータスをトピックへ配信する."""
        self._status_text = status_text
        msg = String()
        msg.data = status_text
        self._status_pub.publish(msg)

    def _on_bolt_poses(self, msg: PoseArray) -> None:
        """ボルト 3D 位置推定結果の最新メッセージを記録する."""
        with self._pose_lock:
            self._latest_pose_msg = msg
            self._pose_seq += 1
            self._pose_event.set()

    def _on_auto_start_timer(self) -> None:
        """自動起動タイマー発火時に一度だけピッキングループを開始する."""
        if self._auto_start_timer is not None:
            self._auto_start_timer.cancel()
            self._auto_start_timer = None
        started, reason = self._start_worker()
        if not started:
            self.get_logger().warning(f'自動ピッキング開始をスキップしました: {reason}')

    def _on_start_picking(
        self,
        request: Trigger.Request,
        response: Trigger.Response,
    ) -> Trigger.Response:
        """ピッキング開始サービス要求を処理する."""
        del request
        started, reason = self._start_worker()
        response.success = started
        response.message = reason
        return response

    def _on_stop_picking(
        self,
        request: Trigger.Request,
        response: Trigger.Response,
    ) -> Trigger.Response:
        """ピッキング停止サービス要求を処理し、動作中ゴールをキャンセルする."""
        del request
        self._request_stop()
        response.success = True
        response.message = 'ピッキング停止を要求しました'
        return response

    def _start_worker(self) -> tuple[bool, str]:
        """バックグラウンドで連続ピッキングループスレッドを起動する."""
        with self._worker_lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return False, 'ピッキング動作は既に実行中です'
            self._stop_event.clear()
            self._worker_thread = threading.Thread(
                target=self._run_picking_loop,
                name='bolt_picker_worker',
                daemon=True,
            )
            self._worker_thread.start()
        return True, '連続ピッキング動作を開始しました'

    def _request_stop(self) -> None:
        """実行中のピッキングループへ停止を通知し、アクティブな PTP ゴールをキャンセルする."""
        self._stop_event.set()
        self._pose_event.set()
        with self._active_goal_lock:
            goal_handle = self._active_goal_handle
        if goal_handle is not None:
            self.get_logger().warning('実行中の /PTP_action ゴールへキャンセルを送信します')
            goal_handle.cancel_goal_async()

    def _sleep_interruptible(self, duration_s: float) -> bool:
        """停止要求を監視しながら指定秒数待機する（中断された場合は False）."""
        deadline_s = time.monotonic() + max(0.0, duration_s)
        while time.monotonic() < deadline_s:
            if self._stop_event.is_set() or not rclpy.ok():
                return False
            remaining_s = deadline_s - time.monotonic()
            time.sleep(min(0.05, max(0.0, remaining_s)))
        return not (self._stop_event.is_set() or not rclpy.ok())

    def _wait_future(self, future, timeout_s: float) -> tuple[bool, str]:
        """ROS 2 Future の完了をタイムアウトおよび停止要求付きで待機する."""
        deadline_s = time.monotonic() + max(0.1, timeout_s)
        while not future.done():
            if self._stop_event.is_set() or not rclpy.ok():
                return False, '停止要求により中断されました'
            if time.monotonic() >= deadline_s:
                return False, f'タイムアウトしました ({timeout_s:.1f}s)'
            time.sleep(0.05)
        return True, 'OK'

    def _wait_for_servers(self) -> tuple[bool, str]:
        """/PTP_action および /dobot_gripper_service の起動を待機する."""
        deadline_s = time.monotonic() + max(0.1, self._server_wait_timeout_s)
        while time.monotonic() < deadline_s:
            if self._stop_event.is_set() or not rclpy.ok():
                return False, '停止要求により中断されました'
            ptp_ready = self._ptp_client.wait_for_server(timeout_sec=0.2)
            gripper_ready = self._gripper_client.wait_for_service(timeout_sec=0.2)
            if ptp_ready and gripper_ready:
                return True, 'OK'

        missing: list[str] = []
        if not self._ptp_client.server_is_ready():
            missing.append(self._ptp_action_name)
        if not self._gripper_client.service_is_ready():
            missing.append(self._gripper_service_name)
        return False, f'必要な制御サーバーが待機時間内に応答しません: {", ".join(missing)}'

    def _execute_ptp_step(self, step: PickStep) -> tuple[bool, str]:
        """1 ステップ分の /PTP_action ゴールを送信して完了を待つ."""
        if step.motion_type is None or step.target_pose is None:
            return False, f'{step.name}: PTP 目標値が未設定です'

        goal_msg = PointToPoint.Goal()
        goal_msg.motion_type = int(step.motion_type)
        goal_msg.target_pose = [float(v) for v in step.target_pose]
        goal_msg.velocity_ratio = float(step.velocity_ratio)
        goal_msg.acceleration_ratio = float(step.acceleration_ratio)

        self.get_logger().info(
            f'[{step.name}] PTP 移動を実行します: mode={goal_msg.motion_type}, '
            f'target={[round(v, 2) for v in goal_msg.target_pose]}'
        )
        send_future = self._ptp_client.send_goal_async(goal_msg)
        ok, err = self._wait_future(send_future, self._ptp_timeout_s)
        if not ok:
            return False, f'{step.name}: ゴール送信に失敗しました ({err})'

        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            return False, f'{step.name}: /PTP_action ゴールが拒否されました'

        with self._active_goal_lock:
            self._active_goal_handle = goal_handle
        try:
            result_future = goal_handle.get_result_async()
            ok, err = self._wait_future(result_future, self._ptp_timeout_s)
            if not ok:
                goal_handle.cancel_goal_async()
                return False, f'{step.name}: PTP 移動完了待ちに失敗しました ({err})'

            wrapped_result = result_future.result()
            if wrapped_result is None:
                return False, f'{step.name}: PTP 結果の取得に失敗しました'
            if wrapped_result.status != GoalStatus.STATUS_SUCCEEDED:
                return (
                    False,
                    f'{step.name}: PTP 移動が失敗しました (status={wrapped_result.status})',
                )
        finally:
            with self._active_goal_lock:
                self._active_goal_handle = None

        return True, 'OK'

    def _execute_gripper_step(self, step: PickStep) -> tuple[bool, str]:
        """1 ステップ分の /dobot_gripper_service を呼び出して完了を待つ."""
        if not step.gripper_state:
            return False, f'{step.name}: gripper_state が未設定です'

        req = GripperControl.Request()
        req.gripper_state = str(step.gripper_state)
        req.keep_compressor_running = bool(step.keep_compressor_running)

        self.get_logger().info(
            f'[{step.name}] グリッパを制御します: state={req.gripper_state}, '
            f'keep_compressor={req.keep_compressor_running}'
        )
        future = self._gripper_client.call_async(req)
        ok, err = self._wait_future(future, self._gripper_timeout_s)
        if not ok:
            return False, f'{step.name}: グリッパサービス呼び出しに失敗しました ({err})'

        response = future.result()
        if response is None or not response.success:
            msg = '' if response is None else response.message
            return False, f'{step.name}: グリッパ制御が失敗しました ({msg})'
        return True, 'OK'

    def _execute_step(self, step: PickStep) -> tuple[bool, str]:
        """ステップ種別に応じて移動・グリッパ・待機を実行する."""
        if step.kind == 'ptp':
            return self._execute_ptp_step(step)
        if step.kind == 'gripper':
            return self._execute_gripper_step(step)
        if step.kind == 'wait':
            if not self._sleep_interruptible(step.wait_s):
                return False, f'{step.name}: 待機中に停止要求を受信しました'
            return True, 'OK'
        return False, f'{step.name}: 未対応のステップ種別です ({step.kind})'

    def _wait_for_target_bolt(self) -> tuple[BoltTargetRootM | None, str, str]:
        """
        撮影姿勢静止後に受信した最新のボルト 3D 位置から対象ボルトを取得する.

        戻り値: (target_bolt, outcome, detail)
          - outcome == 'detected': ボルト検出成功
          - outcome == 'no_bolt': 規定回数連続でボルト未検出（作業完了）
          - outcome == 'stopped': 停止要求
          - outcome == 'error': タイムアウトや不正データによる異常
        """
        with self._pose_lock:
            last_seen_seq = self._pose_seq
            self._pose_event.clear()

        empty_count = 0
        deadline_s = time.monotonic() + max(0.1, self._detection_timeout_s)

        while time.monotonic() < deadline_s:
            if self._stop_event.is_set() or not rclpy.ok():
                return None, 'stopped', '停止要求により中断されました'

            remaining_s = max(0.0, deadline_s - time.monotonic())
            self._pose_event.wait(timeout=min(0.1, remaining_s))

            if self._stop_event.is_set() or not rclpy.ok():
                return None, 'stopped', '停止要求により中断されました'

            with self._pose_lock:
                if self._pose_seq == last_seen_seq or self._latest_pose_msg is None:
                    self._pose_event.clear()
                    continue
                last_seen_seq = self._pose_seq
                msg = self._latest_pose_msg
                self._pose_event.clear()

            frame_id = msg.header.frame_id.strip()
            if self._expected_frame_id and frame_id and frame_id != self._expected_frame_id:
                return (
                    None,
                    'error',
                    f'ボルト座標フレームが不一致です '
                    f'(expected={self._expected_frame_id}, actual={frame_id})',
                )

            if not msg.poses:
                empty_count += 1
                self.get_logger().info(
                    f'ボルト未検出フレームを受信しました '
                    f'({empty_count}/{self._no_bolt_confirm_count})'
                )
                if empty_count >= self._no_bolt_confirm_count:
                    return None, 'no_bolt', 'ボルトが見つからないためピッキングを完了します'
                continue

            empty_count = 0
            if self._pick_config.use_detected_angle and frame_id != self._expected_frame_id:
                return None, 'error', '検出角を使うには正しいボルト座標フレームが必要です'
            candidates = []
            for pose in msg.poses:
                r_deg = self._pick_config.pick_r_deg
                if self._pick_config.use_detected_angle:
                    q = pose.orientation
                    r_deg = compute_pick_rotation_deg(
                        float(pose.position.x), float(pose.position.y),
                        (float(q.x), float(q.y), float(q.z), float(q.w)),
                        self._pick_config.pick_angle_offset_deg,
                        self._pick_config.pick_r_deg,
                        self._kinematics,
                    )
                    if r_deg is None:
                        self.get_logger().warning('ボルトの向きまたは R 軸角度が不正です')
                        continue
                candidates.append(BoltTargetRootM(
                    x_m=float(pose.position.x),
                    y_m=float(pose.position.y),
                    z_m=float(pose.position.z),
                    r_deg=r_deg,
                ))
            target_bolt = select_target_bolt(candidates, strategy=self._selection_strategy)
            if target_bolt is None:
                return None, 'error', '受信したボルト座標に有効な有限値が含まれていません'

            return target_bolt, 'detected', 'OK'

        return (
            None,
            'error',
            f'ボルト 3D 位置トピック ({self._bolt_poses_topic}) の受信が '
            f'{self._detection_timeout_s:.1f}s でタイムアウトしました',
        )

    def _abort_with_error(self, reason: str) -> None:
        """異常発生時にエラーログ出力とステータス更新を行い安全停止する."""
        self.get_logger().error(f'ピッキング異常のため停止します: {reason}')
        self._publish_status(f'ERROR: {reason}')

    def _run_picking_loop(self) -> None:
        """ボルトが見つからなくなるまでピッキングを繰り返し、異常時は即座に停止する."""
        capture_step, err = build_capture_step(self._pick_config, self._kinematics)
        if capture_step is None:
            self._abort_with_error(err)
            return

        self._publish_status('WAITING_FOR_SERVERS')
        ok, err = self._wait_for_servers()
        if not ok:
            if self._stop_event.is_set():
                self._publish_status('STOPPED')
            else:
                self._abort_with_error(err)
            return

        picked_count = 0
        while rclpy.ok() and not self._stop_event.is_set():
            # 1. 待機・撮影姿勢へ移動
            self._publish_status('MOVING_TO_CAPTURE')
            ok, err = self._execute_step(capture_step)
            if not ok:
                if self._stop_event.is_set():
                    self._publish_status('STOPPED')
                else:
                    self._abort_with_error(err)
                return

            if self._capture_settle_s > 0.0 and not self._sleep_interruptible(
                self._capture_settle_s
            ):
                self._publish_status('STOPPED')
                return

            # 2. ボルト 3D 位置取得（見つからなくなるまで繰り返し）
            self._publish_status('WAITING_FOR_BOLT')
            target_bolt, outcome, detail = self._wait_for_target_bolt()
            if outcome == 'stopped':
                self._publish_status('STOPPED')
                return
            if outcome == 'error':
                self._abort_with_error(detail)
                return
            if outcome == 'no_bolt' or target_bolt is None:
                self.get_logger().info(
                    f'ボルトが見つからなくなったため連続ピッキングを正常終了します '
                    f'(合計把持本数: {picked_count})'
                )
                self._publish_status(f'COMPLETED: picked={picked_count}')
                return

            self.get_logger().info(
                f'ピッキング対象ボルトを決定しました (#{picked_count + 1}): '
                f'x={target_bolt.x_m * 1000.0:.1f}mm, '
                f'y={target_bolt.y_m * 1000.0:.1f}mm, '
                f'z={target_bolt.z_m * 1000.0:.1f}mm'
            )

            # 3〜7. グリッパ開 -> 上空アプローチ -> 降下・把持 -> 持ち上げ -> プレース・解放
            steps, err = build_pick_and_place_steps(
                bolt_root_m=target_bolt,
                config=self._pick_config,
                kinematics=self._kinematics,
                workspace=self._workspace,
            )
            if steps is None:
                self._abort_with_error(err)
                return

            for step in steps:
                if self._stop_event.is_set() or not rclpy.ok():
                    self._publish_status('STOPPED')
                    return
                self._publish_status(f'EXECUTING:{step.name}')
                ok, err = self._execute_step(step)
                if not ok:
                    if self._stop_event.is_set():
                        self._publish_status('STOPPED')
                    else:
                        self._abort_with_error(err)
                    return

            picked_count += 1
            self.get_logger().info(
                f'ボルト #{picked_count} のピッキング〜プレースが完了しました'
            )

            if self._max_pick_count > 0 and picked_count >= self._max_pick_count:
                self.get_logger().warning(
                    f'最大ピッキング回数上限 ({self._max_pick_count}) に達したため停止します'
                )
                self._publish_status(f'COMPLETED: max_pick_count={picked_count}')
                return

        self._publish_status('STOPPED')

    def destroy_node(self) -> bool:
        """終了時にワーカースレッドを安全停止してノードを破棄する."""
        self._request_stop()
        with self._worker_lock:
            worker = self._worker_thread
        if worker is not None and worker.is_alive():
            worker.join(timeout=2.0)
        return super().destroy_node()


def main(args: list[str] | None = None) -> None:
    """ノードのエントリポイント."""
    rclpy.init(args=args)
    node = BoltPickerNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
