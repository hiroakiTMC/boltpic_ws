"""シミュレータ上でボルト中心を画像内の目標位置へ合わせるノード."""

from collections import deque
from dataclasses import dataclass
import math
import time
from typing import Callable

import cv2
import numpy as np

from action_msgs.msg import GoalStatus
from bolt_picking_control.visual_alignment_utils import (
    compute_alignment_step,
    compute_target_rotation_deg,
    crop_template,
    estimate_image_jacobian,
    image_axis_to_base_angle_rad,
    match_template,
    Point2D,
    select_target,
    TemplateMatch,
    wrap_axis_angle_deg,
)
from dobot_msgs.action import PointToPoint
from dobot_msgs.srv import GripperControl
from builtin_interfaces.msg import Time
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
import rclpy
from rclpy.action import ActionClient
from rclpy.action.client import ClientGoalHandle
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.task import Future
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, JointState
from vision_msgs.msg import Detection2DArray


@dataclass(frozen=True)
class RobotPose:
    """Dobot 基準座標の位置 [mm] と手先角 [deg]."""

    x_mm: float
    y_mm: float
    z_mm: float
    yaw_deg: float


class VisualAlignmentNode(Node):
    """明示的な開始後、画像を用いてシミュレータ上の位置合わせを行う."""

    def __init__(self) -> None:
        """パラメータと通信先を初期化する."""
        super().__init__('visual_alignment')
        defaults = {
            'detections_topic': '/bolt_detector/detections',
            'image_topic': '/camera/color/image_raw',
            'template_tracking': True,
            'template_min_score': 0.6,
            'template_update_score': 0.8,
            'template_ambiguity_margin': 0.05,
            'template_min_size_px': 16,
            'template_max_disagreement_px': 20.0,
            'tcp_topic': '/dobot_TCP',
            'joint_states_topic': '/joint_states',
            'action_name': '/PTP_action',
            'gripper_service_name': '/dobot_gripper_service',
            'open_gripper': True,
            'align_rotation': True,
            'rotation_tolerance_deg': 3.0,
            'observation_samples': 3,
            'grip_axis_offset_deg': 0.0,
            'r_min_deg': -140.0,
            'r_max_deg': 140.0,
            'target_x_px': 320.0,
            'target_y_px': 240.0,
            'min_confidence': 0.10,
            'tracking_min_confidence': 0.03,
            'lost_target_timeout_s': 3.0,
            'max_lost_recoveries': 2,
            'debug_image_input_topic': '/bolt_detector/debug_image',
            'debug_image_output_topic': '/visual_alignment/debug_image',
            'initial_selection_radius_px': 200.0,
            'tracking_radius_px': 60.0,
            'ambiguity_margin_px': 12.0,
            'calibration_step_mm': 6.0,
            'calibration_min_motion_mm': 2.0,
            'calibration_min_shift_px': 2.0,
            'calibration_return_tolerance_mm': 3.0,
            'calibration_return_tolerance_px': 12.0,
            'alignment_tolerance_px': 12.0,
            'alignment_gain': 0.4,
            'max_step_mm': 3.0,
            'max_total_offset_mm': 20.0,
            'max_alignment_steps': 12,
            'workspace_x_min_mm': 110.0,
            'workspace_x_max_mm': 230.0,
            'workspace_y_min_mm': -100.0,
            'workspace_y_max_mm': 100.0,
            'observation_z_min_mm': 110.0,
            'observation_z_max_mm': 170.0,
            'motion_velocity_ratio': 0.05,
            'motion_acceleration_ratio': 0.05,
            'still_joint_range_rad': 0.005,
            'settle_time_s': 1.0,
            'data_timeout_s': 5.0,
            'max_data_age_s': 2.0,
            'max_future_stamp_s': 0.2,
            'clock_timeout_s': 3.0,
            'action_timeout_s': 25.0,
            'cancel_timeout_s': 5.0,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self._validate_parameters()

        self._detections: Detection2DArray | None = None
        self._detections_received_s = 0.0
        self._pose: PoseStamped | None = None
        self._pose_received_s = 0.0
        self._joints_received_s = 0.0
        self._joints_valid_since_s = 0.0
        self._joint_history: deque[tuple[float, tuple[float, ...]]] = deque()
        self._clock_ns = 0
        self._clock_advanced_s = 0.0
        self._pending_goal: Future | None = None
        self._active_goal: ClientGoalHandle | None = None
        self._active_result: Future | None = None
        self._origin_pose: RobotPose | None = None
        self._commanded_yaw_deg: float | None = None
        self._last_detection_stamp_ns = 0
        self._jacobian: tuple[float, float, float, float] | None = None
        self._tracked_px: Point2D | None = None
        self._predicted_px: Point2D | None = None
        self._status_text = 'waiting'
        self._bridge = CvBridge()
        # 検出結果と同じ時刻の画像でテンプレート照合するため、直近の画像を保持する
        self._images: deque[tuple[int, Image]] = deque(maxlen=90)
        self._template: np.ndarray | None = None
        self._last_axis_rad: float | None = None
        self._last_source = ''

        self.create_subscription(
            Detection2DArray, self._string('detections_topic'), self._on_detections, 10,
        )
        self.create_subscription(
            Image, self._string('image_topic'), self._on_image, qos_profile_sensor_data,
        )
        self.create_subscription(PoseStamped, self._string('tcp_topic'), self._on_pose, 10)
        self.create_subscription(
            JointState, self._string('joint_states_topic'), self._on_joints,
            qos_profile_sensor_data,
        )
        self.create_subscription(Clock, '/clock', self._on_clock, qos_profile_sensor_data)
        self._action_client = ActionClient(
            self, PointToPoint, self._string('action_name'),
        )
        self._gripper_client = self.create_client(
            GripperControl, self._string('gripper_service_name'),
        )
        self._debug_pub = self.create_publisher(
            Image, self._string('debug_image_output_topic'), 10,
        )
        self.create_subscription(
            Image, self._string('debug_image_input_topic'), self._on_debug_image, 10,
        )

    def _float(self, name: str) -> float:
        """数値パラメータを取得する."""
        return float(self.get_parameter(name).value)

    def _string(self, name: str) -> str:
        """文字列パラメータを取得する."""
        return str(self.get_parameter(name).value)

    def _validate_parameters(self) -> None:
        """移動や判定に使用するパラメータを検証する."""
        positive = (
            'initial_selection_radius_px', 'tracking_radius_px', 'ambiguity_margin_px',
            'calibration_step_mm', 'calibration_min_motion_mm', 'calibration_min_shift_px',
            'calibration_return_tolerance_mm', 'calibration_return_tolerance_px',
            'alignment_tolerance_px', 'alignment_gain', 'max_step_mm', 'max_total_offset_mm',
            'motion_velocity_ratio', 'motion_acceleration_ratio', 'still_joint_range_rad',
            'settle_time_s',
            'data_timeout_s', 'max_data_age_s', 'max_future_stamp_s', 'clock_timeout_s',
            'action_timeout_s',
            'cancel_timeout_s', 'rotation_tolerance_deg', 'lost_target_timeout_s',
            'template_ambiguity_margin', 'template_max_disagreement_px',
        )
        for name in positive:
            value = self._float(name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f'{name} は有限の正の値である必要があります')
        for name in ('target_x_px', 'target_y_px', 'min_confidence', 'grip_axis_offset_deg'):
            if not math.isfinite(self._float(name)):
                raise ValueError(f'{name} は有限の値である必要があります')
        if not 0.0 <= self._float('tracking_min_confidence') <= self._float(
            'min_confidence'
        ) <= 1.0:
            raise ValueError('0 <= tracking_min_confidence <= min_confidence <= 1 にしてください')
        if not 0.0 < self._float('template_min_score') <= self._float(
            'template_update_score'
        ) <= 1.0:
            raise ValueError('0 < template_min_score <= template_update_score <= 1 にしてください')
        if int(self.get_parameter('template_min_size_px').value) < 4:
            raise ValueError('template_min_size_px は 4 以上にしてください')
        if not 0.0 < self._float('alignment_gain') <= 1.0:
            raise ValueError('alignment_gain は 0 より大きく 1 以下である必要があります')
        for name in ('motion_velocity_ratio', 'motion_acceleration_ratio'):
            if self._float(name) > 0.2:
                raise ValueError(f'{name} は 0.2 以下にしてください')
        for name in ('max_alignment_steps', 'observation_samples'):
            if int(self.get_parameter(name).value) <= 0:
                raise ValueError(f'{name} は 1 以上である必要があります')
        if self._float('calibration_step_mm') > self._float('max_total_offset_mm'):
            raise ValueError('校正移動量が総移動上限を超えています')
        if self._float('max_step_mm') > self._float('max_total_offset_mm'):
            raise ValueError('１回の移動上限が総移動上限を超えています')
        for lower, upper in (
            ('workspace_x_min_mm', 'workspace_x_max_mm'),
            ('workspace_y_min_mm', 'workspace_y_max_mm'),
            ('observation_z_min_mm', 'observation_z_max_mm'),
            ('r_min_deg', 'r_max_deg'),
        ):
            low, high = self._float(lower), self._float(upper)
            if not math.isfinite(low) or not math.isfinite(high) or low >= high:
                raise ValueError(f'{lower} / {upper} が不正です')
        for name in (
            'detections_topic', 'image_topic', 'tcp_topic', 'joint_states_topic', 'action_name',
            'gripper_service_name', 'debug_image_input_topic', 'debug_image_output_topic',
        ):
            if not self._string(name).startswith('/'):
                raise ValueError(f'{name} は絶対名で指定してください')

    def _on_detections(self, msg: Detection2DArray) -> None:
        """最新の検出結果を記録する."""
        self._detections = msg
        self._detections_received_s = time.monotonic()

    def _on_image(self, msg: Image) -> None:
        """カメラ画像を時刻付きで保持する."""
        self._images.append((self._stamp_ns(msg.header.stamp), msg))

    def _gray_image_at(self, stamp_ns: int) -> np.ndarray | None:
        """指定時刻のカメラ画像をグレースケールで取得する（保持していなければ None）."""
        for image_stamp_ns, msg in reversed(self._images):
            if image_stamp_ns == stamp_ns:
                try:
                    return self._bridge.imgmsg_to_cv2(msg, desired_encoding='mono8')
                except Exception:  # noqa: BLE001
                    return None
        return None

    def _update_template(self, stamp_ns: int, center_px: Point2D, size_px: Point2D) -> None:
        """追跡対象の見え方を、指定時刻の画像から切り出して更新する."""
        image = self._gray_image_at(stamp_ns)
        if image is None:
            return
        template = crop_template(
            image, center_px, size_px, int(self.get_parameter('template_min_size_px').value),
        )
        if template is not None:
            self._template = template

    def _match_tracked_template(
        self, stamp_ns: int, predicted_px: Point2D,
    ) -> TemplateMatch | None:
        """保持したテンプレートを、指定時刻の画像の予測位置周辺で照合する."""
        if not bool(self.get_parameter('template_tracking').value) or self._template is None:
            return None
        image = self._gray_image_at(stamp_ns)
        if image is None:
            return None
        match = match_template(
            image, self._template, predicted_px, self._float('tracking_radius_px'),
        )
        if (
            match is None
            or match.score < self._float('template_min_score')
            or match.score - match.second_score < self._float('template_ambiguity_margin')
        ):
            return None
        return match

    def _on_debug_image(self, msg: Image) -> None:
        """検出画像に、目標画素と追跡中のボルトを重ねて配信する."""
        try:
            image = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception:  # noqa: BLE001
            return
        target = (int(round(self._float('target_x_px'))), int(round(self._float('target_y_px'))))
        cv2.drawMarker(image, target, (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
        if self._predicted_px is not None:
            predicted = (int(round(self._predicted_px.x)), int(round(self._predicted_px.y)))
            cv2.circle(
                image, predicted, int(self._float('tracking_radius_px')), (0, 220, 255), 1,
            )
        if self._tracked_px is not None:
            tracked = (int(round(self._tracked_px.x)), int(round(self._tracked_px.y)))
            cv2.circle(image, tracked, 14, (255, 0, 255), 3)
            cv2.line(image, tracked, target, (255, 0, 255), 1)
        cv2.rectangle(image, (6, 448), (634, 474), (30, 30, 30), -1)
        cv2.putText(
            image, f'TARGET: {self._status_text} {self._last_source}', (12, 467),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (255, 0, 255), 1, cv2.LINE_AA,
        )
        out = self._bridge.cv2_to_imgmsg(image, encoding='bgr8')
        out.header = msg.header
        self._debug_pub.publish(out)

    def _on_pose(self, msg: PoseStamped) -> None:
        """最新の手先姿勢を記録する."""
        self._pose = msg
        self._pose_received_s = time.monotonic()

    def _on_joints(self, msg: JointState) -> None:
        """関節位置を記録し、静止判定用の履歴を更新する."""
        required = tuple(f'magician_joint_{index}' for index in range(1, 5))
        positions = dict(zip(msg.name, msg.position))
        if (
            len(msg.name) != len(msg.position)
            or not self._fresh_stamp(self._stamp_ns(msg.header.stamp))
            or not all(key in positions and math.isfinite(positions[key]) for key in required)
        ):
            self._joints_valid_since_s = 0.0
            self._joint_history.clear()
            return
        now_s = time.monotonic()
        if self._joints_valid_since_s == 0.0:
            self._joints_valid_since_s = now_s
        self._joints_received_s = now_s
        self._joint_history.append((now_s, tuple(float(positions[key]) for key in required)))
        window_s = self._float('settle_time_s')
        while self._joint_history and now_s - self._joint_history[0][0] > window_s:
            self._joint_history.popleft()

    def _joints_still(self) -> bool:
        """直近 settle_time_s の間、関節位置の変動幅が許容値以内か判定する."""
        # シミュレータの速度値は物理ステップ毎に振動するため、位置の変動幅で判定する
        now_s = time.monotonic()
        window_s = self._float('settle_time_s')
        if (
            self._joints_valid_since_s == 0.0
            or now_s - self._joints_valid_since_s < window_s
            or now_s - self._joints_received_s > self._float('max_data_age_s')
        ):
            return False
        recent = [values for stamp_s, values in self._joint_history if now_s - stamp_s <= window_s]
        if not recent:
            return False
        tolerance_rad = self._float('still_joint_range_rad')
        return all(
            max(values[i] for values in recent) - min(values[i] for values in recent)
            <= tolerance_rad
            for i in range(len(recent[0]))
        )

    def _on_clock(self, msg: Clock) -> None:
        """シミュレーション時刻が進行した時刻を記録する."""
        clock_ns = self._stamp_ns(msg.clock)
        if clock_ns < self._clock_ns:
            self._clock_advanced_s = 0.0
        elif clock_ns > self._clock_ns:
            self._clock_advanced_s = time.monotonic()
        self._clock_ns = clock_ns

    @staticmethod
    def _stamp_ns(stamp: Time) -> int:
        """ROS 時刻をナノ秒に変換する."""
        return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)

    def _spin_until(
        self, predicate: Callable[[], bool], timeout_s: float, description: str,
    ) -> None:
        """ROS コールバックを処理しながら条件の成立を待つ."""
        deadline = time.monotonic() + timeout_s
        while not predicate():
            if not rclpy.ok():
                raise RuntimeError('ROS が停止しました')
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0.0:
                raise TimeoutError(f'{description} がタイムアウトしました')
            rclpy.spin_once(self, timeout_sec=min(0.1, remaining_s))

    def _check_clock(self) -> None:
        """シミュレーション時刻が有効かつ進行中であることを確認する."""
        if not bool(self.get_parameter('use_sim_time').value):
            raise RuntimeError('実機での誤動作を避けるため use_sim_time:=true が必要です')
        if self._clock_ns <= 0 or time.monotonic() - self._clock_advanced_s > self._float(
            'clock_timeout_s'
        ):
            raise RuntimeError('/clock が進行していません。シミュレータを確認してください')

    def _check_simulator_server(self, service_name: str | None = None) -> None:
        """同名の実機サーバーに誤送信しないよう、シミュレータ側を確認する."""
        if service_name is None:
            service_name = self._string('action_name').rstrip('/') + '/_action/send_goal'
        providers: list[tuple[str, str]] = []
        # 起動直後や高負荷時は ROS のノード構成の探索が遅れるため、提供元が見つかるまで待つ
        deadline = time.monotonic() + self._float('data_timeout_s')
        while True:
            providers = []
            for name, namespace in self.get_node_names_and_namespaces():
                try:
                    services = self.get_service_names_and_types_by_node(name, namespace)
                except RuntimeError:
                    continue
                if any(service == service_name for service, _ in services):
                    providers.append((name, namespace))
            if providers or time.monotonic() > deadline:
                break
            rclpy.spin_once(self, timeout_sec=0.1)
        if providers != [('dobot_sim_controller', '/')]:
            raise RuntimeError(
                f'{service_name} の提供元がシミュレータ単独ではありません: {providers}'
            )

    def _fresh_stamp(self, stamp_ns: int) -> bool:
        """画像・姿勢のタイムスタンプが現在のシミュレーション時刻に近いか判定する."""
        # 高頻度のトピックは受信済み /clock よりわずかに新しい時刻を持つことがあるため許容する
        age_ns = self.get_clock().now().nanoseconds - stamp_ns
        return (
            stamp_ns > 0
            and -self._float('max_future_stamp_s') * 1e9 <= age_ns
            <= self._float('max_data_age_s') * 1e9
        )

    def _robot_pose(self) -> RobotPose:
        """新しい手先・関節状態から現在姿勢を取得する."""
        self._check_clock()
        now_s = time.monotonic()
        max_age_s = self._float('max_data_age_s')
        if self._pose is None or now_s - self._pose_received_s > max_age_s:
            raise RuntimeError('新しい /dobot_TCP を受信できていません')
        if now_s - self._joints_received_s > max_age_s:
            raise RuntimeError('新しい /joint_states を受信できていません')
        if not self._joints_still():
            raise RuntimeError('関節が十分に静止していません')
        if self._pose.header.frame_id != 'magician_base_link':
            raise RuntimeError(f'未対応の手先基準フレームです: {self._pose.header.frame_id}')
        if not self._fresh_stamp(self._stamp_ns(self._pose.header.stamp)):
            raise RuntimeError('/dobot_TCP の時刻が古いか不正です')

        position = self._pose.pose.position
        rotation = self._pose.pose.orientation
        values = (
            position.x, position.y, position.z, rotation.x, rotation.y, rotation.z, rotation.w,
        )
        if not all(math.isfinite(value) for value in values):
            raise RuntimeError('/dobot_TCP に非有限値があります')
        norm = math.sqrt(sum(value * value for value in values[3:]))
        if abs(norm - 1.0) > 0.01:
            raise RuntimeError('/dobot_TCP の姿勢が正規化されていません')
        if abs(rotation.x) > 0.01 or abs(rotation.y) > 0.01:
            raise RuntimeError('/dobot_TCP の傾きは画像位置合わせに対応していません')
        yaw_rad = math.atan2(
            2.0 * (rotation.w * rotation.z + rotation.x * rotation.y),
            1.0 - 2.0 * (rotation.y * rotation.y + rotation.z * rotation.z),
        )
        return RobotPose(
            position.x * 1000.0, position.y * 1000.0, position.z * 1000.0,
            math.degrees(yaw_rad),
        )

    def _wait_initial_state(self) -> RobotPose:
        """時計・関節状態・手先姿勢の初回受信を待つ."""
        self._spin_until(
            lambda: (
                self._clock_ns > 0 and self._clock_advanced_s > 0.0
                and self._pose is not None and self._joints_received_s > 0.0
            ),
            self._float('data_timeout_s'),
            '時計・関節状態・手先姿勢の受信',
        )
        self._spin_until(
            self._joints_still,
            self._float('data_timeout_s'),
            '関節の静止',
        )
        return self._robot_pose()

    def _wait_target(self, reference_px: Point2D, min_stamp_ns: int, initial: bool) -> Point2D:
        """指定時刻以降の新鮮な検出結果から追跡対象を選択する."""
        center, axis_rad, size = self._wait_target_with_axis(reference_px, min_stamp_ns, initial)
        self._update_template(self._last_detection_stamp_ns, center, size)
        if axis_rad is not None:
            self._last_axis_rad = axis_rad
        return center

    def _wait_target_with_axis(
        self, reference_px: Point2D, min_stamp_ns: int, initial: bool,
    ) -> tuple[Point2D, float | None, Point2D]:
        """追跡対象の中心、画像上の長軸角 [rad]（不明時は None）、検出枠の大きさを取得する."""
        self._spin_until(
            lambda: (
                self._detections is not None
                and self._stamp_ns(self._detections.header.stamp) > min_stamp_ns
                and self._fresh_stamp(self._stamp_ns(self._detections.header.stamp))
                and time.monotonic() - self._detections_received_s <= self._float('max_data_age_s')
            ),
            self._float('data_timeout_s'),
            '新しいボルト検出結果の受信',
        )
        self._check_clock()
        msg = self._detections
        if msg is None:
            raise RuntimeError('ボルト検出結果を取得できません')
        self._last_detection_stamp_ns = self._stamp_ns(msg.header.stamp)
        # 新規選択は高い信頼度で行い、追跡中は予測位置の近くに限り低い信頼度も受け入れる
        min_confidence = self._float('min_confidence' if initial else 'tracking_min_confidence')
        centers = []
        axes: list[float | None] = []
        sizes: list[Point2D] = []
        for detection in msg.detections:
            if not any(
                result.hypothesis.class_id == 'bolt'
                and math.isfinite(result.hypothesis.score)
                and result.hypothesis.score >= min_confidence
                for result in detection.results
            ):
                continue
            size_x, size_y = detection.bbox.size_x, detection.bbox.size_y
            if not all(math.isfinite(size) and size > 0.0 for size in (size_x, size_y)):
                continue
            centers.append(Point2D(
                float(detection.bbox.center.position.x),
                float(detection.bbox.center.position.y),
            ))
            sizes.append(Point2D(float(size_x), float(size_y)))
            theta = float(detection.bbox.center.theta)
            axes.append(theta if math.isfinite(theta) else None)
        radius_name = 'initial_selection_radius_px' if initial else 'tracking_radius_px'
        # 初回選択は最も近い 1 本を選び、追跡中のみ取り違え防止のため一意性を要求する
        selected = select_target(
            centers, reference_px, self._float(radius_name), self._float('ambiguity_margin_px'),
            require_unique=not initial,
        )
        index = centers.index(selected)
        return selected, axes[index], sizes[index]

    def _check_target_pose(self, target_xy: Point2D, current: RobotPose) -> None:
        """観測高さを保ち、設定した作業範囲と総移動量を超えないことを確認する."""
        origin = self._origin_pose
        if origin is None:
            raise RuntimeError('初期姿勢が未設定です')
        if not all(math.isfinite(value) for value in (target_xy.x, target_xy.y)):
            raise ValueError('移動目標に非有限値があります')
        if not (
            self._float('workspace_x_min_mm') <= target_xy.x <= self._float('workspace_x_max_mm')
            and self._float('workspace_y_min_mm') <= target_xy.y
            <= self._float('workspace_y_max_mm')
            and self._float('workspace_x_min_mm') <= current.x_mm
            <= self._float('workspace_x_max_mm')
            and self._float('workspace_y_min_mm') <= current.y_mm
            <= self._float('workspace_y_max_mm')
            and self._float('observation_z_min_mm') <= current.z_mm
            <= self._float('observation_z_max_mm')
        ):
            raise RuntimeError('目標または現在姿勢が設定された作業範囲外です')
        commanded_yaw_deg = (
            origin.yaw_deg if self._commanded_yaw_deg is None else self._commanded_yaw_deg
        )
        if (
            abs(current.z_mm - origin.z_mm) > 3.0
            or abs(current.yaw_deg - commanded_yaw_deg) > 2.0
        ):
            raise RuntimeError('観測高さまたは手先角度が指令値から変化しました')
        max_offset_mm = self._float('max_total_offset_mm')
        if (
            math.hypot(target_xy.x - origin.x_mm, target_xy.y - origin.y_mm) > max_offset_mm
            or math.hypot(current.x_mm - origin.x_mm, current.y_mm - origin.y_mm) > max_offset_mm
        ):
            raise RuntimeError('初期姿勢からの総移動量が上限を超えます')

    def _wait_future(self, future: Future, timeout_s: float, description: str) -> None:
        """移動要求の応答を、時間制限付きで待つ."""
        self._spin_until(future.done, timeout_s, description)
        if future.exception() is not None:
            raise RuntimeError(f'{description} に失敗しました: {future.exception()}')

    def _move(self, target_xy: Point2D, yaw_deg: float | None = None) -> RobotPose:
        """シミュレータに XY 移動・手先回転を要求し、完了と実到達位置を確認する."""
        self._check_simulator_server()
        current = self._robot_pose()
        self._check_target_pose(target_xy, current)
        origin = self._origin_pose
        if origin is None:
            raise RuntimeError('初期姿勢が未設定です')
        if self._commanded_yaw_deg is None:
            self._commanded_yaw_deg = origin.yaw_deg
        target_yaw_deg = self._commanded_yaw_deg if yaw_deg is None else yaw_deg
        if not (
            math.isfinite(target_yaw_deg)
            and self._float('r_min_deg') <= target_yaw_deg <= self._float('r_max_deg')
        ):
            raise RuntimeError(f'手先回転角 {target_yaw_deg:.1f} deg が設定範囲外です')
        goal = PointToPoint.Goal()
        goal.motion_type = PointToPoint.Goal.MOTION_TYPE_MOVL_XYZ
        goal.target_pose = [target_xy.x, target_xy.y, origin.z_mm, target_yaw_deg]
        goal.velocity_ratio = self._float('motion_velocity_ratio')
        goal.acceleration_ratio = self._float('motion_acceleration_ratio')
        self.get_logger().info(
            f'移動を要求: x={target_xy.x:.2f} mm, y={target_xy.y:.2f} mm, '
            f'r={target_yaw_deg:.1f} deg'
        )
        self._pending_goal = self._action_client.send_goal_async(goal)
        self._wait_future(self._pending_goal, self._float('data_timeout_s'), '移動要求の応答')
        self._active_goal = self._pending_goal.result()
        self._pending_goal = None
        if self._active_goal is None or not self._active_goal.accepted:
            self._active_goal = None
            raise RuntimeError('移動要求が拒否されました')

        self._active_result = self._active_goal.get_result_async()
        deadline = time.monotonic() + self._float('action_timeout_s')
        while not self._active_result.done():
            if time.monotonic() >= deadline:
                raise TimeoutError('移動 Action がタイムアウトしました')
            rclpy.spin_once(self, timeout_sec=0.1)
            self._check_clock()
        self._wait_future(self._active_result, 0.1, '移動結果の取得')
        response = self._active_result.result()
        self._active_goal = None
        self._active_result = None
        if response is None:
            raise RuntimeError('移動 Action の結果がありません')
        if response.status != GoalStatus.STATUS_SUCCEEDED:
            raise RuntimeError(f'移動 Action が正常終了しませんでした: status={response.status}')
        achieved = response.result.achieved_pose
        if len(achieved) != 4 or not all(math.isfinite(value) for value in achieved):
            raise RuntimeError('移動 Action の到達姿勢が不正です')
        if math.hypot(achieved[0] - target_xy.x, achieved[1] - target_xy.y) > 3.0:
            raise RuntimeError('移動先への到達誤差が大きすぎます')
        if abs(achieved[2] - origin.z_mm) > 3.0 or abs(achieved[3] - target_yaw_deg) > 2.0:
            raise RuntimeError('移動後の観測高さまたは手先角度が不正です')
        self._commanded_yaw_deg = target_yaw_deg
        return RobotPose(*[float(value) for value in achieved])

    def _observe(self, previous_px: Point2D) -> tuple[Point2D, float | None]:
        """静止を確認後、新しい検出を複数フレーム平均して中心と長軸角を求める."""
        self._spin_until(self._joints_still, self._float('data_timeout_s'), '関節の整定')
        self._robot_pose()
        min_stamp_ns = self.get_clock().now().nanoseconds
        centers: list[Point2D] = []
        axes: list[float] = []
        reference = previous_px
        self._predicted_px = previous_px
        misses = 0
        last_error = ''
        # 検出が一時的に途切れるフレームは読み飛ばし、一定時間見つからない場合のみ見失いとする
        deadline = time.monotonic() + self._float('lost_target_timeout_s')
        while len(centers) < int(self.get_parameter('observation_samples').value):
            if time.monotonic() > deadline:
                raise ValueError(
                    f'追跡対象を検出できません（予測位置 ({previous_px.x:.0f}, '
                    f'{previous_px.y:.0f}) px、未検出 {misses} フレーム: {last_error}）'
                )
            try:
                center, axis_rad, size = self._wait_target_with_axis(
                    reference, min_stamp_ns, initial=False,
                )
            except ValueError as exc:
                min_stamp_ns = self._last_detection_stamp_ns
                # YOLO で見つからないフレームは、直前の見え方のテンプレートで追跡する
                match = self._match_tracked_template(min_stamp_ns, reference)
                if match is None:
                    misses += 1
                    last_error = str(exc)
                    continue
                center, axis_rad = match.center_px, None
                self._last_source = f'template {match.score:.2f}'
                if match.score >= self._float('template_update_score'):
                    self._update_template(
                        min_stamp_ns, center,
                        Point2D(self._template.shape[1], self._template.shape[0]),
                    )
            else:
                min_stamp_ns = self._last_detection_stamp_ns
                # YOLO の結果が見え方の一致する位置と大きく異なる場合は、隣のボルトとみなす
                match = self._match_tracked_template(min_stamp_ns, reference)
                if (
                    match is not None
                    and match.score >= self._float('template_update_score')
                    and math.hypot(
                        center.x - match.center_px.x, center.y - match.center_px.y,
                    ) > self._float('template_max_disagreement_px')
                ):
                    center, axis_rad = match.center_px, None
                    self._last_source = f'template {match.score:.2f}'
                else:
                    self._last_source = 'yolo'
                    self._update_template(min_stamp_ns, center, size)
            centers.append(center)
            reference = center
            # 見失いの判定は「最後に見つけてからの時間」で行う（検出の配信周期が遅くても誤判定しない）
            deadline = time.monotonic() + self._float('lost_target_timeout_s')
            if axis_rad is not None:
                axes.append(axis_rad)
        mean_center = Point2D(
            sum(point.x for point in centers) / len(centers),
            sum(point.y for point in centers) / len(centers),
        )
        self._tracked_px = mean_center
        if not axes:
            return mean_center, None
        # 長軸は 180 度対称なので角度を 2 倍して平均する
        mean_axis_rad = 0.5 * math.atan2(
            sum(math.sin(2.0 * value) for value in axes),
            sum(math.cos(2.0 * value) for value in axes),
        )
        self._last_axis_rad = mean_axis_rad
        return mean_center, mean_axis_rad

    def _settle_and_observe(self, previous_px: Point2D) -> Point2D:
        """移動後に整定を待ち、その後に取得された画像から対象を追跡する."""
        deadline = time.monotonic() + self._float('settle_time_s')
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
            self._check_clock()
        return self._observe(previous_px)[0]

    def _move_and_observe(
        self, target_xy: Point2D, previous_px: Point2D, yaw_deg: float | None = None,
        predict: bool = True,
    ) -> tuple[RobotPose, Point2D]:
        """
        目標へ移動し、整定後の新しい検出を、移動量から予測した位置の近くで探す.

        previous_px は移動直前の姿勢で観測した画像位置であること。predict=False の場合は
        previous_px をそのまま探索位置とする（過去に観測した姿勢へ戻る場合など）。
        """
        before = self._robot_pose()
        pose = self._move(target_xy, yaw_deg)
        expected_px = previous_px
        if predict and self._jacobian is not None:
            a, b, c, d = self._jacobian
            dx_mm = pose.x_mm - before.x_mm
            dy_mm = pose.y_mm - before.y_mm
            expected_px = Point2D(
                previous_px.x + a * dx_mm + b * dy_mm,
                previous_px.y + c * dx_mm + d * dy_mm,
            )
        target = self._settle_and_observe(expected_px)
        return pose, target

    def _calibrate(self, center: RobotPose, center_px: Point2D) -> tuple[
        tuple[float, float, float, float], Point2D
    ]:
        """現在位置の前後左右へ移動し、中心差分で局所的な画像ヤコビ行列を求める."""
        # カメラが傾いているため行列は位置で変わる。往復の差分で検出のぶれの影響も抑える
        self._status_text = 'calibrating'
        distance = self._float('calibration_step_mm')
        center_xy = Point2D(center.x_mm, center.y_mm)
        # 探索位置の予測が正しくなるよう、各移動には直前の姿勢での観測位置を渡す
        plus_x, plus_x_px = self._move_and_observe(
            Point2D(center.x_mm + distance, center.y_mm), center_px,
        )
        minus_x, minus_x_px = self._move_and_observe(
            Point2D(center.x_mm - distance, center.y_mm), plus_x_px,
        )
        returned_x, returned_x_px = self._move_and_observe(center_xy, minus_x_px)
        self._check_calibration_return(center, returned_x, center_px, returned_x_px)
        plus_y, plus_y_px = self._move_and_observe(
            Point2D(center.x_mm, center.y_mm + distance), returned_x_px,
        )
        minus_y, minus_y_px = self._move_and_observe(
            Point2D(center.x_mm, center.y_mm - distance), plus_y_px,
        )
        returned_y, returned_y_px = self._move_and_observe(center_xy, minus_y_px)
        self._check_calibration_return(center, returned_y, center_px, returned_y_px)
        jacobian = estimate_image_jacobian(
            Point2D(plus_x.x_mm - minus_x.x_mm, plus_x.y_mm - minus_x.y_mm),
            Point2D(plus_x_px.x - minus_x_px.x, plus_x_px.y - minus_x_px.y),
            Point2D(plus_y.x_mm - minus_y.x_mm, plus_y.y_mm - minus_y.y_mm),
            Point2D(plus_y_px.x - minus_y_px.x, plus_y_px.y - minus_y_px.y),
            self._float('calibration_min_motion_mm'),
            self._float('calibration_min_shift_px'),
        )
        self.get_logger().info(
            '画像校正が完了しました: ' + ', '.join(f'{value:.3f}' for value in jacobian)
            + ' [px/mm]'
        )
        self._jacobian = jacobian
        return jacobian, returned_y_px

    def _check_calibration_return(
        self, origin: RobotPose, returned: RobotPose, initial_px: Point2D, returned_px: Point2D,
    ) -> None:
        """校正後にほぼ同じ姿勢・検出位置へ戻ったことを確認する."""
        if math.hypot(returned.x_mm - origin.x_mm, returned.y_mm - origin.y_mm) > self._float(
            'calibration_return_tolerance_mm'
        ):
            raise RuntimeError('校正後に初期姿勢へ戻れませんでした')
        if math.hypot(returned_px.x - initial_px.x, returned_px.y - initial_px.y) > self._float(
            'calibration_return_tolerance_px'
        ):
            raise RuntimeError('校正前後の検出位置が一致せず、対象を追跡できません')

    def _open_gripper(self) -> None:
        """シミュレータのグリッパを開き、ボルトが指に隠れにくい状態にする."""
        service_name = self._string('gripper_service_name')
        self._check_simulator_server(service_name)
        self._spin_until(
            self._gripper_client.service_is_ready, self._float('data_timeout_s'),
            'グリッパサービスの接続',
        )
        request = GripperControl.Request()
        request.gripper_state = 'open'
        request.keep_compressor_running = False
        future = self._gripper_client.call_async(request)
        self._wait_future(future, self._float('data_timeout_s'), 'グリッパを開く要求')
        response = future.result()
        if response is None or not response.success:
            message = '' if response is None else response.message
            raise RuntimeError(f'グリッパを開けませんでした: {message}')
        self.get_logger().info('グリッパを開きました')
        self._spin_until(self._joints_still, self._float('data_timeout_s'), '関節の静止')

    def _select_initial_target(self, target_px: Point2D) -> Point2D:
        """グリッパ動作の整定後に撮影された画像の検出から、最初の対象を選ぶ."""
        # グリッパを開く前（指でボルトが隠れていた画像）の検出結果を使わないようにする
        deadline = time.monotonic() + self._float('settle_time_s')
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
            self._check_clock()
        selected = self._wait_target(
            target_px, self.get_clock().now().nanoseconds, initial=True,
        )
        self._tracked_px = selected
        self._status_text = 'selected'
        return selected

    def _align_xy(
        self, selected: Point2D, target_px: Point2D,
        jacobian: tuple[float, float, float, float],
    ) -> Point2D:
        """画像誤差が許容値以内になるまで XY を少しずつ移動する."""
        self._status_text = 'aligning XY'
        tolerance_px = self._float('alignment_tolerance_px')
        error = math.hypot(selected.x - target_px.x, selected.y - target_px.y)
        worsening_count = 0
        max_step_mm = self._float('max_step_mm')
        recoveries = 0
        for _ in range(int(self.get_parameter('max_alignment_steps').value)):
            if error <= tolerance_px:
                return selected
            step = compute_alignment_step(
                selected, target_px, jacobian, self._float('alignment_gain'), max_step_mm,
            )
            current = self._robot_pose()
            try:
                _, observed = self._move_and_observe(
                    Point2D(current.x_mm + step.x, current.y_mm + step.y), selected,
                )
            except ValueError as exc:
                # 見失った場合は、最後に見えていた位置へ戻り、移動量を半分にして再試行する
                recoveries += 1
                if recoveries > int(self.get_parameter('max_lost_recoveries').value):
                    raise
                self.get_logger().warn(f'{exc}。直前の位置へ戻って再試行します')
                _, selected = self._move_and_observe(
                    Point2D(current.x_mm, current.y_mm), selected, predict=False,
                )
                max_step_mm *= 0.5
                continue
            selected = observed
            previous_error = error
            error = math.hypot(selected.x - target_px.x, selected.y - target_px.y)
            self.get_logger().info(
                f'追跡位置 ({selected.x:.1f}, {selected.y:.1f}) px、誤差 {error:.1f} px'
                f'（最終フレーム: {self._last_source}）'
            )
            worsening_count = worsening_count + 1 if error > previous_error + 2.0 else 0
            if worsening_count >= 2:
                raise RuntimeError('画像誤差が連続して増加したため停止します')
        if error <= tolerance_px:
            return selected
        raise RuntimeError('最大移動回数までに位置合わせが完了しませんでした')

    def _align_rotation(
        self, selected: Point2D,
    ) -> tuple[Point2D, tuple[float, float, float, float]]:
        """その場で再校正し、ボルトの長軸に指の向きが合うよう手先を 1 回回転する."""
        jacobian, selected = self._calibrate(self._robot_pose(), selected)
        self._status_text = 'aligning rotation'
        selected, axis_rad = self._observe(selected)
        if axis_rad is None:
            # 現在位置で YOLO の向きが得られない場合は、直前に YOLO で得た向きで代用する
            axis_rad = self._last_axis_rad
            if axis_rad is None:
                raise RuntimeError('ボルトの向きを判定できません（YOLO で向きを取得できていません）')
            self.get_logger().warn(
                '現在位置で YOLO の向きを取得できないため、直前に取得した向きを使用します'
            )
        current = self._robot_pose()
        bolt_axis_base_rad = image_axis_to_base_angle_rad(axis_rad, jacobian)
        target_r_deg = compute_target_rotation_deg(
            bolt_axis_base_rad, math.atan2(current.y_mm, current.x_mm), current.yaw_deg,
            self._float('grip_axis_offset_deg'), self._float('r_min_deg'),
            self._float('r_max_deg'),
        )
        self.get_logger().info(
            f'ボルト長軸: 画像 {math.degrees(axis_rad):.1f} deg、'
            f'ロボット基準 {math.degrees(bolt_axis_base_rad):.1f} deg、'
            f'手先 r {current.yaw_deg:.1f} → {target_r_deg:.1f} deg'
        )
        # カメラは手先回転で動かないため、回転後に指と重なった画像で角度を測り直さない
        if abs(wrap_axis_angle_deg(target_r_deg - current.yaw_deg)) > self._float(
            'rotation_tolerance_deg'
        ):
            _, selected = self._move_and_observe(
                Point2D(current.x_mm, current.y_mm), selected, yaw_deg=target_r_deg,
            )
        return selected, jacobian

    def run(self) -> None:
        """操作者の承認後にグリッパを開き、校正・XY 位置合わせ・回転合わせを実施する."""
        self.get_logger().warn(
            'シミュレータ専用です。実機を切り離し、対象と周囲を確認してください。'
            'グリッパを開き、XY 移動と手先回転を行います。下降・把持は行いません。'
        )
        try:
            confirmation = input('シミュレータでの動作を開始するには START と入力: ').strip()
        except EOFError as exc:
            raise RuntimeError('端末から開始確認を取得できません') from exc
        if confirmation != 'START':
            raise RuntimeError('開始確認がなかったため移動しません')

        origin = self._wait_initial_state()
        self._origin_pose = origin
        self._commanded_yaw_deg = origin.yaw_deg
        self._check_target_pose(Point2D(origin.x_mm, origin.y_mm), origin)
        self._check_simulator_server()
        self._spin_until(
            self._action_client.server_is_ready, self._float('data_timeout_s'), '移動 Action の接続',
        )
        if bool(self.get_parameter('open_gripper').value):
            self._open_gripper()
        target_px = Point2D(self._float('target_x_px'), self._float('target_y_px'))
        selected = self._select_initial_target(target_px)
        self.get_logger().info(f'追跡対象: ({selected.x:.1f}, {selected.y:.1f}) px')
        align_rotation = bool(self.get_parameter('align_rotation').value)
        tolerance_px = self._float('alignment_tolerance_px')
        if (
            not align_rotation
            and math.hypot(selected.x - target_px.x, selected.y - target_px.y) <= tolerance_px
        ):
            self.get_logger().info('ボルト中心は既に許容範囲内です。移動は行いません')
            return

        jacobian, selected = self._calibrate(origin, selected)
        selected = self._align_xy(selected, target_px, jacobian)
        if align_rotation:
            selected, jacobian = self._align_rotation(selected)
            # カメラは回転しないが、指による隠れ等で中心が変わる場合に備えて再確認する
            selected = self._align_xy(selected, target_px, jacobian)
        error = math.hypot(selected.x - target_px.x, selected.y - target_px.y)
        self._status_text = f'done (error {error:.1f} px)'
        self.get_logger().info(f'位置合わせ完了: 誤差 {error:.1f} px。把持は行っていません')

    def cancel_motion(self) -> None:
        """未完了の移動要求があればキャンセルを試みる."""
        timeout_s = self._float('cancel_timeout_s')
        if self._pending_goal is not None:
            self._wait_future(self._pending_goal, timeout_s, '未確認の移動要求')
            self._active_goal = self._pending_goal.result()
            self._pending_goal = None
            if self._active_goal is not None and not self._active_goal.accepted:
                self._active_goal = None
        if self._active_goal is None:
            return
        self.get_logger().warn('移動 Action のキャンセルを要求します')
        result = self._active_result or self._active_goal.get_result_async()
        cancel = self._active_goal.cancel_goal_async()
        self._wait_future(cancel, timeout_s, '移動キャンセルの応答')
        self._wait_future(result, timeout_s, '移動 Action の停止結果')
        if result.result().status not in (GoalStatus.STATUS_CANCELED, GoalStatus.STATUS_SUCCEEDED):
            raise RuntimeError('移動 Action の停止状態を確認してください')
        self._active_goal = None
        self._active_result = None


def main(args: list[str] | None = None) -> int:
    """位置合わせプログラムのエントリーポイント."""
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node: VisualAlignmentNode | None = None
    exit_code = 0
    try:
        node = VisualAlignmentNode()
        node.run()
    except KeyboardInterrupt:
        exit_code = 1
        if node is not None:
            node.get_logger().warn('中断されました。移動中の場合は停止を試みます')
    except (ValueError, RuntimeError, TimeoutError) as exc:
        exit_code = 1
        if node is not None:
            node.get_logger().error(str(exc))
        else:
            print(f'位置合わせノードの初期化に失敗しました: {exc}')
    finally:
        if node is not None:
            try:
                node.cancel_motion()
            except (ValueError, RuntimeError, TimeoutError) as exc:
                exit_code = 1
                node.get_logger().error(
                    f'移動の停止を確認できません: {exc}。シミュレータの状態を確認してください'
                )
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return exit_code
