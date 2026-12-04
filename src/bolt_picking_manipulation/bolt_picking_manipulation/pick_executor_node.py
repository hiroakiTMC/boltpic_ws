"""把持候補に従ってボルトをピックし、置き場所へ運ぶノード."""

from collections import deque
import math
import time
from typing import Callable

from action_msgs.msg import GoalStatus
from dobot_msgs.action import PointToPoint
from dobot_msgs.srv import GripperControl
import rclpy
from rclpy.action import ActionClient
from rclpy.action.client import ClientGoalHandle
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.task import Future
from sensor_msgs.msg import JointState
from vision_msgs.msg import Detection3DArray

from bolt_picking_manipulation.grasp_geometry_utils import (
    AreaBounds,
    compute_tcp_target,
    GraspCandidate,
    select_grasp_candidate,
    TcpTarget,
)

ARM_JOINTS = tuple(f'magician_joint_{index}' for index in range(1, 5))


class PickExecutorNode(Node):
    """観測姿勢で撮影した把持候補から 1 本ずつピックし、見えなくなるまで繰り返す."""

    def __init__(self) -> None:
        """パラメータと通信先を初期化する."""
        super().__init__('pick_executor')
        defaults = {
            'candidates_topic': '/grasp_pose_estimator/grasp_candidates',
            'joint_states_topic': '/joint_states',
            'action_name': '/PTP_action',
            'gripper_service_name': '/dobot_gripper_service',
            'require_simulator': True,
            'simulator_node_name': 'dobot_sim_controller',
            'grasp_check_mode': 'jaw',
            'grasp_check_radius_mm': 10.0,
            'keep_compressor_running': False,
            'hover_only': False,
            'hover_tip_height_mm': 20.0,
            'hover_wait_s': 3.0,
            'observation_pose': [230.0, 0.0, 120.0, 0.0],
            'tool_offset_mm': 60.0,
            'finger_tip_offset_z_mm': 82.5,
            'work_surface_z_mm': -129.3,
            'grasp_tip_height_mm': 2.0,
            'approach_height_mm': 50.0,
            'place_gripper_x_mm': 120.0,
            'place_gripper_y_mm': 150.0,
            'place_tip_height_mm': 30.0,
            'grip_axis_offset_deg': 0.0,
            'r_min_deg': -140.0,
            'r_max_deg': 140.0,
            'min_confidence': 0.03,
            'grasp_area_x_min_mm': 217.0,
            'grasp_area_x_max_mm': 303.0,
            'grasp_area_y_min_mm': -68.0,
            'grasp_area_y_max_mm': 68.0,
            'grasp_radius_min_mm': 212.0,
            'grasp_radius_max_mm': 330.0,
            'jaw_half_span_mm': 21.5,
            'max_grasp_shift_mm': 7.0,
            'jaw_half_width_mm': 6.0,
            'min_neighbor_distance_mm': 25.0,
            'jaw_joint_name': 'magician_joint_prismatic_l',
            'min_grasped_jaw_opening_mm': 1.0,
            'max_picks': 10,
            'max_consecutive_failures': 2,
            'travel_velocity_ratio': 0.3,
            'travel_acceleration_ratio': 0.3,
            'approach_velocity_ratio': 0.1,
            'approach_acceleration_ratio': 0.1,
            'still_joint_range_rad': 0.005,
            'settle_time_s': 1.0,
            'gripper_settle_s': 1.0,
            'data_timeout_s': 10.0,
            'action_timeout_s': 30.0,
            'cancel_timeout_s': 5.0,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self._validate_parameters()

        self._candidates: Detection3DArray | None = None
        self._joint_history: deque[tuple[float, tuple[float, ...]]] = deque()
        self._jaw_position_m: float | None = None
        self._joints_received_s = 0.0
        self._active_goal: ClientGoalHandle | None = None
        self._active_result: Future | None = None

        self.create_subscription(
            Detection3DArray, self._string('candidates_topic'), self._on_candidates, 10,
        )
        self.create_subscription(
            JointState, self._string('joint_states_topic'), self._on_joints,
            qos_profile_sensor_data,
        )
        self._action_client = ActionClient(self, PointToPoint, self._string('action_name'))
        self._gripper_client = self.create_client(
            GripperControl, self._string('gripper_service_name'),
        )

    def _float(self, name: str) -> float:
        """数値パラメータを取得する."""
        return float(self.get_parameter(name).value)

    def _string(self, name: str) -> str:
        """文字列パラメータを取得する."""
        return str(self.get_parameter(name).value)

    def _validate_parameters(self) -> None:
        """動作に使用するパラメータを検証する."""
        positive = (
            'tool_offset_mm', 'finger_tip_offset_z_mm', 'approach_height_mm',
            'place_tip_height_mm', 'jaw_half_span_mm', 'min_grasped_jaw_opening_mm',
            'travel_velocity_ratio', 'travel_acceleration_ratio', 'approach_velocity_ratio',
            'approach_acceleration_ratio', 'still_joint_range_rad', 'settle_time_s',
            'gripper_settle_s', 'data_timeout_s', 'action_timeout_s', 'cancel_timeout_s',
            'grasp_check_radius_mm', 'hover_tip_height_mm', 'hover_wait_s',
        )
        for name in positive:
            value = self._float(name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f'{name} は有限の正の値である必要があります')
        for name in ('travel_velocity_ratio', 'approach_velocity_ratio'):
            if self._float(name) > 0.5:
                raise ValueError(f'{name} は 0.5 以下にしてください')
        if self._string('grasp_check_mode') not in ('jaw', 'vision', 'none'):
            raise ValueError('grasp_check_mode は jaw / vision / none のいずれかです')
        if not bool(self.get_parameter('require_simulator').value) and bool(
            self.get_parameter('use_sim_time').value
        ):
            raise ValueError('実機（require_simulator: false）では use_sim_time: false にしてください')
        if self._float('grasp_tip_height_mm') < 0.0:
            raise ValueError('grasp_tip_height_mm は 0 以上にしてください')
        pose = list(self.get_parameter('observation_pose').value)
        if len(pose) != 4 or not all(math.isfinite(float(v)) for v in pose):
            raise ValueError('observation_pose は [x_mm, y_mm, z_mm, r_deg] で指定してください')
        for lower, upper in (
            ('grasp_area_x_min_mm', 'grasp_area_x_max_mm'),
            ('grasp_area_y_min_mm', 'grasp_area_y_max_mm'),
            ('r_min_deg', 'r_max_deg'),
            ('grasp_radius_min_mm', 'grasp_radius_max_mm'),
        ):
            if not self._float(lower) < self._float(upper):
                raise ValueError(f'{lower} / {upper} が不正です')
        for name in ('max_picks', 'max_consecutive_failures'):
            if int(self.get_parameter(name).value) <= 0:
                raise ValueError(f'{name} は 1 以上である必要があります')

    def _on_candidates(self, msg: Detection3DArray) -> None:
        """最新の把持候補を記録する."""
        self._candidates = msg

    def _on_joints(self, msg: JointState) -> None:
        """関節位置を記録し、静止判定用の履歴を更新する."""
        positions = dict(zip(msg.name, msg.position))
        jaw = positions.get(self._string('jaw_joint_name'))
        if jaw is not None and math.isfinite(jaw):
            self._jaw_position_m = float(jaw)
        if not all(key in positions and math.isfinite(positions[key]) for key in ARM_JOINTS):
            return
        now_s = time.monotonic()
        self._joints_received_s = now_s
        self._joint_history.append((now_s, tuple(float(positions[key]) for key in ARM_JOINTS)))
        while self._joint_history and now_s - self._joint_history[0][0] > self._float(
            'settle_time_s'
        ):
            self._joint_history.popleft()

    def _joints_still(self) -> bool:
        """直近 settle_time_s の間、関節位置の変動幅が許容値以内か判定する."""
        now_s = time.monotonic()
        if not self._joint_history or now_s - self._joints_received_s > 0.5:
            return False
        if now_s - self._joint_history[0][0] < 0.9 * self._float('settle_time_s'):
            return False
        values = [item[1] for item in self._joint_history]
        tolerance = self._float('still_joint_range_rad')
        return all(
            max(v[i] for v in values) - min(v[i] for v in values) <= tolerance
            for i in range(len(ARM_JOINTS))
        )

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

    def _wait_future(self, future: Future, timeout_s: float, description: str) -> None:
        """Future の完了を時間制限付きで待つ."""
        self._spin_until(future.done, timeout_s, description)
        if future.exception() is not None:
            raise RuntimeError(f'{description} に失敗しました: {future.exception()}')

    def _sleep(self, duration_s: float) -> None:
        """コールバックを処理しながら待つ."""
        deadline = time.monotonic() + duration_s
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)

    def _check_simulator(self) -> None:
        """実機への誤送信を防ぐため、移動 Action の提供元がシミュレータだけか確認する."""
        if not bool(self.get_parameter('require_simulator').value):
            return
        if not bool(self.get_parameter('use_sim_time').value):
            raise RuntimeError('シミュレータ専用モードでは use_sim_time:=true が必要です')
        service_name = self._string('action_name').rstrip('/') + '/_action/send_goal'
        expected = [(self._string('simulator_node_name'), '/')]
        deadline = time.monotonic() + self._float('data_timeout_s')
        providers: list[tuple[str, str]] = []
        while time.monotonic() < deadline:
            providers = [
                (name, namespace)
                for name, namespace in self.get_node_names_and_namespaces()
                if any(
                    service == service_name
                    for service, _ in self.get_service_names_and_types_by_node(name, namespace)
                )
            ]
            if providers:
                break
            rclpy.spin_once(self, timeout_sec=0.1)
        if providers != expected:
            raise RuntimeError(f'移動 Action の提供元がシミュレータ単独ではありません: {providers}')

    def _move(self, x_mm: float, y_mm: float, z_mm: float, r_deg: float, linear: bool) -> None:
        """Dobot TCP を指定姿勢へ移動し、正常終了を確認する."""
        goal = PointToPoint.Goal()
        goal.motion_type = (
            PointToPoint.Goal.MOTION_TYPE_MOVL_XYZ if linear
            else PointToPoint.Goal.MOTION_TYPE_MOVJ_XYZ
        )
        goal.target_pose = [float(x_mm), float(y_mm), float(z_mm), float(r_deg)]
        prefix = 'approach' if linear else 'travel'
        goal.velocity_ratio = self._float(f'{prefix}_velocity_ratio')
        goal.acceleration_ratio = self._float(f'{prefix}_acceleration_ratio')
        self.get_logger().info(
            f'移動: x={x_mm:.1f} y={y_mm:.1f} z={z_mm:.1f} mm, r={r_deg:.1f} deg'
            f'（{"直線" if linear else "関節補間"}）'
        )
        send = self._action_client.send_goal_async(goal)
        self._wait_future(send, self._float('data_timeout_s'), '移動要求の応答')
        handle = send.result()
        if handle is None or not handle.accepted:
            raise RuntimeError('移動要求が拒否されました（可動範囲外の可能性があります）')
        self._active_goal = handle
        self._active_result = handle.get_result_async()
        self._wait_future(self._active_result, self._float('action_timeout_s'), '移動 Action')
        response = self._active_result.result()
        self._active_goal = None
        self._active_result = None
        if response is None or response.status != GoalStatus.STATUS_SUCCEEDED:
            status = None if response is None else response.status
            raise RuntimeError(f'移動 Action が正常終了しませんでした: status={status}')

    def _gripper(self, state: str) -> None:
        """グリッパを開閉し、動作完了まで待つ."""
        self._spin_until(
            self._gripper_client.service_is_ready, self._float('data_timeout_s'),
            'グリッパサービスの接続',
        )
        request = GripperControl.Request()
        request.gripper_state = state
        request.keep_compressor_running = bool(
            self.get_parameter('keep_compressor_running').value
        )
        future = self._gripper_client.call_async(request)
        self._wait_future(future, self._float('data_timeout_s'), f'グリッパ {state} 要求')
        response = future.result()
        if response is None or not response.success:
            raise RuntimeError(f'グリッパを {state} にできませんでした')
        self._sleep(self._float('gripper_settle_s'))

    def _is_holding(self) -> bool:
        """閉じた指が物体に当たって止まっているか（何かを挟んでいるか）判定する."""
        if self._jaw_position_m is None:
            raise RuntimeError('グリッパの指の位置を取得できません')
        return abs(self._jaw_position_m) * 1000.0 >= self._float('min_grasped_jaw_opening_mm')

    def _observe_candidates(self) -> list[GraspCandidate]:
        """静止後に撮影された画像の把持候補を取得する."""
        self._spin_until(self._joints_still, self._float('data_timeout_s'), '関節の静止')
        min_stamp_ns = self.get_clock().now().nanoseconds

        def fresh() -> bool:
            msg = self._candidates
            if msg is None:
                return False
            stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
            return stamp_ns > min_stamp_ns

        self._spin_until(fresh, self._float('data_timeout_s'), '静止後の把持候補の受信')
        msg = self._candidates
        assert msg is not None
        candidates = []
        for detection in msg.detections:
            center = detection.bbox.center
            yaw_rad = 2.0 * math.atan2(center.orientation.z, center.orientation.w)
            score = max((r.hypothesis.score for r in detection.results), default=0.0)
            candidates.append(GraspCandidate(
                center.position.x * 1000.0, center.position.y * 1000.0, yaw_rad, score,
            ))
        return candidates

    def _grasp_z_mm(self) -> float:
        """指先を作業面から grasp_tip_height_mm の高さに置く TCP の z [mm]."""
        return (
            self._float('work_surface_z_mm') + self._float('grasp_tip_height_mm')
            + self._float('finger_tip_offset_z_mm')
        )

    def _pick_and_place(self, target: TcpTarget) -> bool:
        """真上から下降して把持し、置き場所で離す。把持できなかった場合は False を返す."""
        grasp_z = self._grasp_z_mm()
        approach_z = grasp_z + self._float('approach_height_mm')
        self._gripper('open')
        self._move(target.x_mm, target.y_mm, approach_z, target.r_deg, linear=False)
        self._move(target.x_mm, target.y_mm, grasp_z, target.r_deg, linear=True)
        self._gripper('close')
        # 実機の空気圧グリッパは指の位置を計測できないため、jaw モード以外では判定しない
        check_jaw = self._string('grasp_check_mode') == 'jaw'
        holding = not check_jaw or self._is_holding()
        self._move(target.x_mm, target.y_mm, approach_z, target.r_deg, linear=True)
        if not holding or (check_jaw and not self._is_holding()):
            self.get_logger().warn('ボルトを把持できませんでした。グリッパを開いて再観測します')
            self._gripper('open')
            return False

        place = compute_tcp_target(
            GraspCandidate(
                self._float('place_gripper_x_mm'), self._float('place_gripper_y_mm'),
                math.radians(target.r_deg) + math.atan2(target.y_mm, target.x_mm), 1.0,
            ),
            self._float('tool_offset_mm'), 0.0,
            self._float('r_min_deg'), self._float('r_max_deg'),
        )
        place_z = (
            self._float('work_surface_z_mm') + self._float('place_tip_height_mm')
            + self._float('finger_tip_offset_z_mm')
        )
        self._move(place.x_mm, place.y_mm, max(place_z, approach_z), place.r_deg, linear=False)
        self._move(place.x_mm, place.y_mm, place_z, place.r_deg, linear=True)
        self._gripper('open')
        self._move(place.x_mm, place.y_mm, max(place_z, approach_z), place.r_deg, linear=True)
        return True

    def _hover(self, target: TcpTarget) -> None:
        """把持せず、指先を作業面から hover_tip_height_mm の高さで対象の真上に止める（位置確認用）."""
        hover_z = (
            self._float('work_surface_z_mm') + self._float('hover_tip_height_mm')
            + self._float('finger_tip_offset_z_mm')
        )
        approach_z = max(hover_z, self._grasp_z_mm() + self._float('approach_height_mm'))
        self._gripper('open')
        self._move(target.x_mm, target.y_mm, approach_z, target.r_deg, linear=False)
        self._move(target.x_mm, target.y_mm, hover_z, target.r_deg, linear=True)
        self.get_logger().info(
            f'確認モード: 指先を作業面から {self._float("hover_tip_height_mm"):.0f} mm 上で停止しています。'
            'ボルトとのずれを確認してください'
        )
        self._sleep(self._float('hover_wait_s'))
        self._move(target.x_mm, target.y_mm, approach_z, target.r_deg, linear=True)

    def _confirm_start(self) -> None:
        """操作者に開始確認を求める（実機では別のキーワードを要求する）."""
        real = not bool(self.get_parameter('require_simulator').value)
        keyword = 'REAL' if real else 'START'
        if real:
            self.get_logger().warn(
                '実機モードです。作業範囲に人や障害物がないこと、非常停止にすぐ手が届くこと、'
                '作業面の高さとカメラ校正値が実測済みであることを確認してください。'
            )
        mode = '確認モード（把持しない）' if bool(self.get_parameter('hover_only').value) else (
            '下降・把持・搬送'
        )
        self.get_logger().warn(f'ロボットが動作します: {mode}')
        try:
            confirmation = input(f'開始するには {keyword} と入力: ').strip()
        except EOFError as exc:
            raise RuntimeError('端末から開始確認を取得できません') from exc
        if confirmation != keyword:
            raise RuntimeError('開始確認がなかったため動作しません')

    def stop_compressor(self) -> None:
        """コンプレッサーを動かし続けた場合、正常終了時にグリッパを開いて停止する."""
        if not bool(self.get_parameter('keep_compressor_running').value):
            return
        if not self._gripper_client.service_is_ready():
            return
        request = GripperControl.Request()
        request.gripper_state = 'open'
        request.keep_compressor_running = False
        future = self._gripper_client.call_async(request)
        self._wait_future(future, self._float('data_timeout_s'), 'コンプレッサー停止要求')

    def run(self) -> None:
        """操作者の承認後、ボルトが見えなくなるまでピック・アンド・プレースを繰り返す."""
        self._confirm_start()
        self._check_simulator()
        self._spin_until(
            self._action_client.server_is_ready, self._float('data_timeout_s'),
            '移動 Action の接続',
        )
        observation = [float(v) for v in self.get_parameter('observation_pose').value]
        area = AreaBounds(
            self._float('grasp_area_x_min_mm'), self._float('grasp_area_x_max_mm'),
            self._float('grasp_area_y_min_mm'), self._float('grasp_area_y_max_mm'),
        )
        picked = 0
        failures = 0
        # vision モードで、まだ成否を確認していない把持位置 [mm]
        unverified: tuple[float, float] | None = None
        max_failures = int(self.get_parameter('max_consecutive_failures').value)
        for _ in range(int(self.get_parameter('max_picks').value) + 1):
            self._move(*observation, linear=False)
            # 置き場所のボルトや指の誤検出など、作業範囲（ケース内）の外の検出は対象にしない
            candidates = [
                c for c in self._observe_candidates()
                if area.contains(c.gripper_x_mm, c.gripper_y_mm)
            ]
            if unverified is not None:
                # 掴んだはずの位置にボルトが残っていれば、把持に失敗したとみなす
                if any(
                    math.hypot(c.gripper_x_mm - unverified[0], c.gripper_y_mm - unverified[1])
                    <= self._float('grasp_check_radius_mm')
                    for c in candidates
                ):
                    failures += 1
                    self.get_logger().warn('前回の位置にボルトが残っています（把持失敗）')
                    if failures >= max_failures:
                        raise RuntimeError('把持に連続して失敗したため停止します')
                else:
                    picked += 1
                    failures = 0
                    self.get_logger().info(f'{picked} 本目のピックを画像で確認しました')
                unverified = None
            if picked >= int(self.get_parameter('max_picks').value):
                break
            if not candidates:
                if picked == 0:
                    raise RuntimeError('ボルトを検出できません')
                self.get_logger().info(
                    f'作業範囲内にボルトが見えなくなりました。{picked} 本をピックしました'
                )
                return
            selected, reasons = select_grasp_candidate(
                candidates, self._float('min_confidence'), area,
                self._float('jaw_half_span_mm'), self._float('min_neighbor_distance_mm'),
                (self._float('grasp_radius_min_mm'), self._float('grasp_radius_max_mm')),
                self._float('max_grasp_shift_mm'), self._float('jaw_half_width_mm'),
            )
            for reason in reasons:
                self.get_logger().info(f'候補を除外: {reason}')
            if selected is None:
                raise RuntimeError(
                    f'把持できないボルトが残っています（{picked} 本ピック済み。壁際・可動範囲外・信頼度不足）'
                )
            target = compute_tcp_target(
                selected, self._float('tool_offset_mm'), self._float('grip_axis_offset_deg'),
                self._float('r_min_deg'), self._float('r_max_deg'),
            )
            self.get_logger().info(
                f'把持対象: ({selected.gripper_x_mm:.1f}, {selected.gripper_y_mm:.1f}) mm, '
                f'長軸 {math.degrees(selected.axis_yaw_rad):.1f} deg, '
                f'信頼度 {selected.score:.2f} → TCP ({target.x_mm:.1f}, {target.y_mm:.1f}) mm, '
                f'r {target.r_deg:.1f} deg'
            )
            if bool(self.get_parameter('hover_only').value):
                self._hover(target)
                self._move(*observation, linear=False)
                self.get_logger().info('確認モードを終了しました（把持は行っていません）')
                return
            succeeded = self._pick_and_place(target)
            if self._string('grasp_check_mode') == 'vision':
                unverified = (selected.gripper_x_mm, selected.gripper_y_mm)
            elif succeeded:
                picked += 1
                failures = 0
                self.get_logger().info(f'{picked} 本目を置き場所へ運びました')
            else:
                failures += 1
                if failures >= max_failures:
                    raise RuntimeError('把持に連続して失敗したため停止します')
        self._move(*observation, linear=False)
        self.get_logger().info(f'最大ピック回数に達しました。{picked} 本をピックしました')

    def cancel_motion(self) -> None:
        """実行中の移動があればキャンセルする."""
        if self._active_goal is None:
            return
        self.get_logger().warn('移動 Action のキャンセルを要求します')
        cancel = self._active_goal.cancel_goal_async()
        self._wait_future(cancel, self._float('cancel_timeout_s'), '移動キャンセルの応答')
        self._active_goal = None
        self._active_result = None


def main(args: list[str] | None = None) -> int:
    """ピッキング実行ノードのエントリーポイント."""
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node: PickExecutorNode | None = None
    exit_code = 0
    try:
        node = PickExecutorNode()
        node.run()
        node.stop_compressor()
    except KeyboardInterrupt:
        exit_code = 1
        if node is not None:
            node.get_logger().warn('中断されました。移動中の場合は停止を試みます')
    except (ValueError, RuntimeError, TimeoutError) as exc:
        exit_code = 1
        if node is not None:
            node.get_logger().error(str(exc))
        else:
            print(f'ピッキングノードの初期化に失敗しました: {exc}')
    finally:
        if node is not None:
            try:
                node.cancel_motion()
            except (RuntimeError, TimeoutError) as exc:
                exit_code = 1
                node.get_logger().error(f'移動の停止を確認できません: {exc}')
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return exit_code
