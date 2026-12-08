"""撮影姿勢への単発移動を実行する ROS 2 ノード."""

import math

from action_msgs.msg import GoalStatus
from bolt_picking_control.bolt_picker_utils import (
    MOTION_TYPE_MOVJ_ANGLE,
    PickAndPlaceConfig,
    RobotKinematicsConfig,
    build_capture_step,
)
from dobot_msgs.action import PointToPoint
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node


class CapturePoseMoverNode(Node):
    """設定済みの撮影姿勢へ一度だけ移動するノード."""

    def __init__(self) -> None:
        super().__init__('capture_pose_mover')
        self.declare_parameter('ptp_action_name', '/PTP_action')
        self.declare_parameter('timing.server_wait_timeout_s', 15.0)
        self.declare_parameter('timing.ptp_timeout_s', 20.0)
        self.declare_parameter('capture.motion_type', MOTION_TYPE_MOVJ_ANGLE)
        self.declare_parameter('capture.target_pose', [0.0, 25.0, -5.0, 0.0])
        self.declare_parameter('motion.transit_velocity_ratio', 0.5)
        self.declare_parameter('motion.transit_acceleration_ratio', 0.5)

        for name, value in (
            ('base_height_m', 0.131305),
            ('rear_arm_length_mm', 135.0),
            ('forearm_length_mm', 147.0),
            ('tool_radial_offset_m', 0.060),
            ('tool_z_offset_m', -0.105),
            ('axis_1_min_deg', -125.0),
            ('axis_1_max_deg', 125.0),
            ('axis_2_min_deg', -5.0),
            ('axis_2_max_deg', 90.0),
            ('axis_3_min_deg', -15.0),
            ('axis_3_max_deg', 70.0),
            ('axis_4_min_deg', -150.0),
            ('axis_4_max_deg', 150.0),
        ):
            self.declare_parameter(f'robot.{name}', value)

        self._ptp_action_name = str(self.get_parameter('ptp_action_name').value)
        self._server_wait_timeout_s = float(
            self.get_parameter('timing.server_wait_timeout_s').value
        )
        self._ptp_timeout_s = float(self.get_parameter('timing.ptp_timeout_s').value)
        self._ptp_client = ActionClient(self, PointToPoint, self._ptp_action_name)

    def move_to_capture(self) -> bool:
        """撮影姿勢への移動を実行し、成功したかを返す."""
        target_raw = list(self.get_parameter('capture.target_pose').value)
        if len(target_raw) != 4:
            self.get_logger().error('capture.target_pose は 4 要素で指定してください')
            return False
        target_pose = (
            float(target_raw[0]),
            float(target_raw[1]),
            float(target_raw[2]),
            float(target_raw[3]),
        )

        kinematics = RobotKinematicsConfig(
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
        config = PickAndPlaceConfig(
            capture_motion_type=int(self.get_parameter('capture.motion_type').value),
            capture_target=target_pose,
            transit_velocity_ratio=float(
                self.get_parameter('motion.transit_velocity_ratio').value
            ),
            transit_acceleration_ratio=float(
                self.get_parameter('motion.transit_acceleration_ratio').value
            ),
        )
        step, error = build_capture_step(config, kinematics)
        if step is None:
            self.get_logger().error(error)
            return False
        if not all(
            math.isfinite(ratio) and 0.0 < ratio <= 1.0
            for ratio in (step.velocity_ratio, step.acceleration_ratio)
        ):
            self.get_logger().error('移動速度・加速度比は 0 より大きく 1 以下で指定してください')
            return False
        if not all(
            math.isfinite(timeout) and timeout > 0.0
            for timeout in (self._server_wait_timeout_s, self._ptp_timeout_s)
        ):
            self.get_logger().error('アクション待機時間は 0 より大きい有限値で指定してください')
            return False
        if step.motion_type is None or step.target_pose is None:
            self.get_logger().error('撮影姿勢の移動目標が設定されていません')
            return False

        if not self._ptp_client.wait_for_server(timeout_sec=self._server_wait_timeout_s):
            self.get_logger().error(
                f'{self._ptp_action_name} が {self._server_wait_timeout_s:.1f}s以内に'
                '起動しませんでした'
            )
            return False

        goal = PointToPoint.Goal()
        goal.motion_type = int(step.motion_type)
        goal.target_pose = [float(value) for value in step.target_pose]
        goal.velocity_ratio = step.velocity_ratio
        goal.acceleration_ratio = step.acceleration_ratio
        self.get_logger().info(
            f'撮影姿勢へ移動します: mode={goal.motion_type}, target={goal.target_pose}'
        )

        goal_future = self._ptp_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(
            self, goal_future, timeout_sec=self._server_wait_timeout_s
        )
        if not goal_future.done():
            self.get_logger().error('撮影姿勢への移動ゴール応答がタイムアウトしました')
            return False
        goal_handle = goal_future.result()
        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error('撮影姿勢への移動ゴールが拒否されました')
            return False

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(
            self, result_future, timeout_sec=self._ptp_timeout_s
        )
        if not result_future.done():
            self.get_logger().error('撮影姿勢への移動がタイムアウトしました。停止を要求します')
            cancel_future = goal_handle.cancel_goal_async()
            rclpy.spin_until_future_complete(self, cancel_future, timeout_sec=5.0)
            if not cancel_future.done():
                self.get_logger().error('移動ゴールのキャンセル応答もタイムアウトしました')
            else:
                cancel_response = cancel_future.result()
                if cancel_response is None or not cancel_response.goals_canceling:
                    self.get_logger().error('移動ゴールのキャンセルが受理されませんでした')
            return False

        result = result_future.result()
        if result is None or result.status != GoalStatus.STATUS_SUCCEEDED:
            status = None if result is None else result.status
            self.get_logger().error(f'撮影姿勢への移動に失敗しました (status={status})')
            return False

        self.get_logger().info('撮影姿勢への移動が完了しました')
        return True


def main(args: list[str] | None = None) -> int:
    """ノードのエントリポイント."""
    rclpy.init(args=args)
    node = CapturePoseMoverNode()
    try:
        return 0 if node.move_to_capture() else 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
