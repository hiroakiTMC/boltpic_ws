"""実機のオンハンドカメラの TF を、Dobot の TCP 位置と校正済みの取付姿勢から配信するノード."""

import math

from geometry_msgs.msg import PoseStamped, TransformStamped
import rclpy
from rclpy.node import Node
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from bolt_picking_manipulation.camera_extrinsics_utils import (
    CameraMount,
    link4_pose_in_base,
    matrix_to_quaternion,
)


class CameraTfPublisherNode(Node):
    """
    magician_base_link → link_4 相当フレーム（TCP 位置・第 1 軸の向き）と、カメラの固定 TF を配信する.

    magician_ros2 は TCP の TF しか配信せず、手先回転 r で回る TCP フレームにはカメラを固定できないため、
    r に依存しない link_4 相当のフレームを作る。
    """

    def __init__(self) -> None:
        """パラメータ・購読・TF 配信を初期化する."""
        super().__init__('camera_tf_publisher')
        self.declare_parameter('tcp_topic', '/dobot_TCP')
        self.declare_parameter('base_frame', 'magician_base_link')
        # robot_state_publisher の magician_link_4 と重複しないよう別名にする
        self.declare_parameter('link4_frame', 'onhand_link_4')
        self.declare_parameter('camera_frame', 'onhand_camera_optical_frame')
        self.declare_parameter('mount_xyz_m', [0.108, 0.0, -0.015])
        self.declare_parameter('mount_rpy_rad', [0.0, 0.490, 0.0])

        xyz = [float(v) for v in self.get_parameter('mount_xyz_m').value]
        rpy = [float(v) for v in self.get_parameter('mount_rpy_rad').value]
        if len(xyz) != 3 or len(rpy) != 3 or not all(math.isfinite(v) for v in xyz + rpy):
            raise ValueError('mount_xyz_m / mount_rpy_rad は有限値 3 要素で指定してください')
        self._base_frame = str(self.get_parameter('base_frame').value)
        self._link4_frame = str(self.get_parameter('link4_frame').value)
        camera_frame = str(self.get_parameter('camera_frame').value)

        position, rotation = CameraMount(*xyz, *rpy).optical_pose_in_link4()
        static = TransformStamped()
        static.header.stamp = self.get_clock().now().to_msg()
        static.header.frame_id = self._link4_frame
        static.child_frame_id = camera_frame
        static.transform.translation.x = float(position[0])
        static.transform.translation.y = float(position[1])
        static.transform.translation.z = float(position[2])
        qx, qy, qz, qw = matrix_to_quaternion(rotation)
        static.transform.rotation.x = qx
        static.transform.rotation.y = qy
        static.transform.rotation.z = qz
        static.transform.rotation.w = qw
        self._static_broadcaster = StaticTransformBroadcaster(self)
        self._static_broadcaster.sendTransform(static)

        self._broadcaster = TransformBroadcaster(self)
        self.create_subscription(
            PoseStamped, str(self.get_parameter('tcp_topic').value), self._on_tcp, 10,
        )
        self.get_logger().info(
            f'カメラ取付姿勢: xyz={xyz} m, rpy={rpy} rad（{self._link4_frame} → {camera_frame}）'
        )

    def _on_tcp(self, msg: PoseStamped) -> None:
        """TCP 位置 [m] の受信ごとに link_4 相当フレームを配信する."""
        tcp_m = [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z]
        if not all(math.isfinite(v) for v in tcp_m) or math.hypot(tcp_m[0], tcp_m[1]) < 1e-6:
            return
        position, rotation = link4_pose_in_base(tcp_m)
        transform = TransformStamped()
        transform.header.stamp = msg.header.stamp
        transform.header.frame_id = self._base_frame
        transform.child_frame_id = self._link4_frame
        transform.transform.translation.x = float(position[0])
        transform.transform.translation.y = float(position[1])
        transform.transform.translation.z = float(position[2])
        qx, qy, qz, qw = matrix_to_quaternion(rotation)
        transform.transform.rotation.x = qx
        transform.transform.rotation.y = qy
        transform.transform.rotation.z = qz
        transform.transform.rotation.w = qw
        self._broadcaster.sendTransform(transform)


def main(args: list[str] | None = None) -> None:
    """カメラ TF 配信ノードのエントリーポイント."""
    rclpy.init(args=args)
    node = CameraTfPublisherNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
