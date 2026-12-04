"""YOLO の 2D 検出をロボット基準座標の把持候補へ変換するノード."""

import math

import numpy as np

from geometry_msgs.msg import Quaternion
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import (
    Detection2DArray,
    Detection3D,
    Detection3DArray,
    ObjectHypothesisWithPose,
)

from bolt_picking_manipulation.grasp_geometry_utils import (
    image_axis_to_base_yaw_rad,
    project_pixel_to_plane,
    quaternion_to_rotation_matrix,
)


class GraspPoseEstimatorNode(Node):
    """検出中心の視線と作業面の交点から、把持位置とボルト長軸の向きを求めて配信する."""

    def __init__(self) -> None:
        """パラメータ・通信・TF を初期化する."""
        super().__init__('grasp_pose_estimator')
        self.declare_parameter('detections_topic', '/bolt_detector/detections')
        self.declare_parameter('camera_info_topic', '/camera/color/camera_info')
        self.declare_parameter('candidates_topic', '/grasp_pose_estimator/grasp_candidates')
        self.declare_parameter('base_frame', 'magician_base_link')
        # 空の場合は画像のフレーム名を使う。実機では camera_tf_publisher のフレームを指定する
        self.declare_parameter('camera_frame', '')
        self.declare_parameter('class_id', 'bolt')
        self.declare_parameter('min_confidence', 0.03)
        # ロボット基準座標での作業面（ケース底面）の高さと、射影に使うボルト上面までの高さ
        self.declare_parameter('work_surface_z_mm', -129.3)
        self.declare_parameter('projection_height_mm', 4.0)
        self.declare_parameter('axis_projection_step_px', 10.0)
        self.declare_parameter('tf_timeout_s', 0.2)
        # 短いボルトなど向きが判定できない検出も、手先を回さない向き（放射方向）で候補にする
        self.declare_parameter('allow_unknown_axis', True)

        self._base_frame = str(self.get_parameter('base_frame').value)
        self._camera_frame = str(self.get_parameter('camera_frame').value)
        self._class_id = str(self.get_parameter('class_id').value)
        self._min_confidence = float(self.get_parameter('min_confidence').value)
        self._plane_z_m = (
            float(self.get_parameter('work_surface_z_mm').value)
            + float(self.get_parameter('projection_height_mm').value)
        ) / 1000.0
        self._axis_step_px = float(self.get_parameter('axis_projection_step_px').value)
        self._tf_timeout = Duration(seconds=float(self.get_parameter('tf_timeout_s').value))
        self._allow_unknown_axis = bool(self.get_parameter('allow_unknown_axis').value)
        if not math.isfinite(self._plane_z_m) or self._axis_step_px <= 0.0:
            raise ValueError('作業面の高さまたは axis_projection_step_px が不正です')

        self._camera_matrix: np.ndarray | None = None
        self._dist_coeffs = np.zeros(5)
        self._tf_buffer = Buffer()
        # 検出コールバック内で TF を待っても受信が止まらないよう、TF は別スレッドで受信する
        self._tf_listener = TransformListener(self._tf_buffer, self, spin_thread=True)
        self._pub = self.create_publisher(
            Detection3DArray, str(self.get_parameter('candidates_topic').value), 10,
        )
        self.create_subscription(
            CameraInfo, str(self.get_parameter('camera_info_topic').value),
            self._on_camera_info, 10,
        )
        self.create_subscription(
            Detection2DArray, str(self.get_parameter('detections_topic').value),
            self._on_detections, 10,
        )

    def _on_camera_info(self, msg: CameraInfo) -> None:
        """カメラ内部パラメータを記録する."""
        matrix = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        if matrix[0, 0] <= 0.0 or matrix[1, 1] <= 0.0:
            return
        self._camera_matrix = matrix
        self._dist_coeffs = np.array(msg.d, dtype=np.float64) if len(msg.d) else np.zeros(5)

    def _on_detections(self, msg: Detection2DArray) -> None:
        """撮影時刻のカメラ姿勢を使い、各検出を作業面へ射影して把持候補を配信する."""
        if self._camera_matrix is None:
            self.get_logger().warn('camera_info を受信していません', throttle_duration_sec=5.0)
            return
        try:
            # カメラは手先とともに動くため、画像の撮影時刻の姿勢を使う
            transform = self._tf_buffer.lookup_transform(
                self._base_frame, self._camera_frame or msg.header.frame_id,
                Time.from_msg(msg.header.stamp),
                self._tf_timeout,
            )
        except TransformException as exc:
            self.get_logger().warn(
                f'カメラ姿勢を取得できません: {exc}', throttle_duration_sec=5.0,
            )
            return
        rotation = transform.transform.rotation
        translation = transform.transform.translation
        rotation_base_cam = quaternion_to_rotation_matrix(
            rotation.x, rotation.y, rotation.z, rotation.w,
        )
        camera_position = np.array([translation.x, translation.y, translation.z])

        out = Detection3DArray()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self._base_frame
        for detection in msg.detections:
            score = max(
                (
                    result.hypothesis.score for result in detection.results
                    if result.hypothesis.class_id == self._class_id
                    and math.isfinite(result.hypothesis.score)
                ),
                default=-1.0,
            )
            axis_image_rad = float(detection.bbox.center.theta)
            axis_known = math.isfinite(axis_image_rad)
            if score < self._min_confidence or not (axis_known or self._allow_unknown_axis):
                continue
            center_px = (
                float(detection.bbox.center.position.x),
                float(detection.bbox.center.position.y),
            )
            point = project_pixel_to_plane(
                center_px[0], center_px[1], self._camera_matrix, self._dist_coeffs,
                rotation_base_cam, camera_position, self._plane_z_m,
            )
            if point is None:
                continue
            if axis_known:
                yaw_rad = image_axis_to_base_yaw_rad(
                    center_px, axis_image_rad, self._camera_matrix, self._dist_coeffs,
                    rotation_base_cam, camera_position, self._plane_z_m, self._axis_step_px,
                )
            else:
                # 細長くない（向きの影響が小さい）物体は、手先回転 r = 0 となる放射方向で掴む
                yaw_rad = math.atan2(point[1], point[0])
            if yaw_rad is None:
                continue
            out.detections.append(self._build_detection(msg, point, yaw_rad, score))
        self._pub.publish(out)

    def _build_detection(
        self, msg: Detection2DArray, point_m: np.ndarray, yaw_rad: float, score: float,
    ) -> Detection3D:
        """把持位置 [m] とボルト長軸の向きを Detection3D に格納する."""
        detection = Detection3D()
        detection.header.stamp = msg.header.stamp
        detection.header.frame_id = self._base_frame
        detection.bbox.center.position.x = float(point_m[0])
        detection.bbox.center.position.y = float(point_m[1])
        detection.bbox.center.position.z = float(point_m[2])
        detection.bbox.center.orientation = Quaternion(
            z=math.sin(yaw_rad / 2.0), w=math.cos(yaw_rad / 2.0),
        )
        result = ObjectHypothesisWithPose()
        result.hypothesis.class_id = self._class_id
        result.hypothesis.score = float(score)
        result.pose.pose = detection.bbox.center
        detection.results.append(result)
        return detection


def main(args: list[str] | None = None) -> None:
    """把持姿勢推定ノードのエントリーポイント."""
    rclpy.init(args=args)
    node = GraspPoseEstimatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
