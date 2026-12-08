"""3 個の ArUco マーカによる 3 点平面推定と TF2 変換でボルト 3D 位置を配信するノード."""

import math

from bolt_picking_vision.aruco_plane_utils import (
    ArucoMarkerPoseCam,
    BoltPose3D,
    CameraIntrinsics,
    draw_pose_estimation_debug,
    estimate_plane_from_image_cam,
    is_within_workspace_xy_m,
    MarkerPositionSmoother,
    Plane3DCam,
    project_obb_axis_yaw_rad,
    project_pixel_to_plane_cam_m,
    transform_point_with_quaternion_m,
)
from bolt_picking_vision.bolt_detector_utils import save_image
from bolt_picking_vision.rviz_marker_utils import build_pose_estimator_marker_array
from cv_bridge import CvBridge
from geometry_msgs.msg import Pose, PoseArray
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection2DArray
from visualization_msgs.msg import MarkerArray


class BoltPoseEstimatorNode(Node):
    """3 個の ArUco マーカと YOLO 検出結果からボルトのロボット座標 3D 位置を推定するノード."""

    def __init__(self) -> None:
        """パラメータを読み込み、送受信インターフェースおよび TF2 バッファを初期化する."""
        super().__init__('bolt_pose_estimator')
        self._declare_parameters()
        self._load_parameters()

        self._bridge = CvBridge()
        self._smoother = MarkerPositionSmoother(window_size=self._smoothing_window_size)
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        self._intrinsics: CameraIntrinsics | None = None
        self._camera_frame_id: str = self._source_frame_override
        self._latest_image_bgr: np.ndarray | None = None
        self._latest_image_header = None
        self._latest_plane_cam: Plane3DCam | None = None
        self._latest_marker_poses: list[ArucoMarkerPoseCam] = []
        self._latest_bolt_poses: list[BoltPose3D] = []
        self._latest_plane_time_ns: int = 0
        self._latest_plane_error: str = 'ArUco マーカ未検出'
        self._last_detection_time_ns: int = 0
        self._debug_image_saved: bool = False

        self._bolt_poses_pub = self.create_publisher(PoseArray, self._bolt_poses_topic, 10)
        self._debug_image_pub = self.create_publisher(Image, self._debug_image_topic, 10)
        self._markers_pub = self.create_publisher(MarkerArray, self._markers_topic, 10)

        self._camera_info_sub = self.create_subscription(
            CameraInfo,
            self._camera_info_topic,
            self._on_camera_info,
            qos_profile_sensor_data,
        )
        self._image_sub = self.create_subscription(
            Image,
            self._input_image_topic,
            self._on_image,
            qos_profile_sensor_data,
        )
        self._detections_sub = self.create_subscription(
            Detection2DArray,
            self._detections_topic,
            self._on_detections,
            10,
        )

        self.get_logger().info(
            f'ボルト 3D 位置推定ノードを起動しました: '
            f'dict={self._aruco_dict_name}, ids={self._target_marker_ids}, '
            f'marker_size={self._marker_size_m * 1000.0:.1f}mm, '
            f'target_frame={self._target_frame}'
        )

    def _declare_parameters(self) -> None:
        """ROS パラメータのデフォルト値を宣言する."""
        self.declare_parameter('input_image_topic', '/camera/color/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/color/camera_info')
        self.declare_parameter('detections_topic', '/bolt_detector/detections')
        self.declare_parameter('bolt_poses_topic', '/bolt_pose_estimator/bolt_poses')
        self.declare_parameter('debug_image_topic', '/bolt_pose_estimator/debug_image')
        self.declare_parameter('publish_debug_image', True)
        self.declare_parameter('markers_topic', '/bolt_pose_estimator/markers')
        self.declare_parameter('publish_markers', True)

        self.declare_parameter('aruco.dictionary', 'DICT_4X4_50')
        self.declare_parameter('aruco.target_marker_ids', [0, 1, 2])
        self.declare_parameter('aruco.marker_size_m', 0.025)
        self.declare_parameter('aruco.use_subpix_refinement', True)
        self.declare_parameter('aruco.max_reprojection_error_px', 3.0)
        self.declare_parameter('aruco.smoothing_window_size', 5)

        self.declare_parameter('plane.min_triangle_area_m2', 0.0005)
        self.declare_parameter('plane.max_normal_angle_deg', 25.0)
        self.declare_parameter('plane.plane_height_offset_m', 0.006)
        self.declare_parameter('plane.min_depth_m', 0.05)
        self.declare_parameter('plane.max_depth_m', 1.50)
        self.declare_parameter('plane.max_age_s', 1.0)
        self.declare_parameter('plane.expected_surface_z_m', 0.006)
        self.declare_parameter('plane.max_z_deviation_m', 0.030)

        self.declare_parameter('tf.target_frame', 'magician_root_link')
        self.declare_parameter('tf.source_frame_override', '')
        self.declare_parameter('tf.lookup_timeout_s', 0.2)
        self.declare_parameter('tf.use_latest_transform', True)

        self.declare_parameter('pick.use_fixed_pick_z', True)
        self.declare_parameter('pick.fixed_pick_z_m', 0.006)

        self.declare_parameter('workspace.enable_check', True)
        self.declare_parameter('workspace.min_radius_m', 0.180)
        self.declare_parameter('workspace.max_radius_m', 0.320)
        self.declare_parameter('workspace.min_yaw_deg', -125.0)
        self.declare_parameter('workspace.max_yaw_deg', 125.0)

        self.declare_parameter('output.save_debug_image', False)
        self.declare_parameter('output.save_image_path', '')
        self.declare_parameter('output.save_only_once', True)
        self.declare_parameter('output.save_only_when_detected', True)

    def _load_parameters(self) -> None:
        """宣言済み ROS パラメータをインスタンス属性へ読み込む."""
        self._input_image_topic = str(self.get_parameter('input_image_topic').value)
        self._camera_info_topic = str(self.get_parameter('camera_info_topic').value)
        self._detections_topic = str(self.get_parameter('detections_topic').value)
        self._bolt_poses_topic = str(self.get_parameter('bolt_poses_topic').value)
        self._debug_image_topic = str(self.get_parameter('debug_image_topic').value)
        self._publish_debug_image = bool(self.get_parameter('publish_debug_image').value)
        self._markers_topic = str(self.get_parameter('markers_topic').value)
        self._publish_markers = bool(self.get_parameter('publish_markers').value)

        self._aruco_dict_name = str(self.get_parameter('aruco.dictionary').value)
        self._target_marker_ids = [
            int(mid) for mid in list(self.get_parameter('aruco.target_marker_ids').value)
        ]
        self._marker_size_m = float(self.get_parameter('aruco.marker_size_m').value)
        self._use_subpix = bool(self.get_parameter('aruco.use_subpix_refinement').value)
        self._max_reproj_error_px = float(
            self.get_parameter('aruco.max_reprojection_error_px').value
        )
        self._smoothing_window_size = int(
            self.get_parameter('aruco.smoothing_window_size').value
        )

        self._min_triangle_area_m2 = float(
            self.get_parameter('plane.min_triangle_area_m2').value
        )
        self._max_normal_angle_deg = float(
            self.get_parameter('plane.max_normal_angle_deg').value
        )
        self._plane_height_offset_m = float(
            self.get_parameter('plane.plane_height_offset_m').value
        )
        self._min_depth_m = float(self.get_parameter('plane.min_depth_m').value)
        self._max_depth_m = float(self.get_parameter('plane.max_depth_m').value)
        self._plane_max_age_s = float(self.get_parameter('plane.max_age_s').value)
        self._expected_surface_z_m = float(
            self.get_parameter('plane.expected_surface_z_m').value
        )
        self._max_z_deviation_m = float(self.get_parameter('plane.max_z_deviation_m').value)

        self._target_frame = str(self.get_parameter('tf.target_frame').value)
        self._source_frame_override = str(
            self.get_parameter('tf.source_frame_override').value
        ).strip()
        self._tf_lookup_timeout_s = float(self.get_parameter('tf.lookup_timeout_s').value)
        self._use_latest_tf = bool(self.get_parameter('tf.use_latest_transform').value)

        self._use_fixed_pick_z = bool(self.get_parameter('pick.use_fixed_pick_z').value)
        self._fixed_pick_z_m = float(self.get_parameter('pick.fixed_pick_z_m').value)

        self._workspace_check_enabled = bool(self.get_parameter('workspace.enable_check').value)
        self._workspace_min_radius_m = float(self.get_parameter('workspace.min_radius_m').value)
        self._workspace_max_radius_m = float(self.get_parameter('workspace.max_radius_m').value)
        self._workspace_min_yaw_deg = float(self.get_parameter('workspace.min_yaw_deg').value)
        self._workspace_max_yaw_deg = float(self.get_parameter('workspace.max_yaw_deg').value)

        self._save_debug_image = bool(self.get_parameter('output.save_debug_image').value)
        self._save_image_path = str(self.get_parameter('output.save_image_path').value)
        self._save_only_once = bool(self.get_parameter('output.save_only_once').value)
        self._save_only_when_detected = bool(
            self.get_parameter('output.save_only_when_detected').value
        )

    def _on_camera_info(self, msg: CameraInfo) -> None:
        """受信した CameraInfo からカメラ内部行列・歪み係数・フレーム ID を更新する."""
        k_arr = np.asarray(msg.k, dtype=np.float64).reshape(3, 3)
        if k_arr[0, 0] <= 0.0 or k_arr[1, 1] <= 0.0:
            self.get_logger().warning(
                '無効な CameraInfo（焦点距離 <= 0）を受信したため無視します',
                throttle_duration_sec=2.0,
            )
            return
        d_arr = np.asarray(msg.d, dtype=np.float64) if len(msg.d) > 0 else np.zeros(5)
        self._intrinsics = CameraIntrinsics(
            camera_matrix=k_arr,
            dist_coeffs=d_arr,
            width_px=int(msg.width),
            height_px=int(msg.height),
        )
        if not self._source_frame_override and msg.header.frame_id:
            self._camera_frame_id = msg.header.frame_id

    def _on_image(self, msg: Image) -> None:
        """カメラ画像から 3 個の ArUco マーカを検出し、3 点作業平面を更新する."""
        try:
            image_bgr = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f'画像変換に失敗しました: {exc}')
            return

        self._latest_image_bgr = image_bgr
        self._latest_image_header = msg.header
        if not self._source_frame_override and not self._camera_frame_id and msg.header.frame_id:
            self._camera_frame_id = msg.header.frame_id

        if self._intrinsics is None:
            self.get_logger().warning(
                'CameraInfo 未受信のため ArUco 平面推定を待機しています',
                throttle_duration_sec=2.0,
            )
            return

        plane_cam, marker_poses, err_msg = estimate_plane_from_image_cam(
            image_bgr=image_bgr,
            intrinsics=self._intrinsics,
            marker_size_m=self._marker_size_m,
            dict_name=self._aruco_dict_name,
            target_marker_ids=self._target_marker_ids,
            use_subpix_refinement=self._use_subpix,
            max_reprojection_error_px=self._max_reproj_error_px,
            min_triangle_area_m2=self._min_triangle_area_m2,
            max_normal_angle_deg=self._max_normal_angle_deg,
            smoother=self._smoother,
        )

        now_ns = self.get_clock().now().nanoseconds
        self._latest_marker_poses = marker_poses
        if plane_cam is not None:
            self._latest_plane_cam = plane_cam
            self._latest_plane_time_ns = now_ns
            self._latest_plane_error = ''
        else:
            self._latest_plane_error = err_msg
            self.get_logger().warning(
                f'ArUco 3 点平面の推定に失敗しました: {err_msg}',
                throttle_duration_sec=2.0,
            )

        # bolt_detector 未起動時でも ArUco 検出状況を確認できるようデバッグ画像・マーカを配信する
        if (now_ns - self._last_detection_time_ns) > int(1.0e9):
            self._latest_bolt_poses = []
            self._publish_rviz_markers(msg.header.stamp, now_ns=now_ns)
            if self._publish_debug_image:
                self._publish_or_save_debug(
                    image_bgr=image_bgr,
                    header=msg.header,
                    bolt_poses=[],
                    status_text='' if plane_cam is not None else f'Plane NG: {err_msg}',
                )

    def _lookup_camera_to_target_transform(self, stamp_msg) -> tuple[
        tuple[float, float, float],
        tuple[float, float, float, float],
    ] | None:
        """TF2 からカメラ光学フレーム → ターゲットフレームの剛体変換を取得する."""
        source_frame = self._source_frame_override or self._camera_frame_id
        if not source_frame:
            self.get_logger().error(
                'カメラ座標フレーム ID が未確定のため TF 変換できません',
                throttle_duration_sec=2.0,
            )
            return None

        query_time = Time() if self._use_latest_tf else Time.from_msg(stamp_msg)
        timeout = Duration(seconds=self._tf_lookup_timeout_s)
        try:
            tf_stamped = self._tf_buffer.lookup_transform(
                self._target_frame,
                source_frame,
                query_time,
                timeout=timeout,
            )
        except TransformException as exc:
            self.get_logger().error(
                f'TF 変換の取得に失敗しました ({source_frame} -> {self._target_frame}): {exc}',
                throttle_duration_sec=2.0,
            )
            return None

        trans = tf_stamped.transform.translation
        rot = tf_stamped.transform.rotation
        return (
            (float(trans.x), float(trans.y), float(trans.z)),
            (float(rot.x), float(rot.y), float(rot.z), float(rot.w)),
        )

    def _publish_empty_poses(self, stamp_msg) -> None:
        """安全停止用として空の PoseArray を配信し、ボルト可視化マーカもクリアする."""
        msg = PoseArray()
        msg.header.stamp = stamp_msg
        msg.header.frame_id = self._target_frame
        self._bolt_poses_pub.publish(msg)
        self._latest_bolt_poses = []
        self._publish_rviz_markers(stamp_msg)

    def _on_detections(self, msg: Detection2DArray) -> None:
        """YOLO 2D 検出結果受信時に各ボルトの 3D 位置を推定しロボット座標系で配信する."""
        now_ns = self.get_clock().now().nanoseconds
        self._last_detection_time_ns = now_ns

        if self._intrinsics is None:
            self.get_logger().warning(
                'CameraInfo 未受信のため空のボルト 3D 位置を配信します',
                throttle_duration_sec=2.0,
            )
            self._publish_empty_poses(msg.header.stamp)
            return

        plane_age_s = (now_ns - self._latest_plane_time_ns) / 1e9
        if self._latest_plane_cam is None or plane_age_s > self._plane_max_age_s:
            self.get_logger().warning(
                f'有効な ArUco 3 点平面がないため安全停止用として空の結果を配信します '
                f'({self._latest_plane_error})',
                throttle_duration_sec=2.0,
            )
            self._publish_empty_poses(msg.header.stamp)
            if self._latest_image_bgr is not None and self._latest_image_header is not None:
                self._publish_or_save_debug(
                    image_bgr=self._latest_image_bgr,
                    header=self._latest_image_header,
                    bolt_poses=[],
                    status_text=f'Plane NG: {self._latest_plane_error}',
                )
            return

        if not msg.detections:
            self.get_logger().warning(
                'ボルト未検出のため安全停止用として空の 3D 位置を配信します',
                throttle_duration_sec=2.0,
            )
            self._publish_empty_poses(msg.header.stamp)
            if self._latest_image_bgr is not None and self._latest_image_header is not None:
                self._publish_or_save_debug(
                    image_bgr=self._latest_image_bgr,
                    header=self._latest_image_header,
                    bolt_poses=[],
                )
            return

        tf_result = self._lookup_camera_to_target_transform(msg.header.stamp)
        if tf_result is None:
            self._publish_empty_poses(msg.header.stamp)
            return
        trans_m, quat_xyzw = tf_result

        pose_array = PoseArray()
        pose_array.header.stamp = msg.header.stamp
        pose_array.header.frame_id = self._target_frame
        bolt_poses_3d: list[BoltPose3D] = []

        for det in msg.detections:
            u_px = float(det.bbox.center.position.x)
            v_px = float(det.bbox.center.position.y)
            class_name = 'bolt'
            confidence = 0.0
            if det.results:
                class_name = str(det.results[0].hypothesis.class_id or 'bolt')
                confidence = float(det.results[0].hypothesis.score)

            pt_cam_m = project_pixel_to_plane_cam_m(
                u_px=u_px,
                v_px=v_px,
                intrinsics=self._intrinsics,
                plane_cam=self._latest_plane_cam,
                plane_height_offset_m=self._plane_height_offset_m,
                min_depth_m=self._min_depth_m,
                max_depth_m=self._max_depth_m,
            )
            if pt_cam_m is None:
                self.get_logger().warning(
                    f'ピクセル ({u_px:.1f}, {v_px:.1f}) と作業平面の交点計算に失敗しました',
                    throttle_duration_sec=2.0,
                )
                continue

            bx_m, by_m, bz_m = transform_point_with_quaternion_m(
                point_m=pt_cam_m,
                translation_m=trans_m,
                quaternion_xyzw=quat_xyzw,
            )

            if self._max_z_deviation_m > 0.0:
                z_diff_m = abs(bz_m - self._expected_surface_z_m)
                if z_diff_m > self._max_z_deviation_m:
                    self.get_logger().warning(
                        f'推定 Z 座標 ({bz_m * 1000.0:.1f}mm) が期待高さ '
                        f'({self._expected_surface_z_m * 1000.0:.1f}mm) から大きく乖離しているため除外します',
                        throttle_duration_sec=2.0,
                    )
                    continue

            if self._workspace_check_enabled and not is_within_workspace_xy_m(
                x_m=bx_m,
                y_m=by_m,
                min_radius_m=self._workspace_min_radius_m,
                max_radius_m=self._workspace_max_radius_m,
                min_yaw_deg=self._workspace_min_yaw_deg,
                max_yaw_deg=self._workspace_max_yaw_deg,
            ):
                self.get_logger().warning(
                    f'推定ボルト位置 ({bx_m * 1000.0:.1f}, {by_m * 1000.0:.1f})mm が'
                    'ロボット可動範囲外のため除外します',
                    throttle_duration_sec=2.0,
                )
                continue

            yaw_base_rad = project_obb_axis_yaw_rad(
                u_px=u_px,
                v_px=v_px,
                length_px=float(det.bbox.size_x),
                angle_rad=float(det.bbox.center.theta),
                intrinsics=self._intrinsics,
                plane_cam=self._latest_plane_cam,
                plane_height_offset_m=self._plane_height_offset_m,
                min_depth_m=self._min_depth_m,
                max_depth_m=self._max_depth_m,
                translation_m=trans_m,
                quaternion_xyzw=quat_xyzw,
            )
            if yaw_base_rad is None:
                self.get_logger().warning(
                    'OBB 長軸の平面投影に失敗したため除外します',
                    throttle_duration_sec=2.0,
                )
                continue

            out_z_m = self._fixed_pick_z_m if self._use_fixed_pick_z else bz_m
            pose_msg = Pose()
            pose_msg.position.x = bx_m
            pose_msg.position.y = by_m
            pose_msg.position.z = out_z_m
            pose_msg.orientation.z = math.sin(yaw_base_rad / 2.0)
            pose_msg.orientation.w = math.cos(yaw_base_rad / 2.0)
            pose_array.poses.append(pose_msg)

            bolt_poses_3d.append(
                BoltPose3D(
                    class_name=class_name,
                    confidence=confidence,
                    center_x_px=u_px,
                    center_y_px=v_px,
                    position_cam_m=pt_cam_m,
                    position_base_m=(bx_m, by_m, out_z_m),
                )
            )

        if not pose_array.poses:
            self.get_logger().warning(
                '検出結果から有効な姿勢を生成できないため配信せず、制御をタイムアウトさせます',
                throttle_duration_sec=2.0,
            )
            self._latest_bolt_poses = []
            self._publish_rviz_markers(msg.header.stamp, now_ns=now_ns)
            return
        self._bolt_poses_pub.publish(pose_array)
        self._latest_bolt_poses = bolt_poses_3d
        self._publish_rviz_markers(msg.header.stamp, now_ns=now_ns)

        if self._latest_image_bgr is not None and self._latest_image_header is not None:
            self._publish_or_save_debug(
                image_bgr=self._latest_image_bgr,
                header=self._latest_image_header,
                bolt_poses=bolt_poses_3d,
            )

    def _publish_rviz_markers(self, stamp_msg, now_ns: int | None = None) -> None:
        """RViz2 用の 3D 可視化 MarkerArray（ArUco・作業平面・推定ボルト・可動範囲）を配信する."""
        if not self._publish_markers:
            return
        current_ns = self.get_clock().now().nanoseconds if now_ns is None else now_ns
        plane_age_s = (current_ns - self._latest_plane_time_ns) / 1e9
        valid_plane = (
            self._latest_plane_cam
            if (self._latest_plane_cam is not None and plane_age_s <= self._plane_max_age_s)
            else None
        )
        source_frame = self._source_frame_override or self._camera_frame_id
        marker_array = build_pose_estimator_marker_array(
            stamp_msg=stamp_msg,
            target_frame_id=self._target_frame,
            camera_frame_id=source_frame,
            marker_poses=self._latest_marker_poses,
            plane_cam=valid_plane,
            bolt_poses=self._latest_bolt_poses,
            marker_size_m=self._marker_size_m,
            workspace_enabled=self._workspace_check_enabled,
            workspace_min_radius_m=self._workspace_min_radius_m,
            workspace_max_radius_m=self._workspace_max_radius_m,
            workspace_min_yaw_deg=self._workspace_min_yaw_deg,
            workspace_max_yaw_deg=self._workspace_max_yaw_deg,
            workspace_z_m=self._fixed_pick_z_m if self._use_fixed_pick_z else 0.0,
        )
        self._markers_pub.publish(marker_array)

    def _publish_or_save_debug(
        self,
        image_bgr: np.ndarray,
        header,
        bolt_poses: list[BoltPose3D],
        status_text: str = '',
    ) -> None:
        """デバッグ画像の配信および必要に応じたファイル保存を行う."""
        need_save = (
            self._save_debug_image
            and bool(self._save_image_path)
            and (not self._save_only_once or not self._debug_image_saved)
            and (not self._save_only_when_detected or len(bolt_poses) > 0)
        )
        if not self._publish_debug_image and not need_save:
            return

        annotated_bgr = draw_pose_estimation_debug(
            image_bgr=image_bgr,
            marker_poses=self._latest_marker_poses,
            plane_cam=self._latest_plane_cam,
            bolt_poses=bolt_poses,
            intrinsics=self._intrinsics,
            axis_length_m=self._marker_size_m * 0.8,
            status_text=status_text,
        )
        if self._publish_debug_image:
            debug_msg = self._bridge.cv2_to_imgmsg(annotated_bgr, encoding='bgr8')
            debug_msg.header = header
            self._debug_image_pub.publish(debug_msg)

        if need_save:
            saved_path = save_image(annotated_bgr, self._save_image_path)
            self._debug_image_saved = True
            self.get_logger().info(
                f'3D 位置推定デバッグ画像を保存しました ({len(bolt_poses)} 件): {saved_path}'
            )


def main(args: list[str] | None = None) -> None:
    """ボルト 3D 位置推定ノードのエントリーポイント."""
    rclpy.init(args=args)
    node: BoltPoseEstimatorNode | None = None
    try:
        node = BoltPoseEstimatorNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
