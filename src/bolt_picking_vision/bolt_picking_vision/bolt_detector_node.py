"""カメラ画像から YOLO でボルトを検出し ROS 2 トピックへ配信するノード."""

from bolt_picking_vision.bolt_detector_utils import (
    BoltDetection,
    draw_detections,
    extract_detections_from_ultralytics_result,
    load_yolo_model,
    normalize_string_list,
    save_image,
)
import math

from cv_bridge import CvBridge
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose


class BoltDetectorNode(Node):
    """オンハンドカメラ画像からボルトを検出する ROS 2 ノード."""

    def __init__(self) -> None:
        """パラメータを読み込み、YOLO モデルと送受信インターフェースを初期化する."""
        super().__init__('bolt_detector')

        self.declare_parameter('input_image_topic', '/camera/color/image_raw')
        self.declare_parameter('detections_topic', '/bolt_detector/detections')
        self.declare_parameter('debug_image_topic', '/bolt_detector/debug_image')
        self.declare_parameter('publish_debug_image', True)

        self.declare_parameter(
            'yolo.model_path', 'package://bolt_picking_vision/models/yoloe-11s-seg.pt'
        )
        self.declare_parameter('yolo.text_prompts', ['small metal object', 'metal bolt', 'screw'])
        self.declare_parameter('yolo.confidence_threshold', 0.10)
        self.declare_parameter('yolo.iou_threshold', 0.45)
        self.declare_parameter('yolo.image_size_px', 640)
        self.declare_parameter('yolo.device', 'cpu')
        self.declare_parameter('yolo.target_classes', [''])
        self.declare_parameter('yolo.output_class_name', 'bolt')
        self.declare_parameter('yolo.min_box_size_px', 8.0)
        self.declare_parameter('yolo.max_box_area_ratio', 0.25)
        self.declare_parameter('yolo.min_axis_aspect_ratio', 1.3)

        self.declare_parameter('output.save_detection_image', False)
        self.declare_parameter('output.save_image_path', '')
        self.declare_parameter('output.save_only_once', True)
        self.declare_parameter('output.save_only_when_detected', True)

        input_topic = str(self.get_parameter('input_image_topic').value)
        detections_topic = str(self.get_parameter('detections_topic').value)
        debug_image_topic = str(self.get_parameter('debug_image_topic').value)
        self._publish_debug_image = bool(self.get_parameter('publish_debug_image').value)

        self._model_path = str(self.get_parameter('yolo.model_path').value)
        self._text_prompts = normalize_string_list(
            list(self.get_parameter('yolo.text_prompts').value)
        )
        self._confidence_threshold = float(self.get_parameter('yolo.confidence_threshold').value)
        self._iou_threshold = float(self.get_parameter('yolo.iou_threshold').value)
        self._image_size_px = int(self.get_parameter('yolo.image_size_px').value)
        self._device = str(self.get_parameter('yolo.device').value)
        self._target_classes = normalize_string_list(
            list(self.get_parameter('yolo.target_classes').value)
        )
        self._output_class_name = str(self.get_parameter('yolo.output_class_name').value)
        self._min_box_size_px = float(self.get_parameter('yolo.min_box_size_px').value)
        self._max_box_area_ratio = float(self.get_parameter('yolo.max_box_area_ratio').value)
        self._min_axis_aspect_ratio = float(
            self.get_parameter('yolo.min_axis_aspect_ratio').value
        )

        self._save_detection_image = bool(self.get_parameter('output.save_detection_image').value)
        self._save_image_path = str(self.get_parameter('output.save_image_path').value)
        self._save_only_once = bool(self.get_parameter('output.save_only_once').value)
        self._save_only_when_detected = bool(
            self.get_parameter('output.save_only_when_detected').value
        )
        self._image_saved = False

        self._bridge = CvBridge()
        self.get_logger().info(
            f'YOLO モデルを読み込みます: model={self._model_path}, '
            f'prompts={self._text_prompts}, device={self._device}'
        )
        self._model = load_yolo_model(
            model_path=self._model_path,
            text_prompts=self._text_prompts,
        )
        self.get_logger().info('YOLO モデルの読み込みが完了しました')

        self._detections_pub = self.create_publisher(Detection2DArray, detections_topic, 10)
        self._debug_image_pub = self.create_publisher(Image, debug_image_topic, 10)
        self._image_sub = self.create_subscription(
            Image,
            input_topic,
            self._on_image,
            qos_profile_sensor_data,
        )

    def _build_detection_array_msg(
        self,
        header,
        detections: list[BoltDetection],
    ) -> Detection2DArray:
        """ボルト検出結果リストを vision_msgs/Detection2DArray メッセージへ変換する."""
        msg = Detection2DArray()
        msg.header = header
        for det in detections:
            det_msg = Detection2D()
            det_msg.header = header
            det_msg.bbox.center.position.x = det.center_x_px
            det_msg.bbox.center.position.y = det.center_y_px
            det_msg.bbox.size_x = det.width_px
            det_msg.bbox.size_y = det.height_px
            # 長軸角 [rad]（画像座標系）。向きが不明な場合は NaN
            det_msg.bbox.center.theta = (
                det.axis_angle_rad if det.axis_angle_rad is not None else math.nan
            )

            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id = det.class_name
            hypothesis.hypothesis.score = det.confidence
            det_msg.results.append(hypothesis)
            msg.detections.append(det_msg)
        return msg

    def _on_image(self, msg: Image) -> None:
        """カメラ画像受信時に YOLO 推論・結果配信・デバッグ画像保存を行う."""
        try:
            image_bgr = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f'画像変換に失敗しました: {exc}')
            return

        results = self._model.predict(
            source=image_bgr,
            conf=self._confidence_threshold,
            iou=self._iou_threshold,
            imgsz=self._image_size_px,
            device=self._device,
            verbose=False,
        )

        detections: list[BoltDetection] = []
        if results:
            detections = extract_detections_from_ultralytics_result(
                result=results[0],
                confidence_threshold=self._confidence_threshold,
                target_classes=self._target_classes,
                min_box_size_px=self._min_box_size_px,
                max_box_area_ratio=self._max_box_area_ratio,
                output_class_name=self._output_class_name,
                min_axis_aspect_ratio=self._min_axis_aspect_ratio,
            )

        det_array_msg = self._build_detection_array_msg(msg.header, detections)
        self._detections_pub.publish(det_array_msg)

        if not detections:
            self.get_logger().warning(
                'ボルトが検出されませんでした（安全停止用として空の検出結果を配信します）',
                throttle_duration_sec=2.0,
            )

        need_save = (
            self._save_detection_image
            and bool(self._save_image_path)
            and (not self._save_only_once or not self._image_saved)
            and (not self._save_only_when_detected or len(detections) > 0)
        )
        if not self._publish_debug_image and not need_save:
            return

        annotated_bgr = draw_detections(image_bgr, detections)
        if self._publish_debug_image:
            debug_msg = self._bridge.cv2_to_imgmsg(annotated_bgr, encoding='bgr8')
            debug_msg.header = msg.header
            self._debug_image_pub.publish(debug_msg)

        if need_save:
            saved_path = save_image(annotated_bgr, self._save_image_path)
            self._image_saved = True
            self.get_logger().info(
                f'検出結果画像を保存しました ({len(detections)} 件): {saved_path}'
            )


def main(args: list[str] | None = None) -> None:
    """ボルト検出ノードのエントリーポイント."""
    rclpy.init(args=args)
    node: BoltDetectorNode | None = None
    try:
        node = BoltDetectorNode()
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
