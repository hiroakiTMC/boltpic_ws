"""YOLO ボルト検出の純粋ロジック（後処理・描画・モデル読込、ROS 非依存）."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class BoltDetection:
    """単一ボルトの 2D 検出結果（画像座標系 [px]）."""

    class_name: str
    confidence: float
    x1_px: float
    y1_px: float
    x2_px: float
    y2_px: float
    angle_rad: float | None = None

    @property
    def center_x_px(self) -> float:
        """バウンディングボックス中心 X 座標 [px] を返す."""
        return 0.5 * (self.x1_px + self.x2_px)

    @property
    def center_y_px(self) -> float:
        """バウンディングボックス中心 Y 座標 [px] を返す."""
        return 0.5 * (self.y1_px + self.y2_px)

    @property
    def width_px(self) -> float:
        """バウンディングボックス幅 [px] を返す."""
        return max(0.0, self.x2_px - self.x1_px)

    @property
    def height_px(self) -> float:
        """バウンディングボックス高さ [px] を返す."""
        return max(0.0, self.y2_px - self.y1_px)


def normalize_string_list(values: Sequence[str] | None) -> list[str]:
    """空文字や空白のみの要素を除いた文字列リストを返す."""
    if not values:
        return []
    return [item.strip() for item in values if item and item.strip()]


def parse_yolo_boxes(
    xyxy_list: Sequence[Sequence[float]],
    conf_list: Sequence[float],
    cls_id_list: Sequence[int | float],
    names_map: Mapping[int, str],
    confidence_threshold: float,
    target_classes: Sequence[str] | None = None,
    min_box_size_px: float = 0.0,
    max_box_area_ratio: float = 1.0,
    image_width_px: int = 0,
    image_height_px: int = 0,
    output_class_name: str = '',
) -> list[BoltDetection]:
    """推論出力のバウンディングボックス配列をフィルタ・整形し、信頼度降順で返す."""
    allowed_classes = {name.lower() for name in normalize_string_list(target_classes)}
    override_class = output_class_name.strip()
    image_area_px2 = float(image_width_px * image_height_px)
    detections: list[BoltDetection] = []

    for xyxy, conf_raw, cls_raw in zip(xyxy_list, conf_list, cls_id_list):
        confidence = float(conf_raw)
        if confidence < confidence_threshold:
            continue

        cls_id = int(cls_raw)
        class_name = str(names_map.get(cls_id, str(cls_id)))
        if allowed_classes and class_name.lower() not in allowed_classes:
            continue

        x1_px, y1_px, x2_px, y2_px = (float(v) for v in xyxy[:4])
        if image_width_px > 0 and image_height_px > 0:
            x1_px = max(0.0, min(x1_px, float(image_width_px)))
            x2_px = max(0.0, min(x2_px, float(image_width_px)))
            y1_px = max(0.0, min(y1_px, float(image_height_px)))
            y2_px = max(0.0, min(y2_px, float(image_height_px)))

        width_px = x2_px - x1_px
        height_px = y2_px - y1_px
        if width_px < min_box_size_px or height_px < min_box_size_px:
            continue

        if image_area_px2 > 0.0 and max_box_area_ratio < 1.0:
            box_area_ratio = (width_px * height_px) / image_area_px2
            if box_area_ratio > max_box_area_ratio:
                continue

        detections.append(
            BoltDetection(
                class_name=override_class or class_name,
                confidence=confidence,
                x1_px=x1_px,
                y1_px=y1_px,
                x2_px=x2_px,
                y2_px=y2_px,
            )
        )

    detections.sort(key=lambda det: det.confidence, reverse=True)
    return detections


def extract_detections_from_ultralytics_result(
    result: Any,
    confidence_threshold: float,
    target_classes: Sequence[str] | None = None,
    min_box_size_px: float = 0.0,
    max_box_area_ratio: float = 1.0,
    output_class_name: str = '',
) -> list[BoltDetection]:
    """Ultralytics の単一推論結果オブジェクトから BoltDetection リストを抽出する."""
    boxes = getattr(result, 'obb', None)
    if boxes is None:
        raise ValueError('OBB 推論結果がありません。OBB モデルを指定してください')
    if len(boxes) == 0:
        return []

    orig_shape = getattr(result, 'orig_shape', None)
    image_height_px = int(orig_shape[0]) if orig_shape and len(orig_shape) >= 2 else 0
    image_width_px = int(orig_shape[1]) if orig_shape and len(orig_shape) >= 2 else 0

    names_map = getattr(result, 'names', {}) or {}
    conf_list = boxes.conf.cpu().tolist()
    cls_id_list = boxes.cls.cpu().tolist()
    xywhr_list = boxes.xywhr.cpu().tolist()

    if not (len(xywhr_list) == len(conf_list) == len(cls_id_list)):
        raise ValueError('OBB 推論結果の配列長が一致しません')
    allowed_classes = {name.lower() for name in normalize_string_list(target_classes)}
    image_area_px2 = float(image_width_px * image_height_px)
    detections: list[BoltDetection] = []
    for xywhr, conf_raw, cls_raw in zip(xywhr_list, conf_list, cls_id_list):
        if len(xywhr) != 5:
            raise ValueError('OBB の座標が不正です')
        cx, cy, width, height, angle = (float(value) for value in xywhr)
        confidence = float(conf_raw)
        if not all(math.isfinite(v) for v in (cx, cy, width, height, angle, confidence)):
            raise ValueError('OBB に非有限値が含まれています')
        if width <= 0.0 or height <= 0.0:
            raise ValueError('OBB の幅または高さが不正です')
        class_name = str(names_map.get(int(cls_raw), str(int(cls_raw))))
        if confidence < confidence_threshold or (
            allowed_classes and class_name.lower() not in allowed_classes
        ):
            continue
        if width < height:
            width, height = height, width
            angle += math.pi / 2.0
        if height < min_box_size_px:
            continue
        if image_area_px2 > 0.0 and width * height / image_area_px2 > max_box_area_ratio:
            continue
        detections.append(BoltDetection(
            class_name=output_class_name.strip() or class_name,
            confidence=confidence,
            x1_px=cx - width / 2.0,
            y1_px=cy - height / 2.0,
            x2_px=cx + width / 2.0,
            y2_px=cy + height / 2.0,
            angle_rad=angle,
        ))
    detections.sort(key=lambda det: det.confidence, reverse=True)
    return detections


def resolve_model_path(model_path: str) -> Path:
    """モデルパス文字列（package:// 形式・絶対パス・相対パス）を実パスへ解決する."""
    package_prefix = 'package://'
    if model_path.startswith(package_prefix):
        remainder = model_path[len(package_prefix):]
        parts = remainder.split('/', maxsplit=1)
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(f'不正な package:// パス形式です: {model_path}')
        pkg_name, rel_path = parts
        from ament_index_python.packages import get_package_share_directory

        return Path(get_package_share_directory(pkg_name)) / rel_path
    return Path(model_path).expanduser()


def load_yolo_model(
    model_path: str,
    text_prompts: Sequence[str] | None = None,
) -> Any:
    """設定に応じた Ultralytics YOLO / Open-Vocabulary モデルを読み込む."""
    prompts = normalize_string_list(text_prompts)
    resolved_path = resolve_model_path(model_path)
    model_dir = resolved_path.parent
    model_dir.mkdir(parents=True, exist_ok=True)
    model_filename = resolved_path.name
    model_name_lower = model_filename.lower()

    # Ultralytics の付随重み（mobileclip_blt.ts 等）も同じ models ディレクトリで解決させる
    original_dir = os.getcwd()
    os.chdir(model_dir)
    try:
        if 'yoloe' in model_name_lower:
            from ultralytics import YOLOE  # 遅延インポート（単体テスト高速化のため）

            model = YOLOE(model_filename)
            if prompts:
                model.set_classes(prompts, model.get_text_pe(prompts))
            return model

        if 'world' in model_name_lower:
            from ultralytics import YOLOWorld

            model = YOLOWorld(model_filename)
            if prompts:
                model.set_classes(prompts)
            return model

        from ultralytics import YOLO

        return YOLO(model_filename)
    finally:
        os.chdir(original_dir)


def draw_detections(
    image_bgr: np.ndarray,
    detections: Sequence[BoltDetection],
) -> np.ndarray:
    """検出されたボルトのバウンディングボックス・中心点・ラベルを画像に描画する."""
    annotated = image_bgr.copy()
    box_color_bgr = (0, 220, 0)
    center_color_bgr = (0, 0, 255)
    text_bg_bgr = (0, 140, 0)
    text_color_bgr = (255, 255, 255)

    for idx, det in enumerate(detections, start=1):
        pt1 = (int(round(det.x1_px)), int(round(det.y1_px)))
        pt2 = (int(round(det.x2_px)), int(round(det.y2_px)))
        center = (int(round(det.center_x_px)), int(round(det.center_y_px)))

        if det.angle_rad is None:
            cv2.rectangle(annotated, pt1, pt2, box_color_bgr, 2)
        else:
            rect = (
                (det.center_x_px, det.center_y_px),
                (det.width_px, det.height_px),
                math.degrees(det.angle_rad),
            )
            points = cv2.boxPoints(rect).astype(np.int32)
            cv2.polylines(annotated, [points], True, box_color_bgr, 2)
        cv2.circle(annotated, center, 4, center_color_bgr, -1)

        label = f'#{idx} {det.class_name} {det.confidence:.2f}'
        (text_w_px, text_h_px), baseline_px = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        label_y_px = max(text_h_px + baseline_px + 4, pt1[1])
        bg_pt1 = (pt1[0], label_y_px - text_h_px - baseline_px - 4)
        bg_pt2 = (pt1[0] + text_w_px + 6, label_y_px)
        cv2.rectangle(annotated, bg_pt1, bg_pt2, text_bg_bgr, -1)
        cv2.putText(
            annotated,
            label,
            (pt1[0] + 3, label_y_px - baseline_px - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            text_color_bgr,
            1,
            cv2.LINE_AA,
        )

    summary_text = f'Detected bolts: {len(detections)}'
    cv2.rectangle(annotated, (6, 6), (225, 34), (30, 30, 30), -1)
    cv2.putText(
        annotated,
        summary_text,
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return annotated


def save_image(image_bgr: np.ndarray, save_path: str | Path) -> Path:
    """画像をファイルへ保存し、保存先パスを返す."""
    output_path = Path(save_path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(output_path), image_bgr)
    if not ok:
        raise RuntimeError(f'検出結果画像の保存に失敗しました: {output_path}')
    return output_path
