"""YOLO ボルト検出ロジックおよびパラメータ YAML の単体テスト."""

import math
from pathlib import Path
import sys
from types import SimpleNamespace

from bolt_picking_vision.bolt_detector_utils import (
    BoltDetection,
    draw_detections,
    extract_detections_from_ultralytics_result,
    load_yolo_model,
    normalize_string_list,
    parse_yolo_boxes,
    resolve_model_path,
    save_image,
)
import cv2
import numpy as np
import pytest
import yaml


PACKAGE_ROOT = Path(__file__).resolve().parent.parent
YOLO_PARAMS_PATH = PACKAGE_ROOT / 'config' / 'yolo_params.yaml'


def test_normalize_string_list_strips_empty_entries() -> None:
    """空文字や空白のみの要素が除外されることを検証する."""
    assert normalize_string_list(['', '  ', 'bolt', ' hex bolt ']) == ['bolt', 'hex bolt']
    assert normalize_string_list(None) == []


def test_parse_yolo_boxes_filters_and_sorts_detections() -> None:
    """信頼度・クラス名・最小サイズ・最大面積比フィルタおよび降順ソートを検証する."""
    xyxy_list = [
        [10.0, 20.0, 50.0, 60.0],    # 有効 (40x40, conf=0.60)
        [100.0, 100.0, 150.0, 140.0],  # 有効 (50x40, conf=0.85)
        [200.0, 200.0, 240.0, 240.0],  # 低信頼度で除外
        [300.0, 200.0, 340.0, 240.0],  # 対象外クラスで除外
        [400.0, 200.0, 403.0, 203.0],  # 小さすぎて除外
        [0.0, 0.0, 600.0, 450.0],      # 画面の大部分を占めるため除外
    ]
    conf_list = [0.60, 0.85, 0.10, 0.95, 0.90, 0.92]
    cls_id_list = [0, 1, 0, 2, 0, 0]
    names_map = {0: 'bolt', 1: 'hex bolt', 2: 'case'}

    detections = parse_yolo_boxes(
        xyxy_list=xyxy_list,
        conf_list=conf_list,
        cls_id_list=cls_id_list,
        names_map=names_map,
        confidence_threshold=0.25,
        target_classes=['bolt', 'hex bolt'],
        min_box_size_px=8.0,
        max_box_area_ratio=0.30,
        image_width_px=640,
        image_height_px=480,
    )

    assert len(detections) == 2
    assert detections[0].class_name == 'hex bolt'
    assert detections[0].confidence == 0.85
    assert detections[0].center_x_px == 125.0
    assert detections[0].center_y_px == 120.0
    assert detections[0].width_px == 50.0
    assert detections[0].height_px == 40.0

    assert detections[1].class_name == 'bolt'
    assert detections[1].confidence == 0.60

    unified = parse_yolo_boxes(
        xyxy_list=[[10.0, 20.0, 50.0, 60.0]],
        conf_list=[0.50],
        cls_id_list=[0],
        names_map={0: 'small metal object'},
        confidence_threshold=0.10,
        output_class_name='bolt',
    )
    assert len(unified) == 1
    assert unified[0].class_name == 'bolt'


def test_extract_obb_long_axis_and_filtering() -> None:
    """OBB の幅・高さが入れ替わっても長軸を得られることを確認する."""
    class Tensor:
        def __init__(self, value):
            self.value = value

        def cpu(self):
            return self

        def tolist(self):
            return self.value

    class OBB:
        xywhr = Tensor([[100, 100, 10, 40, 0], [200, 200, 30, 10, 0.25]])
        conf = Tensor([0.9, 0.2])
        cls = Tensor([0, 0])

        def __len__(self):
            return 2

    result = SimpleNamespace(obb=OBB(), orig_shape=(480, 640), names={0: 'bolt'})
    detections = extract_detections_from_ultralytics_result(result, 0.5)
    assert len(detections) == 1
    det = detections[0]
    assert (det.center_x_px, det.center_y_px, det.width_px, det.height_px) == (
        100.0, 100.0, 40.0, 10.0,
    )
    assert det.angle_rad == pytest.approx(math.pi / 2)
    with pytest.raises(ValueError, match='OBB'):
        extract_detections_from_ultralytics_result(SimpleNamespace(obb=None), 0.5)


def test_obb_detection_message_keeps_orientation() -> None:
    """OBB 角度・サイズを Detection2D に渡す."""
    pytest.importorskip('rclpy')
    from bolt_picking_vision.bolt_detector_node import BoltDetectorNode
    from std_msgs.msg import Header

    det = BoltDetection('bolt', 0.9, 80.0, 95.0, 120.0, 105.0, math.pi / 4)
    msg = BoltDetectorNode._build_detection_array_msg(None, Header(), [det])
    bbox = msg.detections[0].bbox
    assert bbox.center.position.x == pytest.approx(100.0)
    assert bbox.center.position.y == pytest.approx(100.0)
    assert bbox.center.theta == pytest.approx(math.pi / 4)
    assert bbox.size_x == pytest.approx(40.0)
    assert bbox.size_y == pytest.approx(10.0)


def test_draw_and_save_detections_image(tmp_path: Path) -> None:
    """検出結果の描画および画像ファイル保存が正常に行えることを検証する."""
    image_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = [
        BoltDetection(
            class_name='bolt',
            confidence=0.78,
            x1_px=120.0,
            y1_px=140.0,
            x2_px=180.0,
            y2_px=190.0,
        )
    ]

    annotated = draw_detections(image_bgr, detections)
    assert annotated.shape == image_bgr.shape
    assert np.any(annotated != image_bgr)

    out_path = tmp_path / 'nested' / 'result.png'
    saved = save_image(annotated, out_path)
    assert saved == out_path
    assert out_path.is_file()

    loaded = cv2.imread(str(out_path))
    assert loaded is not None
    assert loaded.shape == (480, 640, 3)


def test_resolve_model_path_supports_package_uri() -> None:
    """パッケージ URI（package://）および通常パスの解決が正しく動作することを検証する."""
    resolved = resolve_model_path('package://bolt_picking_vision/models/yoloe-11s-seg.pt')
    assert resolved.name == 'yoloe-11s-seg.pt'
    assert resolved.parent.name == 'models'
    assert resolved.parent.parent.name == 'bolt_picking_vision'

    plain = resolve_model_path('/tmp/custom_model.pt')
    assert plain == Path('/tmp/custom_model.pt')


@pytest.mark.parametrize('fail', [False, True])
def test_load_yolo_model_restores_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: bool,
) -> None:
    """モデル読み込みの成功・失敗時に作業ディレクトリを復元する."""
    original_dir = Path.cwd()
    model_dir = tmp_path / 'models'
    model = object()

    def fake_yolo(filename: str) -> object:
        assert Path.cwd() == model_dir
        assert filename == 'custom.pt'
        if fail:
            raise RuntimeError('model load failed')
        return model

    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(YOLO=fake_yolo))
    if fail:
        with pytest.raises(RuntimeError, match='model load failed'):
            load_yolo_model(str(model_dir / 'custom.pt'))
    else:
        assert load_yolo_model(str(model_dir / 'custom.pt')) is model
    assert Path.cwd() == original_dir


def test_yolo_params_yaml_structure() -> None:
    """設定 YAML に必須パラメータが揃っており、カメラトピック名が統一されていることを検証する."""
    with YOLO_PARAMS_PATH.open('r', encoding='utf-8') as f:
        data = yaml.safe_load(f)

    params = data['bolt_detector']['ros__parameters']
    assert params['input_image_topic'] == '/camera/color/image_raw'
    assert params['detections_topic'] == '/bolt_detector/detections'
    assert params['debug_image_topic'] == '/bolt_detector/debug_image'
    assert params['yolo']['model_path'].startswith('package://bolt_picking_vision/models/')
    assert 0.0 < float(params['yolo']['confidence_threshold']) < 1.0
    assert int(params['yolo']['image_size_px']) > 0
