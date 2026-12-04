"""画像位置合わせの計算テスト."""

import math

import numpy as np

from bolt_picking_control.visual_alignment_utils import (
    compute_alignment_step,
    compute_target_rotation_deg,
    crop_template,
    estimate_image_jacobian,
    image_axis_to_base_angle_rad,
    match_template,
    Point2D,
    select_target,
    wrap_axis_angle_deg,
)
import pytest


def test_target_selection_rejects_missing_or_ambiguous_targets() -> None:
    """対象が見失われた場合や候補が曖昧な場合は停止する."""
    points = [Point2D(120.0, 100.0), Point2D(200.0, 100.0)]
    assert select_target(points, Point2D(110.0, 100.0), 30.0, 5.0) == points[0]
    with pytest.raises(ValueError, match='一意'):
        select_target(points, Point2D(160.0, 100.0), 100.0, 5.0)
    assert select_target(
        points, Point2D(160.0, 100.0), 100.0, 5.0, require_unique=False,
    ) == points[0]
    with pytest.raises(ValueError, match='検出'):
        select_target(points, Point2D(0.0, 0.0), 20.0, 5.0)


def test_calibration_and_alignment_with_cross_axis_motion() -> None:
    """軸が交差する実移動から校正し、画像誤差を減らす."""
    jacobian = estimate_image_jacobian(
        Point2D(6.0, 1.0), Point2D(-11.0, 6.0),
        Point2D(1.0, 6.0), Point2D(4.0, -16.5),
        min_motion_mm=2.0, min_shift_px=2.0,
    )
    assert jacobian == pytest.approx((-2.0, 1.0, 1.5, -3.0))
    step = compute_alignment_step(
        Point2D(300.0, 230.0), Point2D(320.0, 240.0), jacobian, 1.0, 100.0,
    )
    assert jacobian[0] * step.x + jacobian[1] * step.y == pytest.approx(20.0)
    assert jacobian[2] * step.x + jacobian[3] * step.y == pytest.approx(10.0)


def test_calibration_rejects_unobservable_motion() -> None:
    """小さすぎる変化や独立しない画像変化は校正に使わない."""
    with pytest.raises(ValueError, match='小さすぎ'):
        estimate_image_jacobian(
            Point2D(5.0, 0.0), Point2D(0.1, 0.0),
            Point2D(0.0, 5.0), Point2D(0.0, 5.0), 2.0, 1.0,
        )
    with pytest.raises(ValueError, match='区別'):
        estimate_image_jacobian(
            Point2D(5.0, 0.0), Point2D(5.0, 0.0),
            Point2D(0.0, 5.0), Point2D(5.0, 0.0), 2.0, 1.0,
        )


def test_alignment_step_is_bounded_and_rejects_invalid_input() -> None:
    """移動量を上限以内とし、異常な校正結果を拒否する."""
    step = compute_alignment_step(
        Point2D(0.0, 0.0), Point2D(100.0, 100.0), (1.0, 0.0, 0.0, 1.0), 1.0, 3.0,
    )
    assert math.hypot(step.x, step.y) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        compute_alignment_step(
            Point2D(float('nan'), 0.0), Point2D(1.0, 1.0),
            (1.0, 0.0, 0.0, 1.0), 1.0, 3.0,
        )
    with pytest.raises(ValueError):
        compute_alignment_step(
            Point2D(0.0, 0.0), Point2D(1.0, 1.0),
            (1.0, 0.0, 0.0, 1.0), 1.0, -3.0,
        )
    with pytest.raises(ValueError):
        estimate_image_jacobian(
            Point2D(0.0, 0.0), Point2D(0.0, 0.0),
            Point2D(0.0, 0.0), Point2D(0.0, 0.0), 0.0, 0.0,
        )


def test_image_axis_is_converted_with_calibrated_jacobian() -> None:
    """画像の向きを、校正行列の逆変換で作業面の向きへ変換する."""
    # ロボット +X 移動で画像 -X、ロボット +Y 移動で画像 -Y の場合（軸の向きは保たれる）
    jacobian = (-2.0, 0.0, 0.0, -3.0)
    assert image_axis_to_base_angle_rad(0.0, jacobian) % math.pi == pytest.approx(0.0, abs=1e-9)
    # 画像で 45 度の線は、Y 方向の倍率が大きいため作業面では 45 度より X 寄りになる
    base_rad = image_axis_to_base_angle_rad(math.radians(45.0), jacobian)
    assert math.tan(base_rad) == pytest.approx(2.0 / 3.0)
    with pytest.raises(ValueError):
        image_axis_to_base_angle_rad(0.0, (1.0, 2.0, 2.0, 4.0))


def test_target_rotation_uses_axis_symmetry_and_limits() -> None:
    """180 度対称性を使って最小回転を選び、可動範囲外は拒否する."""
    assert wrap_axis_angle_deg(170.0) == pytest.approx(-10.0)
    # ボルト長軸 100 度・腕の向き 0 度 → 100 度より -80 度の方が回転量が小さい
    assert compute_target_rotation_deg(
        math.radians(100.0), 0.0, 0.0, 0.0, -150.0, 150.0,
    ) == pytest.approx(-80.0)
    # 腕の向きを差し引く
    assert compute_target_rotation_deg(
        math.radians(30.0), math.radians(20.0), 0.0, 0.0, -150.0, 150.0,
    ) == pytest.approx(10.0)
    # 最小回転の候補が範囲外なら、180 度反対の候補を選ぶ
    assert compute_target_rotation_deg(
        math.radians(-60.0), 0.0, 140.0, 0.0, -150.0, 150.0,
    ) == pytest.approx(120.0)
    with pytest.raises(ValueError, match='可動範囲外'):
        compute_target_rotation_deg(math.radians(80.0), 0.0, 0.0, 0.0, -5.0, 5.0)


def _blob_image(centers: list[tuple[int, int]]) -> np.ndarray:
    """指定位置に同じ形の暗い物体を描いた画像を作成する."""
    image = np.full((200, 300), 210, dtype=np.uint8)
    for cx, cy in centers:
        image[cy - 5:cy + 5, cx - 12:cx + 12] = 50
        image[cy - 9:cy + 9, cx + 7:cx + 12] = 70
    return image


def test_template_is_found_near_prediction_and_rejected_when_ambiguous() -> None:
    """予測位置の周辺でテンプレートを見つけ、同形の物体が並ぶ場合は次点スコアが近くなる."""
    template = crop_template(_blob_image([(100, 100)]), Point2D(100.0, 100.0), Point2D(30, 22), 8)
    assert template is not None
    assert crop_template(_blob_image([]), Point2D(5.0, 5.0), Point2D(30, 22), 8) is None

    match = match_template(_blob_image([(130, 90)]), template, Point2D(120.0, 95.0), 30.0)
    assert match is not None
    assert (match.center_px.x, match.center_px.y) == (130.0, 90.0)
    assert match.score > 0.95
    # 探索範囲外の物体は見つけない
    far = match_template(_blob_image([(250, 90)]), template, Point2D(120.0, 95.0), 30.0)
    assert far is None or far.score < 0.5
    twin = match_template(
        _blob_image([(110, 95), (160, 95)]), template, Point2D(135.0, 95.0), 40.0,
    )
    assert twin is not None
    assert twin.score - twin.second_score < 0.05
