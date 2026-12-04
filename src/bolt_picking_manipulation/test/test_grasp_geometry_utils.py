"""画像座標からロボット座標への変換と把持姿勢計算のテスト."""

import math

import numpy as np
import pytest

from bolt_picking_manipulation.grasp_geometry_utils import (
    AreaBounds,
    compute_tcp_target,
    GraspCandidate,
    image_axis_to_base_yaw_rad,
    intersect_ray_with_plane_z,
    project_pixel_to_plane,
    quaternion_to_rotation_matrix,
    select_grasp_candidate,
)

K = np.array([[554.26, 0.0, 320.0], [0.0, 554.26, 240.0], [0.0, 0.0, 1.0]])
D = np.zeros(5)
# シミュレータの magician_base_link → camera_optical_frame（下向きから約 28 度傾いたカメラ）
R_BASE_CAM = quaternion_to_rotation_matrix(0.686, -0.686, -0.173, 0.173)
T_BASE_CAM = np.array([0.255, 0.0, 0.119])


def _project_to_pixel(point_base: np.ndarray) -> tuple[float, float]:
    """ロボット基準座標の点を画素へ投影する（テスト用のカメラモデル）."""
    point_cam = R_BASE_CAM.T @ (point_base - T_BASE_CAM)
    return (
        K[0, 0] * point_cam[0] / point_cam[2] + K[0, 2],
        K[1, 1] * point_cam[1] / point_cam[2] + K[1, 2],
    )


def test_pixel_projects_back_to_point_on_tilted_plane() -> None:
    """傾いたカメラでも、画素の視線と作業面の交点が元の 3 次元点に一致する."""
    plane_z = -0.125
    for point in ([0.17, 0.0, plane_z], [0.21, -0.06, plane_z], [0.13, 0.08, plane_z]):
        expected = np.array(point)
        u_px, v_px = _project_to_pixel(expected)
        actual = project_pixel_to_plane(u_px, v_px, K, D, R_BASE_CAM, T_BASE_CAM, plane_z)
        assert actual is not None
        assert np.allclose(actual, expected, atol=1e-6)


def test_ray_parallel_or_behind_plane_has_no_intersection() -> None:
    """平面と平行な視線や、平面がカメラの後方にある場合は交点なしとする."""
    origin = np.array([0.0, 0.0, 0.1])
    assert intersect_ray_with_plane_z(origin, np.array([1.0, 0.0, 0.0]), 0.0) is None
    assert intersect_ray_with_plane_z(origin, np.array([0.0, 0.0, 1.0]), 0.0) is None


def test_image_axis_is_converted_to_robot_yaw() -> None:
    """画像上の長軸角を、射影の歪みを考慮してロボット基準の向きへ変換する."""
    plane_z = -0.125
    center = np.array([0.18, 0.02, plane_z])
    for yaw_deg in (0.0, 30.0, -60.0, 89.0):
        direction = np.array([math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg)), 0])
        c_px = _project_to_pixel(center)
        tip_px = _project_to_pixel(center + 0.01 * direction)
        axis_image_rad = math.atan2(tip_px[1] - c_px[1], tip_px[0] - c_px[0])
        yaw_rad = image_axis_to_base_yaw_rad(
            c_px, axis_image_rad, K, D, R_BASE_CAM, T_BASE_CAM, plane_z, 10.0,
        )
        assert yaw_rad is not None
        error_deg = (math.degrees(yaw_rad) - yaw_deg + 90.0) % 180.0 - 90.0
        assert abs(error_deg) < 1.0


def test_tcp_target_is_offset_radially_and_aligns_gripper_with_bolt_axis() -> None:
    """TCP はグリッパ中心軸から半径方向に戻した位置とし、r は j1 を差し引いた最小回転とする."""
    target = compute_tcp_target(GraspCandidate(160.0, 0.0, math.radians(30.0), 0.5), 60.0, 0.0,
                                -140.0, 140.0)
    assert (target.x_mm, target.y_mm) == pytest.approx((100.0, 0.0))
    assert target.r_deg == pytest.approx(30.0)

    # j1 = 45 度、ボルト長軸 -80 度 → r = -125 度だが、180 度対称で 55 度の方が回転が小さい
    diagonal = GraspCandidate(120.0, 120.0, math.radians(-80.0), 0.5)
    target = compute_tcp_target(diagonal, 60.0, 0.0, -140.0, 140.0)
    radius = math.hypot(target.x_mm, target.y_mm)
    assert radius == pytest.approx(math.hypot(120.0, 120.0) - 60.0)
    assert math.atan2(target.y_mm, target.x_mm) == pytest.approx(math.radians(45.0))
    assert target.r_deg == pytest.approx(55.0)

    with pytest.raises(ValueError, match='近すぎ'):
        compute_tcp_target(GraspCandidate(40.0, 0.0, 0.0, 0.5), 60.0, 0.0, -140.0, 140.0)
    with pytest.raises(ValueError, match='可動範囲外'):
        compute_tcp_target(GraspCandidate(160.0, 0.0, math.radians(80.0), 0.5), 60.0, 0.0,
                           -10.0, 10.0)


def test_candidate_selection_skips_wall_interference_and_prefers_isolated_bolts() -> None:
    """到達不能・指が壁にかかる候補は除外し、隣と離れた候補を信頼度より優先する."""
    area = AreaBounds(120.0, 220.0, -95.0, 95.0)
    near_wall = GraspCandidate(170.0, 85.0, 0.0, 0.9)
    crowded_a = GraspCandidate(170.0, 0.0, 0.0, 0.8)
    crowded_b = GraspCandidate(170.0, 15.0, 0.0, 0.3)
    isolated = GraspCandidate(150.0, -60.0, 0.0, 0.4)
    weak = GraspCandidate(200.0, -60.0, 0.0, 0.05)
    too_close = GraspCandidate(125.0, 0.0, 0.0, 0.95)
    reach = (120.0, 330.0)
    selected, reasons = select_grasp_candidate(
        [near_wall, crowded_a, crowded_b, isolated, weak], 0.1, area, 21.5, 25.0, reach,
    )
    assert selected == isolated
    assert any('作業範囲外' in reason for reason in reasons)
    assert any('信頼度' in reason for reason in reasons)

    selected, _ = select_grasp_candidate([crowded_a, crowded_b], 0.1, area, 21.5, 25.0, reach)
    assert selected == crowded_a
    assert select_grasp_candidate([near_wall], 0.1, area, 21.5, 25.0, reach)[0] is None
    selected, reasons = select_grasp_candidate(
        [too_close, isolated], 0.1, area, 21.5, 25.0, (130.0, 330.0),
    )
    assert selected == isolated
    assert any('可動範囲外' in reason for reason in reasons)


def test_candidate_near_wall_is_shifted_along_jaw_direction() -> None:
    """壁際の候補は、指が壁にかからない位置まで指の開閉方向へずらして把持する."""
    area = AreaBounds(120.0, 220.0, -70.0, 70.0)
    near_wall = GraspCandidate(170.0, 52.0, 0.0, 0.9)
    selected, _ = select_grasp_candidate(
        [near_wall], 0.1, area, 21.5, 25.0, (0.0, 400.0), max_shift_mm=5.0,
    )
    assert selected is not None
    assert selected.gripper_x_mm == pytest.approx(170.0)
    assert selected.gripper_y_mm == pytest.approx(48.5)
    selected, reasons = select_grasp_candidate(
        [GraspCandidate(170.0, 60.0, 0.0, 0.9)], 0.1, area, 21.5, 25.0, (0.0, 400.0), 5.0,
    )
    assert selected is None
    assert any('作業範囲外' in reason for reason in reasons)

    # 斜めのボルトでは、指の幅の分だけ角が壁側へ張り出すため、さらにずらす
    tilted = GraspCandidate(170.0, 48.0, math.radians(25.0), 0.9)
    selected, _ = select_grasp_candidate(
        [tilted], 0.1, area, 21.5, 25.0, (0.0, 400.0), 5.0, jaw_half_width_mm=6.0,
    )
    assert selected is not None
    corners = [
        selected.gripper_y_mm + side * 21.5 * math.cos(math.radians(25.0))
        + along * 6.0 * math.sin(math.radians(25.0))
        for side in (1.0, -1.0) for along in (1.0, -1.0)
    ]
    assert max(corners) <= 70.0
    assert selected.gripper_y_mm < 48.0
