"""カメラ取付姿勢の変換と校正計算のテスト."""

import math

import numpy as np
import pytest

from bolt_picking_manipulation.camera_extrinsics_utils import (
    board_corner_model_mm,
    CameraMount,
    fit_board_to_touches,
    link4_pose_in_base,
    matrix_to_quaternion,
    solve_camera_mount,
    tip_point_from_tcp_mm,
)
from bolt_picking_manipulation.grasp_geometry_utils import (
    project_pixel_to_plane,
    quaternion_to_rotation_matrix,
)

K = np.array([[615.0, 0.0, 322.0], [0.0, 615.0, 238.0], [0.0, 0.0, 1.0]])
D = np.zeros(5)
DESIGN = CameraMount(0.108, 0.0, -0.015, 0.0, 0.490, 0.0)


def test_design_mount_matches_simulator_camera_tf() -> None:
    """設計値の取付姿勢から、シミュレータの URDF と同じカメラ TF が得られる."""
    link4_position, link4_rotation = link4_pose_in_base([0.147, 0.0, 0.1349])
    position, rotation = DESIGN.optical_pose_in_link4()
    camera_position = link4_position + link4_rotation @ position
    camera_rotation = link4_rotation @ rotation
    expected = quaternion_to_rotation_matrix(0.686, -0.686, -0.173, 0.173)
    assert camera_position == pytest.approx([0.255, 0.0, 0.1199], abs=1e-3)
    # 比較対象の四元数は tf2_echo の表示（小数 3 桁）のため、丸め誤差を許容する
    assert np.allclose(camera_rotation, expected, atol=5e-3)
    assert np.allclose(
        quaternion_to_rotation_matrix(*matrix_to_quaternion(camera_rotation)), camera_rotation,
    )
    restored = CameraMount.from_optical_pose_in_link4(position, rotation)
    assert restored.pitch_rad == pytest.approx(0.490)
    assert restored.x_m == pytest.approx(0.108)


def test_camera_mount_is_recovered_from_touched_points() -> None:
    """設計値からずれた実際の取付姿勢を、触れた点とクリック位置の対応から復元する."""
    actual = CameraMount(0.112, 0.004, -0.010, math.radians(1.5), 0.520, math.radians(-2.0))
    tcp_m = [0.20, 0.05, 0.11]
    link4_position, link4_rotation = link4_pose_in_base(tcp_m)
    position, rotation = actual.optical_pose_in_link4()
    camera_rotation = link4_rotation @ rotation
    camera_position = link4_position + link4_rotation @ position
    # 画像全体に散らばる点を作業面へ射影し、触れた点（真値）とする
    pixels = np.array([
        [100.0, 80.0], [540.0, 90.0], [320.0, 200.0], [120.0, 300.0], [520.0, 320.0],
        [300.0, 60.0],
    ])
    points = np.array([
        project_pixel_to_plane(u, v, K, D, camera_rotation, camera_position, -0.125)
        for u, v in pixels
    ])

    result = solve_camera_mount(points, pixels, K, D, tcp_m, DESIGN)
    assert result.reprojection_rms_px < 1e-3
    assert max(result.ground_errors_mm) < 1e-3
    assert (result.mount.x_m, result.mount.y_m, result.mount.z_m) == pytest.approx(
        (actual.x_m, actual.y_m, actual.z_m), abs=1e-5,
    )
    assert (result.mount.roll_rad, result.mount.pitch_rad, result.mount.yaw_rad) == (
        pytest.approx((actual.roll_rad, actual.pitch_rad, actual.yaw_rad), abs=1e-5)
    )
    with pytest.raises(ValueError, match='4 点以上'):
        solve_camera_mount(points[:3], pixels[:3], K, D, tcp_m, DESIGN)


def test_tip_point_is_offset_radially_and_downward() -> None:
    """閉じた指先は、TCP から半径方向に tool_offset、下方向に finger_tip_offset の位置にある."""
    tip = tip_point_from_tcp_mm([100.0, 100.0, 10.0], 60.0, 82.5)
    assert tip == pytest.approx([
        100.0 + 60.0 / math.sqrt(2.0), 100.0 + 60.0 / math.sqrt(2.0), -72.5,
    ])


def test_checkerboard_from_two_touched_corners_recovers_camera_mount() -> None:
    """届く 2 か所の角に触れるだけで全ての角の位置を求め、鏡像でない並びの解を選べる."""
    actual = CameraMount(0.110, -0.003, -0.012, math.radians(-1.0), 0.505, math.radians(1.5))
    tcp_m = [0.18, -0.02, 0.15]
    link4_position, link4_rotation = link4_pose_in_base(tcp_m)
    position, rotation = actual.optical_pose_in_link4()
    camera_rotation = link4_rotation @ rotation
    camera_position = link4_position + link4_rotation @ position
    # 実際のボード: 角 0 が (250, -70) mm、行方向が +y から 10 度回転、高さ -127 mm
    angle = math.radians(100.0)
    row_axis = np.array([math.cos(angle), math.sin(angle)])
    column_axis = np.array([math.cos(angle - math.pi / 2), math.sin(angle - math.pi / 2)])
    origin = np.array([250.0, -70.0])
    true_mm = np.array([
        [*(origin + (i % 9) * 25.0 * row_axis + (i // 9) * 25.0 * column_axis), -127.0]
        for i in range(54)
    ])
    camera_points = (true_mm / 1000.0 - camera_position) @ camera_rotation
    assert np.all(camera_points[:, 2] > 0.0)
    pixels = np.column_stack([
        K[0, 0] * camera_points[:, 0] / camera_points[:, 2] + K[0, 2],
        K[1, 1] * camera_points[:, 1] / camera_points[:, 2] + K[1, 2],
    ])
    touched = {0: true_mm[0] + [0.3, -0.2, 0.0], 8: true_mm[8] + [-0.2, 0.3, 0.4]}

    results = {}
    for mirrored in (False, True):
        points_mm, fit_error_mm = fit_board_to_touches(touched, (9, 6), 25.0, mirrored)
        assert fit_error_mm < 1.0
        try:
            results[mirrored] = solve_camera_mount(
                points_mm / 1000.0, pixels, K, D, tcp_m, DESIGN,
            )
        except ValueError:
            continue
    best = min(results.values(), key=lambda r: r.reprojection_rms_px)
    assert best.reprojection_rms_px < 2.0
    assert max(best.ground_errors_mm) < 1.5
    assert best.mount.pitch_rad == pytest.approx(actual.pitch_rad, abs=math.radians(0.5))
    assert (best.mount.x_m, best.mount.y_m) == pytest.approx((actual.x_m, actual.y_m), abs=2e-3)
    assert all(
        r.reprojection_rms_px > 10.0 for r in results.values() if r is not best
    )
    with pytest.raises(ValueError, match='2 か所以上'):
        fit_board_to_touches({0: true_mm[0]}, (9, 6), 25.0, False)
    assert board_corner_model_mm(10, 9, 25.0, True) == pytest.approx([25.0, -25.0])
