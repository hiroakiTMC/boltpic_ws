"""3 個の ArUco マーカによる 3 点平面推定および 3D 変換ロジックの単体テスト."""

import math
from pathlib import Path

from bolt_picking_vision.aruco_plane_utils import (
    ArucoMarkerPoseCam,
    BoltPose3D,
    build_marker_object_points_m,
    CameraIntrinsics,
    compute_plane_from_three_markers_cam,
    draw_pose_estimation_debug,
    estimate_plane_from_image_cam,
    estimate_single_marker_pose_candidates_cam,
    get_aruco_dictionary,
    is_within_workspace_xy_m,
    MarkerPositionSmoother,
    Plane3DCam,
    project_obb_axis_yaw_rad,
    project_pixel_to_plane_cam_m,
    select_consistent_three_marker_poses,
    transform_point_with_quaternion_m,
)
import cv2
import numpy as np
import pytest
import yaml


PACKAGE_ROOT = Path(__file__).resolve().parent.parent
ARUCO_PARAMS_PATH = PACKAGE_ROOT / 'config' / 'aruco_plane_params.yaml'


def test_obb_axis_projection_accounts_for_camera_geometry() -> None:
    """カメラ内部パラメータと TF を使い OBB 長軸をベース方位角へ変換する."""
    intrinsics = CameraIntrinsics(
        camera_matrix=np.array([[100.0, 0, 0], [0, 200.0, 0], [0, 0, 1]]),
        dist_coeffs=np.zeros(5), width_px=640, height_px=480,
    )
    plane = Plane3DCam(
        normal_cam=np.array([0.0, 0.0, 1.0]), d_m=-1.0,
        marker_ids=(0, 1, 2), triangle_area_m2=1.0, max_normal_angle_deg=0.0,
    )
    yaw = project_obb_axis_yaw_rad(
        100.0, 100.0, 40.0, math.pi / 4, intrinsics, plane, 0.0,
        0.1, 2.0, (0.0, 0.0, 0.0),
        (0.0, 0.0, math.sin(math.pi / 8), math.cos(math.pi / 8)),
    )
    assert yaw == pytest.approx(math.atan2(0.5, 1.0) + math.pi / 4)
    assert project_obb_axis_yaw_rad(
        100.0, 100.0, 0.0, 0.0, intrinsics, plane, 0.0,
        0.1, 2.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0),
    ) is None


def _make_tilted_camera_setup() -> tuple[
    CameraIntrinsics,
    np.ndarray,
    np.ndarray,
    tuple[float, float, float],
    tuple[float, float, float, float],
]:
    """Dobot オンハンドカメラ（約 28.1 deg 傾斜）相当の合成カメラ幾何を作成する."""
    width_px = 640
    height_px = 480
    fov_rad = 1.0471975512
    focal_px = (width_px / 2.0) / math.tan(fov_rad / 2.0)
    camera_matrix = np.array(
        [
            [focal_px, 0.0, width_px / 2.0],
            [0.0, focal_px, height_px / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros(5, dtype=np.float64)
    intrinsics = CameraIntrinsics(
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        width_px=width_px,
        height_px=height_px,
    )

    # カメラ位置・光学軸（world -> camera_optical_frame）
    pitch_rad = 0.490
    cp = math.cos(pitch_rad)
    sp = math.sin(pitch_rad)
    cam_pos_world_m = np.array([0.255, 0.0325, 0.255], dtype=np.float64)
    x_opt = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    y_opt = np.array([-cp, 0.0, sp], dtype=np.float64)
    z_opt = np.array([-sp, 0.0, -cp], dtype=np.float64)

    # R_world_from_cam の列がカメラ光学座標軸
    rot_world_from_cam = np.column_stack([x_opt, y_opt, z_opt])
    rot_cam_from_world = rot_world_from_cam.T
    t_cam_from_world = -rot_cam_from_world @ cam_pos_world_m

    # R_world_from_cam をクォータニオン (x, y, z, w) へ変換
    r = rot_world_from_cam
    trace = r[0, 0] + r[1, 1] + r[2, 2]
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        qw = 0.25 * s
        qx = (r[2, 1] - r[1, 2]) / s
        qy = (r[0, 2] - r[2, 0]) / s
        qz = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        qw = (r[2, 1] - r[1, 2]) / s
        qx = 0.25 * s
        qy = (r[0, 1] + r[1, 0]) / s
        qz = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        qw = (r[0, 2] - r[2, 0]) / s
        qx = (r[0, 1] + r[1, 0]) / s
        qy = 0.25 * s
        qz = (r[1, 2] + r[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        qw = (r[1, 0] - r[0, 1]) / s
        qx = (r[0, 2] + r[2, 0]) / s
        qy = (r[1, 2] + r[2, 1]) / s
        qz = 0.25 * s

    trans_world_from_cam = (
        float(cam_pos_world_m[0]),
        float(cam_pos_world_m[1]),
        float(cam_pos_world_m[2]),
    )
    quat_world_from_cam = (float(qx), float(qy), float(qz), float(qw))
    return (
        intrinsics,
        rot_cam_from_world,
        t_cam_from_world,
        trans_world_from_cam,
        quat_world_from_cam,
    )


def _project_world_points(
    points_world_m: np.ndarray,
    intrinsics: CameraIntrinsics,
    rot_cam_from_world: np.ndarray,
    t_cam_from_world: np.ndarray,
) -> np.ndarray:
    """ワールド 3D 点群 (N, 3) を画像ピクセル座標 (N, 2) へ投影する."""
    rvec, _ = cv2.Rodrigues(rot_cam_from_world)
    projected, _ = cv2.projectPoints(
        points_world_m.astype(np.float64),
        rvec,
        t_cam_from_world.reshape(3, 1),
        intrinsics.camera_matrix,
        intrinsics.dist_coeffs,
    )
    return projected.reshape(-1, 2)


def _render_synthetic_aruco_scene(
    marker_specs: list[tuple[int, float, float, float]],
    marker_size_m: float,
    intrinsics: CameraIntrinsics,
    rot_cam_from_world: np.ndarray,
    t_cam_from_world: np.ndarray,
    dict_name: str = 'DICT_4X4_50',
) -> np.ndarray:
    """指定 3D 位置の水平 ArUco マーカ群を斜めカメラ画像へレンダリングする."""
    canvas = np.full((intrinsics.height_px, intrinsics.width_px, 3), 185, dtype=np.uint8)
    aruco_dict = get_aruco_dictionary(dict_name)
    marker_px = 240
    border_px = 36
    total_px = marker_px + 2 * border_px
    border_ratio = border_px / marker_px
    plate_half_m = marker_size_m * (0.5 + border_ratio)

    src_quad = np.array(
        [
            [0.0, 0.0],
            [float(total_px - 1), 0.0],
            [float(total_px - 1), float(total_px - 1)],
            [0.0, float(total_px - 1)],
        ],
        dtype=np.float32,
    )

    for marker_id, cx_m, cy_m, cz_m in marker_specs:
        marker_gray = cv2.aruco.generateImageMarker(aruco_dict, marker_id, marker_px)
        plate_gray = np.full((total_px, total_px), 255, dtype=np.uint8)
        plate_gray[border_px:border_px + marker_px, border_px:border_px + marker_px] = marker_gray
        plate_bgr = cv2.cvtColor(plate_gray, cv2.COLOR_GRAY2BGR)

        # プレート四隅（左上・右上・右下・左下、+Z 上向き）
        dst_world_m = np.array(
            [
                [cx_m - plate_half_m, cy_m + plate_half_m, cz_m],
                [cx_m + plate_half_m, cy_m + plate_half_m, cz_m],
                [cx_m + plate_half_m, cy_m - plate_half_m, cz_m],
                [cx_m - plate_half_m, cy_m - plate_half_m, cz_m],
            ],
            dtype=np.float64,
        )
        dst_quad = _project_world_points(
            dst_world_m, intrinsics, rot_cam_from_world, t_cam_from_world
        ).astype(np.float32)

        homography = cv2.getPerspectiveTransform(src_quad, dst_quad)
        warped = cv2.warpPerspective(
            plate_bgr,
            homography,
            (intrinsics.width_px, intrinsics.height_px),
            flags=cv2.INTER_AREA,
        )
        mask = np.zeros((intrinsics.height_px, intrinsics.width_px), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.round(dst_quad).astype(np.int32), 255)
        canvas[mask > 0] = warped[mask > 0]

    return canvas


def test_exact_three_marker_pnp_and_plane_intersection_submillimeter() -> None:
    """ノイズ無し投影の 3 マーカ個別 PnP → 3 点平面 → 視線交点＋TF 変換がサブミリ精度であることを検証する."""
    (
        intrinsics,
        rot_cw,
        t_cw,
        trans_wc,
        quat_wc,
    ) = _make_tilted_camera_setup()
    marker_size_m = 0.025
    obj_local = build_marker_object_points_m(marker_size_m)
    marker_centers = [
        (0, 0.185, 0.115, 0.0),
        (1, 0.085, -0.100, 0.0),
        (2, 0.090, 0.105, 0.0),
    ]

    candidates_by_id: dict[int, list[ArucoMarkerPoseCam]] = {}
    for mid, cx_m, cy_m, cz_m in marker_centers:
        corners_world = obj_local + np.array([cx_m, cy_m, cz_m], dtype=np.float64)
        corners_px = _project_world_points(corners_world, intrinsics, rot_cw, t_cw)
        cands = estimate_single_marker_pose_candidates_cam(
            marker_id=mid,
            corners_px=corners_px,
            marker_size_m=marker_size_m,
            intrinsics=intrinsics,
        )
        assert len(cands) >= 1
        candidates_by_id[mid] = cands

    selected = select_consistent_three_marker_poses(
        candidates_by_id=candidates_by_id,
        target_marker_ids=[0, 1, 2],
        max_reprojection_error_px=1.0,
    )
    assert selected is not None
    assert [m.marker_id for m in selected] == [0, 1, 2]

    plane_cam = compute_plane_from_three_markers_cam(
        marker_poses=selected,
        min_triangle_area_m2=1e-4,
        max_normal_angle_deg=5.0,
    )
    # ワールド +Z 軸をカメラ座標系に変換した真の法線と一致すること
    true_normal_cam = rot_cw @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    assert float(np.dot(plane_cam.normal_cam, true_normal_cam)) == pytest.approx(1.0, abs=1e-6)

    # ケース底面上のボルト（高さオフセット 6 mm）を逆投影し、サブミリで復元できること
    offset_z_m = 0.006
    true_bolts_world = [
        (0.170, 0.000, offset_z_m),
        (0.140, 0.050, offset_z_m),
        (0.200, -0.045, offset_z_m),
    ]
    for bx_m, by_m, bz_m in true_bolts_world:
        uv = _project_world_points(
            np.array([[bx_m, by_m, bz_m]], dtype=np.float64),
            intrinsics,
            rot_cw,
            t_cw,
        )[0]
        pt_cam = project_pixel_to_plane_cam_m(
            u_px=float(uv[0]),
            v_px=float(uv[1]),
            intrinsics=intrinsics,
            plane_cam=plane_cam,
            plane_height_offset_m=offset_z_m,
        )
        assert pt_cam is not None
        pt_base = transform_point_with_quaternion_m(pt_cam, trans_wc, quat_wc)
        assert pt_base[0] == pytest.approx(bx_m, abs=1e-4)
        assert pt_base[1] == pytest.approx(by_m, abs=1e-4)
        assert pt_base[2] == pytest.approx(bz_m, abs=1e-4)


def test_end_to_end_rendered_aruco_image_and_parallax_offset_correction() -> None:
    """合成レンダリング画像から ArUco 3 マーカ検出→3 点平面→高さオフセット補正で高精度復元できることを検証する."""
    (
        intrinsics,
        rot_cw,
        t_cw,
        trans_wc,
        quat_wc,
    ) = _make_tilted_camera_setup()
    marker_size_m = 0.025
    marker_specs = [
        (0, 0.185, 0.115, 0.0),
        (1, 0.085, -0.100, 0.0),
        (2, 0.090, 0.105, 0.0),
    ]
    image_bgr = _render_synthetic_aruco_scene(
        marker_specs=marker_specs,
        marker_size_m=marker_size_m,
        intrinsics=intrinsics,
        rot_cam_from_world=rot_cw,
        t_cam_from_world=t_cw,
        dict_name='DICT_4X4_50',
    )

    plane_cam, selected, err_msg = estimate_plane_from_image_cam(
        image_bgr=image_bgr,
        intrinsics=intrinsics,
        marker_size_m=marker_size_m,
        dict_name='DICT_4X4_50',
        target_marker_ids=[0, 1, 2],
        use_subpix_refinement=True,
        max_reprojection_error_px=3.0,
        min_triangle_area_m2=1e-4,
        max_normal_angle_deg=25.0,
    )
    assert err_msg == ''
    assert plane_cam is not None
    assert len(selected) == 3

    # 高さ 15 mm の点を、オフセット補正あり・なしで投影比較し、斜め視差が補正されることを確認
    elevated_world = (0.170, 0.010, 0.015)
    uv = _project_world_points(
        np.array([elevated_world], dtype=np.float64),
        intrinsics,
        rot_cw,
        t_cw,
    )[0]

    pt_cam_corrected = project_pixel_to_plane_cam_m(
        u_px=float(uv[0]),
        v_px=float(uv[1]),
        intrinsics=intrinsics,
        plane_cam=plane_cam,
        plane_height_offset_m=0.015,
    )
    pt_cam_uncorrected = project_pixel_to_plane_cam_m(
        u_px=float(uv[0]),
        v_px=float(uv[1]),
        intrinsics=intrinsics,
        plane_cam=plane_cam,
        plane_height_offset_m=0.0,
    )
    assert pt_cam_corrected is not None
    assert pt_cam_uncorrected is not None

    base_corrected = transform_point_with_quaternion_m(pt_cam_corrected, trans_wc, quat_wc)
    base_uncorrected = transform_point_with_quaternion_m(pt_cam_uncorrected, trans_wc, quat_wc)
    err_corrected_m = math.hypot(
        base_corrected[0] - elevated_world[0],
        base_corrected[1] - elevated_world[1],
    )
    err_uncorrected_m = math.hypot(
        base_uncorrected[0] - elevated_world[0],
        base_uncorrected[1] - elevated_world[1],
    )
    assert err_corrected_m < 0.004
    assert err_uncorrected_m > err_corrected_m + 0.003

    # デバッグ画像描画が例外なく実行でき、描画差分があること
    debug_img = draw_pose_estimation_debug(
        image_bgr=image_bgr,
        marker_poses=selected,
        plane_cam=plane_cam,
        bolt_poses=[
            BoltPose3D(
                class_name='bolt',
                confidence=0.90,
                center_x_px=float(uv[0]),
                center_y_px=float(uv[1]),
                position_cam_m=pt_cam_corrected,
                position_base_m=base_corrected,
            )
        ],
        intrinsics=intrinsics,
    )
    assert debug_img.shape == image_bgr.shape
    assert np.any(debug_img != image_bgr)


def test_error_handling_for_missing_collinear_and_inconsistent_markers() -> None:
    """マーカ不足・一直線配置・法線乖離などの異常系が安全に拒否されることを検証する."""
    intrinsics, _, _, _, _ = _make_tilted_camera_setup()

    # マーカが 1 つもない空白画像
    blank_img = np.full((480, 640, 3), 200, dtype=np.uint8)
    plane_cam, poses, err_msg = estimate_plane_from_image_cam(
        image_bgr=blank_img,
        intrinsics=intrinsics,
        marker_size_m=0.025,
        target_marker_ids=[0, 1, 2],
    )
    assert plane_cam is None
    assert poses == []
    assert '3 個未満' in err_msg

    # 3 点が一直線上のマーカ姿勢
    dummy_corners = np.zeros((4, 2), dtype=np.float64)
    dummy_rot = np.eye(3, dtype=np.float64)
    dummy_rvec = np.zeros(3, dtype=np.float64)
    normal_up = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    collinear_poses = [
        ArucoMarkerPoseCam(
            marker_id=idx,
            corners_px=dummy_corners,
            position_cam_m=np.array([0.05 * idx, 0.0, 0.30], dtype=np.float64),
            rotation_cam_from_marker=dummy_rot,
            rvec_cam=dummy_rvec,
            normal_cam=normal_up,
            reprojection_error_px=0.2,
        )
        for idx in range(3)
    ]
    with pytest.raises(ValueError, match='一直線'):
        compute_plane_from_three_markers_cam(collinear_poses, min_triangle_area_m2=1e-4)

    # 1 マーカの法線が大きく乖離している場合
    inconsistent_poses = [
        ArucoMarkerPoseCam(
            marker_id=0,
            corners_px=dummy_corners,
            position_cam_m=np.array([0.0, 0.0, 0.30], dtype=np.float64),
            rotation_cam_from_marker=dummy_rot,
            rvec_cam=dummy_rvec,
            normal_cam=normal_up,
            reprojection_error_px=0.2,
        ),
        ArucoMarkerPoseCam(
            marker_id=1,
            corners_px=dummy_corners,
            position_cam_m=np.array([0.10, 0.0, 0.30], dtype=np.float64),
            rotation_cam_from_marker=dummy_rot,
            rvec_cam=dummy_rvec,
            normal_cam=normal_up,
            reprojection_error_px=0.2,
        ),
        ArucoMarkerPoseCam(
            marker_id=2,
            corners_px=dummy_corners,
            position_cam_m=np.array([0.0, 0.10, 0.30], dtype=np.float64),
            rotation_cam_from_marker=dummy_rot,
            rvec_cam=dummy_rvec,
            normal_cam=np.array([0.0, 1.0, 0.0], dtype=np.float64),
            reprojection_error_px=0.2,
        ),
    ]
    with pytest.raises(ValueError, match='乖離'):
        compute_plane_from_three_markers_cam(inconsistent_poses, max_normal_angle_deg=20.0)

    with pytest.raises(ValueError):
        get_aruco_dictionary('INVALID_DICT')
    with pytest.raises(ValueError):
        build_marker_object_points_m(0.0)


def test_marker_smoother_and_workspace_limits() -> None:
    """中央値フィルタ平滑化・急変リセットおよびロボット可動範囲判定が正しく動作することを検証する."""
    smoother = MarkerPositionSmoother(window_size=3, reset_distance_m=0.02)
    p1 = smoother.update(0, np.array([0.1, 0.2, 0.300]))
    assert np.allclose(p1, [0.1, 0.2, 0.300])
    smoother.update(0, np.array([0.1, 0.2, 0.312]))  # 小さな外れ値（12mm）
    p3 = smoother.update(0, np.array([0.1, 0.2, 0.302]))
    assert np.allclose(p3, [0.1, 0.2, 0.302])
    # アーム移動相当の大きな変化（> 20mm）では即座に履歴リセットされること
    p_moved = smoother.update(0, np.array([0.2, 0.0, 0.250]))
    assert np.allclose(p_moved, [0.2, 0.0, 0.250])
    smoother.reset()
    p_after = smoother.update(0, np.array([0.15, 0.05, 0.280]))
    assert np.allclose(p_after, [0.15, 0.05, 0.280])

    assert is_within_workspace_xy_m(0.17, 0.0) is True
    assert is_within_workspace_xy_m(0.02, 0.0) is False  # 内側近すぎ
    assert is_within_workspace_xy_m(0.45, 0.0) is False  # 遠すぎ
    assert is_within_workspace_xy_m(-0.18, 0.0) is False  # 背面 180 deg


def test_aruco_plane_params_yaml_structure() -> None:
    """座標変換用 ArUco パラメータ YAML に必須キーが揃っていることを検証する."""
    with ARUCO_PARAMS_PATH.open('r', encoding='utf-8') as f:
        data = yaml.safe_load(f)

    params = data['bolt_pose_estimator']['ros__parameters']
    assert params['input_image_topic'] == '/camera/color/image_raw'
    assert params['camera_info_topic'] == '/camera/color/camera_info'
    assert params['detections_topic'] == '/bolt_detector/detections'
    assert params['bolt_poses_topic'] == '/bolt_pose_estimator/bolt_poses'
    assert len(params['aruco']['target_marker_ids']) == 3
    assert float(params['aruco']['marker_size_m']) > 0.0
    assert params['tf']['target_frame'] == 'magician_root_link'
