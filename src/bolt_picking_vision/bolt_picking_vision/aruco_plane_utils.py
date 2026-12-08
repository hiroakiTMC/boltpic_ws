"""3 個の ArUco マーカによる 3 点平面推定および視線交点計算ロジック（ROS 非依存）."""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
import math

import cv2
import numpy as np


ARUCO_DICT_MAP: dict[str, int] = {
    'DICT_4X4_50': cv2.aruco.DICT_4X4_50,
    'DICT_4X4_100': cv2.aruco.DICT_4X4_100,
    'DICT_4X4_250': cv2.aruco.DICT_4X4_250,
    'DICT_5X5_50': cv2.aruco.DICT_5X5_50,
    'DICT_5X5_100': cv2.aruco.DICT_5X5_100,
    'DICT_6X6_50': cv2.aruco.DICT_6X6_50,
    'DICT_6X6_100': cv2.aruco.DICT_6X6_100,
    'DICT_ARUCO_ORIGINAL': cv2.aruco.DICT_ARUCO_ORIGINAL,
}


@dataclass(frozen=True)
class CameraIntrinsics:
    """カメラ内部パラメータ（CameraInfo 相当）."""

    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    width_px: int
    height_px: int


@dataclass(frozen=True)
class ArucoMarkerPoseCam:
    """単一 ArUco マーカのカメラ光学座標系における 3D 姿勢."""

    marker_id: int
    corners_px: np.ndarray
    position_cam_m: np.ndarray
    rotation_cam_from_marker: np.ndarray
    rvec_cam: np.ndarray
    normal_cam: np.ndarray
    reprojection_error_px: float


@dataclass(frozen=True)
class Plane3DCam:
    """カメラ光学座標系における作業平面方程式（normal_cam . x + d_m = 0）."""

    normal_cam: np.ndarray
    d_m: float
    marker_ids: tuple[int, int, int]
    triangle_area_m2: float
    max_normal_angle_deg: float


@dataclass(frozen=True)
class BoltPose3D:
    """推定された単一ボルトの 3 次元位置情報."""

    class_name: str
    confidence: float
    center_x_px: float
    center_y_px: float
    position_cam_m: tuple[float, float, float]
    position_base_m: tuple[float, float, float] | None = None


class MarkerPositionSmoother:
    """静止撮影時のマーカ 3D 位置ノイズを抑える中央値フィルタ."""

    def __init__(
        self,
        window_size: int = 1,
        reset_distance_m: float = 0.02,
    ) -> None:
        """移動ウィンドウ幅と急変リセット閾値 [m] を指定してフィルタを初期化する."""
        self._window_size = max(1, int(window_size))
        self._reset_distance_m = max(0.0, float(reset_distance_m))
        self._history_by_id: dict[int, deque[np.ndarray]] = {}

    def update(self, marker_id: int, position_cam_m: np.ndarray) -> np.ndarray:
        """マーカ 3D 位置を登録し、平滑化済み 3D 位置 [m] を返す."""
        pos = np.asarray(position_cam_m, dtype=np.float64).reshape(3)
        if self._window_size <= 1:
            return pos.copy()
        buf = self._history_by_id.setdefault(marker_id, deque(maxlen=self._window_size))
        if buf and self._reset_distance_m > 0.0:
            prev_median = np.median(np.stack(list(buf), axis=0), axis=0)
            if float(np.linalg.norm(pos - prev_median)) > self._reset_distance_m:
                buf.clear()
        buf.append(pos.copy())
        stacked = np.stack(list(buf), axis=0)
        return np.median(stacked, axis=0)

    def reset(self) -> None:
        """保持している履歴をすべて消去する."""
        self._history_by_id.clear()


def get_aruco_dictionary(dict_name: str) -> cv2.aruco.Dictionary:
    """辞書名文字列から OpenCV の ArUco 辞書オブジェクトを取得する."""
    key = dict_name.strip().upper()
    if key not in ARUCO_DICT_MAP:
        supported = ', '.join(sorted(ARUCO_DICT_MAP.keys()))
        raise ValueError(f'未対応の ArUco 辞書名です: {dict_name}（対応: {supported}）')
    return cv2.aruco.getPredefinedDictionary(ARUCO_DICT_MAP[key])


def build_marker_object_points_m(marker_size_m: float) -> np.ndarray:
    """マーカ四隅の 3D ローカル座標 [m]（OpenCV ArUco コーナー順）を返す."""
    if marker_size_m <= 0.0:
        raise ValueError(f'marker_size_m は正の値である必要があります: {marker_size_m}')
    half_m = marker_size_m / 2.0
    return np.array(
        [
            [-half_m, half_m, 0.0],
            [half_m, half_m, 0.0],
            [half_m, -half_m, 0.0],
            [-half_m, -half_m, 0.0],
        ],
        dtype=np.float64,
    )


def detect_aruco_marker_corners(
    image_bgr: np.ndarray,
    dict_name: str = 'DICT_4X4_50',
    target_marker_ids: Sequence[int] | None = None,
    use_subpix_refinement: bool = True,
) -> dict[int, np.ndarray]:
    """画像から ArUco マーカを検出し、{marker_id: corners_4x2_px} を返す."""
    dictionary = get_aruco_dictionary(dict_name)
    params = cv2.aruco.DetectorParameters()
    if use_subpix_refinement:
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, params)

    gray = (
        cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        if image_bgr.ndim == 3
        else image_bgr
    )
    corners_list, ids, _ = detector.detectMarkers(gray)
    if ids is None or len(ids) == 0:
        return {}

    allowed_ids = set(int(mid) for mid in target_marker_ids) if target_marker_ids else None
    detected: dict[int, np.ndarray] = {}
    for corners_raw, id_arr in zip(corners_list, ids):
        marker_id = int(id_arr[0])
        if allowed_ids is not None and marker_id not in allowed_ids:
            continue
        corners_2d = np.asarray(corners_raw, dtype=np.float64).reshape(4, 2)
        if marker_id in detected:
            prev_area = float(cv2.contourArea(detected[marker_id].astype(np.float32)))
            curr_area = float(cv2.contourArea(corners_2d.astype(np.float32)))
            if curr_area <= prev_area:
                continue
        detected[marker_id] = corners_2d
    return detected


def estimate_single_marker_pose_candidates_cam(
    marker_id: int,
    corners_px: np.ndarray,
    marker_size_m: float,
    intrinsics: CameraIntrinsics,
) -> list[ArucoMarkerPoseCam]:
    """単一マーカの 4 隅から SOLVEPNP_IPPE_SQUARE でカメラ座標系姿勢候補を求める."""
    obj_pts_m = build_marker_object_points_m(marker_size_m)
    img_pts_px = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)
    camera_matrix = np.asarray(intrinsics.camera_matrix, dtype=np.float64).reshape(3, 3)
    dist_coeffs = np.asarray(intrinsics.dist_coeffs, dtype=np.float64).reshape(-1)

    num_solutions, rvecs, tvecs, _ = cv2.solvePnPGeneric(
        obj_pts_m,
        img_pts_px,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    if num_solutions <= 0:
        return []

    candidates: list[ArucoMarkerPoseCam] = []
    for rvec_raw, tvec_raw in zip(rvecs, tvecs):
        rvec = np.asarray(rvec_raw, dtype=np.float64).reshape(3)
        tvec = np.asarray(tvec_raw, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(rvec)) or not np.all(np.isfinite(tvec)):
            continue
        if tvec[2] <= 1e-6:
            continue

        rot_mat, _ = cv2.Rodrigues(rvec)
        normal_cam = rot_mat[:, 2].copy()
        normal_norm = float(np.linalg.norm(normal_cam))
        if normal_norm <= 1e-9:
            continue
        normal_cam /= normal_norm
        if float(np.dot(normal_cam, tvec)) > 0.0:
            normal_cam = -normal_cam

        projected_px, _ = cv2.projectPoints(
            obj_pts_m,
            rvec,
            tvec,
            camera_matrix,
            dist_coeffs,
        )
        projected_2d = projected_px.reshape(4, 2)
        reproj_err_px = float(np.mean(np.linalg.norm(projected_2d - img_pts_px, axis=1)))

        candidates.append(
            ArucoMarkerPoseCam(
                marker_id=marker_id,
                corners_px=img_pts_px.copy(),
                position_cam_m=tvec,
                rotation_cam_from_marker=rot_mat,
                rvec_cam=rvec,
                normal_cam=normal_cam,
                reprojection_error_px=reproj_err_px,
            )
        )

    candidates.sort(key=lambda item: item.reprojection_error_px)
    return candidates


def _angle_between_unit_vectors_deg(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """2 つの単位ベクトル間の角度 [deg] を返す."""
    cos_val = float(np.clip(np.dot(vec_a, vec_b), -1.0, 1.0))
    return math.degrees(math.acos(cos_val))


def select_consistent_three_marker_poses(
    candidates_by_id: dict[int, list[ArucoMarkerPoseCam]],
    target_marker_ids: Sequence[int] | None = None,
    max_reprojection_error_px: float = 3.0,
) -> list[ArucoMarkerPoseCam] | None:
    """
    3 個のマーカの IPPE 解候補から、3 点平面法線と最も整合する組み合わせを選ぶ.

    再投影誤差制限を満たす 3 マーカが揃わない場合は None を返す。
    """
    if target_marker_ids:
        ordered_ids = [int(mid) for mid in target_marker_ids[:3]]
        if len(ordered_ids) != 3:
            return None
        if any(mid not in candidates_by_id for mid in ordered_ids):
            return None
    else:
        ordered_ids = sorted(candidates_by_id.keys())
        if len(ordered_ids) < 3:
            return None
        ordered_ids = ordered_ids[:3]

    filtered_lists: list[list[ArucoMarkerPoseCam]] = []
    for mid in ordered_ids:
        valid = [
            cand
            for cand in candidates_by_id[mid]
            if cand.reprojection_error_px <= max_reprojection_error_px
        ]
        if not valid:
            return None
        filtered_lists.append(valid)

    best_combo: list[ArucoMarkerPoseCam] | None = None
    best_score: tuple[float, float] | None = None

    for combo in product(*filtered_lists):
        p1, p2, p3 = (item.position_cam_m for item in combo)
        cross = np.cross(p2 - p1, p3 - p1)
        cross_norm = float(np.linalg.norm(cross))
        if cross_norm <= 1e-9:
            max_angle_deg = 180.0
        else:
            plane_normal = cross / cross_norm
            if float(np.dot(plane_normal, p1)) > 0.0:
                plane_normal = -plane_normal
            angles_deg = [
                _angle_between_unit_vectors_deg(plane_normal, item.normal_cam)
                for item in combo
            ]
            max_angle_deg = max(angles_deg)

        reproj_sum_px = sum(item.reprojection_error_px for item in combo)
        score = (max_angle_deg, reproj_sum_px)
        if best_score is None or score < best_score:
            best_score = score
            best_combo = list(combo)

    return best_combo


def compute_plane_from_three_markers_cam(
    marker_poses: Sequence[ArucoMarkerPoseCam],
    min_triangle_area_m2: float = 1e-4,
    max_normal_angle_deg: float = 25.0,
) -> Plane3DCam:
    """
    3 個のマーカ中心 3D 位置からカメラ座標系の作業平面を計算し、妥当性を検証する.

    法線ベクトルは常にカメラ原点側を向く（normal_cam . p1 <= 0）ように正規化する。
    """
    if len(marker_poses) != 3:
        raise ValueError(f'平面計算には 3 個のマーカが必要です（現在: {len(marker_poses)} 個）')

    m1, m2, m3 = marker_poses[0], marker_poses[1], marker_poses[2]
    p1 = np.asarray(m1.position_cam_m, dtype=np.float64).reshape(3)
    p2 = np.asarray(m2.position_cam_m, dtype=np.float64).reshape(3)
    p3 = np.asarray(m3.position_cam_m, dtype=np.float64).reshape(3)

    v1 = p2 - p1
    v2 = p3 - p1
    cross = np.cross(v1, v2)
    cross_norm = float(np.linalg.norm(cross))
    triangle_area_m2 = 0.5 * cross_norm
    if triangle_area_m2 < min_triangle_area_m2:
        raise ValueError(
            f'3 マーカが一直線に近いため平面を安定計算できません '
            f'(area={triangle_area_m2:.6f} m^2 < {min_triangle_area_m2:.6f} m^2)'
        )

    normal_cam = cross / cross_norm
    d_m = -float(np.dot(normal_cam, p1))
    if float(np.dot(normal_cam, p1)) > 0.0:
        normal_cam = -normal_cam
        d_m = -d_m

    max_angle = max(
        _angle_between_unit_vectors_deg(normal_cam, m.normal_cam)
        for m in marker_poses
    )
    if max_normal_angle_deg > 0.0 and max_angle > max_normal_angle_deg:
        raise ValueError(
            f'3 点平面法線と個別マーカ法線の乖離が許容値を超えています '
            f'({max_angle:.1f} deg > {max_normal_angle_deg:.1f} deg)'
        )

    return Plane3DCam(
        normal_cam=normal_cam,
        d_m=d_m,
        marker_ids=(m1.marker_id, m2.marker_id, m3.marker_id),
        triangle_area_m2=triangle_area_m2,
        max_normal_angle_deg=max_angle,
    )


def estimate_plane_from_image_cam(
    image_bgr: np.ndarray,
    intrinsics: CameraIntrinsics,
    marker_size_m: float,
    dict_name: str = 'DICT_4X4_50',
    target_marker_ids: Sequence[int] | None = None,
    use_subpix_refinement: bool = True,
    max_reprojection_error_px: float = 3.0,
    min_triangle_area_m2: float = 1e-4,
    max_normal_angle_deg: float = 25.0,
    smoother: MarkerPositionSmoother | None = None,
) -> tuple[Plane3DCam | None, list[ArucoMarkerPoseCam], str]:
    """
    画像から 3 個の ArUco マーカを検出・個別 PnP し、カメラ座標系の作業平面を推定する.

    戻り値は (plane_cam, selected_marker_poses, error_message)。
    成功時は error_message が空文字となる。
    """
    corners_by_id = detect_aruco_marker_corners(
        image_bgr=image_bgr,
        dict_name=dict_name,
        target_marker_ids=target_marker_ids,
        use_subpix_refinement=use_subpix_refinement,
    )
    if len(corners_by_id) < 3:
        found_ids = sorted(corners_by_id.keys())
        return (
            None,
            [],
            f'検出された対象 ArUco マーカが 3 個未満です (検出 ID: {found_ids})',
        )

    candidates_by_id: dict[int, list[ArucoMarkerPoseCam]] = {}
    for marker_id, corners_px in corners_by_id.items():
        cands = estimate_single_marker_pose_candidates_cam(
            marker_id=marker_id,
            corners_px=corners_px,
            marker_size_m=marker_size_m,
            intrinsics=intrinsics,
        )
        if cands:
            candidates_by_id[marker_id] = cands

    selected = select_consistent_three_marker_poses(
        candidates_by_id=candidates_by_id,
        target_marker_ids=target_marker_ids,
        max_reprojection_error_px=max_reprojection_error_px,
    )
    if selected is None:
        return (
            None,
            [],
            '3 個の対象 ArUco マーカの PnP 姿勢推定に失敗したか再投影誤差が許容値を超えました',
        )

    if smoother is not None:
        smoothed_poses: list[ArucoMarkerPoseCam] = []
        for pose in selected:
            smoothed_pos = smoother.update(pose.marker_id, pose.position_cam_m)
            smoothed_poses.append(
                ArucoMarkerPoseCam(
                    marker_id=pose.marker_id,
                    corners_px=pose.corners_px,
                    position_cam_m=smoothed_pos,
                    rotation_cam_from_marker=pose.rotation_cam_from_marker,
                    rvec_cam=pose.rvec_cam,
                    normal_cam=pose.normal_cam,
                    reprojection_error_px=pose.reprojection_error_px,
                )
            )
        selected = smoothed_poses

    try:
        plane_cam = compute_plane_from_three_markers_cam(
            marker_poses=selected,
            min_triangle_area_m2=min_triangle_area_m2,
            max_normal_angle_deg=max_normal_angle_deg,
        )
    except ValueError as exc:
        return None, selected, str(exc)

    return plane_cam, selected, ''


def project_pixel_to_plane_cam_m(
    u_px: float,
    v_px: float,
    intrinsics: CameraIntrinsics,
    plane_cam: Plane3DCam,
    plane_height_offset_m: float = 0.0,
    min_depth_m: float = 0.02,
    max_depth_m: float = 3.0,
) -> tuple[float, float, float] | None:
    """
    画像ピクセル座標 (u_px, v_px) をカメラ座標系のオフセット平面へ逆投影し 3D 位置 [m] を求める.

    plane_height_offset_m > 0 はマーカ設置面からカメラ側（上方向 +normal_cam）へのオフセットを表す。
    """
    camera_matrix = np.asarray(intrinsics.camera_matrix, dtype=np.float64).reshape(3, 3)
    dist_coeffs = np.asarray(intrinsics.dist_coeffs, dtype=np.float64).reshape(-1)
    pixel_arr = np.array([[[float(u_px), float(v_px)]]], dtype=np.float64)
    undistorted = cv2.undistortPoints(pixel_arr, camera_matrix, dist_coeffs)
    x_norm = float(undistorted[0, 0, 0])
    y_norm = float(undistorted[0, 0, 1])

    ray_cam = np.array([x_norm, y_norm, 1.0], dtype=np.float64)
    denom = float(np.dot(plane_cam.normal_cam, ray_cam))
    if abs(denom) < 1e-6:
        return None

    scale_t = (float(plane_height_offset_m) - plane_cam.d_m) / denom
    if scale_t <= 0.0 or not math.isfinite(scale_t):
        return None

    point_cam_m = scale_t * ray_cam
    depth_z_m = float(point_cam_m[2])
    if depth_z_m < min_depth_m or depth_z_m > max_depth_m:
        return None

    return (float(point_cam_m[0]), float(point_cam_m[1]), depth_z_m)


def transform_point_with_quaternion_m(
    point_m: Sequence[float],
    translation_m: Sequence[float],
    quaternion_xyzw: Sequence[float],
) -> tuple[float, float, float]:
    """並進とクォータニオン (x, y, z, w) で 3D 点座標 [m] を剛体変換する."""
    qx, qy, qz, qw = (float(v) for v in quaternion_xyzw[:4])
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm <= 1e-12:
        raise ValueError('クォータニオンのノルムが 0 です')
    qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm

    rot_mat = np.array(
        [
            [
                1.0 - 2.0 * (qy * qy + qz * qz),
                2.0 * (qx * qy - qz * qw),
                2.0 * (qx * qz + qy * qw),
            ],
            [
                2.0 * (qx * qy + qz * qw),
                1.0 - 2.0 * (qx * qx + qz * qz),
                2.0 * (qy * qz - qx * qw),
            ],
            [
                2.0 * (qx * qz - qy * qw),
                2.0 * (qy * qz + qx * qw),
                1.0 - 2.0 * (qx * qx + qy * qy),
            ],
        ],
        dtype=np.float64,
    )
    pt = np.asarray(point_m, dtype=np.float64).reshape(3)
    trans = np.asarray(translation_m, dtype=np.float64).reshape(3)
    out = rot_mat @ pt + trans
    return (float(out[0]), float(out[1]), float(out[2]))


def project_obb_axis_yaw_rad(
    u_px: float,
    v_px: float,
    length_px: float,
    angle_rad: float,
    intrinsics: CameraIntrinsics,
    plane_cam: Plane3DCam,
    plane_height_offset_m: float,
    min_depth_m: float,
    max_depth_m: float,
    translation_m: Sequence[float],
    quaternion_xyzw: Sequence[float],
) -> float | None:
    """画像上の OBB 長軸を平面に投影し、変換先フレームの方位角を求める."""
    if not all(math.isfinite(v) for v in (u_px, v_px, length_px, angle_rad)):
        return None
    if length_px <= 0.0:
        return None
    dx_px = 0.5 * length_px * math.cos(angle_rad)
    dy_px = 0.5 * length_px * math.sin(angle_rad)
    points = []
    for sign in (-1.0, 1.0):
        point_cam = project_pixel_to_plane_cam_m(
            u_px + sign * dx_px, v_px + sign * dy_px,
            intrinsics, plane_cam, plane_height_offset_m, min_depth_m, max_depth_m,
        )
        if point_cam is None:
            return None
        points.append(transform_point_with_quaternion_m(
            point_cam, translation_m, quaternion_xyzw,
        ))
    dx_m = points[1][0] - points[0][0]
    dy_m = points[1][1] - points[0][1]
    if not math.isfinite(dx_m) or not math.isfinite(dy_m) or math.hypot(dx_m, dy_m) < 1e-6:
        return None
    return math.atan2(dy_m, dx_m)


def is_within_workspace_xy_m(
    x_m: float,
    y_m: float,
    min_radius_m: float = 0.08,
    max_radius_m: float = 0.32,
    min_yaw_deg: float = -125.0,
    max_yaw_deg: float = 125.0,
) -> bool:
    """ロボットベース座標系での XY 位置が可動範囲内か判定する."""
    radius_m = math.hypot(x_m, y_m)
    if radius_m < min_radius_m or radius_m > max_radius_m:
        return False
    yaw_deg = math.degrees(math.atan2(y_m, x_m))
    return min_yaw_deg <= yaw_deg <= max_yaw_deg


def draw_pose_estimation_debug(
    image_bgr: np.ndarray,
    marker_poses: Sequence[ArucoMarkerPoseCam],
    plane_cam: Plane3DCam | None,
    bolt_poses: Sequence[BoltPose3D],
    intrinsics: CameraIntrinsics | None = None,
    axis_length_m: float = 0.02,
    status_text: str = '',
) -> np.ndarray:
    """検出した ArUco 3 マーカ・平面三角形・推定ボルト 3D 座標をデバッグ画像に描画する."""
    annotated = image_bgr.copy()

    marker_centers_px: list[tuple[int, int]] = []
    for pose in marker_poses:
        pts = np.round(pose.corners_px).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(annotated, [pts], True, (255, 180, 0), 2)
        center_px = tuple(np.round(np.mean(pose.corners_px, axis=0)).astype(int))
        marker_centers_px.append(center_px)
        cv2.circle(annotated, center_px, 4, (0, 200, 255), -1)

        if intrinsics is not None:
            cv2.drawFrameAxes(
                annotated,
                intrinsics.camera_matrix,
                intrinsics.dist_coeffs,
                pose.rvec_cam.reshape(3, 1),
                pose.position_cam_m.reshape(3, 1),
                axis_length_m,
            )

        label = (
            f'ID:{pose.marker_id} '
            f'z={pose.position_cam_m[2] * 1000.0:.0f}mm'
        )
        cv2.putText(
            annotated,
            label,
            (center_px[0] - 28, max(16, center_px[1] - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 220, 0),
            1,
            cv2.LINE_AA,
        )

    if len(marker_centers_px) == 3:
        tri_color = (0, 255, 255) if plane_cam is not None else (0, 0, 255)
        tri_pts = np.array(marker_centers_px, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(annotated, [tri_pts], True, tri_color, 1, cv2.LINE_AA)

    for idx, bolt in enumerate(bolt_poses, start=1):
        cx = int(round(bolt.center_x_px))
        cy = int(round(bolt.center_y_px))
        cv2.circle(annotated, (cx, cy), 5, (0, 0, 255), -1)
        if bolt.position_base_m is not None:
            bx_mm = bolt.position_base_m[0] * 1000.0
            by_mm = bolt.position_base_m[1] * 1000.0
            bz_mm = bolt.position_base_m[2] * 1000.0
            coord_label = f'#{idx} ({bx_mm:.1f},{by_mm:.1f},{bz_mm:.1f})mm'
        else:
            cx_mm = bolt.position_cam_m[0] * 1000.0
            cy_mm = bolt.position_cam_m[1] * 1000.0
            cz_mm = bolt.position_cam_m[2] * 1000.0
            coord_label = f'#{idx} cam({cx_mm:.1f},{cy_mm:.1f},{cz_mm:.1f})mm'
        cv2.putText(
            annotated,
            coord_label,
            (cx + 6, max(18, cy - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    banner = status_text
    if not banner:
        if plane_cam is not None:
            banner = (
                f'Plane OK | markers={list(plane_cam.marker_ids)} '
                f'ang={plane_cam.max_normal_angle_deg:.1f}deg bolts={len(bolt_poses)}'
            )
        else:
            banner = f'Plane NG | markers={len(marker_poses)}'
    cv2.rectangle(annotated, (6, 6), (min(annotated.shape[1] - 6, 560), 32), (25, 25, 25), -1)
    cv2.putText(
        annotated,
        banner,
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return annotated
