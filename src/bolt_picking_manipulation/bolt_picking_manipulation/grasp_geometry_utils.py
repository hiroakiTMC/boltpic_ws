"""画像座標からロボット座標への変換と把持姿勢の計算（ROS 非依存）."""

from dataclasses import dataclass
import math
from typing import Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class GraspCandidate:
    """ロボット基準座標での把持候補（グリッパ中心軸の位置 [mm]、ボルト長軸の向き [rad]）."""

    gripper_x_mm: float
    gripper_y_mm: float
    axis_yaw_rad: float
    score: float


@dataclass(frozen=True)
class TcpTarget:
    """Dobot の TCP（link_4 原点）へ指令する位置 [mm] と手先回転角 [deg]."""

    x_mm: float
    y_mm: float
    r_deg: float


@dataclass(frozen=True)
class AreaBounds:
    """指先が入ってよい XY 範囲 [mm]（ケース内側など）."""

    x_min_mm: float
    x_max_mm: float
    y_min_mm: float
    y_max_mm: float

    def contains(self, x_mm: float, y_mm: float) -> bool:
        """点が範囲内にあるか判定する."""
        return self.x_min_mm <= x_mm <= self.x_max_mm and self.y_min_mm <= y_mm <= self.y_max_mm


def quaternion_to_rotation_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    """四元数を 3x3 回転行列へ変換する."""
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(norm) or norm < 1e-9:
        raise ValueError('四元数が不正です')
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ])


def pixel_to_ray_optical(
    u_px: float, v_px: float, camera_matrix: np.ndarray, dist_coeffs: np.ndarray,
) -> np.ndarray:
    """画素位置を、カメラ光学座標系（Z 前方・X 右・Y 下）の単位視線ベクトルへ変換する."""
    points = np.array([[[u_px, v_px]]], dtype=np.float64)
    normalized = cv2.undistortPoints(points, camera_matrix, dist_coeffs).reshape(2)
    ray = np.array([normalized[0], normalized[1], 1.0])
    return ray / np.linalg.norm(ray)


def intersect_ray_with_plane_z(
    origin: np.ndarray, direction: np.ndarray, plane_z: float,
) -> np.ndarray | None:
    """視線と水平面 z = plane_z の交点を求める（平行・後方の場合は None）."""
    if abs(direction[2]) < 1e-9:
        return None
    distance = (plane_z - origin[2]) / direction[2]
    if distance <= 0.0:
        return None
    return origin + distance * direction


def project_pixel_to_plane(
    u_px: float,
    v_px: float,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    rotation_base_cam: np.ndarray,
    camera_position_base: np.ndarray,
    plane_z_base: float,
) -> np.ndarray | None:
    """画素位置を、ロボット基準座標の水平面上の点へ射影する（単位は位置ベクトルと同じ）."""
    ray_cam = pixel_to_ray_optical(u_px, v_px, camera_matrix, dist_coeffs)
    return intersect_ray_with_plane_z(
        camera_position_base, rotation_base_cam @ ray_cam, plane_z_base,
    )


def wrap_axis_angle_rad(angle_rad: float) -> float:
    """向きを持たない軸の角度を [-pi/2, pi/2) に正規化する."""
    return (angle_rad + math.pi / 2.0) % math.pi - math.pi / 2.0


def image_axis_to_base_yaw_rad(
    center_px: tuple[float, float],
    axis_image_rad: float,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    rotation_base_cam: np.ndarray,
    camera_position_base: np.ndarray,
    plane_z_base: float,
    step_px: float,
) -> float | None:
    """画像上の長軸角を、軸上の 2 点を平面へ射影してロボット基準の向き [rad] に変換する."""
    dx_px = step_px * math.cos(axis_image_rad)
    dy_px = step_px * math.sin(axis_image_rad)
    points = [
        project_pixel_to_plane(
            center_px[0] + sign * dx_px, center_px[1] + sign * dy_px,
            camera_matrix, dist_coeffs, rotation_base_cam, camera_position_base, plane_z_base,
        )
        for sign in (1.0, -1.0)
    ]
    if points[0] is None or points[1] is None:
        return None
    delta = points[0] - points[1]
    if math.hypot(delta[0], delta[1]) < 1e-9:
        return None
    return wrap_axis_angle_rad(math.atan2(delta[1], delta[0]))


def compute_tcp_target(
    candidate: GraspCandidate,
    tool_offset_mm: float,
    grip_axis_offset_deg: float,
    r_min_deg: float,
    r_max_deg: float,
) -> TcpTarget:
    """
    グリッパ中心軸を把持点に合わせる TCP 位置と、指の閉じ方向がボルト長軸と直交する r を求める.

    グリッパ中心軸は TCP から半径方向に tool_offset_mm 先にあり、グリッパの向きは j1 + r となる。
    指はグリッパ Y 方向に閉じるため、グリッパ X 軸をボルト長軸に合わせる。
    """
    values = (
        candidate.gripper_x_mm, candidate.gripper_y_mm, candidate.axis_yaw_rad,
        tool_offset_mm, grip_axis_offset_deg, r_min_deg, r_max_deg,
    )
    if not all(math.isfinite(value) for value in values) or r_min_deg >= r_max_deg:
        raise ValueError('把持姿勢の入力が不正です')
    radius_mm = math.hypot(candidate.gripper_x_mm, candidate.gripper_y_mm)
    if radius_mm <= tool_offset_mm:
        raise ValueError('把持点がロボットに近すぎます')
    azimuth_rad = math.atan2(candidate.gripper_y_mm, candidate.gripper_x_mm)
    tcp_radius_mm = radius_mm - tool_offset_mm
    desired_deg = math.degrees(candidate.axis_yaw_rad - azimuth_rad) + grip_axis_offset_deg
    # 長軸は 180 度対称なので、可動範囲内で回転量が最小となる角度を選ぶ
    base_deg = math.degrees(wrap_axis_angle_rad(math.radians(desired_deg)))
    options = [
        base_deg + 180.0 * k for k in range(-2, 3)
        if r_min_deg <= base_deg + 180.0 * k <= r_max_deg
    ]
    if not options:
        raise ValueError('ボルトの向きに合わせる手先回転角が可動範囲外です')
    return TcpTarget(
        tcp_radius_mm * math.cos(azimuth_rad),
        tcp_radius_mm * math.sin(azimuth_rad),
        min(options, key=abs),
    )


def jaw_tip_points_mm(
    candidate: GraspCandidate, jaw_half_span_mm: float, jaw_half_width_mm: float = 0.0,
) -> list[tuple[float, float]]:
    """
    開いた指の外側の面の四隅の XY 位置 [mm] を求める.

    指はボルト長軸と直交方向に開き、長軸方向に 2 * jaw_half_width_mm の幅を持つ。
    """
    ax = math.cos(candidate.axis_yaw_rad)
    ay = math.sin(candidate.axis_yaw_rad)
    nx, ny = -ay, ax
    return [
        (
            candidate.gripper_x_mm + side * jaw_half_span_mm * nx + along * jaw_half_width_mm * ax,
            candidate.gripper_y_mm + side * jaw_half_span_mm * ny + along * jaw_half_width_mm * ay,
        )
        for side in (1.0, -1.0)
        for along in (1.0, -1.0)
    ]


def shift_to_fit_area(
    candidate: GraspCandidate, area: AreaBounds, jaw_half_span_mm: float,
    jaw_half_width_mm: float, max_shift_mm: float, step_mm: float = 0.5,
) -> GraspCandidate | None:
    """
    開いた指が作業範囲に収まるよう、把持点を指の開閉方向へ最小量ずらす（収まらなければ None）.

    指の開き幅はボルト径より十分大きいため、max_shift_mm 以内ならボルトは指の間に残る。
    """
    nx = -math.sin(candidate.axis_yaw_rad)
    ny = math.cos(candidate.axis_yaw_rad)
    steps = int(max_shift_mm / step_mm)
    for shift_mm in sorted((k * step_mm for k in range(-steps, steps + 1)), key=abs):
        shifted = GraspCandidate(
            candidate.gripper_x_mm + shift_mm * nx, candidate.gripper_y_mm + shift_mm * ny,
            candidate.axis_yaw_rad, candidate.score,
        )
        if all(
            area.contains(x, y)
            for x, y in jaw_tip_points_mm(shifted, jaw_half_span_mm, jaw_half_width_mm)
        ):
            return shifted
    return None


def select_grasp_candidate(
    candidates: Sequence[GraspCandidate],
    min_score: float,
    area: AreaBounds,
    jaw_half_span_mm: float,
    min_neighbor_distance_mm: float,
    radius_range_mm: tuple[float, float],
    max_shift_mm: float = 0.0,
    jaw_half_width_mm: float = 0.0,
) -> tuple[GraspCandidate | None, list[str]]:
    """
    到達可能で指が作業範囲に収まる候補のうち、周囲と離れたものを優先して信頼度最大の 1 本を選ぶ.

    radius_range_mm は、把持高さでグリッパ中心軸が到達できるロボット中心からの距離の範囲。
    壁際の候補は、指が範囲に収まるよう把持点を最大 max_shift_mm ずらした位置で返す。

    戻り値の 2 番目は、除外した候補の理由（ログ用）。
    """
    reasons: list[str] = []
    valid: list[GraspCandidate] = []
    for candidate in candidates:
        label = f'({candidate.gripper_x_mm:.0f}, {candidate.gripper_y_mm:.0f}) mm'
        if not all(math.isfinite(value) for value in (
            candidate.gripper_x_mm, candidate.gripper_y_mm, candidate.axis_yaw_rad,
            candidate.score,
        )):
            reasons.append(f'{label}: 値が不正')
            continue
        if candidate.score < min_score:
            reasons.append(f'{label}: 信頼度 {candidate.score:.2f} が低い')
            continue
        radius_mm = math.hypot(candidate.gripper_x_mm, candidate.gripper_y_mm)
        if not radius_range_mm[0] <= radius_mm <= radius_range_mm[1]:
            reasons.append(f'{label}: ロボットの可動範囲外（中心から {radius_mm:.0f} mm）')
            continue
        fitted = shift_to_fit_area(
            candidate, area, jaw_half_span_mm, jaw_half_width_mm, max_shift_mm,
        )
        if fitted is None:
            reasons.append(f'{label}: 指が作業範囲外（壁など）にかかる')
            continue
        valid.append(fitted)
    if not valid:
        return None, reasons

    def nearest_neighbor_mm(target: GraspCandidate) -> float:
        distances = [
            math.hypot(
                other.gripper_x_mm - target.gripper_x_mm,
                other.gripper_y_mm - target.gripper_y_mm,
            )
            for other in candidates
            if math.hypot(
                other.gripper_x_mm - target.gripper_x_mm,
                other.gripper_y_mm - target.gripper_y_mm,
            ) > max_shift_mm + 1e-6
        ]
        return min(distances, default=math.inf)

    isolated = [c for c in valid if nearest_neighbor_mm(c) >= min_neighbor_distance_mm]
    pool = isolated if isolated else valid
    return max(pool, key=lambda c: c.score), reasons
