"""オンハンドカメラの取付姿勢（外部パラメータ）の変換と校正計算（ROS 非依存）."""

from dataclasses import dataclass
import math
from typing import Sequence

import cv2
import numpy as np

from bolt_picking_manipulation.grasp_geometry_utils import project_pixel_to_plane


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF と同じ規約（R = Rz(yaw) Ry(pitch) Rx(roll)）で回転行列を求める."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def matrix_to_rpy(rotation: np.ndarray) -> tuple[float, float, float]:
    """回転行列を URDF 規約の roll, pitch, yaw [rad] へ変換する."""
    pitch = math.asin(max(-1.0, min(1.0, -float(rotation[2, 0]))))
    if abs(math.cos(pitch)) < 1e-9:
        return 0.0, pitch, math.atan2(-float(rotation[0, 1]), float(rotation[1, 1]))
    roll = math.atan2(float(rotation[2, 1]), float(rotation[2, 2]))
    yaw = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
    return roll, pitch, yaw


def matrix_to_quaternion(rotation: np.ndarray) -> tuple[float, float, float, float]:
    """回転行列を四元数 (x, y, z, w) へ変換する."""
    trace = float(np.trace(rotation))
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        return (
            (rotation[2, 1] - rotation[1, 2]) / s, (rotation[0, 2] - rotation[2, 0]) / s,
            (rotation[1, 0] - rotation[0, 1]) / s, 0.25 * s,
        )
    i = int(np.argmax(np.diag(rotation)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2.0 * math.sqrt(max(1.0 + rotation[i, i] - rotation[j, j] - rotation[k, k], 1e-12))
    q = [0.0, 0.0, 0.0, 0.0]
    q[i] = 0.25 * s
    q[j] = (rotation[j, i] + rotation[i, j]) / s
    q[k] = (rotation[k, i] + rotation[i, k]) / s
    q[3] = (rotation[k, j] - rotation[j, k]) / s
    return float(q[0]), float(q[1]), float(q[2]), float(q[3])


# camera_mount_link（URDF のカメラ取付リンク）から光学座標系（Z 前方・X 右・Y 下）への回転
MOUNT_TO_OPTICAL = rpy_to_matrix(0.0, math.pi / 2.0, 0.0) @ rpy_to_matrix(
    -math.pi / 2.0, 0.0, -math.pi / 2.0,
)


@dataclass(frozen=True)
class CameraMount:
    """magician_link_4 に対するカメラ取付姿勢（URDF の camera_mount_joint と同じ表現）."""

    x_m: float
    y_m: float
    z_m: float
    roll_rad: float
    pitch_rad: float
    yaw_rad: float

    def optical_pose_in_link4(self) -> tuple[np.ndarray, np.ndarray]:
        """link_4 から見た光学座標系の位置 [m] と回転行列を求める."""
        rotation = rpy_to_matrix(self.roll_rad, self.pitch_rad, self.yaw_rad) @ MOUNT_TO_OPTICAL
        return np.array([self.x_m, self.y_m, self.z_m]), rotation

    @staticmethod
    def from_optical_pose_in_link4(position: np.ndarray, rotation: np.ndarray) -> 'CameraMount':
        """link_4 から見た光学座標系の姿勢から、取付姿勢を求める."""
        roll, pitch, yaw = matrix_to_rpy(rotation @ MOUNT_TO_OPTICAL.T)
        return CameraMount(
            float(position[0]), float(position[1]), float(position[2]), roll, pitch, yaw,
        )


def link4_pose_in_base(tcp_m: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """
    Dobot の TCP 位置 [m] から magician_link_4 の位置と回転行列を求める.

    link_4 は平行リンクで常に水平に保たれ、原点は TCP、向きは第 1 軸の角度（TCP の方位）となる。
    手先回転 r ではカメラは回らない。
    """
    yaw = math.atan2(tcp_m[1], tcp_m[0])
    return np.array(tcp_m, dtype=np.float64), rpy_to_matrix(0.0, 0.0, yaw)


def tip_point_from_tcp_mm(
    tcp_mm: Sequence[float], tool_offset_mm: float, finger_tip_offset_z_mm: float,
) -> np.ndarray:
    """閉じた指先（グリッパ中心軸の下端）のロボット基準位置 [mm] を TCP 位置から求める."""
    azimuth = math.atan2(tcp_mm[1], tcp_mm[0])
    return np.array([
        tcp_mm[0] + tool_offset_mm * math.cos(azimuth),
        tcp_mm[1] + tool_offset_mm * math.sin(azimuth),
        tcp_mm[2] - finger_tip_offset_z_mm,
    ])


@dataclass(frozen=True)
class CalibrationResult:
    """外部パラメータ校正の結果."""

    mount: CameraMount
    reprojection_rms_px: float
    ground_errors_mm: list[float]


def solve_camera_mount(
    points_base_m: np.ndarray,
    pixels_px: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    tcp_m: Sequence[float],
    initial_mount: CameraMount,
) -> CalibrationResult:
    """
    ロボット基準の既知点と画像上の対応点から、link_4 に対するカメラ取付姿勢を求める.

    tcp_m は撮影時の TCP 位置。initial_mount は解の初期値（平面パターンの鏡像解を避ける）。
    """
    points = np.asarray(points_base_m, dtype=np.float64).reshape(-1, 3)
    pixels = np.asarray(pixels_px, dtype=np.float64).reshape(-1, 2)
    if len(points) < 4 or len(points) != len(pixels):
        raise ValueError('対応点は 4 点以上、同じ数だけ必要です')
    link4_position, link4_rotation = link4_pose_in_base(tcp_m)
    initial_position, initial_rotation = initial_mount.optical_pose_in_link4()
    # 初期値: ロボット基準 → 光学座標系 の変換（x_cam = R x_base + t）
    base_cam_rotation = link4_rotation @ initial_rotation
    base_cam_position = link4_position + link4_rotation @ initial_position
    rvec, _ = cv2.Rodrigues(base_cam_rotation.T)
    tvec = -base_cam_rotation.T @ base_cam_position
    ok, rvec, tvec = cv2.solvePnP(
        points, pixels, camera_matrix, dist_coeffs, rvec.copy(), tvec.reshape(3, 1).copy(),
        useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        raise ValueError('カメラ姿勢を推定できませんでした')
    cam_base_rotation, _ = cv2.Rodrigues(rvec)
    base_cam_rotation = cam_base_rotation.T
    base_cam_position = -base_cam_rotation @ tvec.reshape(3)
    if (base_cam_rotation @ np.array([0.0, 0.0, 1.0]))[2] >= 0.0:
        raise ValueError('推定したカメラが上を向いています（対応点の順番を確認してください）')

    projected, _ = cv2.projectPoints(points, rvec, tvec, camera_matrix, dist_coeffs)
    residual = projected.reshape(-1, 2) - pixels
    rms_px = float(math.sqrt(np.mean(np.sum(residual ** 2, axis=1))))
    ground_errors_mm = []
    for point, pixel in zip(points, pixels):
        estimated = project_pixel_to_plane(
            pixel[0], pixel[1], camera_matrix, dist_coeffs, base_cam_rotation,
            base_cam_position, point[2],
        )
        ground_errors_mm.append(
            math.inf if estimated is None
            else 1000.0 * float(np.linalg.norm(estimated[:2] - point[:2]))
        )
    mount = CameraMount.from_optical_pose_in_link4(
        link4_rotation.T @ (base_cam_position - link4_position),
        link4_rotation.T @ base_cam_rotation,
    )
    return CalibrationResult(mount, rms_px, ground_errors_mm)


def board_corner_model_mm(
    index: int, pattern_cols: int, square_size_mm: float, mirrored: bool,
) -> np.ndarray:
    """
    チェッカーボードの内側の角（OpenCV の検出順の番号）のボード上の位置 [mm] を求める.

    検出順は行ごとに pattern_cols 個ずつ並ぶ。上から見た並びの向き（鏡像かどうか）は
    画像だけでは決まらないため、mirrored で切り替える。
    """
    column = index % pattern_cols
    row = index // pattern_cols
    return np.array([
        column * square_size_mm, (-row if mirrored else row) * square_size_mm,
    ])


def fit_board_to_touches(
    touched_mm: dict[int, Sequence[float]],
    pattern_size: tuple[int, int],
    square_size_mm: float,
    mirrored: bool,
) -> tuple[np.ndarray, float]:
    """
    指先で触れた 2 か所以上の角の位置から、全ての角のロボット基準位置 [mm] を求める.

    ボードは水平に置かれているとみなし、触れた点の平均の高さを全ての角の高さとする。
    戻り値の 2 番目は、触れた点に対する当てはめの最大誤差 [mm]（触れ方のずれの目安）。
    """
    if len(touched_mm) < 2:
        raise ValueError('ボードの角に 2 か所以上触れる必要があります')
    cols, rows = pattern_size
    indices = sorted(touched_mm)
    model = np.array([
        board_corner_model_mm(i, cols, square_size_mm, mirrored) for i in indices
    ])
    touched = np.array([touched_mm[i] for i in indices], dtype=np.float64)
    model_center = model.mean(axis=0)
    touched_center = touched[:, :2].mean(axis=0)
    # ボード上の配置から作業面上の配置への回転（鏡像を含まない 2 次元の剛体変換）
    u, _, vt = np.linalg.svd((model - model_center).T @ (touched[:, :2] - touched_center))
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0.0:
        vt[-1] *= -1.0
        rotation = vt.T @ u.T
    translation = touched_center - rotation @ model_center
    fit_error_mm = float(max(
        np.linalg.norm(rotation @ m + translation - t[:2]) for m, t in zip(model, touched)
    ))
    all_model = np.array([
        board_corner_model_mm(i, cols, square_size_mm, mirrored) for i in range(cols * rows)
    ])
    xy = all_model @ rotation.T + translation
    z = np.full((len(xy), 1), touched[:, 2].mean())
    return np.hstack([xy, z]), fit_error_mm
