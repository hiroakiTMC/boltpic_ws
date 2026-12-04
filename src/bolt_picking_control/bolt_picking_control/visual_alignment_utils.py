"""画像を使ったボルトの位置合わせ用計算."""

from dataclasses import dataclass
import math
from typing import Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class Point2D:
    """2 次元の点."""

    x: float
    y: float


def select_target(
    centers_px: Sequence[Point2D],
    reference_px: Point2D,
    max_distance_px: float,
    ambiguity_margin_px: float,
    require_unique: bool = True,
) -> Point2D:
    """基準点に最も近い検出中心を選択する（require_unique 時は曖昧な場合に拒否する）."""
    if not all(math.isfinite(value) for value in (
        reference_px.x, reference_px.y, max_distance_px, ambiguity_margin_px,
    )) or max_distance_px <= 0.0 or ambiguity_margin_px <= 0.0:
        raise ValueError('追跡の基準点または距離設定が不正です')
    ranked = sorted(
        (
            (math.hypot(center.x - reference_px.x, center.y - reference_px.y), index, center)
            for index, center in enumerate(centers_px)
            if math.isfinite(center.x) and math.isfinite(center.y)
        ),
        key=lambda item: (item[0], item[1]),
    )
    if not ranked or ranked[0][0] > max_distance_px:
        raise ValueError('追跡対象を検出できません')
    if require_unique and len(ranked) > 1 and ranked[1][0] - ranked[0][0] < ambiguity_margin_px:
        raise ValueError('追跡対象を一意に識別できません')
    return ranked[0][2]


def estimate_image_jacobian(
    first_motion_mm: Point2D,
    first_shift_px: Point2D,
    second_motion_mm: Point2D,
    second_shift_px: Point2D,
    min_motion_mm: float,
    min_shift_px: float,
) -> tuple[float, float, float, float]:
    """２回の実移動と画像変化から、局所的な画像ヤコビ行列 [px/mm] を推定する."""
    values = (
        first_motion_mm.x, first_motion_mm.y, first_shift_px.x, first_shift_px.y,
        second_motion_mm.x, second_motion_mm.y, second_shift_px.x, second_shift_px.y,
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError('校正データに非有限値があります')
    if not all(math.isfinite(value) and value > 0.0 for value in (min_motion_mm, min_shift_px)):
        raise ValueError('校正の最小移動量または最小画像変化が不正です')

    motion_1 = math.hypot(first_motion_mm.x, first_motion_mm.y)
    motion_2 = math.hypot(second_motion_mm.x, second_motion_mm.y)
    shift_1 = math.hypot(first_shift_px.x, first_shift_px.y)
    shift_2 = math.hypot(second_shift_px.x, second_shift_px.y)
    if min(motion_1, motion_2) < min_motion_mm or min(shift_1, shift_2) < min_shift_px:
        raise ValueError('校正時の移動または画像変化が小さすぎます')

    motion_det = (
        first_motion_mm.x * second_motion_mm.y
        - second_motion_mm.x * first_motion_mm.y
    )
    if abs(motion_det) < 0.1 * motion_1 * motion_2:
        raise ValueError('校正時の２方向の移動が独立していません')

    j11 = (first_shift_px.x * second_motion_mm.y - second_shift_px.x * first_motion_mm.y)
    j12 = (second_shift_px.x * first_motion_mm.x - first_shift_px.x * second_motion_mm.x)
    j21 = (first_shift_px.y * second_motion_mm.y - second_shift_px.y * first_motion_mm.y)
    j22 = (second_shift_px.y * first_motion_mm.x - first_shift_px.y * second_motion_mm.x)
    jacobian = (j11 / motion_det, j12 / motion_det, j21 / motion_det, j22 / motion_det)
    determinant = jacobian[0] * jacobian[3] - jacobian[1] * jacobian[2]
    column_1 = math.hypot(jacobian[0], jacobian[2])
    column_2 = math.hypot(jacobian[1], jacobian[3])
    if abs(determinant) < 0.1 * column_1 * column_2:
        raise ValueError('画像の変化から２方向の移動を区別できません')
    return jacobian


def compute_alignment_step(
    current_px: Point2D,
    target_px: Point2D,
    jacobian: tuple[float, float, float, float],
    gain: float,
    max_step_mm: float,
) -> Point2D:
    """画像誤差を減らす移動量 [mm] を算出し、最大移動量に制限する."""
    error_x = target_px.x - current_px.x
    error_y = target_px.y - current_px.y
    a, b, c, d = jacobian
    determinant = a * d - b * c
    if not all(math.isfinite(value) for value in (*jacobian, error_x, error_y, gain, max_step_mm)):
        raise ValueError('位置合わせの入力に非有限値があります')
    if not 0.0 < gain <= 1.0 or max_step_mm <= 0.0:
        raise ValueError('位置合わせのゲインまたは最大移動量が不正です')
    if abs(determinant) < 1e-9:
        raise ValueError('校正行列を逆変換できません')

    dx_mm = gain * (d * error_x - b * error_y) / determinant
    dy_mm = gain * (a * error_y - c * error_x) / determinant
    distance_mm = math.hypot(dx_mm, dy_mm)
    if not math.isfinite(distance_mm):
        raise ValueError('移動量が非有限値です')
    if distance_mm > max_step_mm:
        scale = max_step_mm / distance_mm
        dx_mm *= scale
        dy_mm *= scale
    return Point2D(dx_mm, dy_mm)


def wrap_axis_angle_deg(angle_deg: float) -> float:
    """向きを持たない軸の角度差を [-90, 90) [deg] に正規化する."""
    return (angle_deg + 90.0) % 180.0 - 90.0


def image_axis_to_base_angle_rad(
    axis_angle_image_rad: float,
    jacobian: tuple[float, float, float, float],
) -> float:
    """画像上の長軸角を、校正済み画像ヤコビ行列でロボット基準 XY 平面の角度へ変換する."""
    a, b, c, d = jacobian
    determinant = a * d - b * c
    if not all(math.isfinite(value) for value in (axis_angle_image_rad, *jacobian)):
        raise ValueError('長軸角または校正行列に非有限値があります')
    if abs(determinant) < 1e-9:
        raise ValueError('校正行列を逆変換できません')
    image_x = math.cos(axis_angle_image_rad)
    image_y = math.sin(axis_angle_image_rad)
    # 画像上の方向に対応する作業面上の方向（符号は軸なので無関係）
    base_x = (d * image_x - b * image_y) / determinant
    base_y = (a * image_y - c * image_x) / determinant
    return math.atan2(base_y, base_x)


def compute_target_rotation_deg(
    bolt_axis_base_rad: float,
    arm_yaw_rad: float,
    current_r_deg: float,
    grip_axis_offset_deg: float,
    r_min_deg: float,
    r_max_deg: float,
) -> float:
    """ボルト長軸に指の向きを合わせる手先回転角 r [deg] を、可動範囲内で最小回転となるよう求める."""
    values = (
        bolt_axis_base_rad, arm_yaw_rad, current_r_deg, grip_axis_offset_deg,
        r_min_deg, r_max_deg,
    )
    if not all(math.isfinite(value) for value in values) or r_min_deg >= r_max_deg:
        raise ValueError('回転角の入力が不正です')
    desired_deg = (
        math.degrees(bolt_axis_base_rad - arm_yaw_rad) + grip_axis_offset_deg
    )
    nearest_deg = current_r_deg + wrap_axis_angle_deg(desired_deg - current_r_deg)
    candidates = [
        nearest_deg + 180.0 * k for k in range(-2, 3)
        if r_min_deg <= nearest_deg + 180.0 * k <= r_max_deg
    ]
    if not candidates:
        raise ValueError('ボルトの向きに合わせる回転角が可動範囲外です')
    return min(candidates, key=lambda value: abs(value - current_r_deg))


@dataclass(frozen=True)
class TemplateMatch:
    """テンプレート照合の結果（中心 [px]、最良スコア、次点スコア）."""

    center_px: Point2D
    score: float
    second_score: float


def crop_template(
    image: np.ndarray, center_px: Point2D, size_px: Point2D, min_size_px: int,
) -> np.ndarray | None:
    """検出枠を中心とした画像片を切り出す（画像外にはみ出す場合は None）."""
    width_px = max(int(round(size_px.x)), min_size_px)
    height_px = max(int(round(size_px.y)), min_size_px)
    left_px = int(round(center_px.x - width_px / 2.0))
    top_px = int(round(center_px.y - height_px / 2.0))
    if (
        left_px < 0 or top_px < 0
        or left_px + width_px > image.shape[1] or top_px + height_px > image.shape[0]
    ):
        return None
    return image[top_px:top_px + height_px, left_px:left_px + width_px].copy()


def match_template(
    image: np.ndarray, template: np.ndarray, predicted_px: Point2D, search_radius_px: float,
) -> TemplateMatch | None:
    """予測位置の周辺だけでテンプレートを探し、最良位置と次点スコアを返す."""
    height_px, width_px = template.shape[:2]
    if height_px < 2 or width_px < 2 or not all(
        math.isfinite(value) for value in (predicted_px.x, predicted_px.y, search_radius_px)
    ):
        return None
    radius_px = int(math.ceil(search_radius_px))
    # 探索窓はテンプレート中心が予測位置から search_radius_px 以内に収まる範囲
    left_px = max(int(round(predicted_px.x - width_px / 2.0)) - radius_px, 0)
    top_px = max(int(round(predicted_px.y - height_px / 2.0)) - radius_px, 0)
    right_px = min(int(round(predicted_px.x + width_px / 2.0)) + radius_px, image.shape[1])
    bottom_px = min(int(round(predicted_px.y + height_px / 2.0)) + radius_px, image.shape[0])
    window = image[top_px:bottom_px, left_px:right_px]
    if window.shape[0] < height_px or window.shape[1] < width_px:
        return None
    scores = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED)
    scores = np.nan_to_num(scores, nan=-1.0)
    _, best, _, best_loc = cv2.minMaxLoc(scores)
    # 最良位置の近傍を除いた次点スコアで、似た別物体との取り違えを判定する
    suppressed = scores.copy()
    sx, sy = best_loc
    suppressed[
        max(sy - height_px // 2, 0):sy + height_px // 2 + 1,
        max(sx - width_px // 2, 0):sx + width_px // 2 + 1,
    ] = -1.0
    second = float(suppressed.max())
    center = Point2D(
        left_px + sx + width_px / 2.0,
        top_px + sy + height_px / 2.0,
    )
    return TemplateMatch(center, float(best), second)
