"""ボルトピッキング制御用の座標変換・軌道ステップ生成・安全検証ロジック（ROS 非依存）."""

from dataclasses import dataclass
import math


# dobot_msgs/action/PointToPoint の motion_type 定数
MOTION_TYPE_MOVJ_XYZ = 1
MOTION_TYPE_MOVL_XYZ = 2
MOTION_TYPE_MOVJ_ANGLE = 4
MOTION_TYPE_MOVL_ANGLE = 5

VALID_MOTION_TYPES = {
    MOTION_TYPE_MOVJ_XYZ,
    MOTION_TYPE_MOVL_XYZ,
    MOTION_TYPE_MOVJ_ANGLE,
    MOTION_TYPE_MOVL_ANGLE,
}

VALID_SELECTION_STRATEGIES = {'nearest_to_base', 'first'}


@dataclass(frozen=True)
class RobotKinematicsConfig:
    """Dobot Magician の幾何・ツールオフセット・関節可動範囲設定."""

    base_height_m: float = 0.131305
    rear_arm_length_mm: float = 135.0
    forearm_length_mm: float = 147.0
    tool_radial_offset_m: float = 0.060
    tool_z_offset_m: float = -0.105
    axis_1_min_deg: float = -125.0
    axis_1_max_deg: float = 125.0
    axis_2_min_deg: float = -5.0
    axis_2_max_deg: float = 90.0
    axis_3_min_deg: float = -15.0
    axis_3_max_deg: float = 70.0
    axis_4_min_deg: float = -150.0
    axis_4_max_deg: float = 150.0


@dataclass(frozen=True)
class WorkspaceLimitsConfig:
    """ロボットベース座標系（magician_root_link）での作業領域安全範囲 [m, deg]."""

    enable_check: bool = True
    min_radius_m: float = 0.180
    max_radius_m: float = 0.320
    min_yaw_deg: float = -125.0
    max_yaw_deg: float = 125.0
    min_z_root_m: float = 0.0
    max_z_root_m: float = 0.300


@dataclass(frozen=True)
class BoltTargetRootM:
    """magician_root_link 基準のボルト 3D 位置 [m] および把持回転角 [deg]."""

    x_m: float
    y_m: float
    z_m: float
    r_deg: float = 0.0


@dataclass(frozen=True)
class PickAndPlaceConfig:
    """ピッキング一連動作の姿勢・速度・待機時間設定."""

    capture_motion_type: int = MOTION_TYPE_MOVJ_ANGLE
    capture_target: tuple[float, float, float, float] = (0.0, 25.0, -5.0, 0.0)
    use_fixed_pick_z: bool = True
    fixed_pick_z_m: float = 0.004
    pick_approach_offset_z_m: float = 0.060
    pick_r_deg: float = 0.0
    use_detected_angle: bool = False
    pick_angle_offset_deg: float = 0.0
    place_x_root_m: float = 0.120
    place_y_root_m: float = -0.180
    place_z_root_m: float = 0.020
    place_approach_offset_z_m: float = 0.060
    place_r_deg: float = 0.0
    transit_motion_type: int = MOTION_TYPE_MOVJ_XYZ
    linear_motion_type: int = MOTION_TYPE_MOVL_XYZ
    transit_velocity_ratio: float = 0.5
    transit_acceleration_ratio: float = 0.5
    approach_velocity_ratio: float = 0.3
    approach_acceleration_ratio: float = 0.3
    gripper_keep_compressor_running: bool = False
    grasp_settle_s: float = 0.3
    release_settle_s: float = 0.2


@dataclass(frozen=True)
class PickStep:
    """ピッキング制御で順次実行する 1 ステップのコマンド定義."""

    name: str
    kind: str
    motion_type: int | None = None
    target_pose: tuple[float, float, float, float] | None = None
    velocity_ratio: float = 1.0
    acceleration_ratio: float = 1.0
    gripper_state: str | None = None
    keep_compressor_running: bool = False
    wait_s: float = 0.0


def is_finite_pose_m(x_m: float, y_m: float, z_m: float) -> bool:
    """3D 座標がすべて有限値であるか判定する."""
    return math.isfinite(x_m) and math.isfinite(y_m) and math.isfinite(z_m)


def is_within_workspace_root_m(
    x_m: float,
    y_m: float,
    z_m: float,
    workspace: WorkspaceLimitsConfig = WorkspaceLimitsConfig(),
) -> tuple[bool, str]:
    """magician_root_link 基準の座標 [m] が作業領域の安全範囲内か判定する."""
    if not is_finite_pose_m(x_m, y_m, z_m):
        return False, f'座標に非有限値が含まれています: ({x_m}, {y_m}, {z_m})'

    if not workspace.enable_check:
        return True, 'OK'

    radius_m = math.hypot(x_m, y_m)
    if not (workspace.min_radius_m <= radius_m <= workspace.max_radius_m):
        min_r_mm = workspace.min_radius_m * 1000.0
        max_r_mm = workspace.max_radius_m * 1000.0
        return (
            False,
            f'XY 半径 {radius_m * 1000.0:.1f}mm が許容範囲 [{min_r_mm:.1f}, {max_r_mm:.1f}]mm 外です',
        )

    yaw_deg = math.degrees(math.atan2(y_m, x_m))
    if not (workspace.min_yaw_deg <= yaw_deg <= workspace.max_yaw_deg):
        return (
            False,
            f'旋回角 {yaw_deg:.1f}deg が許容範囲 '
            f'[{workspace.min_yaw_deg:.1f}, {workspace.max_yaw_deg:.1f}]deg 外です',
        )

    if not (workspace.min_z_root_m <= z_m <= workspace.max_z_root_m):
        min_z_mm = workspace.min_z_root_m * 1000.0
        max_z_mm = workspace.max_z_root_m * 1000.0
        return (
            False,
            f'高さ Z={z_m * 1000.0:.1f}mm が許容範囲 [{min_z_mm:.1f}, {max_z_mm:.1f}]mm 外です',
        )

    return True, 'OK'


def compute_dobot_ik_deg(
    x_base_mm: float,
    y_base_mm: float,
    z_base_mm: float,
    r_deg: float,
    kinematics: RobotKinematicsConfig = RobotKinematicsConfig(),
) -> list[float] | None:
    """
    Dobot ベース座標系の手先目標 [mm, deg] から Dobot 規約関節角 [deg] を計算する.

    到達不能な場合は None を返す。
    """
    if not (
        math.isfinite(x_base_mm)
        and math.isfinite(y_base_mm)
        and math.isfinite(z_base_mm)
        and math.isfinite(r_deg)
    ):
        return None

    l2_mm = kinematics.rear_arm_length_mm
    l3_mm = kinematics.forearm_length_mm

    r_xy_mm = math.hypot(x_base_mm, y_base_mm)
    dist_sq = r_xy_mm * r_xy_mm + z_base_mm * z_base_mm
    dist_mm = math.sqrt(dist_sq)
    if dist_mm < 1e-6:
        return None

    cos_psi = (dist_sq + l2_mm * l2_mm - l3_mm * l3_mm) / (2.0 * l2_mm * dist_mm)
    cos_elbow = (dist_sq - l2_mm * l2_mm - l3_mm * l3_mm) / (2.0 * l2_mm * l3_mm)
    if abs(cos_psi) > 1.0 + 1e-9 or abs(cos_elbow) > 1.0 + 1e-9:
        return None

    cos_psi = max(-1.0, min(1.0, cos_psi))
    cos_elbow = max(-1.0, min(1.0, cos_elbow))

    theta1_rad = math.atan2(y_base_mm, x_base_mm)
    beta_rad = math.atan2(z_base_mm, r_xy_mm)
    psi_rad = math.acos(cos_psi)
    elbow_rad = math.acos(cos_elbow)

    theta2_rad = (math.pi / 2.0) - (beta_rad + psi_rad)
    rel_theta3_rad = elbow_rad - (math.pi / 2.0)
    theta3_rad = rel_theta3_rad + theta2_rad

    return [
        math.degrees(theta1_rad),
        math.degrees(theta2_rad),
        math.degrees(theta3_rad),
        float(r_deg),
    ]


def is_within_joint_limits_deg(
    angles_deg: list[float] | tuple[float, float, float, float],
    kinematics: RobotKinematicsConfig = RobotKinematicsConfig(),
) -> bool:
    """Dobot 規約関節角 [deg] が各軸可動範囲内か判定する."""
    if len(angles_deg) != 4:
        return False
    if not all(math.isfinite(a) for a in angles_deg):
        return False
    t1, t2, t3, t4 = angles_deg
    return (
        kinematics.axis_1_min_deg <= t1 <= kinematics.axis_1_max_deg
        and kinematics.axis_2_min_deg <= t2 <= kinematics.axis_2_max_deg
        and kinematics.axis_3_min_deg <= t3 <= kinematics.axis_3_max_deg
        and kinematics.axis_4_min_deg <= t4 <= kinematics.axis_4_max_deg
    )


def convert_root_tip_m_to_dobot_ptp_mm(
    x_root_m: float,
    y_root_m: float,
    z_root_m: float,
    r_deg: float,
    kinematics: RobotKinematicsConfig = RobotKinematicsConfig(),
) -> tuple[tuple[float, float, float, float] | None, str]:
    """
    magician_root_link 基準のグリッパ先端目標 [m] を PTP 目標 [mm, deg] へ変換する.

    Dobot Magician（magician_ros2 / dobot_sim_controller 共通）の /PTP_action は
    magician_base_link 基準のリンク4先端（手首原点）[mm] を受け取るため、
    ロボットベース高さおよび 2 指グリッパの径方向・Z 方向オフセットを補正する。
    """
    if not (is_finite_pose_m(x_root_m, y_root_m, z_root_m) and math.isfinite(r_deg)):
        return None, '入力座標に非有限値が含まれています'

    r_tip_m = math.hypot(x_root_m, y_root_m)
    if r_tip_m < 1e-6:
        return None, 'XY 座標がロボット旋回軸原点に近すぎるため方位角を決定できません'

    r_wrist_m = r_tip_m - kinematics.tool_radial_offset_m
    if r_wrist_m <= 1e-6:
        return (
            None,
            f'目標半径 {r_tip_m * 1000.0:.1f}mm がツール径方向オフセット '
            f'{kinematics.tool_radial_offset_m * 1000.0:.1f}mm 以下のため到達不能です',
        )

    yaw_rad = math.atan2(y_root_m, x_root_m)
    wrist_x_base_mm = r_wrist_m * math.cos(yaw_rad) * 1000.0
    wrist_y_base_mm = r_wrist_m * math.sin(yaw_rad) * 1000.0
    wrist_z_root_m = z_root_m - kinematics.tool_z_offset_m
    wrist_z_base_mm = (wrist_z_root_m - kinematics.base_height_m) * 1000.0
    return (wrist_x_base_mm, wrist_y_base_mm, wrist_z_base_mm, float(r_deg)), 'OK'


def validate_ptp_target(
    motion_type: int,
    target_pose: tuple[float, float, float, float],
    kinematics: RobotKinematicsConfig = RobotKinematicsConfig(),
) -> tuple[bool, str]:
    """PTP 目標値と動作モードが Dobot 可動範囲内であるか検証する."""
    if motion_type not in VALID_MOTION_TYPES:
        return False, f'未対応の motion_type です: {motion_type}'
    if len(target_pose) != 4 or not all(math.isfinite(v) for v in target_pose):
        return False, f'target_pose が不正です: {target_pose}'

    if motion_type in (MOTION_TYPE_MOVJ_XYZ, MOTION_TYPE_MOVL_XYZ):
        angles_deg = compute_dobot_ik_deg(
            target_pose[0],
            target_pose[1],
            target_pose[2],
            target_pose[3],
            kinematics,
        )
        if angles_deg is None:
            return False, f'PTP 目標 {[round(v, 2) for v in target_pose]} は逆運動学解なしです'
        if not is_within_joint_limits_deg(angles_deg, kinematics):
            return (
                False,
                f'PTP 目標 {[round(v, 2) for v in target_pose]} の関節角 '
                f'{[round(a, 1) for a in angles_deg]}deg が可動範囲外です',
            )
        return True, 'OK'

    if not is_within_joint_limits_deg(target_pose, kinematics):
        return False, f'目標関節角 {[round(v, 1) for v in target_pose]}deg が可動範囲外です'
    return True, 'OK'


def select_target_bolt(
    candidates_root_m: list[BoltTargetRootM],
    strategy: str = 'nearest_to_base',
) -> BoltTargetRootM | None:
    """
    検出されたボルト候補一覧から次に把持する 1 本を選択する.

    - nearest_to_base: ベース原点 (0, 0) からの水平距離が最小のボルトを選択
    - first: 受信リスト先頭のボルトを選択
    """
    valid_candidates = [
        bolt for bolt in candidates_root_m if is_finite_pose_m(bolt.x_m, bolt.y_m, bolt.z_m)
    ]
    if not valid_candidates:
        return None

    if strategy == 'first':
        return valid_candidates[0]
    if strategy == 'nearest_to_base':
        return min(valid_candidates, key=lambda bolt: math.hypot(bolt.x_m, bolt.y_m))
    raise ValueError(f'未対応のターゲット選択戦略です: {strategy}')


def compute_pick_rotation_deg(
    x_m: float,
    y_m: float,
    quaternion_xyzw: tuple[float, float, float, float],
    offset_deg: float,
    reference_deg: float,
    kinematics: RobotKinematicsConfig,
) -> float | None:
    """ボルト長軸から 180 度対称性と第 4 軸可動範囲を考慮した R 角を求める."""
    values = (x_m, y_m, *quaternion_xyzw, offset_deg, reference_deg,
              kinematics.axis_4_min_deg, kinematics.axis_4_max_deg)
    if not all(math.isfinite(value) for value in values) or math.hypot(x_m, y_m) < 1e-6:
        return None
    qx, qy, qz, qw = quaternion_xyzw
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-6:
        return None
    qx, qy, qz, qw = (value / norm for value in (qx, qy, qz, qw))
    yaw_rad = math.atan2(
        2.0 * (qw * qz + qx * qy),
        1.0 - 2.0 * (qy * qy + qz * qz),
    )
    raw_deg = math.degrees(yaw_rad - math.atan2(y_m, x_m)) + offset_deg
    min_k = math.ceil((kinematics.axis_4_min_deg - raw_deg) / 180.0)
    max_k = math.floor((kinematics.axis_4_max_deg - raw_deg) / 180.0)
    if min_k > max_k:
        return None
    k = max(min_k, min(max_k, round((reference_deg - raw_deg) / 180.0)))
    return raw_deg + 180.0 * k


def build_capture_step(
    config: PickAndPlaceConfig,
    kinematics: RobotKinematicsConfig = RobotKinematicsConfig(),
) -> tuple[PickStep | None, str]:
    """待機・撮影姿勢への移動ステップを生成し可動範囲を検証する."""
    is_valid, reason = validate_ptp_target(
        config.capture_motion_type,
        config.capture_target,
        kinematics,
    )
    if not is_valid:
        return None, f'待機・撮影姿勢が不正です: {reason}'

    step = PickStep(
        name='move_to_capture',
        kind='ptp',
        motion_type=config.capture_motion_type,
        target_pose=config.capture_target,
        velocity_ratio=config.transit_velocity_ratio,
        acceleration_ratio=config.transit_acceleration_ratio,
    )
    return step, 'OK'


def _build_cartesian_step(
    name: str,
    x_root_m: float,
    y_root_m: float,
    z_root_m: float,
    r_deg: float,
    motion_type: int,
    velocity_ratio: float,
    acceleration_ratio: float,
    kinematics: RobotKinematicsConfig,
    workspace: WorkspaceLimitsConfig,
) -> tuple[PickStep | None, str]:
    """magician_root_link 座標から検証済み PTP 移動ステップを生成する."""
    ws_ok, ws_reason = is_within_workspace_root_m(x_root_m, y_root_m, z_root_m, workspace)
    if not ws_ok:
        return None, f'{name} が作業領域外です: {ws_reason}'

    ptp_mm, conv_reason = convert_root_tip_m_to_dobot_ptp_mm(
        x_root_m, y_root_m, z_root_m, r_deg, kinematics
    )
    if ptp_mm is None:
        return None, f'{name} の座標変換に失敗しました: {conv_reason}'

    ik_ok, ik_reason = validate_ptp_target(motion_type, ptp_mm, kinematics)
    if not ik_ok:
        return None, f'{name} が可動範囲外です: {ik_reason}'

    return (
        PickStep(
            name=name,
            kind='ptp',
            motion_type=motion_type,
            target_pose=ptp_mm,
            velocity_ratio=velocity_ratio,
            acceleration_ratio=acceleration_ratio,
        ),
        'OK',
    )


def build_pick_and_place_steps(
    bolt_root_m: BoltTargetRootM,
    config: PickAndPlaceConfig,
    kinematics: RobotKinematicsConfig = RobotKinematicsConfig(),
    workspace: WorkspaceLimitsConfig = WorkspaceLimitsConfig(),
) -> tuple[list[PickStep] | None, str]:
    """
    ボルト 1 本分のピッキング〜プレース一連ステップ列を生成・事前検証する.

    シーケンス:
      1. グリッパ開（初期閉状態でのボルトとの干渉防止）
      2. 上空アプローチ
      3. 降下（ピッキング高さ）
      4. グリッパ閉（把持）+ 安定待ち
      5. 持ち上げ（上空アプローチ高さ）
      6. プレース位置上空へ移動
      7. プレース位置へ降下
      8. グリッパ開（解放）+ 安定待ち
      9. プレース位置上空へ退避
    """
    if config.pick_approach_offset_z_m <= 0.0:
        return None, 'pick_approach_offset_z_m は正の値で指定してください'
    if config.place_approach_offset_z_m <= 0.0:
        return None, 'place_approach_offset_z_m は正の値で指定してください'

    pick_z_root_m = config.fixed_pick_z_m if config.use_fixed_pick_z else bolt_root_m.z_m
    pick_approach_z_root_m = pick_z_root_m + config.pick_approach_offset_z_m
    place_approach_z_root_m = config.place_z_root_m + config.place_approach_offset_z_m

    pick_approach_step, err = _build_cartesian_step(
        name='move_to_pick_approach',
        x_root_m=bolt_root_m.x_m,
        y_root_m=bolt_root_m.y_m,
        z_root_m=pick_approach_z_root_m,
        # r_deg=config.pick_r_deg,
        r_deg=bolt_root_m.r_deg if config.use_detected_angle else config.pick_r_deg,
        motion_type=config.transit_motion_type,
        velocity_ratio=config.transit_velocity_ratio,
        acceleration_ratio=config.transit_acceleration_ratio,
        kinematics=kinematics,
        workspace=workspace,
    )
    if pick_approach_step is None:
        return None, err

    pick_step, err = _build_cartesian_step(
        name='move_to_pick',
        x_root_m=bolt_root_m.x_m,
        y_root_m=bolt_root_m.y_m,
        z_root_m=pick_z_root_m,
        # r_deg=config.pick_r_deg,
        r_deg=bolt_root_m.r_deg if config.use_detected_angle else config.pick_r_deg,
        motion_type=config.linear_motion_type,
        velocity_ratio=config.approach_velocity_ratio,
        acceleration_ratio=config.approach_acceleration_ratio,
        kinematics=kinematics,
        workspace=workspace,
    )
    if pick_step is None:
        return None, err

    lift_step, err = _build_cartesian_step(
        name='lift_after_pick',
        x_root_m=bolt_root_m.x_m,
        y_root_m=bolt_root_m.y_m,
        z_root_m=pick_approach_z_root_m,
        # r_deg=config.pick_r_deg,
        r_deg=bolt_root_m.r_deg if config.use_detected_angle else config.pick_r_deg,
        motion_type=config.linear_motion_type,
        velocity_ratio=config.approach_velocity_ratio,
        acceleration_ratio=config.approach_acceleration_ratio,
        kinematics=kinematics,
        workspace=workspace,
    )
    if lift_step is None:
        return None, err

    place_approach_step, err = _build_cartesian_step(
        name='move_to_place_approach',
        x_root_m=config.place_x_root_m,
        y_root_m=config.place_y_root_m,
        z_root_m=place_approach_z_root_m,
        r_deg=config.place_r_deg,
        motion_type=config.transit_motion_type,
        velocity_ratio=config.transit_velocity_ratio,
        acceleration_ratio=config.transit_acceleration_ratio,
        kinematics=kinematics,
        workspace=workspace,
    )
    if place_approach_step is None:
        return None, err

    place_step, err = _build_cartesian_step(
        name='move_to_place',
        x_root_m=config.place_x_root_m,
        y_root_m=config.place_y_root_m,
        z_root_m=config.place_z_root_m,
        r_deg=config.place_r_deg,
        motion_type=config.linear_motion_type,
        velocity_ratio=config.approach_velocity_ratio,
        acceleration_ratio=config.approach_acceleration_ratio,
        kinematics=kinematics,
        workspace=workspace,
    )
    if place_step is None:
        return None, err

    place_lift_step, err = _build_cartesian_step(
        name='lift_after_place',
        x_root_m=config.place_x_root_m,
        y_root_m=config.place_y_root_m,
        z_root_m=place_approach_z_root_m,
        r_deg=config.place_r_deg,
        motion_type=config.linear_motion_type,
        velocity_ratio=config.approach_velocity_ratio,
        acceleration_ratio=config.approach_acceleration_ratio,
        kinematics=kinematics,
        workspace=workspace,
    )
    if place_lift_step is None:
        return None, err

    steps: list[PickStep] = [
        # 初期状態がグリッパ閉でもボルトと干渉しないよう、上空アプローチ前に必ず開く
        PickStep(
            name='open_gripper_before_approach',
            kind='gripper',
            gripper_state='open',
            keep_compressor_running=False,
        ),
        pick_approach_step,
        pick_step,
        PickStep(
            name='close_gripper',
            kind='gripper',
            gripper_state='close',
            keep_compressor_running=config.gripper_keep_compressor_running,
        ),
    ]
    if config.grasp_settle_s > 0.0:
        steps.append(PickStep(name='wait_after_grasp', kind='wait', wait_s=config.grasp_settle_s))

    steps.extend([
        lift_step,
        place_approach_step,
        place_step,
        PickStep(
            name='open_gripper_at_place',
            kind='gripper',
            gripper_state='open',
            keep_compressor_running=False,
        ),
    ])
    if config.release_settle_s > 0.0:
        steps.append(
            PickStep(name='wait_after_release', kind='wait', wait_s=config.release_settle_s)
        )
    steps.append(place_lift_step)

    return steps, 'OK'
