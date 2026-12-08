"""ボルトピッキング制御ロジックおよび設定 YAML の単体テスト."""

import math
from pathlib import Path

from bolt_picking_control.bolt_picker_utils import (
    BoltTargetRootM,
    build_capture_step,
    build_pick_and_place_steps,
    compute_dobot_ik_deg,
    compute_pick_rotation_deg,
    convert_root_tip_m_to_dobot_ptp_mm,
    is_within_joint_limits_deg,
    is_within_workspace_root_m,
    MOTION_TYPE_MOVJ_ANGLE,
    MOTION_TYPE_MOVJ_XYZ,
    MOTION_TYPE_MOVL_XYZ,
    PickAndPlaceConfig,
    RobotKinematicsConfig,
    select_target_bolt,
    validate_ptp_target,
    WorkspaceLimitsConfig,
)
import pytest
import yaml


def test_convert_root_tip_m_to_dobot_ptp_mm_accuracy() -> None:
    """magician_root_link [m] から Dobot PTP [mm, deg] への変換精度を検証する."""
    kin = RobotKinematicsConfig(
        base_height_m=0.131305,
        tool_radial_offset_m=0.060,
        tool_z_offset_m=-0.105,
    )
    ptp_mm, reason = convert_root_tip_m_to_dobot_ptp_mm(0.200, 0.0, 0.006, 15.0, kin)
    assert reason == 'OK'
    assert ptp_mm is not None
    # X: 200 - 60 = 140mm, Y: 0mm, Z: (0.006 - (-0.105) - 0.131305) * 1000 = -20.305mm
    assert ptp_mm[0] == pytest.approx(140.0, abs=1e-6)
    assert ptp_mm[1] == pytest.approx(0.0, abs=1e-6)
    assert ptp_mm[2] == pytest.approx(-20.305, abs=1e-6)
    assert ptp_mm[3] == pytest.approx(15.0, abs=1e-6)


def test_convert_root_tip_m_to_dobot_ptp_mm_invalid_inputs() -> None:
    """原点近傍・ツールオフセット以下・非有限値の変換が安全に拒否されることを検証する."""
    kin = RobotKinematicsConfig(tool_radial_offset_m=0.060)
    assert convert_root_tip_m_to_dobot_ptp_mm(0.0, 0.0, 0.01, 0.0, kin)[0] is None
    assert convert_root_tip_m_to_dobot_ptp_mm(0.050, 0.0, 0.01, 0.0, kin)[0] is None
    assert convert_root_tip_m_to_dobot_ptp_mm(math.nan, 0.1, 0.01, 0.0, kin)[0] is None


def test_workspace_limits_check() -> None:
    """作業領域の半径・旋回角・高さチェックを検証する."""
    ws = WorkspaceLimitsConfig(
        enable_check=True,
        min_radius_m=0.080,
        max_radius_m=0.320,
        min_yaw_deg=-125.0,
        max_yaw_deg=125.0,
        min_z_root_m=0.0,
        max_z_root_m=0.300,
    )
    assert is_within_workspace_root_m(0.180, 0.030, 0.010, ws)[0] is True
    assert is_within_workspace_root_m(0.050, 0.0, 0.010, ws)[0] is False
    assert is_within_workspace_root_m(0.400, 0.0, 0.010, ws)[0] is False
    assert is_within_workspace_root_m(-0.180, 0.0, 0.010, ws)[0] is False
    assert is_within_workspace_root_m(0.180, 0.030, -0.010, ws)[0] is False
    assert is_within_workspace_root_m(0.180, 0.030, 0.350, ws)[0] is False
    assert is_within_workspace_root_m(math.inf, 0.0, 0.010, ws)[0] is False

    ws_disabled = WorkspaceLimitsConfig(enable_check=False)
    assert is_within_workspace_root_m(0.500, 0.0, 0.500, ws_disabled)[0] is True


def test_dobot_ik_and_validate_ptp_target() -> None:
    """Dobot IK 計算および可動範囲検証をテストする."""
    kin = RobotKinematicsConfig()
    # (0, 0, 0, 0) の順運動学位置 (147, 0, 135, 0)
    angles_deg = compute_dobot_ik_deg(147.0, 0.0, 135.0, 0.0, kin)
    assert angles_deg is not None
    assert angles_deg == pytest.approx([0.0, 0.0, 0.0, 0.0], abs=1e-4)
    assert is_within_joint_limits_deg(angles_deg, kin) is True

    assert validate_ptp_target(MOTION_TYPE_MOVJ_XYZ, (147.0, 0.0, 135.0, 0.0), kin)[0] is True
    assert validate_ptp_target(MOTION_TYPE_MOVJ_XYZ, (500.0, 0.0, 0.0, 0.0), kin)[0] is False
    assert validate_ptp_target(MOTION_TYPE_MOVJ_ANGLE, (0.0, 0.0, 0.0, 0.0), kin)[0] is True
    assert validate_ptp_target(MOTION_TYPE_MOVJ_ANGLE, (140.0, 0.0, 0.0, 0.0), kin)[0] is False
    assert validate_ptp_target(99, (0.0, 0.0, 0.0, 0.0), kin)[0] is False


def test_select_target_bolt() -> None:
    """複数ボルト候補からの選択戦略と不正値スキップを検証する."""
    candidates = [
        BoltTargetRootM(0.220, 0.050, 0.006),
        BoltTargetRootM(math.nan, 0.0, 0.006),
        BoltTargetRootM(0.175, 0.020, 0.006),
    ]
    nearest = select_target_bolt(candidates, strategy='nearest_to_base')
    assert nearest == BoltTargetRootM(0.175, 0.020, 0.006)

    first = select_target_bolt(candidates, strategy='first')
    assert first == BoltTargetRootM(0.220, 0.050, 0.006)

    assert select_target_bolt([], strategy='nearest_to_base') is None
    assert select_target_bolt([BoltTargetRootM(math.nan, 0.0, 0.0)], 'first') is None

    with pytest.raises(ValueError):
        select_target_bolt(candidates, strategy='unknown')


def test_detected_axis_rotation_and_pick_steps() -> None:
    """長軸と第1軸から R 角を求め、ピックの各ステップへ伝える."""
    kin = RobotKinematicsConfig()
    yaw = math.radians(120.0)
    q = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
    r_deg = compute_pick_rotation_deg(0.2, 0.0, q, 0.0, 0.0, kin)
    assert r_deg == pytest.approx(-60.0)
    assert compute_pick_rotation_deg(0.2, 0.0, (0, 0, 0, 0), 0, 0, kin) is None
    narrow = RobotKinematicsConfig(axis_4_min_deg=10.0, axis_4_max_deg=20.0)
    assert compute_pick_rotation_deg(0.2, 0.0, q, 0, 0, narrow) is None
    steps, reason = build_pick_and_place_steps(
        BoltTargetRootM(0.185, 0.0325, 0.006, r_deg),
        PickAndPlaceConfig(use_detected_angle=True), kin,
    )
    assert reason == 'OK'
    assert steps is not None
    for step in steps:
        if step.name in ('move_to_pick_approach', 'move_to_pick', 'lift_after_pick'):
            assert step.target_pose is not None
            assert step.target_pose[3] == pytest.approx(-60.0)


def test_build_capture_step() -> None:
    """待機・撮影姿勢ステップの生成および可動範囲外拒否を検証する."""
    kin = RobotKinematicsConfig()
    cfg = PickAndPlaceConfig()
    step, reason = build_capture_step(cfg, kin)
    assert reason == 'OK'
    assert step is not None
    assert step.name == 'move_to_capture'
    assert step.kind == 'ptp'
    assert step.motion_type == MOTION_TYPE_MOVJ_ANGLE

    invalid_cfg = PickAndPlaceConfig(
        capture_motion_type=MOTION_TYPE_MOVJ_ANGLE,
        capture_target=(180.0, 0.0, 0.0, 0.0),
    )
    assert build_capture_step(invalid_cfg, kin)[0] is None


def test_build_pick_and_place_steps_sequence_order() -> None:
    """上空アプローチ前にグリッパ開が必ず挿入される一連シーケンス順を検証する."""
    kin = RobotKinematicsConfig()
    ws = WorkspaceLimitsConfig()
    cfg = PickAndPlaceConfig()
    bolt = BoltTargetRootM(x_m=0.185, y_m=0.0325, z_m=0.006)

    steps, reason = build_pick_and_place_steps(bolt, cfg, kin, ws)
    assert reason == 'OK'
    assert steps is not None

    step_names = [step.name for step in steps]
    assert step_names == [
        'open_gripper_before_approach',
        'move_to_pick_approach',
        'move_to_pick',
        'close_gripper',
        'wait_after_grasp',
        'lift_after_pick',
        'move_to_place_approach',
        'move_to_place',
        'open_gripper_at_place',
        'wait_after_release',
        'lift_after_place',
    ]

    # 先頭ステップがグリッパ開であること（初期閉状態での干渉防止）
    assert steps[0].kind == 'gripper'
    assert steps[0].gripper_state == 'open'
    assert steps[0].keep_compressor_running is False

    # アプローチは MOVJ_XYZ、降下・持ち上げは MOVL_XYZ
    assert steps[1].motion_type == MOTION_TYPE_MOVJ_XYZ
    assert steps[2].motion_type == MOTION_TYPE_MOVL_XYZ
    assert steps[5].motion_type == MOTION_TYPE_MOVL_XYZ

    # アプローチ高さはピッキング高さより pick_approach_offset_z_m 分だけ高いこと
    assert steps[1].target_pose is not None
    assert steps[2].target_pose is not None
    assert steps[1].target_pose[2] - steps[2].target_pose[2] == pytest.approx(
        cfg.pick_approach_offset_z_m * 1000.0, abs=1e-4
    )

    # 把持と解放のグリッパコマンド確認
    assert steps[3].kind == 'gripper'
    assert steps[3].gripper_state == 'close'
    assert steps[8].kind == 'gripper'
    assert steps[8].gripper_state == 'open'


def test_build_pick_and_place_steps_rejects_unreachable_target() -> None:
    """可動範囲外・到達不能なボルト位置で異常として安全拒否されることを検証する."""
    kin = RobotKinematicsConfig()
    ws = WorkspaceLimitsConfig()
    cfg = PickAndPlaceConfig()

    # 作業領域外（遠すぎる）
    far_bolt = BoltTargetRootM(x_m=0.450, y_m=0.0, z_m=0.006)
    steps, reason = build_pick_and_place_steps(far_bolt, cfg, kin, ws)
    assert steps is None
    assert '作業領域外' in reason

    # 作業領域チェック無効でも IK で到達不能（近すぎる）
    near_bolt = BoltTargetRootM(x_m=0.090, y_m=0.0, z_m=0.006)
    steps, reason = build_pick_and_place_steps(
        near_bolt, cfg, kin, WorkspaceLimitsConfig(enable_check=False)
    )
    assert steps is None
    assert '可動範囲外' in reason

    # アプローチオフセットが 0 以下
    bad_cfg = PickAndPlaceConfig(pick_approach_offset_z_m=0.0)
    steps, _ = build_pick_and_place_steps(
        BoltTargetRootM(0.185, 0.0325, 0.006), bad_cfg, kin, ws
    )
    assert steps is None


def test_bolt_picker_params_yaml_is_valid_and_reachable() -> None:
    """config/bolt_picker_params.yaml の既定値が整合し代表ボルトへ到達可能であることを検証する."""
    pkg_root = Path(__file__).resolve().parents[1]
    yaml_path = pkg_root / 'config' / 'bolt_picker_params.yaml'
    assert yaml_path.exists()

    with yaml_path.open('r', encoding='utf-8') as f:
        data = yaml.safe_load(f)

    params = data['bolt_picker']['ros__parameters']
    robot = params['robot']
    ws_cfg = params['workspace']
    capture = params['capture']
    pick = params['pick']
    place = params['place']
    motion = params['motion']
    timing = params['timing']

    kin = RobotKinematicsConfig(
        base_height_m=float(robot['base_height_m']),
        rear_arm_length_mm=float(robot['rear_arm_length_mm']),
        forearm_length_mm=float(robot['forearm_length_mm']),
        tool_radial_offset_m=float(robot['tool_radial_offset_m']),
        tool_z_offset_m=float(robot['tool_z_offset_m']),
        axis_1_min_deg=float(robot['axis_1_min_deg']),
        axis_1_max_deg=float(robot['axis_1_max_deg']),
        axis_2_min_deg=float(robot['axis_2_min_deg']),
        axis_2_max_deg=float(robot['axis_2_max_deg']),
        axis_3_min_deg=float(robot['axis_3_min_deg']),
        axis_3_max_deg=float(robot['axis_3_max_deg']),
        axis_4_min_deg=float(robot['axis_4_min_deg']),
        axis_4_max_deg=float(robot['axis_4_max_deg']),
    )
    ws = WorkspaceLimitsConfig(
        enable_check=bool(ws_cfg['enable_check']),
        min_radius_m=float(ws_cfg['min_radius_m']),
        max_radius_m=float(ws_cfg['max_radius_m']),
        min_yaw_deg=float(ws_cfg['min_yaw_deg']),
        max_yaw_deg=float(ws_cfg['max_yaw_deg']),
        min_z_root_m=float(ws_cfg['min_z_root_m']),
        max_z_root_m=float(ws_cfg['max_z_root_m']),
    )
    cfg = PickAndPlaceConfig(
        capture_motion_type=int(capture['motion_type']),
        capture_target=tuple(float(v) for v in capture['target_pose']),
        use_fixed_pick_z=bool(pick['use_fixed_pick_z']),
        fixed_pick_z_m=float(pick['fixed_pick_z_m']),
        pick_approach_offset_z_m=float(pick['approach_offset_z_m']),
        pick_r_deg=float(pick['r_deg']),
        place_x_root_m=float(place['x_root_m']),
        place_y_root_m=float(place['y_root_m']),
        place_z_root_m=float(place['z_root_m']),
        place_approach_offset_z_m=float(place['approach_offset_z_m']),
        place_r_deg=float(place['r_deg']),
        transit_motion_type=int(motion['transit_motion_type']),
        linear_motion_type=int(motion['linear_motion_type']),
        transit_velocity_ratio=float(motion['transit_velocity_ratio']),
        transit_acceleration_ratio=float(motion['transit_acceleration_ratio']),
        approach_velocity_ratio=float(motion['approach_velocity_ratio']),
        approach_acceleration_ratio=float(motion['approach_acceleration_ratio']),
        grasp_settle_s=float(timing['grasp_settle_s']),
        release_settle_s=float(timing['release_settle_s']),
    )

    capture_step, err = build_capture_step(cfg, kin)
    assert err == 'OK'
    assert capture_step is not None

    # ボルトケース底面 (2mm) 上の M6〜M10 を確実に把持できる固定高さ (4mm) が設定されていること
    assert cfg.fixed_pick_z_m == pytest.approx(0.004, abs=1e-6)

    # ボルトケース中心 (0.230, 0.0325) および内寸四隅で全ステップ生成可能であること
    for x_m, y_m in (
        (0.230, 0.0325),
        (0.185, -0.0375),
        (0.185, 0.1025),
        (0.275, -0.0375),
        (0.275, 0.1025),
    ):
        steps, err = build_pick_and_place_steps(
            BoltTargetRootM(x_m, y_m, 0.006), cfg, kin, ws
        )
        assert err == 'OK', f'({x_m}, {y_m}) が到達不能: {err}'
        assert steps is not None
        assert steps[0].name == 'open_gripper_before_approach'
