"""BoltPickerNode の連続ピッキングループ・異常停止制御の統合単体テスト."""

from dataclasses import replace
import math
import threading
import time

import pytest

rclpy = pytest.importorskip('rclpy')

from bolt_picking_control.bolt_picker_node import BoltPickerNode  # noqa: E402
from bolt_picking_control.bolt_picker_utils import PickStep  # noqa: E402
from geometry_msgs.msg import Pose, PoseArray  # noqa: E402


def _make_pose_array(
    points_m: list[tuple[float, float, float]],
    frame_id: str = 'magician_root_link',
) -> PoseArray:
    """指定座標リストから PoseArray メッセージを生成する."""
    msg = PoseArray()
    msg.header.frame_id = frame_id
    for x_m, y_m, z_m in points_m:
        pose = Pose()
        pose.position.x = x_m
        pose.position.y = y_m
        pose.position.z = z_m
        pose.orientation.w = 1.0
        msg.poses.append(pose)
    return msg


def _create_test_node(monkeypatch: pytest.MonkeyPatch) -> BoltPickerNode:
    """テスト用の短タイムアウト設定で BoltPickerNode を生成する."""
    node = BoltPickerNode()
    node._auto_start = False
    if node._auto_start_timer is not None:
        node._auto_start_timer.cancel()
        node._auto_start_timer = None
    node._capture_settle_s = 0.0
    node._detection_timeout_s = 1.0
    node._no_bolt_confirm_count = 2
    node._pick_config = node._pick_config.__class__(
        **{
            **node._pick_config.__dict__,
            'grasp_settle_s': 0.0,
            'release_settle_s': 0.0,
        }
    )
    monkeypatch.setattr(node, '_wait_for_servers', lambda: (True, 'OK'))
    return node


@pytest.mark.parametrize('use_detected_angle, expected_deg', [(False, 15.0), (True, -60.0)])
def test_target_rotation_is_selected(
    monkeypatch: pytest.MonkeyPatch, use_detected_angle: bool, expected_deg: float,
) -> None:
    """設定に応じて固定角または検出姿勢の角度をターゲットへ渡す."""
    rclpy.init()
    node = _create_test_node(monkeypatch)
    node._pick_config = replace(
        node._pick_config, use_detected_angle=use_detected_angle, pick_r_deg=15.0,
    )
    msg = _make_pose_array([(0.2, 0.0, 0.006)])
    yaw_rad = math.radians(120.0)
    msg.poses[0].orientation.z = math.sin(yaw_rad / 2.0)
    msg.poses[0].orientation.w = math.cos(yaw_rad / 2.0)

    def feed_pose() -> None:
        time.sleep(0.02)
        node._on_bolt_poses(msg)

    thread = threading.Thread(target=feed_pose)
    try:
        thread.start()
        target, outcome, _ = node._wait_for_target_bolt()
        assert outcome == 'detected'
        assert target is not None
        assert target.r_deg == pytest.approx(expected_deg)
    finally:
        thread.join()
        node.destroy_node()
        rclpy.shutdown()


def test_picking_loop_repeats_until_no_bolts_and_opens_gripper_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ボルトが無くなるまで繰り返し、毎回アプローチ前にグリッパ開が実行されることを検証する."""
    rclpy.init()
    node = _create_test_node(monkeypatch)
    executed_steps: list[PickStep] = []
    capture_count = 0

    def fake_execute_step(step: PickStep) -> tuple[bool, str]:
        nonlocal capture_count
        executed_steps.append(step)
        if step.name == 'move_to_capture':
            capture_count += 1
            cycle = capture_count

            def feed_poses() -> None:
                time.sleep(0.02)
                if cycle == 1:
                    node._on_bolt_poses(
                        _make_pose_array([(0.185, 0.030, 0.006), (0.205, 0.010, 0.006)])
                    )
                elif cycle == 2:
                    node._on_bolt_poses(_make_pose_array([(0.205, 0.010, 0.006)]))
                else:
                    node._on_bolt_poses(_make_pose_array([]))
                    time.sleep(0.02)
                    node._on_bolt_poses(_make_pose_array([]))

            threading.Thread(target=feed_poses, daemon=True).start()
        return True, 'OK'

    monkeypatch.setattr(node, '_execute_step', fake_execute_step)

    try:
        node._run_picking_loop()
        assert node._status_text == 'COMPLETED: picked=2'
        names = [step.name for step in executed_steps]
        one_cycle = [
            'move_to_capture',
            'open_gripper_before_approach',
            'move_to_pick_approach',
            'move_to_pick',
            'close_gripper',
            'lift_after_pick',
            'move_to_place_approach',
            'move_to_place',
            'open_gripper_at_place',
            'lift_after_place',
        ]
        # 2 本ピッキングした後、3 回目の撮影姿勢で未検出となり正常終了
        assert names == one_cycle + one_cycle + ['move_to_capture']
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_picking_loop_stops_immediately_on_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """途中で異常が発生した場合に後続ステップを実行せず即座に停止することを検証する."""
    rclpy.init()
    node = _create_test_node(monkeypatch)
    executed_names: list[str] = []

    def fake_execute_step(step: PickStep) -> tuple[bool, str]:
        executed_names.append(step.name)
        if step.name == 'move_to_capture':
            def feed_pose() -> None:
                time.sleep(0.02)
                node._on_bolt_poses(_make_pose_array([(0.185, 0.030, 0.006)]))

            threading.Thread(target=feed_pose, daemon=True).start()
            return True, 'OK'
        if step.name == 'move_to_pick':
            return False, 'move_to_pick: PTP 移動が失敗しました'
        return True, 'OK'

    monkeypatch.setattr(node, '_execute_step', fake_execute_step)

    try:
        node._run_picking_loop()
        assert node._status_text.startswith('ERROR:')
        assert executed_names == [
            'move_to_capture',
            'open_gripper_before_approach',
            'move_to_pick_approach',
            'move_to_pick',
        ]
    finally:
        node.destroy_node()
        rclpy.shutdown()
