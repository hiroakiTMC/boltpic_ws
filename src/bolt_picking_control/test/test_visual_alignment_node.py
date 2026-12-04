"""ROS 通信部の画像追跡と安全条件を検証する."""

import itertools
import math
import time
from types import SimpleNamespace
from typing import Generator

import numpy as np

from action_msgs.msg import GoalStatus
from bolt_picking_control.visual_alignment_node import RobotPose, VisualAlignmentNode
from bolt_picking_control.visual_alignment_utils import Point2D, wrap_axis_angle_deg
from cv_bridge import CvBridge
from dobot_msgs.action import PointToPoint
from geometry_msgs.msg import PoseStamped
import pytest
import rclpy
from rclpy.task import Future
from sensor_msgs.msg import Image, JointState
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

SIZE = Point2D(20.0, 20.0)


@pytest.fixture
def node() -> Generator[VisualAlignmentNode, None, None]:
    """移動先へ接続しないテスト用ノードを作成する."""
    rclpy.init()
    instance = VisualAlignmentNode()
    yield instance
    instance.destroy_node()
    rclpy.shutdown()


def _detection(x_px: float, y_px: float) -> Detection2D:
    """テスト用のボルト検出を作成する."""
    detection = Detection2D()
    detection.bbox.center.position.x = x_px
    detection.bbox.center.position.y = y_px
    detection.bbox.size_x = 20.0
    detection.bbox.size_y = 20.0
    result = ObjectHypothesisWithPose()
    result.hypothesis.class_id = 'bolt'
    result.hypothesis.score = 0.9
    detection.results.append(result)
    return detection


def test_target_tracking_rejects_lost_ambiguous_and_invalid_detections(
    node: VisualAlignmentNode, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """対象の喪失、候補の競合、不正な矩形を拒否する."""
    monkeypatch.setattr(node, '_check_clock', lambda: None)
    monkeypatch.setattr(node, '_fresh_stamp', lambda stamp: True)
    msg = Detection2DArray()
    msg.header.stamp.sec = 1
    msg.detections = [_detection(100.0, 100.0)]
    node._on_detections(msg)
    assert node._wait_target(Point2D(100.0, 100.0), 0, False) == Point2D(100.0, 100.0)

    msg.detections = [_detection(99.0, 100.0), _detection(101.0, 100.0)]
    node._on_detections(msg)
    with pytest.raises(ValueError, match='一意'):
        node._wait_target(Point2D(100.0, 100.0), 0, False)

    invalid = _detection(100.0, 100.0)
    invalid.bbox.size_x = float('nan')
    msg.detections = [invalid]
    node._on_detections(msg)
    with pytest.raises(ValueError, match='検出'):
        node._wait_target(Point2D(100.0, 100.0), 0, False)


def test_pose_requires_fresh_complete_joint_state(
    node: VisualAlignmentNode, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """関節状態の欠落や古い姿勢を停止条件とする."""
    monkeypatch.setattr(node, '_check_clock', lambda: None)
    monkeypatch.setattr(node, '_fresh_stamp', lambda stamp: True)
    pose = PoseStamped()
    pose.header.frame_id = 'magician_base_link'
    pose.pose.position.x = 0.15
    pose.pose.position.z = 0.135
    pose.pose.orientation.w = 1.0
    node._on_pose(pose)
    joints = JointState()
    joints.name = ['magician_joint_1', 'magician_joint_2', 'magician_joint_3']
    joints.position = [0.0, 0.0, 0.0]
    node._on_joints(joints)
    with pytest.raises(RuntimeError, match='joint_states'):
        node._robot_pose()

    joints.name.append('magician_joint_4')
    joints.position.append(0.0)
    node._on_joints(joints)
    with pytest.raises(RuntimeError, match='静止'):
        node._robot_pose()

    # Gazebo のように速度値が大きく振動しても、位置がほぼ一定なら静止とみなす
    node._joints_valid_since_s = time.monotonic() - 2.0
    for sign in (1.0, -1.0, 1.0):
        joints.position = [0.0, 0.0004 * sign, -0.001 * sign, 0.0]
        joints.velocity = [0.0, 0.76 * sign, -2.0 * sign, 0.0]
        node._on_joints(joints)
    assert node._robot_pose() == RobotPose(150.0, 0.0, 135.0, 0.0)

    joints.position = [0.0, 0.0, 0.05, 0.0]
    node._on_joints(joints)
    with pytest.raises(RuntimeError, match='静止'):
        node._robot_pose()
    node._pose_received_s = time.monotonic() - 10.0
    with pytest.raises(RuntimeError, match='dobot_TCP'):
        node._robot_pose()


def test_calibration_uses_central_differences_of_actual_motion(
    node: VisualAlignmentNode, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """前後左右の実移動の差分から校正し、中心への復帰を確認する."""
    center = RobotPose(150.0, 0.0, 135.0, 0.0)
    observations = iter([
        (RobotPose(156.0, 1.0, 135.0, 0.0), Point2D(308.0, 237.0)),
        (RobotPose(144.0, -1.0, 135.0, 0.0), Point2D(332.0, 243.0)),
        (RobotPose(150.5, 0.0, 135.0, 0.0), Point2D(319.0, 240.0)),
        (RobotPose(150.0, 6.0, 135.0, 0.0), Point2D(320.0, 222.0)),
        (RobotPose(150.0, -6.0, 135.0, 0.0), Point2D(320.0, 258.0)),
        (center, Point2D(320.0, 240.0)),
    ])
    references = []

    def move_and_observe(
        target: Point2D, previous: Point2D, yaw_deg: float | None = None,
    ) -> tuple[RobotPose, Point2D]:
        references.append(previous)
        return next(observations)

    monkeypatch.setattr(node, '_move_and_observe', move_and_observe)
    jacobian, target = node._calibrate(center, Point2D(320.0, 240.0))
    assert jacobian == pytest.approx((-2.0, 0.0, 0.0, -3.0))
    assert target == Point2D(320.0, 240.0)
    # 予測の基準として、直前の姿勢で観測した位置を渡していること
    assert references[1:3] == [Point2D(308.0, 237.0), Point2D(332.0, 243.0)]
    assert references[4:6] == [Point2D(320.0, 222.0), Point2D(320.0, 258.0)]


def test_workspace_and_total_offset_are_enforced(node: VisualAlignmentNode) -> None:
    """可動範囲と初期位置からの移動上限を超える要求を拒否する."""
    node._origin_pose = RobotPose(150.0, 0.0, 135.0, 0.0)
    node._check_target_pose(Point2D(153.0, 0.0), node._origin_pose)
    with pytest.raises(RuntimeError, match='総移動量'):
        node._check_target_pose(Point2D(171.0, 0.0), node._origin_pose)
    with pytest.raises(RuntimeError, match='作業範囲外'):
        node._check_target_pose(Point2D(240.0, 0.0), node._origin_pose)
    with pytest.raises(RuntimeError, match='総移動量'):
        node._check_target_pose(Point2D(153.0, 0.0), RobotPose(180.0, 0.0, 135.0, 0.0))


def test_motion_goal_keeps_observation_height_and_handles_result(
    node: VisualAlignmentNode, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """移動目標の高さと角度を固定し、到達姿勢を取得する."""
    origin = RobotPose(150.0, 0.0, 135.0, 10.0)
    node._origin_pose = origin
    monkeypatch.setattr(node, '_check_simulator_server', lambda: None)
    monkeypatch.setattr(node, '_robot_pose', lambda: origin)
    response = SimpleNamespace(
        status=GoalStatus.STATUS_SUCCEEDED,
        result=SimpleNamespace(achieved_pose=[153.0, 0.0, 135.0, 10.0]),
    )
    result_future = Future()
    result_future.set_result(response)
    goal_handle = SimpleNamespace(accepted=True, get_result_async=lambda: result_future)
    goal_future = Future()
    goal_future.set_result(goal_handle)
    goals: list[PointToPoint.Goal] = []

    def send_goal(goal: PointToPoint.Goal) -> Future:
        goals.append(goal)
        return goal_future

    monkeypatch.setattr(node._action_client, 'send_goal_async', send_goal)
    assert node._move(Point2D(153.0, 0.0)) == RobotPose(153.0, 0.0, 135.0, 10.0)
    assert list(goals[0].target_pose) == [153.0, 0.0, 135.0, 10.0]
    assert node._active_goal is None
    response.status = GoalStatus.STATUS_ABORTED
    with pytest.raises(RuntimeError, match='正常終了しませんでした'):
        node._move(Point2D(153.0, 0.0))
    assert node._active_goal is None


def test_inflight_motion_is_cancelled(node: VisualAlignmentNode) -> None:
    """移動が未完了のときキャンセル要求と停止結果を確認する."""
    cancel_future = Future()
    cancel_future.set_result(SimpleNamespace())
    result_future = Future()
    result_future.set_result(SimpleNamespace(status=GoalStatus.STATUS_CANCELED))
    cancellations = []

    def cancel_goal() -> Future:
        cancellations.append(True)
        return cancel_future

    node._active_goal = SimpleNamespace(
        cancel_goal_async=cancel_goal, get_result_async=lambda: result_future,
    )
    node.cancel_motion()
    assert cancellations == [True]
    assert node._active_goal is None


def test_missing_start_confirmation_prevents_movement(
    node: VisualAlignmentNode, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """開始確認を得られない場合、移動処理へ進まない."""
    monkeypatch.setattr('builtins.input', lambda prompt: 'NO')
    with pytest.raises(RuntimeError, match='開始確認'):
        node.run()


def test_rotation_aligns_gripper_axis_with_detected_bolt_axis(
    node: VisualAlignmentNode, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """その場で校正した行列で長軸角を変換し、XY を保ったまま 1 回だけ回転する."""
    pose = RobotPose(150.0, 0.0, 135.0, 0.0)
    monkeypatch.setattr(node, '_robot_pose', lambda: pose)
    # ロボット +X 移動で画像 -Y、+Y 移動で画像 -X（カメラが前方を見下ろす配置）
    local_jacobian = (0.0, -2.0, -2.0, 0.0)
    monkeypatch.setattr(
        node, '_calibrate', lambda center, center_px: (local_jacobian, center_px),
    )
    # 画像で縦向き（ロボット +X と同じ向き）から 30 度傾いたボルト
    axis = {'value': math.radians(90.0 + 30.0)}
    monkeypatch.setattr(node, '_observe', lambda previous: (previous, axis['value']))
    moves = []

    def move_and_observe(
        target: Point2D, previous: Point2D, yaw_deg: float | None = None,
    ) -> tuple[RobotPose, Point2D]:
        moves.append((target, yaw_deg))
        return RobotPose(150.0, 0.0, 135.0, yaw_deg), previous

    monkeypatch.setattr(node, '_move_and_observe', move_and_observe)
    _, jacobian = node._align_rotation(Point2D(320.0, 240.0))
    assert jacobian == local_jacobian
    assert len(moves) == 1
    assert moves[0][0] == Point2D(150.0, 0.0)
    assert wrap_axis_angle_deg(moves[0][1] - (-30.0)) == pytest.approx(0.0, abs=1e-6)

    axis['value'] = None
    with pytest.raises(RuntimeError, match='向き'):
        node._align_rotation(Point2D(320.0, 240.0))


def test_observation_averages_centers_and_axis_angles(
    node: VisualAlignmentNode, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """複数フレームの中心を平均し、±90 度をまたぐ長軸角も正しく平均する."""
    monkeypatch.setattr(node, '_joints_still', lambda: True)
    monkeypatch.setattr(node, '_robot_pose', lambda: RobotPose(150.0, 0.0, 135.0, 0.0))
    samples = iter([
        (Point2D(100.0, 100.0), math.radians(88.0), SIZE),
        (Point2D(102.0, 100.0), math.radians(-88.0), SIZE),
        (Point2D(104.0, 103.0), math.radians(90.0), SIZE),
    ])
    monkeypatch.setattr(
        node, '_wait_target_with_axis', lambda reference, min_stamp, initial: next(samples),
    )
    center, axis_rad = node._observe(Point2D(100.0, 100.0))
    assert center == Point2D(102.0, 101.0)
    assert abs(wrap_axis_angle_deg(math.degrees(axis_rad) - 90.0)) < 1e-6


def test_failed_gripper_open_stops_before_motion(
    node: VisualAlignmentNode, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """グリッパを開けない場合は移動へ進まない."""
    monkeypatch.setattr(node, '_check_simulator_server', lambda service_name=None: None)
    monkeypatch.setattr(node._gripper_client, 'service_is_ready', lambda: True)
    future = Future()
    future.set_result(SimpleNamespace(success=False, message='busy'))
    monkeypatch.setattr(node._gripper_client, 'call_async', lambda request: future)
    with pytest.raises(RuntimeError, match='グリッパを開けません'):
        node._open_gripper()


def test_slightly_future_stamp_is_accepted(node: VisualAlignmentNode) -> None:
    """/clock より僅かに新しい時刻は許容し、大きく未来や古い時刻は拒否する."""
    now_ns = node.get_clock().now().nanoseconds
    assert node._fresh_stamp(now_ns + 50_000_000)
    assert not node._fresh_stamp(now_ns + 1_000_000_000)
    assert not node._fresh_stamp(now_ns - 5_000_000_000)


def test_initial_target_uses_detection_taken_after_gripper_settles(
    node: VisualAlignmentNode, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """グリッパを開く前の古い検出結果では最初の対象を選ばない."""
    monkeypatch.setattr(node, '_check_clock', lambda: None)
    node.set_parameters([rclpy.parameter.Parameter('settle_time_s', value=0.2)])
    calls = []

    def wait_target(reference: Point2D, min_stamp_ns: int, initial: bool) -> Point2D:
        calls.append((min_stamp_ns, initial))
        return reference

    monkeypatch.setattr(node, '_wait_target', wait_target)
    before_ns = node.get_clock().now().nanoseconds
    assert node._select_initial_target(Point2D(320.0, 240.0)) == Point2D(320.0, 240.0)
    assert calls[0][0] >= before_ns + 150_000_000
    assert calls[0][1] is True


def _detection_with_score(x_px: float, y_px: float, score: float) -> Detection2D:
    """信頼度を指定したテスト用検出を作成する."""
    detection = _detection(x_px, y_px)
    detection.results[0].hypothesis.score = score
    return detection


def test_low_confidence_is_accepted_only_while_tracking(
    node: VisualAlignmentNode, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """信頼度の低い検出は新規選択に使わず、追跡中の予測位置付近でのみ受け入れる."""
    monkeypatch.setattr(node, '_check_clock', lambda: None)
    monkeypatch.setattr(node, '_fresh_stamp', lambda stamp: True)
    msg = Detection2DArray()
    msg.header.stamp.sec = 1
    msg.detections = [_detection_with_score(300.0, 230.0, 0.05)]
    node._on_detections(msg)
    with pytest.raises(ValueError, match='検出'):
        node._wait_target(Point2D(320.0, 240.0), 0, True)
    assert node._wait_target(Point2D(310.0, 235.0), 0, False) == Point2D(300.0, 230.0)


def test_observation_skips_missed_frames(
    node: VisualAlignmentNode, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """一時的に検出が途切れたフレームは読み飛ばして平均する."""
    monkeypatch.setattr(node, '_joints_still', lambda: True)
    monkeypatch.setattr(node, '_robot_pose', lambda: RobotPose(150.0, 0.0, 135.0, 0.0))
    samples = iter([
        ValueError('追跡対象を検出できません'),
        (Point2D(100.0, 100.0), None, SIZE),
        ValueError('追跡対象を検出できません'),
        (Point2D(102.0, 100.0), None, SIZE),
        (Point2D(104.0, 100.0), None, SIZE),
    ])

    def wait(
        reference: Point2D, min_stamp: int, initial: bool,
    ) -> tuple[Point2D, None, Point2D]:
        item = next(samples)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(node, '_wait_target_with_axis', wait)
    assert node._observe(Point2D(100.0, 100.0)) == (Point2D(102.0, 100.0), None)

    monkeypatch.setattr(
        node, '_wait_target_with_axis',
        lambda reference, min_stamp, initial: (_ for _ in ()).throw(ValueError('none')),
    )
    node.set_parameters([rclpy.parameter.Parameter('lost_target_timeout_s', value=0.2)])
    with pytest.raises(ValueError, match='追跡対象を検出できません'):
        node._observe(Point2D(100.0, 100.0))


def test_tracking_reference_is_predicted_from_actual_motion(
    node: VisualAlignmentNode, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """校正後は実移動量と画像ヤコビ行列から、次の画像位置を予測して探す."""
    poses = iter([RobotPose(150.0, 0.0, 135.0, 0.0)])
    monkeypatch.setattr(node, '_robot_pose', lambda: next(poses))
    monkeypatch.setattr(
        node, '_move', lambda target, yaw_deg=None: RobotPose(153.0, 1.0, 135.0, 0.0),
    )
    references = []
    monkeypatch.setattr(
        node, '_settle_and_observe', lambda reference: references.append(reference) or reference,
    )
    node._jacobian = (0.0, 2.0, 2.0, 0.0)
    node._move_and_observe(Point2D(153.0, 1.0), Point2D(300.0, 200.0))
    assert references == [Point2D(302.0, 206.0)]


def test_lost_target_returns_to_last_seen_pose_and_retries(
    node: VisualAlignmentNode, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """見失ったら直前の位置へ戻り、小さい移動量で再試行する."""
    monkeypatch.setattr(node, '_robot_pose', lambda: RobotPose(150.0, 0.0, 135.0, 0.0))
    moves = []
    predicts = []
    outcomes = iter([
        ValueError('追跡対象を検出できません'),
        Point2D(300.0, 230.0),
        Point2D(318.0, 239.0),
    ])

    def move_and_observe(
        target: Point2D, previous: Point2D, yaw_deg: float | None = None,
        predict: bool = True,
    ) -> tuple[RobotPose, Point2D]:
        moves.append(target)
        predicts.append(predict)
        item = next(outcomes)
        if isinstance(item, Exception):
            raise item
        return RobotPose(target.x, target.y, 135.0, 0.0), item

    monkeypatch.setattr(node, '_move_and_observe', move_and_observe)
    result = node._align_xy(Point2D(300.0, 230.0), Point2D(320.0, 240.0), (2.0, 0.0, 0.0, 2.0))
    assert result == Point2D(318.0, 239.0)
    assert moves[1] == Point2D(150.0, 0.0)
    assert predicts[1] is False
    first_step = math.hypot(moves[0].x - 150.0, moves[0].y)
    retry_step = math.hypot(moves[2].x - 150.0, moves[2].y)
    assert retry_step == pytest.approx(first_step * 0.5)


def _gray_image_msg(stamp_ns: int, center_px: Point2D) -> Image:
    """中心に暗い長方形（ボルトの代わり）を描いたテスト画像を作成する."""
    image = np.full((240, 320), 200, dtype=np.uint8)
    cx, cy = int(center_px.x), int(center_px.y)
    image[cy - 6:cy + 6, cx - 15:cx + 15] = 40
    image[cy - 10:cy + 10, cx + 9:cx + 15] = 60
    msg = CvBridge().cv2_to_imgmsg(image, encoding='mono8')
    msg.header.stamp.sec = stamp_ns // 1_000_000_000
    msg.header.stamp.nanosec = stamp_ns % 1_000_000_000
    return msg


def test_observation_falls_back_to_template_when_yolo_misses(
    node: VisualAlignmentNode, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """YOLO が対象を見失ったフレームでは、直前の見え方のテンプレートで追跡を続ける."""
    monkeypatch.setattr(node, '_joints_still', lambda: True)
    monkeypatch.setattr(node, '_robot_pose', lambda: RobotPose(150.0, 0.0, 135.0, 0.0))
    node._on_image(_gray_image_msg(1_000, Point2D(100.0, 100.0)))
    node._update_template(1_000, Point2D(100.0, 100.0), Point2D(36.0, 26.0))
    stamps = iter([2_000, 3_000, 4_000])
    for stamp_ns, x_px in ((2_000, 110.0), (3_000, 112.0), (4_000, 114.0)):
        node._on_image(_gray_image_msg(stamp_ns, Point2D(x_px, 100.0)))

    def wait(reference: Point2D, min_stamp: int, initial: bool) -> None:
        node._last_detection_stamp_ns = next(stamps)
        raise ValueError('追跡対象を検出できません')

    monkeypatch.setattr(node, '_wait_target_with_axis', wait)
    center, axis_rad = node._observe(Point2D(104.0, 100.0))
    assert center.x == pytest.approx(112.0, abs=1.0)
    assert center.y == pytest.approx(100.0, abs=1.0)
    assert axis_rad is None

    # テンプレートが無効な場合は、従来どおり一定時間後に見失いとして停止する
    node.set_parameters([
        rclpy.parameter.Parameter('template_tracking', value=False),
        rclpy.parameter.Parameter('lost_target_timeout_s', value=0.2),
    ])
    stamps = itertools.count(5_000, 1_000)
    with pytest.raises(ValueError, match='追跡対象を検出できません'):
        node._observe(Point2D(114.0, 100.0))
