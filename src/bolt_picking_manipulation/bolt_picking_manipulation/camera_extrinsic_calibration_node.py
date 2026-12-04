"""チェッカーボードを用いてオンハンドカメラの取付姿勢を校正する対話型ツール."""

import math
import time

import cv2
import numpy as np

from geometry_msgs.msg import PoseStamped
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from bolt_picking_manipulation.camera_extrinsics_utils import (
    CalibrationResult,
    CameraMount,
    fit_board_to_touches,
    solve_camera_mount,
    tip_point_from_tcp_mm,
)

WINDOW_NAME = 'camera_extrinsic_calibration'


class CameraExtrinsicCalibrationNode(Node):
    """
    撮影画像でチェッカーボードの角を検出し、指先で触れた角の位置と対応付けて取付姿勢を求める.

    ボード全体が画角に入らなくてもよいよう、写っている部分の格子を検出し、その四隅（A〜D）を
    ラベルとする。奥の角には指が届かないことがあるため、A〜D のうち 2 か所以上に触れれば、
    マス目の大きさから残りの角の位置を計算する。
    """

    def __init__(self) -> None:
        """パラメータと購読を初期化する."""
        super().__init__('camera_extrinsic_calibration')
        self.declare_parameter('tcp_topic', '/dobot_TCP')
        self.declare_parameter('image_topic', '/camera/color/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/color/camera_info')
        # 検出に必要な最小の格子（内側の角の数）とマス目の大きさ。ボードの一部が写っていればよい
        self.declare_parameter('min_pattern_cols', 4)
        self.declare_parameter('min_pattern_rows', 3)
        self.declare_parameter('square_size_mm', 25.0)
        self.declare_parameter('tool_offset_mm', 60.0)
        self.declare_parameter('finger_tip_offset_z_mm', 82.5)
        # 解の初期値（設計値）。大きく異なると誤った解に収束することがある
        self.declare_parameter('initial_mount_xyz_m', [0.108, 0.0, -0.015])
        self.declare_parameter('initial_mount_rpy_rad', [0.0, 0.490, 0.0])
        # 角のラベルを描いた画像の保存先（ウィンドウを閉じた後も確認できるようにする）
        self.declare_parameter('label_image_path', '/tmp/checkerboard_labels.png')
        # 空の場合は結果を表示するだけで保存しない
        self.declare_parameter('output_path', '')

        self._min_cols = int(self.get_parameter('min_pattern_cols').value)
        self._min_rows = int(self.get_parameter('min_pattern_rows').value)
        self._square_mm = float(self.get_parameter('square_size_mm').value)
        if self._min_cols < 2 or self._min_rows < 2 or self._square_mm <= 0.0:
            raise ValueError('チェッカーボードの設定が不正です')
        # 検出した格子の大きさ（内側の角の数）と、四隅の角の番号（検出時に決まる）
        self._cols = 0
        self._rows = 0
        self._labels: dict[str, int] = {}

        self._tcp: PoseStamped | None = None
        self._image: Image | None = None
        self._camera_info: CameraInfo | None = None
        self.create_subscription(
            PoseStamped, str(self.get_parameter('tcp_topic').value), self._on_tcp, 10,
        )
        self.create_subscription(
            Image, str(self.get_parameter('image_topic').value), self._on_image,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            CameraInfo, str(self.get_parameter('camera_info_topic').value),
            self._on_camera_info, 10,
        )

    def _on_tcp(self, msg: PoseStamped) -> None:
        self._tcp = msg

    def _on_image(self, msg: Image) -> None:
        self._image = msg

    def _on_camera_info(self, msg: CameraInfo) -> None:
        self._camera_info = msg

    def _spin_for(self, duration_s: float) -> None:
        """指定時間コールバックを処理する."""
        deadline = time.monotonic() + duration_s
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)

    def _wait_inputs(self) -> None:
        """TCP・画像・camera_info の受信を待つ."""
        deadline = time.monotonic() + 10.0
        while None in (self._tcp, self._image, self._camera_info):
            if time.monotonic() > deadline:
                missing = [
                    name for name, value in (
                        ('TCP', self._tcp), ('画像', self._image),
                        ('camera_info', self._camera_info),
                    ) if value is None
                ]
                raise RuntimeError(f'{", ".join(missing)} を受信できません')
            rclpy.spin_once(self, timeout_sec=0.1)

    def _latest_tcp_mm(self) -> np.ndarray:
        """最新の TCP 位置 [mm] を取得する."""
        self._spin_for(0.5)
        assert self._tcp is not None
        position = self._tcp.pose.position
        return np.array([position.x, position.y, position.z]) * 1000.0

    def _capture(self) -> tuple[np.ndarray, np.ndarray]:
        """静止した姿勢で撮影した画像（BGR）と TCP 位置 [m] を取得する."""
        self._image = None
        tcp_before = self._latest_tcp_mm()
        self._spin_for(1.0)
        deadline = time.monotonic() + 5.0
        while self._image is None:
            if time.monotonic() > deadline:
                raise RuntimeError('画像を受信できません')
            rclpy.spin_once(self, timeout_sec=0.1)
        tcp_after = self._latest_tcp_mm()
        if np.linalg.norm(tcp_after - tcp_before) > 0.5:
            raise RuntimeError('撮影中にロボットが動いています。静止させてから再実行してください')
        image = self._image
        array = np.frombuffer(image.data, dtype=np.uint8).reshape(image.height, image.step)
        channels = image.step // image.width
        frame = array[:, :image.width * channels].reshape(image.height, image.width, channels)
        if image.encoding == 'rgb8':
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        elif image.encoding != 'bgr8':
            raise RuntimeError(f'未対応の画像形式です: {image.encoding}')
        return frame.copy(), tcp_after / 1000.0

    def _detect_corners(self, frame: np.ndarray) -> np.ndarray:
        """写っている範囲のチェッカーボードの内側の角を検出する（N x 2、行ごとに _cols 個）."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # CALIB_CB_LARGER: 画角からはみ出したボードでも、見えている格子全体を返す
        found, corners, meta = cv2.findChessboardCornersSBWithMeta(
            gray, (self._min_cols, self._min_rows),
            cv2.CALIB_CB_LARGER | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY,
        )
        if not found or corners is None or meta is None:
            raise RuntimeError(
                'チェッカーボードを検出できません。'
                f'内側の角が {self._min_cols}x{self._min_rows} 以上写り、ボードが指で隠れない姿勢で'
                '再実行してください'
            )
        self._rows, self._cols = (int(v) for v in meta.shape[:2])
        if len(corners) != self._rows * self._cols:
            raise RuntimeError('検出した角の数が格子の大きさと一致しません')
        self._labels = {
            'A': 0, 'B': self._cols - 1,
            'C': self._cols * (self._rows - 1), 'D': self._cols * self._rows - 1,
        }
        return corners.reshape(-1, 2).astype(np.float64)

    def _show_labels(self, frame: np.ndarray, corners: np.ndarray) -> None:
        """検出結果と四隅の角のラベル（A〜D）を表示・保存する."""
        view = frame.copy()
        cv2.drawChessboardCorners(
            view, (self._cols, self._rows), corners.reshape(-1, 1, 2).astype(np.float32), True,
        )
        for label, index in self._labels.items():
            x, y = (int(round(v)) for v in corners[index])
            cv2.circle(view, (x, y), 12, (0, 0, 255), 3)
            cv2.putText(
                view, label, (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3,
            )
        path = str(self.get_parameter('label_image_path').value)
        if path:
            cv2.imwrite(path, view)
            print(f'  ラベル付きの画像を保存しました: {path}')
        try:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.imshow(WINDOW_NAME, view)
            print('  画像ウィンドウで A〜D の位置を確認し、何かキーを押して閉じてください')
            cv2.waitKey(0)
            cv2.destroyWindow(WINDOW_NAME)
        except cv2.error:
            print('  画像ウィンドウを開けないため、保存した画像で A〜D の位置を確認してください')

    def _record_touches(self) -> dict[int, np.ndarray]:
        """ラベルの角に指先で触れた位置を記録する."""
        tool_offset_mm = float(self.get_parameter('tool_offset_mm').value)
        tip_offset_mm = float(self.get_parameter('finger_tip_offset_z_mm').value)
        print(
            '\n[手順 2] ボードを動かさずに、グリッパを閉じて指先（2 本の指の合わせ目の下端）を\n'
            'ラベル A〜D の角（白黒のマスが交わる点）に軽く触れさせ、そのラベルを入力して Enter。\n'
            '届く角だけで構いません（2 か所以上。離れた角ほど精度が上がります）。\n'
            '  u + Enter: 直前の記録を取り消し / d + Enter: 記録終了'
        )
        touched: dict[int, np.ndarray] = {}
        order: list[int] = []
        while True:
            command = input(f'角のラベル（記録済み {len(touched)} 点）: ').strip().upper()
            if command == 'U':
                if order:
                    touched.pop(order.pop())
                    print('  取り消しました')
                continue
            if command == 'D':
                if len(touched) >= 2:
                    return touched
                print('  2 か所以上必要です')
                continue
            if command not in self._labels:
                print('  A / B / C / D のいずれかを入力してください')
                continue
            tcp_mm = self._latest_tcp_mm()
            tip_mm = tip_point_from_tcp_mm(tcp_mm, tool_offset_mm, tip_offset_mm)
            index = self._labels[command]
            if index in touched:
                order.remove(index)
            touched[index] = tip_mm
            order.append(index)
            print(
                f'  {command}: TCP ({tcp_mm[0]:.1f}, {tcp_mm[1]:.1f}, {tcp_mm[2]:.1f}) mm → 指先 '
                f'({tip_mm[0]:.1f}, {tip_mm[1]:.1f}, {tip_mm[2]:.1f}) mm'
            )

    def _record_work_surface(self) -> float | None:
        """ケースの底（作業面）に指先で触れた高さ [mm] を記録する（省略可）."""
        tool_offset_mm = float(self.get_parameter('tool_offset_mm').value)
        tip_offset_mm = float(self.get_parameter('finger_tip_offset_z_mm').value)
        command = input(
            '\n[手順 3] 作業面の高さを測ります。ボードを片付け、ケースの底に指先を軽く触れさせて Enter'
            '（省略は s + Enter）: '
        ).strip().lower()
        if command == 's':
            return None
        tip_mm = tip_point_from_tcp_mm(self._latest_tcp_mm(), tool_offset_mm, tip_offset_mm)
        print(f'  作業面の高さ: {tip_mm[2]:.1f} mm')
        return float(tip_mm[2])

    def _solve(
        self, touched: dict[int, np.ndarray], corners: np.ndarray, tcp_m: np.ndarray,
    ) -> tuple[CalibrationResult, float]:
        """角の並びの向き（鏡像かどうか）の 2 通りで解き、再投影誤差の小さい方を採用する."""
        assert self._camera_info is not None
        camera_matrix = np.array(self._camera_info.k, dtype=np.float64).reshape(3, 3)
        dist_coeffs = (
            np.array(self._camera_info.d, dtype=np.float64) if len(self._camera_info.d)
            else np.zeros(5)
        )
        initial = CameraMount(
            *[float(v) for v in self.get_parameter('initial_mount_xyz_m').value],
            *[float(v) for v in self.get_parameter('initial_mount_rpy_rad').value],
        )
        best: tuple[CalibrationResult, float] | None = None
        for mirrored in (False, True):
            points_mm, fit_error_mm = fit_board_to_touches(
                touched, (self._cols, self._rows), self._square_mm, mirrored,
            )
            try:
                result = solve_camera_mount(
                    points_mm / 1000.0, corners, camera_matrix, dist_coeffs, tcp_m, initial,
                )
            except ValueError:
                continue
            if best is None or result.reprojection_rms_px < best[0].reprojection_rms_px:
                best = (result, fit_error_mm)
        if best is None:
            raise RuntimeError('カメラ姿勢を推定できませんでした')
        return best

    def _report(
        self, result: CalibrationResult, fit_error_mm: float, touched_z_mm: list[float],
        work_surface_z_mm: float | None,
    ) -> None:
        """校正結果を表示し、必要なら保存する."""
        mount = result.mount
        xyz = [mount.x_m, mount.y_m, mount.z_m]
        rpy = [mount.roll_rad, mount.pitch_rad, mount.yaw_rad]
        errors = result.ground_errors_mm
        print('\n[結果]')
        print(f'  再投影誤差 RMS: {result.reprojection_rms_px:.2f} px')
        print(
            f'  作業面上の位置誤差: 平均 {sum(errors) / len(errors):.1f} mm、'
            f'最大 {max(errors):.1f} mm'
        )
        print(
            f'  触れた角とボード寸法のずれ: 最大 {fit_error_mm:.1f} mm、'
            f'触れた角の高さの差: {max(touched_z_mm) - min(touched_z_mm):.1f} mm'
        )
        print(
            f'  取付位置 mount_xyz_m: [{xyz[0]:.4f}, {xyz[1]:.4f}, {xyz[2]:.4f}]\n'
            f'  取付角度 mount_rpy_rad: [{rpy[0]:.4f}, {rpy[1]:.4f}, {rpy[2]:.4f}]'
            f'（deg: {", ".join(f"{math.degrees(v):.2f}" for v in rpy)}）'
        )
        if work_surface_z_mm is not None:
            print(
                f'  → work_surface_z_mm に設定する値: {work_surface_z_mm:.1f}'
                '（grasp_pose_estimator_real.yaml と pick_executor_real.yaml の両方）'
            )
        if result.reprojection_rms_px > 2.0 or fit_error_mm > 3.0 or max(errors) > 3.0:
            print(
                '  ※ 誤差が大きいです。触れた位置が角の交点からずれていないか、'
                'ボードが動いていないか確認してください'
            )
        output_path = str(self.get_parameter('output_path').value)
        if not output_path:
            return
        with open(output_path, 'w', encoding='utf-8') as file:
            file.write(
                '# camera_extrinsic_calibration で求めたオンハンドカメラの取付姿勢\n'
                f'# 再投影誤差 RMS {result.reprojection_rms_px:.2f} px、'
                f'作業面上の最大誤差 {max(errors):.1f} mm\n'
                'camera_tf_publisher:\n'
                '  ros__parameters:\n'
                f'    mount_xyz_m: [{xyz[0]:.5f}, {xyz[1]:.5f}, {xyz[2]:.5f}]\n'
                f'    mount_rpy_rad: [{rpy[0]:.5f}, {rpy[1]:.5f}, {rpy[2]:.5f}]\n'
            )
        print(f'  保存しました: {output_path}')

    def run(self) -> None:
        """撮影・角の検出・角への接触・計算の順に校正を行う."""
        self._wait_inputs()
        input(
            f'\n[手順 1] チェッカーボード（マス {self._square_mm:.0f} mm）を作業面に水平に置き、\n'
            'ボードが画像の広い範囲に写る姿勢へロボットを移動してください（全体が入らなくてもよい）。'
            '静止したら Enter: '
        )
        frame, tcp_m = self._capture()
        corners = self._detect_corners(frame)
        print(f'  {self._cols}x{self._rows}（{len(corners)} 個）の角を検出しました')
        self._show_labels(frame, corners)
        touched = self._record_touches()
        work_surface_z_mm = self._record_work_surface()
        result, fit_error_mm = self._solve(touched, corners, tcp_m)
        self._report(
            result, fit_error_mm, [float(p[2]) for p in touched.values()], work_surface_z_mm,
        )


def main(args: list[str] | None = None) -> int:
    """校正ツールのエントリーポイント."""
    rclpy.init(args=args)
    exit_code = 0
    node: CameraExtrinsicCalibrationNode | None = None
    try:
        node = CameraExtrinsicCalibrationNode()
        node.run()
    except (KeyboardInterrupt, EOFError):
        exit_code = 1
        print('\n中止しました')
    except (RuntimeError, ValueError) as exc:
        exit_code = 1
        print(f'\n校正に失敗しました: {exc}')
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return exit_code
