"""実機 Dobot Magician 制御スタックとロボット・カメラ接続 TF を一括起動する Launch ファイル."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description() -> LaunchDescription:
    """dobot_magician_control_system と実機向け robot_state_publisher を同時起動する."""
    sim_pkg_share = get_package_share_directory('bolt_picking_sim')
    dobot_bringup_share = get_package_share_directory('dobot_bringup')

    default_rviz_config = os.path.join(
        sim_pkg_share, 'rviz', 'bolt_picking.rviz'
    )

    camera_name_arg = DeclareLaunchArgument(
        'camera_name',
        default_value='camera',
        description='RealSense ドライバ側の camera_name（<camera_name>_link として接続）',
    )
    camera_x_arg = DeclareLaunchArgument(
        'camera_x_m',
        default_value='0.108',
        description='magician_link_4 基準のカメラ筐体前面中心 X 位置 [m]',
    )
    camera_y_arg = DeclareLaunchArgument(
        'camera_y_m',
        default_value='0.0',
        description='magician_link_4 基準のカメラ筐体前面中心 Y 位置 [m]',
    )
    camera_z_arg = DeclareLaunchArgument(
        'camera_z_m',
        default_value='-0.015',
        description='magician_link_4 基準のカメラ筐体前面中心 Z 位置 [m]',
    )
    camera_pitch_arg = DeclareLaunchArgument(
        'camera_pitch_rad',
        default_value='0.490',
        description='カメラ筐体のピッチ角 [rad]（真下から 2 指ハンド先端方向への傾き）',
    )
    camera_depth_offset_x_arg = DeclareLaunchArgument(
        'camera_depth_offset_x_m',
        default_value='0.0',
        description='カメラ筐体前面中心から D435 Depth/Left IR 原点までの X オフセット [m]',
    )
    camera_depth_offset_y_arg = DeclareLaunchArgument(
        'camera_depth_offset_y_m',
        default_value='0.0175',
        description='カメラ筐体前面中心から D435 Depth/Left IR 原点までの Y オフセット [m]',
    )
    camera_depth_offset_z_arg = DeclareLaunchArgument(
        'camera_depth_offset_z_m',
        default_value='0.0042',
        description='カメラ筐体前面中心から D435 Depth/Left IR 原点までの Z オフセット [m]',
    )
    use_rviz_arg = DeclareLaunchArgument(
        'use_rviz',
        default_value='false',
        choices=['true', 'false'],
        description='RViz2 可視化ウィンドウを同時に起動するか',
    )
    rviz_config_arg = DeclareLaunchArgument(
        'rviz_config',
        default_value=default_rviz_config,
        description='RViz2 起動時に読み込む設定ファイル (.rviz) のパス',
    )

    control_system_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                dobot_bringup_share,
                'dobot_magician_control_system.launch.py',
            )
        ),
    )

    real_tf_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(sim_pkg_share, 'launch', 'dobot_real_tf.launch.py')
        ),
        launch_arguments={
            'use_sim_time': 'false',
            'use_mimic': 'true',
            'use_realsense_driver': 'true',
            'camera_name': LaunchConfiguration('camera_name'),
            'camera_x_m': LaunchConfiguration('camera_x_m'),
            'camera_y_m': LaunchConfiguration('camera_y_m'),
            'camera_z_m': LaunchConfiguration('camera_z_m'),
            'camera_pitch_rad': LaunchConfiguration('camera_pitch_rad'),
            'camera_depth_offset_x_m': LaunchConfiguration('camera_depth_offset_x_m'),
            'camera_depth_offset_y_m': LaunchConfiguration('camera_depth_offset_y_m'),
            'camera_depth_offset_z_m': LaunchConfiguration('camera_depth_offset_z_m'),
        }.items(),
    )

    rviz_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(sim_pkg_share, 'launch', 'rviz.launch.py')
        ),
        condition=IfCondition(LaunchConfiguration('use_rviz')),
        launch_arguments={
            'use_sim_time': 'false',
            'rviz_config': LaunchConfiguration('rviz_config'),
            'launch_robot_description': 'false',
            'use_joint_state_publisher_gui': 'false',
        }.items(),
    )

    return LaunchDescription([
        camera_name_arg,
        camera_x_arg,
        camera_y_arg,
        camera_z_arg,
        camera_pitch_arg,
        camera_depth_offset_x_arg,
        camera_depth_offset_y_arg,
        camera_depth_offset_z_arg,
        use_rviz_arg,
        rviz_config_arg,
        control_system_launch,
        real_tf_launch,
        rviz_launch,
    ])
