"""撮影姿勢へ一度だけ移動する Launch ファイル."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    """撮影姿勢パラメータを読み込み、単発移動ノードを起動する."""
    control_pkg_share = get_package_share_directory('bolt_picking_control')
    default_params_file = os.path.join(
        control_pkg_share, 'config', 'bolt_picker_params.yaml'
    )

    params_file_arg = DeclareLaunchArgument(
        'params_file',
        default_value=default_params_file,
        description='撮影姿勢を含むピッキング制御パラメータ YAML のパス',
    )
    use_sim_time_arg = DeclareLaunchArgument(
        'use_sim_time',
        default_value='false',
        choices=['true', 'false'],
        description='シミュレーション時刻 (/clock) を使用するか',
    )

    mover_node = Node(
        package='bolt_picking_control',
        executable='move_to_capture',
        name='bolt_picker',
        output='screen',
        parameters=[
            LaunchConfiguration('params_file'),
            {
                'use_sim_time': ParameterValue(
                    LaunchConfiguration('use_sim_time'), value_type=bool
                ),
            },
        ],
    )

    return LaunchDescription([
        params_file_arg,
        use_sim_time_arg,
        mover_node,
    ])
