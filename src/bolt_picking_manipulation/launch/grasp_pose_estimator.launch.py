"""把持姿勢推定ノードを起動する Launch ファイル."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    """設定 YAML と use_sim_time 引数を用いて grasp_pose_estimator ノードを起動する."""
    pkg_share = get_package_share_directory('bolt_picking_manipulation')
    params_file_arg = DeclareLaunchArgument(
        'params_file',
        default_value=os.path.join(pkg_share, 'config', 'grasp_pose_estimator.yaml'),
        description='把持姿勢推定パラメータ YAML ファイルのパス',
    )
    use_sim_time_arg = DeclareLaunchArgument(
        'use_sim_time',
        default_value='true',
        choices=['true', 'false'],
        description='シミュレーション時刻 (/clock) を使用するか',
    )
    estimator_node = Node(
        package='bolt_picking_manipulation',
        executable='grasp_pose_estimator',
        name='grasp_pose_estimator',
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
    return LaunchDescription([params_file_arg, use_sim_time_arg, estimator_node])
