"""実機用に、カメラ TF 配信ノードと把持姿勢推定ノードを起動する Launch ファイル."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    """校正済みのカメラ取付姿勢と実機用パラメータで 2 ノードを起動する."""
    config_dir = os.path.join(get_package_share_directory('bolt_picking_manipulation'), 'config')
    camera_tf_file_arg = DeclareLaunchArgument(
        'camera_tf_file',
        default_value=os.path.join(config_dir, 'camera_tf_real.yaml'),
        description='カメラ取付姿勢 YAML（camera_extrinsic_calibration の出力）',
    )
    params_file_arg = DeclareLaunchArgument(
        'params_file',
        default_value=os.path.join(config_dir, 'grasp_pose_estimator_real.yaml'),
        description='把持姿勢推定パラメータ YAML ファイルのパス',
    )
    camera_tf_node = Node(
        package='bolt_picking_manipulation',
        executable='camera_tf_publisher',
        name='camera_tf_publisher',
        output='screen',
        parameters=[LaunchConfiguration('camera_tf_file'), {'use_sim_time': False}],
    )
    estimator_node = Node(
        package='bolt_picking_manipulation',
        executable='grasp_pose_estimator',
        name='grasp_pose_estimator',
        output='screen',
        parameters=[LaunchConfiguration('params_file'), {'use_sim_time': False}],
    )
    return LaunchDescription([
        camera_tf_file_arg, params_file_arg, camera_tf_node, estimator_node,
    ])
