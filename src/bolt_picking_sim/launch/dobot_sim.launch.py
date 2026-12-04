"""オンハンドカメラ付き Dobot Magician を Gazebo にスポーンする Launch ファイル."""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    SetEnvironmentVariable,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    Command,
    LaunchConfiguration,
    PythonExpression,
)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _build_gz_resource_path() -> str:
    """Gazebo が package://dobot_description 等を解決できるようリソースパスを構築する."""
    dobot_share_parent = str(
        Path(get_package_share_directory('dobot_description')).parent
    )
    sim_share_parent = str(
        Path(get_package_share_directory('bolt_picking_sim')).parent
    )
    paths = [dobot_share_parent, sim_share_parent]
    existing_path = os.environ.get('GZ_SIM_RESOURCE_PATH', '')
    if existing_path:
        paths.append(existing_path)
    return os.pathsep.join(paths)


def generate_launch_description() -> LaunchDescription:
    """Gazebo 起動・Dobot スポーン・TF/カメラブリッジの LaunchDescription を生成する."""
    sim_pkg_share = get_package_share_directory('bolt_picking_sim')
    ros_gz_sim_share = get_package_share_directory('ros_gz_sim')

    default_xacro_path = os.path.join(
        sim_pkg_share, 'urdf', 'dobot_magician_camera.urdf.xacro'
    )
    default_world_path = os.path.join(
        sim_pkg_share, 'worlds', 'bolt_picking.sdf'
    )
    default_bridge_config = os.path.join(
        sim_pkg_share, 'config', 'sim_bridge.yaml'
    )
    default_controller_config = os.path.join(
        sim_pkg_share, 'config', 'dobot_sim_controller.yaml'
    )
    default_spawner_config = os.path.join(
        sim_pkg_share, 'config', 'bolt_spawner.yaml'
    )
    default_gui_config = os.path.join(
        sim_pkg_share, 'config', 'gz_sim_gui.config'
    )

    headless_arg = DeclareLaunchArgument(
        'headless',
        default_value='false',
        choices=['true', 'false'],
        description='true の場合は GUI なしのサーバーモードで Gazebo を起動する',
    )
    use_sim_time_arg = DeclareLaunchArgument(
        'use_sim_time',
        default_value='true',
        choices=['true', 'false'],
        description='シミュレーション時刻 (/clock) を使用するかどうか',
    )
    world_arg = DeclareLaunchArgument(
        'world',
        default_value=default_world_path,
        description='読み込む Gazebo SDF ワールドファイルのパス',
    )
    gui_config_arg = DeclareLaunchArgument(
        'gui_config',
        default_value=default_gui_config,
        description='Gazebo GUI の設定ファイル（初期カメラ視点など）のパス',
    )
    spawn_x_arg = DeclareLaunchArgument(
        'x_m',
        default_value='0.0',
        description='ロボットのスポーン X 座標 [m]',
    )
    spawn_y_arg = DeclareLaunchArgument(
        'y_m',
        default_value='0.0',
        description='ロボットのスポーン Y 座標 [m]',
    )
    spawn_z_arg = DeclareLaunchArgument(
        'z_m',
        default_value='0.0',
        description='ロボットのスポーン Z 座標 [m]（底面基準）',
    )
    spawn_yaw_arg = DeclareLaunchArgument(
        'yaw_rad',
        default_value='0.0',
        description='ロボットのスポーン Yaw 角 [rad]',
    )
    spawn_bolts_arg = DeclareLaunchArgument(
        'spawn_bolts',
        default_value='true',
        choices=['true', 'false'],
        description='起動時にボルトケースおよびランダムボルト 5 本を自動スポーンするか',
    )
    bolt_seed_arg = DeclareLaunchArgument(
        'bolt_seed',
        default_value='-1',
        description='ランダムボルト生成の乱数シード（-1 で毎回ランダム）',
    )
    spawner_config_arg = DeclareLaunchArgument(
        'spawner_config',
        default_value=default_spawner_config,
        description='ボルトケース・ボルトのスポーン設定 YAML（把持用は bolt_spawner_pick.yaml）',
    )

    set_gz_resource_path = SetEnvironmentVariable(
        name='GZ_SIM_RESOURCE_PATH',
        value=_build_gz_resource_path(),
    )

    gz_args = PythonExpression([
        "'-s -r --headless-rendering ' if '",
        LaunchConfiguration('headless'),
        "' == 'true' else '-r --gui-config ' + '",
        LaunchConfiguration('gui_config'),
        "' + ' '",
    ])

    gz_sim_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(ros_gz_sim_share, 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={
            'gz_args': [gz_args, LaunchConfiguration('world')],
            'on_exit_shutdown': 'true',
        }.items(),
    )

    robot_description = ParameterValue(
        Command(['xacro ', default_xacro_path]),
        value_type=str,
    )

    robot_state_publisher_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': robot_description,
            'use_sim_time': ParameterValue(
                LaunchConfiguration('use_sim_time'), value_type=bool
            ),
        }],
    )

    spawn_dobot_node = Node(
        package='ros_gz_sim',
        executable='create',
        name='spawn_dobot_magician',
        output='screen',
        arguments=[
            '-world', 'bolt_picking_world',
            '-name', 'dobot_magician',
            '-topic', 'robot_description',
            '-x', LaunchConfiguration('x_m'),
            '-y', LaunchConfiguration('y_m'),
            '-z', LaunchConfiguration('z_m'),
            '-Y', LaunchConfiguration('yaw_rad'),
        ],
    )

    ros_gz_bridge_node = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='sim_bridge',
        output='screen',
        parameters=[{
            'config_file': default_bridge_config,
            'use_sim_time': ParameterValue(
                LaunchConfiguration('use_sim_time'), value_type=bool
            ),
        }],
    )

    dobot_sim_controller_node = Node(
        package='bolt_picking_sim',
        executable='dobot_sim_controller',
        name='dobot_sim_controller',
        output='screen',
        parameters=[
            default_controller_config,
            {
                'use_sim_time': ParameterValue(
                    LaunchConfiguration('use_sim_time'), value_type=bool
                ),
            },
        ],
    )

    bolt_spawner_node = Node(
        package='bolt_picking_sim',
        executable='bolt_spawner',
        name='bolt_spawner',
        output='screen',
        condition=IfCondition(LaunchConfiguration('spawn_bolts')),
        parameters=[
            LaunchConfiguration('spawner_config'),
            {
                'use_sim_time': ParameterValue(
                    LaunchConfiguration('use_sim_time'), value_type=bool
                ),
                'random_seed': ParameterValue(
                    LaunchConfiguration('bolt_seed'), value_type=int
                ),
            },
        ],
    )

    return LaunchDescription([
        headless_arg,
        use_sim_time_arg,
        world_arg,
        gui_config_arg,
        spawn_x_arg,
        spawn_y_arg,
        spawn_z_arg,
        spawn_yaw_arg,
        spawn_bolts_arg,
        bolt_seed_arg,
        spawner_config_arg,
        set_gz_resource_path,
        gz_sim_launch,
        robot_state_publisher_node,
        spawn_dobot_node,
        ros_gz_bridge_node,
        dobot_sim_controller_node,
        bolt_spawner_node,
    ])
