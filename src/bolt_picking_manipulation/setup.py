from glob import glob
import os

from setuptools import find_packages, setup


package_name = 'bolt_picking_manipulation'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='bolt_picking',
    maintainer_email='maintainer@example.com',
    description='カメラ画像からロボット座標へ変換してボルトをピッキングするパッケージ',
    license='Apache-2.0',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'grasp_pose_estimator = '
            'bolt_picking_manipulation.grasp_pose_estimator_node:main',
            'pick_executor = bolt_picking_manipulation.pick_executor_node:main',
            'camera_tf_publisher = bolt_picking_manipulation.camera_tf_publisher_node:main',
            'camera_extrinsic_calibration = '
            'bolt_picking_manipulation.camera_extrinsic_calibration_node:main',
        ],
    },
)
