from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'bolt_picking_control'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='bolt_picking',
    maintainer_email='maintainer@example.com',
    description='ボルトピッキングロボットのピッキング制御パッケージ',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'bolt_picker = bolt_picking_control.bolt_picker_node:main',
            'move_to_capture = bolt_picking_control.capture_pose_mover_node:main',
        ],
    },
)
