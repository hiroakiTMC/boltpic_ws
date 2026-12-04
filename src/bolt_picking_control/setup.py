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
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='bolt_picking',
    maintainer_email='maintainer@example.com',
    description='画像を用いたボルト位置合わせの制御パッケージ',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'visual_alignment = bolt_picking_control.visual_alignment_node:main',
        ],
    },
)
