import os
import shutil

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _has_nvidia_gpu_backend() -> bool:
    return shutil.which("nvidia-smi") is not None and os.path.exists("/dev/nvidia0")


def _build_node(context):
    backend = LaunchConfiguration("backend").perform(context).strip().lower()
    config_file = LaunchConfiguration("config_file").perform(context)
    image_topic = LaunchConfiguration("image_topic").perform(context)
    model_path = LaunchConfiguration("model_path").perform(context)
    device = LaunchConfiguration("device").perform(context)
    publish_debug = LaunchConfiguration("publish_debug").perform(context)
    enable_transfer_area = LaunchConfiguration("enable_transfer_area").perform(context)
    target_class = LaunchConfiguration("target_class").perform(context)
    legacy_v1_mode = LaunchConfiguration("legacy_v1_mode").perform(context)

    if backend == "auto":
        use_gpu = _has_nvidia_gpu_backend()
    elif backend == "gpu":
        use_gpu = True
    elif backend == "openvino":
        use_gpu = False
    else:
        raise RuntimeError(f"Unknown backend '{backend}'. Expected 'auto', 'gpu', or 'openvino'.")

    overrides = {"config_file": config_file}
    if image_topic:
        overrides["image_topic"] = image_topic
    if model_path:
        overrides["model_path"] = model_path
    if device and not use_gpu:
        overrides["device"] = device
    if publish_debug:
        overrides["publish_debug"] = publish_debug.lower() in ("true", "1", "yes")
    if enable_transfer_area:
        overrides["transfer_area.enable"] = enable_transfer_area.lower() in ("true", "1", "yes")
    if target_class and use_gpu:
        overrides["lock.target_class"] = target_class
    if legacy_v1_mode and use_gpu:
        overrides["legacy_v1_mode"] = legacy_v1_mode.lower() in ("true", "1", "yes")

    executable = "omni_vision_gpu_node.py" if use_gpu else "omni_vision_node"

    return [
        Node(
            package="package_vision",
            executable=executable,
            name="omni_vision_node",
            output="screen",
            parameters=[config_file, overrides],
        )
    ]


def generate_launch_description():
    pkg_share = get_package_share_directory("package_vision")
    default_config = os.path.join(pkg_share, "config", "omni_vision.yaml")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "backend",
                default_value="auto",
                description="Inference backend: 'auto' (NVIDIA GPU if available else OpenVINO), 'gpu', or 'openvino'.",
            ),
            DeclareLaunchArgument(
                "config_file",
                default_value=default_config,
                description="Path to omni_vision YAML parameter file.",
            ),
            DeclareLaunchArgument(
                "image_topic",
                default_value="",
                description="Optional override for input sensor_msgs/Image topic (YAML default: /omni/image_raw).",
            ),
            DeclareLaunchArgument(
                "model_path",
                default_value="",
                description="Optional override path to model (.pt/.engine for gpu, .xml for openvino).",
            ),
            DeclareLaunchArgument(
                "device",
                default_value="",
                description="Optional OpenVINO device override (e.g. AUTO:GPU,CPU, GPU, CPU).",
            ),
            DeclareLaunchArgument(
                "publish_debug",
                default_value="",
                description="Optional override ('true'/'false') for /omni/debug_image overlay publication.",
            ),
            DeclareLaunchArgument(
                "enable_transfer_area",
                default_value="",
                description="Optional override ('true'/'false') for VR-06 yellow Transfer Area detection.",
            ),
            DeclareLaunchArgument(
                "target_class",
                default_value="",
                description="Optional target lock class filter ('all', 'eart_block_biru', 'eart_block_merah', 'skyblock').",
            ),
            DeclareLaunchArgument(
                "legacy_v1_mode",
                default_value="",
                description="Optional ('true'/'false') to revert GPU node to stateless v1 behavior.",
            ),
            OpaqueFunction(function=_build_node),
        ]
    )
