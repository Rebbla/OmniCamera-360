#include "package_vision/omni_vision_node.hpp"

#include <rclcpp/rclcpp.hpp>

#include <exception>
#include <iostream>
#include <memory>

int main(int argc, char *argv[])
{
    rclcpp::init(argc, argv);

    int exit_code = 0;
    try
    {
        auto node = std::make_shared<package_vision::OmniVisionNode>();
        rclcpp::spin(node);
    }
    catch (const std::exception &e)
    {
        std::cerr << "[ERROR] package_vision startup/runtime failure: " << e.what() << std::endl;
        exit_code = 1;
    }

    if (rclcpp::ok())
    {
        rclcpp::shutdown();
    }
    return exit_code;
}
