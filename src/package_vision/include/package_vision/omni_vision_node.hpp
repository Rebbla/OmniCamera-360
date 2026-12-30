#pragma once

#include "package_vision/hsv_disambiguation.hpp"
#include "package_vision/msg/block_detection_array.hpp"
#include "package_vision/msg/transfer_area.hpp"
#include "package_vision/predictor.hpp"
#include "package_vision/vision_utils.hpp"

#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/string.hpp>

#include <chrono>
#include <memory>
#include <string>

namespace package_vision
{

class OmniVisionNode : public rclcpp::Node
{
public:
    explicit OmniVisionNode(const rclcpp::NodeOptions &options = rclcpp::NodeOptions());

private:
    void image_callback(const sensor_msgs::msg::Image::ConstSharedPtr &msg);
    void watchdog_callback();
    void publish_diagnostics(
        uint8_t level,
        const std::string &state,
        const std::string &message,
        double ms_since_last_frame
    );

    // Core processing pipeline
    std::unique_ptr<Predictor> predictor_;
    HsvDisambiguator hsv_disambiguator_;
    TransferAreaDetector transfer_area_detector_;
    FpsCalculator fps_calculator_;

    // ROS interfaces
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
    rclcpp::Publisher<package_vision::msg::BlockDetectionArray>::SharedPtr detections_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr detections_json_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr debug_pub_;
    rclcpp::Publisher<package_vision::msg::TransferArea>::SharedPtr transfer_area_pub_;
    rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diagnostics_pub_;
    rclcpp::TimerBase::SharedPtr watchdog_timer_;

    // Configuration
    std::string image_topic_;
    std::string detections_topic_;
    std::string detections_json_topic_;
    std::string debug_image_topic_;
    std::string transfer_area_topic_;
    bool publish_debug_ = true;
    bool publish_json_ = true;
    bool transfer_area_enabled_ = false;
    double input_timeout_ms_ = 1000.0;

    // Stream health & telemetry state
    bool has_received_frame_ = false;
    bool stream_stalled_ = false;
    std::chrono::steady_clock::time_point last_frame_steady_;
    std_msgs::msg::Header last_frame_header_;
    int last_frame_width_ = 0;
    int last_frame_height_ = 0;
    size_t last_detection_count_ = 0;
    double last_latency_ms_ = 0.0;
};

}  // namespace package_vision
