#include <gtest/gtest.h>

#include "package_vision/omni_vision_node.hpp"

#include <cv_bridge/cv_bridge.hpp>
#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <opencv2/core.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/string.hpp>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace package_vision
{
namespace
{

class OmniVisionNodeIntegrationTest : public ::testing::Test
{
protected:
    static void SetUpTestSuite()
    {
        if (!rclcpp::ok())
        {
            rclcpp::init(0, nullptr);
        }
    }

    static void TearDownTestSuite()
    {
        if (rclcpp::ok())
        {
            rclcpp::shutdown();
        }
    }
};

sensor_msgs::msg::Image::SharedPtr make_rgb8_image_msg(
    int width,
    int height,
    int32_t stamp_sec,
    uint32_t stamp_nanosec,
    const std::string &frame_id)
{
    cv::Mat img(height, width, CV_8UC3, cv::Scalar(40, 40, 40));
    std_msgs::msg::Header header;
    header.stamp.sec = stamp_sec;
    header.stamp.nanosec = stamp_nanosec;
    header.frame_id = frame_id;
    return cv_bridge::CvImage(header, sensor_msgs::image_encodings::RGB8, img).toImageMsg();
}

TEST_F(OmniVisionNodeIntegrationTest, PublishesEmptyDetectionListAndRecoversAfterDisconnect)
{
    rclcpp::NodeOptions opts;
    opts.parameter_overrides({
        rclcpp::Parameter("model_path", std::string(TEST_MODEL_PATH)),
        rclcpp::Parameter("metadata_path", std::string(TEST_METADATA_PATH)),
        rclcpp::Parameter("image_topic", std::string("/test_omni/image_raw")),
        rclcpp::Parameter("detections_topic", std::string("/test_omni/detections")),
        rclcpp::Parameter("detections_json_topic", std::string("/test_omni/detections_json")),
        rclcpp::Parameter("debug_image_topic", std::string("/test_omni/debug_image")),
        rclcpp::Parameter("image_qos", std::string("reliable")),
        rclcpp::Parameter("publish_debug", true),
        rclcpp::Parameter("publish_json", true),
        rclcpp::Parameter("input_timeout_ms", 300.0),
        rclcpp::Parameter("diagnostics_period_ms", 100.0)
    });

    auto vision_node = std::make_shared<OmniVisionNode>(opts);
    auto harness = std::make_shared<rclcpp::Node>("omni_test_harness");

    std::mutex mtx;
    std::vector<package_vision::msg::BlockDetectionArray> received_dets;
    std::vector<std::string> received_jsons;
    std::atomic<int> debug_img_count{0};
    std::atomic<bool> saw_stalled_error{false};
    std::atomic<bool> saw_recovered_ok{false};

    auto img_pub = harness->create_publisher<sensor_msgs::msg::Image>(
        "/test_omni/image_raw", rclcpp::QoS(10).reliable());

    auto det_sub = harness->create_subscription<package_vision::msg::BlockDetectionArray>(
        "/test_omni/detections",
        10,
        [&](const package_vision::msg::BlockDetectionArray::SharedPtr msg) {
            std::lock_guard<std::mutex> lk(mtx);
            received_dets.push_back(*msg);
        });

    auto json_sub = harness->create_subscription<std_msgs::msg::String>(
        "/test_omni/detections_json",
        10,
        [&](const std_msgs::msg::String::SharedPtr msg) {
            std::lock_guard<std::mutex> lk(mtx);
            received_jsons.push_back(msg->data);
        });

    auto dbg_sub = harness->create_subscription<sensor_msgs::msg::Image>(
        "/test_omni/debug_image",
        10,
        [&](const sensor_msgs::msg::Image::SharedPtr) {
            debug_img_count.fetch_add(1);
        });

    auto diag_sub = harness->create_subscription<diagnostic_msgs::msg::DiagnosticArray>(
        "/diagnostics",
        10,
        [&](const diagnostic_msgs::msg::DiagnosticArray::SharedPtr msg) {
            for (const auto &st : msg->status)
            {
                if (st.name != "package_vision/omni_vision_node")
                {
                    continue;
                }
                if (st.level == diagnostic_msgs::msg::DiagnosticStatus::ERROR)
                {
                    saw_stalled_error.store(true);
                }
                else if (saw_stalled_error.load() &&
                         st.level == diagnostic_msgs::msg::DiagnosticStatus::OK)
                {
                    saw_recovered_ok.store(true);
                }
            }
        });

    rclcpp::executors::SingleThreadedExecutor exec;
    exec.add_node(vision_node);
    exec.add_node(harness);

    auto spin_for = [&](int ms) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
        while (std::chrono::steady_clock::now() < deadline)
        {
            exec.spin_some(std::chrono::milliseconds(10));
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    };

    // Wait for DDS discovery
    spin_for(200);

    // 1. Publish blank RGB8 frame with stamp T1 -> expect empty detection list with matching header
    img_pub->publish(*make_rgb8_image_msg(640, 480, 1000, 123456789u, "omni_cam"));
    spin_for(500);

    {
        std::lock_guard<std::mutex> lk(mtx);
        ASSERT_EQ(received_dets.size(), 1u);
        EXPECT_EQ(received_dets[0].header.stamp.sec, 1000);
        EXPECT_EQ(received_dets[0].header.stamp.nanosec, 123456789u);
        EXPECT_EQ(received_dets[0].header.frame_id, "omni_cam");
        EXPECT_EQ(received_dets[0].image_width, 640u);
        EXPECT_EQ(received_dets[0].image_height, 480u);
        EXPECT_TRUE(received_dets[0].detections.empty());
        ASSERT_EQ(received_jsons.size(), 1u);
        EXPECT_NE(received_jsons[0].find("\"detections\":[]"), std::string::npos);
    }
    EXPECT_GE(debug_img_count.load(), 1);

    // 2. Simulate camera disconnect (> 300ms timeout): expect ERROR diagnostic & NO new detections
    spin_for(500);
    EXPECT_TRUE(saw_stalled_error.load());
    {
        std::lock_guard<std::mutex> lk(mtx);
        EXPECT_EQ(received_dets.size(), 1u);
    }

    // 3. Reconnect camera with stamp T2: expect detection resumption & OK diagnostic recovery
    img_pub->publish(*make_rgb8_image_msg(640, 480, 2000, 987654321u, "omni_cam"));
    spin_for(500);

    EXPECT_TRUE(saw_recovered_ok.load());
    {
        std::lock_guard<std::mutex> lk(mtx);
        ASSERT_EQ(received_dets.size(), 2u);
        EXPECT_EQ(received_dets[1].header.stamp.sec, 2000);
        EXPECT_EQ(received_dets[1].header.stamp.nanosec, 987654321u);
    }

    exec.remove_node(harness);
    exec.remove_node(vision_node);
}

TEST_F(OmniVisionNodeIntegrationTest, FailsStartupCleanlyWhenMetadataMismatches)
{
    const auto bad_meta = std::filesystem::temp_directory_path() / "pv_node_bad_meta.yaml";
    {
        std::ofstream ofs(bad_meta);
        ofs << "task: detect\n"
            << "names:\n"
            << "  0: wrong\n";
    }

    rclcpp::NodeOptions opts;
    opts.parameter_overrides({
        rclcpp::Parameter("model_path", std::string(TEST_MODEL_PATH)),
        rclcpp::Parameter("metadata_path", bad_meta.string())
    });

    EXPECT_THROW((void)std::make_shared<OmniVisionNode>(opts), std::runtime_error);
    std::filesystem::remove(bad_meta);
}

}  // namespace
}  // namespace package_vision
