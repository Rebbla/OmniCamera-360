#include <gtest/gtest.h>

#include "package_vision/vision_utils.hpp"

#include <opencv2/imgproc.hpp>

#include <string>
#include <vector>

namespace package_vision
{
namespace
{

TEST(VisionUtilsTest, MaskCentroidMatchesMaskCenterOfMass)
{
    const cv::Size frame_sz(640, 480);
    const cv::Rect box(100, 100, 100, 100);
    cv::Mat mask = cv::Mat::zeros(frame_sz, CV_8UC1);
    // Asymmetric mask occupying only the top-left quadrant of the box: [100..150, 100..150)
    cv::rectangle(mask, cv::Rect(100, 100, 50, 50), cv::Scalar(255), cv::FILLED);

    const CentroidResult res = compute_centroid(mask, box, frame_sz);
    EXPECT_EQ(res.source, "mask");
    EXPECT_EQ(res.mask_pixels, 2500);
    EXPECT_NEAR(res.u_px, 124.5f, 1.0f);
    EXPECT_NEAR(res.v_px, 124.5f, 1.0f);
}

TEST(VisionUtilsTest, EmptyMaskFallsBackToBboxCenter)
{
    const cv::Size frame_sz(640, 480);
    const cv::Rect box(380, 180, 80, 70);
    cv::Mat empty_mask;

    const CentroidResult res1 = compute_centroid(empty_mask, box, frame_sz);
    EXPECT_EQ(res1.source, "bbox");
    EXPECT_EQ(res1.mask_pixels, 0);
    EXPECT_FLOAT_EQ(res1.u_px, 420.0f);
    EXPECT_FLOAT_EQ(res1.v_px, 215.0f);

    // Zeroed mask of matching size should also fall back to bbox
    cv::Mat zero_mask = cv::Mat::zeros(frame_sz, CV_8UC1);
    const CentroidResult res2 = compute_centroid(zero_mask, box, frame_sz);
    EXPECT_EQ(res2.source, "bbox");
    EXPECT_FLOAT_EQ(res2.u_px, 420.0f);
    EXPECT_FLOAT_EQ(res2.v_px, 215.0f);
}

TEST(VisionUtilsTest, JsonFormatMatchesPrdContract)
{
    BlockObservation obs;
    obs.class_id = 1;
    obs.class_name = "eart_block_merah";
    obs.original_class_id = 2;
    obs.original_class_name = "skyblock";
    obs.confidence = 0.87f;
    obs.bbox_px = cv::Rect(380, 180, 80, 70);
    obs.u_px = 420.0f;
    obs.v_px = 215.0f;
    obs.centroid_source = "mask";
    obs.red_ratio = 0.85f;
    obs.blue_ratio = 0.02f;
    obs.relabeled = true;

    const std::string json =
        format_detections_json(100, 250000000u, "omni_camera_link", 640, 480, {obs});

    EXPECT_NE(json.find("\"sec\":100"), std::string::npos);
    EXPECT_NE(json.find("\"nanosec\":250000000"), std::string::npos);
    EXPECT_NE(json.find("\"frame_id\":\"omni_camera_link\""), std::string::npos);
    EXPECT_NE(json.find("\"class_id\":1"), std::string::npos);
    EXPECT_NE(json.find("\"class_name\":\"eart_block_merah\""), std::string::npos);
    EXPECT_NE(json.find("\"original_class_id\":2"), std::string::npos);
    EXPECT_NE(json.find("\"bbox_px\":{\"x\":380,\"y\":180,\"width\":80,\"height\":70}"), std::string::npos);
    EXPECT_NE(json.find("\"u_px\":420.00"), std::string::npos);
    EXPECT_NE(json.find("\"v_px\":215.00"), std::string::npos);
    EXPECT_NE(json.find("\"centroid_source\":\"mask\""), std::string::npos);

    const std::string empty_json =
        format_detections_json(101, 0u, "omni_camera_link", 640, 480, {});
    EXPECT_NE(empty_json.find("\"detections\":[]"), std::string::npos);
}

TEST(VisionUtilsTest, DebugOverlayDrawsWithoutError)
{
    cv::Mat canvas(480, 640, CV_8UC3, cv::Scalar(20, 20, 20));
    BlockObservation obs;
    obs.class_id = 1;
    obs.class_name = "eart_block_merah";
    obs.original_class_id = 2;
    obs.original_class_name = "skyblock";
    obs.confidence = 0.87f;
    obs.bbox_px = cv::Rect(100, 100, 80, 80);
    obs.u_px = 140.0f;
    obs.v_px = 140.0f;
    obs.centroid_source = "mask";
    obs.red_ratio = 0.80f;
    obs.blue_ratio = 0.01f;
    obs.relabeled = true;
    obs.mask = cv::Mat::zeros(canvas.size(), CV_8UC1);
    cv::rectangle(obs.mask, obs.bbox_px, cv::Scalar(255), cv::FILLED);

    TransferAreaResult ta;
    EXPECT_NO_THROW(draw_debug_overlay(canvas, {obs}, ta, 15.0, 42.5));
}

}  // namespace
}  // namespace package_vision
