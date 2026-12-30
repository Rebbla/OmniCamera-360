#pragma once

#include "package_vision/hsv_disambiguation.hpp"

#include <opencv2/core.hpp>

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace package_vision
{

struct CentroidResult
{
    float u_px = 0.0f;
    float v_px = 0.0f;
    std::string source = "bbox";  // "mask" or "bbox"
    int mask_pixels = 0;
};

struct BlockObservation
{
    int class_id = -1;
    std::string class_name;
    int original_class_id = -1;
    std::string original_class_name;
    float confidence = 0.0f;
    cv::Rect bbox_px;
    float u_px = 0.0f;
    float v_px = 0.0f;
    std::string centroid_source = "bbox";
    float red_ratio = 0.0f;
    float blue_ratio = 0.0f;
    bool relabeled = false;
    cv::Mat mask;
};

class FpsCalculator
{
public:
    explicit FpsCalculator(double alpha = 0.9);
    double update();
    double value() const { return fps_; }

private:
    double alpha_;
    double fps_;
    bool initialized_;
    std::chrono::steady_clock::time_point last_time_;
};

// Computes object centroid from binary segmentation mask inside box.
// Falls back to bounding box center with source="bbox" when mask is empty.
CentroidResult compute_centroid(
    const cv::Mat &mask,
    const cv::Rect &box,
    const cv::Size &frame_size
);

// Formats per-frame observations as JSON matching the PRD Section 6 schema.
std::string format_detections_json(
    int32_t stamp_sec,
    uint32_t stamp_nanosec,
    const std::string &frame_id,
    int image_width,
    int image_height,
    const std::vector<BlockObservation> &observations
);

// Draws VR-05 debug overlay: mask contours, semi-transparent fill, bounding box,
// centroid marker, initial/final label, red/blue proportions, optional transfer area, and HUD.
void draw_debug_overlay(
    cv::Mat &canvas_bgr,
    const std::vector<BlockObservation> &observations,
    const TransferAreaResult &transfer_area,
    double fps,
    double latency_ms
);

}  // namespace package_vision
