#pragma once

#include <opencv2/core.hpp>

#include <string>
#include <vector>

namespace package_vision
{

struct HsvDisambiguationConfig
{
    bool enable = true;

    // Red HSV wrap-around ranges in OpenCV [0..180]: [0..red_h1_max] U [red_h2_min..180]
    int red_h1_max = 10;
    int red_h2_min = 165;
    int red_s_min = 70;
    int red_v_min = 50;

    // Blue HSV range in OpenCV [0..180]: [blue_h_min..blue_h_max]
    int blue_h_min = 95;
    int blue_h_max = 130;
    int blue_s_min = 70;
    int blue_v_min = 50;

    // Color proportion thresholds inside object segmentation mask (VR-03)
    float sky_min_red_ratio = 0.15f;
    float sky_min_blue_ratio = 0.15f;
    float earth_min_primary_ratio = 0.30f;
    float earth_max_opposite_ratio = 0.08f;

    // Minimum mask pixels required for HSV relabeling; smaller/empty mask keeps original YOLO label.
    int min_mask_pixels = 20;

    // Cross-class containment & overlap suppression thresholds (VR-04)
    float containment_ios_threshold = 0.60f;
    float cross_class_iou_threshold = 0.55f;
};

struct BlockCandidate
{
    cv::Rect box;
    cv::Mat mask;
    int class_id = -1;
    std::string class_name;
    float confidence = 0.0f;

    // Diagnostics filled by HsvDisambiguator::refine()
    int original_class_id = -1;
    std::string original_class_name;
    float red_ratio = 0.0f;
    float blue_ratio = 0.0f;
    int mask_pixels = 0;
    bool hsv_verified = false;
    bool relabeled = false;
};

struct BlockClassMap
{
    int blue_id = -1;
    int red_id = -1;
    int sky_id = -1;

    bool valid() const { return blue_id >= 0 || red_id >= 0 || sky_id >= 0; }
};

struct TransferAreaConfig
{
    bool enable = false;
    double downscale_factor = 0.5;
    int yellow_h_min = 18;
    int yellow_h_max = 35;
    int yellow_s_min = 80;
    int yellow_v_min = 70;
    float min_area_ratio = 0.02f;
};

struct TransferAreaResult
{
    bool detected = false;
    cv::Rect bbox;
    cv::Point2f centroid{0.0f, 0.0f};
    float area_ratio = 0.0f;
    std::vector<cv::Point> contour;
};

// Resolves class IDs for blue earth block, red earth block, and sky block from metadata names.
BlockClassMap resolve_block_classes(const std::vector<std::string> &class_names);

// Computes IoU, Intersection-over-Smaller-Area (IoS), and containment of `inner` inside `outer`.
float box_iou(const cv::Rect &a, const cv::Rect &b);
float box_ios(const cv::Rect &a, const cv::Rect &b);
float box_containment(const cv::Rect &outer, const cv::Rect &inner);

class HsvDisambiguator
{
public:
    explicit HsvDisambiguator(const HsvDisambiguationConfig &config = HsvDisambiguationConfig{});

    void set_config(const HsvDisambiguationConfig &config) { config_ = config; }
    const HsvDisambiguationConfig &config() const { return config_; }

    // Refines class labels using per-mask HSV ratios and suppresses cross-class duplicates.
    void refine(
        const cv::Mat &frame_bgr,
        std::vector<BlockCandidate> &candidates,
        const std::vector<std::string> &class_names
    );

private:
    HsvDisambiguationConfig config_;

    // Reusable per-ROI scratch buffers to minimize heap allocations on NUC i3.
    cv::Mat hsv_roi_;
    cv::Mat red1_;
    cv::Mat red2_;
    cv::Mat red_mask_;
    cv::Mat blue_mask_;
};

class TransferAreaDetector
{
public:
    explicit TransferAreaDetector(const TransferAreaConfig &config = TransferAreaConfig{});

    void set_config(const TransferAreaConfig &config) { config_ = config; }
    const TransferAreaConfig &config() const { return config_; }

    TransferAreaResult detect(const cv::Mat &frame_bgr);

    static bool is_block_in_transfer_area(
        const cv::Rect &block_box,
        const TransferAreaResult &area
    );

private:
    TransferAreaConfig config_;
    cv::Mat morph_kernel_;

    cv::Mat small_bgr_;
    cv::Mat small_hsv_;
    cv::Mat yellow_mask_;
};

}  // namespace package_vision
