#include "package_vision/hsv_disambiguation.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>

namespace package_vision
{

namespace
{

std::string to_lower_copy(const std::string &s)
{
    std::string out = s;
    std::transform(
        out.begin(),
        out.end(),
        out.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

std::string lookup_name(const std::vector<std::string> &class_names, int id)
{
    if (id >= 0 && static_cast<size_t>(id) < class_names.size())
    {
        return class_names[static_cast<size_t>(id)];
    }
    return "unknown";
}

}  // namespace

BlockClassMap resolve_block_classes(const std::vector<std::string> &class_names)
{
    BlockClassMap map;
    for (size_t i = 0; i < class_names.size(); ++i)
    {
        const std::string name = to_lower_copy(class_names[i]);
        if (name.find("sky") != std::string::npos)
        {
            map.sky_id = static_cast<int>(i);
        }
        else if (name.find("biru") != std::string::npos || name.find("blue") != std::string::npos)
        {
            map.blue_id = static_cast<int>(i);
        }
        else if (name.find("merah") != std::string::npos || name.find("red") != std::string::npos)
        {
            map.red_id = static_cast<int>(i);
        }
    }
    return map;
}

float box_iou(const cv::Rect &a, const cv::Rect &b)
{
    const cv::Rect inter = a & b;
    if (inter.area() <= 0)
    {
        return 0.0f;
    }
    const float inter_area = static_cast<float>(inter.area());
    const float union_area = static_cast<float>(a.area() + b.area()) - inter_area;
    return union_area > 0.0f ? (inter_area / union_area) : 0.0f;
}

float box_ios(const cv::Rect &a, const cv::Rect &b)
{
    const cv::Rect inter = a & b;
    if (inter.area() <= 0)
    {
        return 0.0f;
    }
    const int min_area = std::min(a.area(), b.area());
    return min_area > 0 ? (static_cast<float>(inter.area()) / static_cast<float>(min_area)) : 0.0f;
}

float box_containment(const cv::Rect &outer, const cv::Rect &inner)
{
    if (inner.area() <= 0)
    {
        return 0.0f;
    }
    const cv::Rect inter = outer & inner;
    if (inter.area() <= 0)
    {
        return 0.0f;
    }
    return static_cast<float>(inter.area()) / static_cast<float>(inner.area());
}

HsvDisambiguator::HsvDisambiguator(const HsvDisambiguationConfig &config)
    : config_(config)
{
}

void HsvDisambiguator::refine(
    const cv::Mat &frame_bgr,
    std::vector<BlockCandidate> &candidates,
    const std::vector<std::string> &class_names)
{
    for (auto &c : candidates)
    {
        c.original_class_id = c.class_id;
        c.original_class_name =
            c.class_name.empty() ? lookup_name(class_names, c.class_id) : c.class_name;
        c.class_name = c.original_class_name;
        c.relabeled = false;
        c.hsv_verified = false;
        c.red_ratio = 0.0f;
        c.blue_ratio = 0.0f;
        c.mask_pixels = 0;
    }

    if (!config_.enable || frame_bgr.empty() || candidates.empty())
    {
        return;
    }

    const BlockClassMap cls = resolve_block_classes(class_names);
    if (!cls.valid())
    {
        return;
    }

    const cv::Rect frame_rect(0, 0, frame_bgr.cols, frame_bgr.rows);
    const int min_mask_px = std::max(1, config_.min_mask_pixels);

    // --------------------------------------------------------
    // Stage 1: Per-mask HSV color verification & relabeling (VR-03)
    // --------------------------------------------------------
    for (auto &c : candidates)
    {
        const bool is_block =
            (c.class_id == cls.blue_id || c.class_id == cls.red_id || c.class_id == cls.sky_id);
        if (!is_block)
        {
            continue;
        }

        const cv::Rect roi = c.box & frame_rect;
        if (roi.area() <= 0)
        {
            continue;
        }

        // PRD VR-03 & Section 5:
        // If mask is empty or too small, retain the original YOLO label without relabeling.
        const bool has_valid_mask =
            !c.mask.empty() && c.mask.type() == CV_8UC1 && c.mask.size() == frame_bgr.size();
        if (!has_valid_mask)
        {
            continue;
        }

        const cv::Mat mask_roi = c.mask(roi);
        const int mask_px = cv::countNonZero(mask_roi);
        c.mask_pixels = mask_px;
        if (mask_px < min_mask_px)
        {
            continue;
        }

        // Convert only the bounding-box ROI to HSV for low CPU overhead on Intel NUC i3.
        cv::cvtColor(frame_bgr(roi), hsv_roi_, cv::COLOR_BGR2HSV);

        cv::inRange(
            hsv_roi_,
            cv::Scalar(0, config_.red_s_min, config_.red_v_min),
            cv::Scalar(config_.red_h1_max, 255, 255),
            red1_);
        cv::inRange(
            hsv_roi_,
            cv::Scalar(config_.red_h2_min, config_.red_s_min, config_.red_v_min),
            cv::Scalar(180, 255, 255),
            red2_);
        cv::bitwise_or(red1_, red2_, red_mask_);
        cv::bitwise_and(red_mask_, mask_roi, red_mask_);

        cv::inRange(
            hsv_roi_,
            cv::Scalar(config_.blue_h_min, config_.blue_s_min, config_.blue_v_min),
            cv::Scalar(config_.blue_h_max, 255, 255),
            blue_mask_);
        cv::bitwise_and(blue_mask_, mask_roi, blue_mask_);

        c.red_ratio = static_cast<float>(cv::countNonZero(red_mask_)) / static_cast<float>(mask_px);
        c.blue_ratio = static_cast<float>(cv::countNonZero(blue_mask_)) / static_cast<float>(mask_px);
        c.hsv_verified = true;

        int new_class = c.class_id;
        if (cls.sky_id >= 0 &&
            c.red_ratio >= config_.sky_min_red_ratio &&
            c.blue_ratio >= config_.sky_min_blue_ratio)
        {
            new_class = cls.sky_id;
        }
        else if (cls.blue_id >= 0 &&
                 c.blue_ratio >= config_.earth_min_primary_ratio &&
                 c.red_ratio < config_.earth_max_opposite_ratio)
        {
            new_class = cls.blue_id;
        }
        else if (cls.red_id >= 0 &&
                 c.red_ratio >= config_.earth_min_primary_ratio &&
                 c.blue_ratio < config_.earth_max_opposite_ratio)
        {
            new_class = cls.red_id;
        }
        // Ambiguous evidence keeps original YOLO label (new_class == c.class_id).

        if (new_class != c.class_id)
        {
            c.class_id = new_class;
            c.class_name = lookup_name(class_names, new_class);
            c.relabeled = true;
        }
    }

    // --------------------------------------------------------
    // Stage 2: Cross-Class Containment & Overlap Suppression (VR-04)
    // --------------------------------------------------------
    if (candidates.size() <= 1)
    {
        return;
    }

    auto is_earth = [&](int id) {
        return (id >= 0) && (id == cls.blue_id || id == cls.red_id);
    };
    auto is_sky = [&](int id) {
        return (cls.sky_id >= 0) && (id == cls.sky_id);
    };

    std::vector<bool> suppressed(candidates.size(), false);

    // Pass 1: Suppress any Earth Block contained inside a Sky Block
    // (prevents a dual-color Sky Block from spawning duplicate Earth half-detections).
    for (size_t i = 0; i < candidates.size(); ++i)
    {
        if (suppressed[i] || !is_sky(candidates[i].class_id))
        {
            continue;
        }

        for (size_t j = 0; j < candidates.size(); ++j)
        {
            if (i == j || suppressed[j] || !is_earth(candidates[j].class_id))
            {
                continue;
            }

            const float contained = box_containment(candidates[i].box, candidates[j].box);
            const float iou = box_iou(candidates[i].box, candidates[j].box);
            if (contained >= config_.containment_ios_threshold ||
                iou >= config_.cross_class_iou_threshold)
            {
                suppressed[j] = true;
            }
        }
    }

    // Pass 2: Confidence-ordered suppression of remaining heavy overlaps
    // (adjacent/touching Earth blocks have low IoU and are both preserved).
    std::vector<size_t> order(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i)
    {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return candidates[a].confidence > candidates[b].confidence;
    });

    for (size_t oi = 0; oi < order.size(); ++oi)
    {
        const size_t i = order[oi];
        if (suppressed[i])
        {
            continue;
        }

        for (size_t oj = oi + 1; oj < order.size(); ++oj)
        {
            const size_t j = order[oj];
            if (suppressed[j])
            {
                continue;
            }

            if (box_iou(candidates[i].box, candidates[j].box) >= config_.cross_class_iou_threshold)
            {
                suppressed[j] = true;
            }
        }
    }

    std::vector<BlockCandidate> filtered;
    filtered.reserve(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i)
    {
        if (!suppressed[i])
        {
            filtered.push_back(std::move(candidates[i]));
        }
    }
    candidates = std::move(filtered);
}

TransferAreaDetector::TransferAreaDetector(const TransferAreaConfig &config)
    : config_(config),
      morph_kernel_(cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)))
{
}

TransferAreaResult TransferAreaDetector::detect(const cv::Mat &frame_bgr)
{
    TransferAreaResult result;
    if (!config_.enable || frame_bgr.empty())
    {
        return result;
    }

    const double scale = std::clamp(config_.downscale_factor, 0.1, 1.0);
    const cv::Mat *src = &frame_bgr;
    if (scale < 0.99)
    {
        const int sw = std::max(16, static_cast<int>(std::lround(frame_bgr.cols * scale)));
        const int sh = std::max(16, static_cast<int>(std::lround(frame_bgr.rows * scale)));
        cv::resize(frame_bgr, small_bgr_, cv::Size(sw, sh), 0, 0, cv::INTER_NEAREST);
        src = &small_bgr_;
    }

    cv::cvtColor(*src, small_hsv_, cv::COLOR_BGR2HSV);
    cv::inRange(
        small_hsv_,
        cv::Scalar(config_.yellow_h_min, config_.yellow_s_min, config_.yellow_v_min),
        cv::Scalar(config_.yellow_h_max, 255, 255),
        yellow_mask_);

    cv::morphologyEx(yellow_mask_, yellow_mask_, cv::MORPH_OPEN, morph_kernel_);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(yellow_mask_, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours.empty())
    {
        return result;
    }

    size_t best_idx = 0;
    double best_area = 0.0;
    for (size_t i = 0; i < contours.size(); ++i)
    {
        const double area = cv::contourArea(contours[i]);
        if (area > best_area)
        {
            best_area = area;
            best_idx = i;
        }
    }

    const double total_area = static_cast<double>(src->cols * src->rows);
    const float area_ratio = total_area > 0.0 ? static_cast<float>(best_area / total_area) : 0.0f;
    if (area_ratio < config_.min_area_ratio)
    {
        return result;
    }

    const double inv_sx = static_cast<double>(frame_bgr.cols) / static_cast<double>(src->cols);
    const double inv_sy = static_cast<double>(frame_bgr.rows) / static_cast<double>(src->rows);

    const cv::Rect small_box = cv::boundingRect(contours[best_idx]);
    result.detected = true;
    result.area_ratio = area_ratio;
    result.bbox = cv::Rect(
        static_cast<int>(std::lround(small_box.x * inv_sx)),
        static_cast<int>(std::lround(small_box.y * inv_sy)),
        static_cast<int>(std::lround(small_box.width * inv_sx)),
        static_cast<int>(std::lround(small_box.height * inv_sy))) &
                  cv::Rect(0, 0, frame_bgr.cols, frame_bgr.rows);

    const cv::Moments m = cv::moments(contours[best_idx]);
    if (m.m00 > 1e-6)
    {
        result.centroid = cv::Point2f(
            static_cast<float>((m.m10 / m.m00) * inv_sx),
            static_cast<float>((m.m01 / m.m00) * inv_sy));
    }
    else
    {
        result.centroid = cv::Point2f(
            result.bbox.x + result.bbox.width * 0.5f,
            result.bbox.y + result.bbox.height * 0.5f);
    }

    result.contour.reserve(contours[best_idx].size());
    for (const auto &pt : contours[best_idx])
    {
        result.contour.emplace_back(
            std::clamp(static_cast<int>(std::lround(pt.x * inv_sx)), 0, frame_bgr.cols - 1),
            std::clamp(static_cast<int>(std::lround(pt.y * inv_sy)), 0, frame_bgr.rows - 1));
    }

    return result;
}

bool TransferAreaDetector::is_block_in_transfer_area(
    const cv::Rect &block_box,
    const TransferAreaResult &area)
{
    if (!area.detected || block_box.empty())
    {
        return false;
    }

    const cv::Point2f center(
        block_box.x + block_box.width * 0.5f,
        block_box.y + block_box.height * 0.5f);
    const cv::Point2f bottom_center(
        block_box.x + block_box.width * 0.5f,
        static_cast<float>(block_box.y + block_box.height - 1));

    if (!area.contour.empty())
    {
        if (cv::pointPolygonTest(area.contour, center, false) >= 0.0 ||
            cv::pointPolygonTest(area.contour, bottom_center, false) >= 0.0)
        {
            return true;
        }
    }

    return box_ios(block_box, area.bbox) >= 0.25f;
}

}  // namespace package_vision
