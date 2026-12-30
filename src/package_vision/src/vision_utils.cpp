#include "package_vision/vision_utils.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace package_vision
{

namespace
{

std::string escape_json(const std::string &input)
{
    std::ostringstream oss;
    for (char c : input)
    {
        switch (c)
        {
            case '"': oss << "\\\""; break;
            case '\\': oss << "\\\\"; break;
            case '\b': oss << "\\b"; break;
            case '\f': oss << "\\f"; break;
            case '\n': oss << "\\n"; break;
            case '\r': oss << "\\r"; break;
            case '\t': oss << "\\t"; break;
            default: oss << c; break;
        }
    }
    return oss.str();
}

cv::Scalar class_color_bgr(const std::string &class_name)
{
    std::string lower = class_name;
    std::transform(
        lower.begin(),
        lower.end(),
        lower.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    if (lower.find("sky") != std::string::npos)
    {
        return cv::Scalar(255, 0, 255);  // Magenta for dual-color Sky Block
    }
    if (lower.find("biru") != std::string::npos || lower.find("blue") != std::string::npos)
    {
        return cv::Scalar(255, 140, 0);  // Vivid blue
    }
    if (lower.find("merah") != std::string::npos || lower.find("red") != std::string::npos)
    {
        return cv::Scalar(40, 40, 255);  // Vivid red
    }
    return cv::Scalar(0, 255, 0);
}

}  // namespace

FpsCalculator::FpsCalculator(double alpha)
    : alpha_(alpha),
      fps_(0.0),
      initialized_(false),
      last_time_(std::chrono::steady_clock::now())
{
}

double FpsCalculator::update()
{
    const auto now = std::chrono::steady_clock::now();
    const double dt = std::chrono::duration<double>(now - last_time_).count();
    last_time_ = now;
    if (dt <= 0.0)
    {
        return fps_;
    }

    const double instant = 1.0 / dt;
    if (!initialized_)
    {
        fps_ = instant;
        initialized_ = true;
    }
    else
    {
        fps_ = alpha_ * fps_ + (1.0 - alpha_) * instant;
    }
    return fps_;
}

CentroidResult compute_centroid(
    const cv::Mat &mask,
    const cv::Rect &box,
    const cv::Size &frame_size)
{
    CentroidResult res;
    res.u_px = static_cast<float>(box.x) + static_cast<float>(box.width) * 0.5f;
    res.v_px = static_cast<float>(box.y) + static_cast<float>(box.height) * 0.5f;
    res.source = "bbox";
    res.mask_pixels = 0;

    if (frame_size.width <= 0 || frame_size.height <= 0)
    {
        return res;
    }

    const cv::Rect valid_box = box & cv::Rect(0, 0, frame_size.width, frame_size.height);
    if (valid_box.area() <= 0)
    {
        return res;
    }

    if (!mask.empty() && mask.type() == CV_8UC1 && mask.size() == frame_size)
    {
        const cv::Mat mask_roi = mask(valid_box);
        const cv::Moments m = cv::moments(mask_roi, true);
        if (m.m00 > 0.0)
        {
            res.u_px = static_cast<float>(static_cast<double>(valid_box.x) + m.m10 / m.m00);
            res.v_px = static_cast<float>(static_cast<double>(valid_box.y) + m.m01 / m.m00);
            res.source = "mask";
            res.mask_pixels = static_cast<int>(std::lround(m.m00));
        }
    }

    return res;
}

std::string format_detections_json(
    int32_t stamp_sec,
    uint32_t stamp_nanosec,
    const std::string &frame_id,
    int image_width,
    int image_height,
    const std::vector<BlockObservation> &observations)
{
    std::ostringstream oss;
    oss << std::fixed;
    oss << "{"
        << "\"header\":{"
        << "\"stamp\":{\"sec\":" << stamp_sec << ",\"nanosec\":" << stamp_nanosec << "},"
        << "\"frame_id\":\"" << escape_json(frame_id) << "\""
        << "},"
        << "\"image_width\":" << image_width << ","
        << "\"image_height\":" << image_height << ","
        << "\"detections\":[";

    for (size_t i = 0; i < observations.size(); ++i)
    {
        if (i > 0)
        {
            oss << ",";
        }
        const auto &obs = observations[i];
        oss << "{"
            << "\"class_id\":" << obs.class_id << ","
            << "\"class_name\":\"" << escape_json(obs.class_name) << "\","
            << "\"original_class_id\":" << obs.original_class_id << ","
            << "\"original_class_name\":\"" << escape_json(obs.original_class_name) << "\","
            << "\"confidence\":" << std::setprecision(4) << obs.confidence << ","
            << "\"bbox_px\":{"
            << "\"x\":" << obs.bbox_px.x << ","
            << "\"y\":" << obs.bbox_px.y << ","
            << "\"width\":" << obs.bbox_px.width << ","
            << "\"height\":" << obs.bbox_px.height
            << "},"
            << "\"u_px\":" << std::setprecision(2) << obs.u_px << ","
            << "\"v_px\":" << std::setprecision(2) << obs.v_px << ","
            << "\"centroid_source\":\"" << escape_json(obs.centroid_source) << "\","
            << "\"red_ratio\":" << std::setprecision(4) << obs.red_ratio << ","
            << "\"blue_ratio\":" << std::setprecision(4) << obs.blue_ratio << ","
            << "\"relabeled\":" << (obs.relabeled ? "true" : "false")
            << "}";
    }

    oss << "]}";
    return oss.str();
}

void draw_debug_overlay(
    cv::Mat &canvas_bgr,
    const std::vector<BlockObservation> &observations,
    const TransferAreaResult &transfer_area,
    double fps,
    double latency_ms)
{
    if (canvas_bgr.empty())
    {
        return;
    }

    const cv::Rect frame_rect(0, 0, canvas_bgr.cols, canvas_bgr.rows);

    // Optional VR-06 Transfer Area contour
    if (transfer_area.detected && !transfer_area.contour.empty())
    {
        std::vector<std::vector<cv::Point>> ta_contours{transfer_area.contour};
        cv::drawContours(canvas_bgr, ta_contours, 0, cv::Scalar(0, 255, 255), 2);
        cv::drawMarker(
            canvas_bgr,
            cv::Point(cvRound(transfer_area.centroid.x), cvRound(transfer_area.centroid.y)),
            cv::Scalar(0, 255, 255),
            cv::MARKER_DIAMOND,
            12,
            2);
        std::ostringstream ta_label;
        ta_label << "TRANSFER_AREA (" << std::fixed << std::setprecision(1)
                 << (transfer_area.area_ratio * 100.0f) << "%)";
        cv::putText(
            canvas_bgr,
            ta_label.str(),
            cv::Point(std::max(5, transfer_area.bbox.x), std::max(20, transfer_area.bbox.y - 6)),
            cv::FONT_HERSHEY_SIMPLEX,
            0.5,
            cv::Scalar(0, 255, 255),
            1,
            cv::LINE_AA);
    }

    for (const auto &obs : observations)
    {
        const cv::Scalar color = class_color_bgr(obs.class_name);
        const cv::Rect box = obs.bbox_px & frame_rect;
        if (box.area() <= 0)
        {
            continue;
        }

        // Semi-transparent mask fill + explicit mask contour (VR-05)
        if (!obs.mask.empty() && obs.mask.type() == CV_8UC1 && obs.mask.size() == canvas_bgr.size())
        {
            const cv::Mat mask_roi = obs.mask(box);
            if (cv::countNonZero(mask_roi) > 0)
            {
                cv::Mat roi = canvas_bgr(box);
                cv::Mat tint(roi.size(), roi.type(), color);
                cv::Mat blended;
                cv::addWeighted(roi, 0.72, tint, 0.28, 0.0, blended);
                blended.copyTo(roi, mask_roi);

                std::vector<std::vector<cv::Point>> contours;
                cv::findContours(mask_roi, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE, box.tl());
                cv::drawContours(canvas_bgr, contours, -1, color, 2);
            }
        }

        // Bounding box
        cv::rectangle(canvas_bgr, box, color, 2);

        // Centroid marker (filled circle + crosshair for mask, hollow triangle/square for bbox fallback)
        const cv::Point centroid_pt(
            std::clamp(cvRound(obs.u_px), 0, canvas_bgr.cols - 1),
            std::clamp(cvRound(obs.v_px), 0, canvas_bgr.rows - 1));
        if (obs.centroid_source == "mask")
        {
            cv::circle(canvas_bgr, centroid_pt, 5, cv::Scalar(0, 255, 0), cv::FILLED);
            cv::drawMarker(canvas_bgr, centroid_pt, cv::Scalar(255, 255, 255), cv::MARKER_CROSS, 12, 1);
        }
        else
        {
            cv::drawMarker(canvas_bgr, centroid_pt, cv::Scalar(0, 165, 255), cv::MARKER_TILTED_CROSS, 12, 2);
        }

        // Line 1: Final label (and original YOLO label), confidence
        std::ostringstream line1;
        line1 << obs.class_name << " " << std::fixed << std::setprecision(2) << obs.confidence;
        if (obs.relabeled)
        {
            line1 << " (YOLO:" << obs.original_class_name << ")";
        }
        else
        {
            line1 << " [orig:" << obs.original_class_id << "]";
        }

        // Line 2: HSV Red/Blue proportions + centroid source
        std::ostringstream line2;
        line2 << "R:" << std::fixed << std::setprecision(0) << (obs.red_ratio * 100.0f) << "% "
              << "B:" << (obs.blue_ratio * 100.0f) << "% "
              << "(" << cvRound(obs.u_px) << "," << cvRound(obs.v_px) << " " << obs.centroid_source << ")";

        int base1 = 0;
        int base2 = 0;
        const cv::Size s1 = cv::getTextSize(line1.str(), cv::FONT_HERSHEY_SIMPLEX, 0.48, 1, &base1);
        const cv::Size s2 = cv::getTextSize(line2.str(), cv::FONT_HERSHEY_SIMPLEX, 0.44, 1, &base2);
        const int bg_w = std::max(s1.width, s2.width) + 8;
        const int bg_h = s1.height + s2.height + base1 + base2 + 10;

        const int x0 = std::clamp(box.x, 0, std::max(0, canvas_bgr.cols - bg_w));
        int y0 = box.y - bg_h - 2;
        if (y0 < 0)
        {
            y0 = std::min(box.y + 2, std::max(0, canvas_bgr.rows - bg_h));
        }

        cv::rectangle(canvas_bgr, cv::Rect(x0, y0, bg_w, bg_h) & frame_rect, color, cv::FILLED);
        cv::putText(
            canvas_bgr,
            line1.str(),
            cv::Point(x0 + 4, y0 + s1.height + 3),
            cv::FONT_HERSHEY_SIMPLEX,
            0.48,
            cv::Scalar(0, 0, 0),
            1,
            cv::LINE_AA);
        cv::putText(
            canvas_bgr,
            line2.str(),
            cv::Point(x0 + 4, y0 + s1.height + base1 + s2.height + 6),
            cv::FONT_HERSHEY_SIMPLEX,
            0.44,
            cv::Scalar(0, 0, 0),
            1,
            cv::LINE_AA);
    }

    // Top-left HUD
    std::ostringstream hud;
    hud << "FPS: " << std::fixed << std::setprecision(1) << fps
        << " | Lat: " << std::setprecision(1) << latency_ms << " ms"
        << " | Obj: " << observations.size()
        << " | " << canvas_bgr.cols << "x" << canvas_bgr.rows;

    int hud_base = 0;
    const cv::Size hud_sz = cv::getTextSize(hud.str(), cv::FONT_HERSHEY_SIMPLEX, 0.55, 1, &hud_base);
    cv::rectangle(
        canvas_bgr,
        cv::Rect(8, 8, hud_sz.width + 12, hud_sz.height + hud_base + 10) & frame_rect,
        cv::Scalar(0, 0, 0),
        cv::FILLED);
    cv::putText(
        canvas_bgr,
        hud.str(),
        cv::Point(14, 13 + hud_sz.height),
        cv::FONT_HERSHEY_SIMPLEX,
        0.55,
        cv::Scalar(0, 255, 0),
        1,
        cv::LINE_AA);
}

}  // namespace package_vision
