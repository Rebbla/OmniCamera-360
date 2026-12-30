#pragma once

#include <opencv2/core.hpp>
#include <openvino/openvino.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace package_vision
{

struct LetterboxInfo
{
    float scale = 1.0f;
    int pad_x = 0;
    int pad_y = 0;
    int resized_w = 0;
    int resized_h = 0;
};

struct RawDetection
{
    int class_id = -1;
    std::string class_name;
    float confidence = 0.0f;
    cv::Rect box;
    cv::Mat mask;  // CV_8UC1 in source frame resolution (0 or 255)
};

struct ModelInfo
{
    std::string model_path;
    std::string metadata_path;
    std::string device;
    std::string execution_devices;
    int input_size = 0;
    size_t num_predictions = 0;
    size_t prediction_channels = 0;
    size_t mask_channels = 0;
    size_t proto_height = 0;
    size_t proto_width = 0;
    std::vector<std::string> class_names;
};

class Predictor
{
public:
    Predictor(
        const std::string &model_path,
        const std::string &device = "CPU",
        float confidence = 0.5f,
        float iou = 0.45f,
        size_t max_detections = 20,
        const std::string &metadata_path = ""
    );

    std::vector<RawDetection> predict(const cv::Mat &frame_bgr);

    const std::vector<std::string> &class_names() const { return info_.class_names; }
    const ModelInfo &model_info() const { return info_; }
    int input_size() const { return info_.input_size; }

    LetterboxInfo compute_letterbox(const cv::Size &image_size) const;

private:
    friend struct PredictorTestAccess;

    ov::Core core_;
    ov::CompiledModel compiled_model_;
    ov::InferRequest infer_request_;

    ModelInfo info_;
    float confidence_ = 0.5f;
    float iou_ = 0.45f;
    size_t max_detections_ = 20;

    // Reusable preprocess buffers to reduce per-frame heap allocations on NUC i3.
    cv::Mat resized_buf_;
    cv::Mat letterbox_buf_;
    cv::Mat float_buf_;

    void load_and_validate_metadata(const std::string &metadata_path, int &meta_imgsz, int &meta_channels);

    cv::Mat preprocess(const cv::Mat &frame_bgr, LetterboxInfo &lb);

    std::vector<RawDetection> postprocess(
        const cv::Size &image_size,
        const ov::Tensor &detection_output,
        const ov::Tensor &proto_output,
        const LetterboxInfo &lb
    ) const;

    cv::Mat process_mask(
        const std::vector<float> &mask_coefficients,
        const ov::Tensor &proto_output,
        const cv::Rect &box,
        const cv::Size &image_size,
        const LetterboxInfo &lb
    ) const;
};

}  // namespace package_vision
