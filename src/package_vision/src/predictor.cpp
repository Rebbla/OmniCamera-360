#include "package_vision/predictor.hpp"

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace package_vision
{

namespace fs = std::filesystem;

namespace
{

std::string shape_to_string(const ov::PartialShape &shape)
{
    std::ostringstream oss;
    oss << shape;
    return oss.str();
}

}  // namespace

Predictor::Predictor(
    const std::string &model_path,
    const std::string &device,
    float confidence,
    float iou,
    size_t max_detections,
    const std::string &metadata_path)
    : confidence_(confidence),
      iou_(iou),
      max_detections_(max_detections)
{
    if (model_path.empty())
    {
        throw std::runtime_error("Model path is empty");
    }

    const fs::path model_fs_path(model_path);
    if (!fs::exists(model_fs_path) || !fs::is_regular_file(model_fs_path))
    {
        throw std::runtime_error(
            "Failed to load OpenVINO model at '" + model_path + "': file does not exist or is not a regular file");
    }

    if (model_fs_path.extension() == ".xml")
    {
        fs::path bin_path = model_fs_path;
        bin_path.replace_extension(".bin");
        if (!fs::exists(bin_path) || !fs::is_regular_file(bin_path))
        {
            throw std::runtime_error(
                "Failed to load OpenVINO model weights at '" + bin_path.string() +
                "': companion .bin file is missing for '" + model_path + "'");
        }
    }

    const std::string resolved_metadata_path =
        metadata_path.empty() ? (model_fs_path.parent_path() / "metadata.yaml").string() : metadata_path;

    int meta_imgsz = -1;
    int meta_channels = -1;
    load_and_validate_metadata(resolved_metadata_path, meta_imgsz, meta_channels);

    std::shared_ptr<ov::Model> model;
    try
    {
        model = core_.read_model(model_path);
    }
    catch (const std::exception &e)
    {
        throw std::runtime_error(
            "Failed to read OpenVINO model at '" + model_path + "': " + e.what());
    }

    if (model->inputs().size() != 1)
    {
        throw std::runtime_error(
            "Invalid OpenVINO model at '" + model_path + "': expected 1 input tensor, got " +
            std::to_string(model->inputs().size()));
    }

    const auto input_pshape = model->input().get_partial_shape();
    if (!input_pshape.is_static())
    {
        throw std::runtime_error(
            "Invalid OpenVINO model at '" + model_path + "': expected static NCHW input, got " +
            shape_to_string(input_pshape));
    }

    const ov::Shape input_shape = input_pshape.to_shape();
    if (input_shape.size() != 4 || input_shape[0] != 1 || input_shape[1] != 3 ||
        input_shape[2] == 0 || input_shape[2] != input_shape[3])
    {
        throw std::runtime_error(
            "Invalid OpenVINO model at '" + model_path + "': expected static square RGB input [1,3,H,H], got " +
            shape_to_string(input_pshape));
    }

    const int model_input_size = static_cast<int>(input_shape[2]);
    if (meta_imgsz > 0 && meta_imgsz != model_input_size)
    {
        throw std::runtime_error(
            "Metadata mismatch at '" + resolved_metadata_path + "': imgsz=" + std::to_string(meta_imgsz) +
            " does not match model '" + model_path + "' input size " + std::to_string(model_input_size));
    }
    if (meta_channels > 0 && meta_channels != static_cast<int>(input_shape[1]))
    {
        throw std::runtime_error(
            "Metadata mismatch at '" + resolved_metadata_path + "': channels=" + std::to_string(meta_channels) +
            " does not match model '" + model_path + "' input channels " + std::to_string(input_shape[1]));
    }

    bool has_predictions = false;
    bool has_prototypes = false;
    size_t prediction_channels = 0;
    size_t num_predictions = 0;
    size_t mask_channels = 0;
    size_t proto_h = 0;
    size_t proto_w = 0;

    for (const auto &output : model->outputs())
    {
        const auto pshape = output.get_partial_shape();
        if (!pshape.is_static())
        {
            throw std::runtime_error(
                "Invalid OpenVINO model at '" + model_path + "': dynamic output shape not supported: " +
                shape_to_string(pshape));
        }
        const ov::Shape shape = pshape.to_shape();
        if (shape.size() == 3 && shape[0] == 1)
        {
            has_predictions = true;
            prediction_channels = shape[1];
            num_predictions = shape[2];
        }
        else if (shape.size() == 4 && shape[0] == 1)
        {
            has_prototypes = true;
            mask_channels = shape[1];
            proto_h = shape[2];
            proto_w = shape[3];
        }
    }

    if (!has_predictions || !has_prototypes)
    {
        throw std::runtime_error(
            "Invalid OpenVINO segmentation model at '" + model_path +
            "': expected 3D prediction tensor [1,C,N] and 4D mask prototype tensor [1,M,H,W]");
    }

    const size_t expected_channels = 4 + info_.class_names.size() + mask_channels;
    if (prediction_channels != expected_channels)
    {
        throw std::runtime_error(
            "Model/metadata mismatch between '" + model_path + "' and '" + resolved_metadata_path +
            "': prediction channels=" + std::to_string(prediction_channels) +
            ", expected 4 + " + std::to_string(info_.class_names.size()) + " classes + " +
            std::to_string(mask_channels) + " mask coeffs = " + std::to_string(expected_channels));
    }

    std::string target_device = device;
    if (device == "AUTO" || device == "AUTO:GPU,CPU")
    {
        bool has_gpu = false;
        try
        {
            const auto available = core_.get_available_devices();
            for (const auto &d : available)
            {
                if (d == "GPU" || d.rfind("GPU.", 0) == 0)
                {
                    has_gpu = true;
                    break;
                }
            }
        }
        catch (const std::exception &)
        {
            has_gpu = false;
        }
        target_device = has_gpu ? "GPU" : "CPU";
    }

    try
    {
        const char *home_env = std::getenv("HOME");
        const fs::path cache_path =
            (home_env && *home_env) ? (fs::path(home_env) / ".cache" / "package_vision_ov")
                                    : (fs::temp_directory_path() / "package_vision_ov_cache");
        std::error_code ec;
        fs::create_directories(cache_path, ec);
        if (!ec)
        {
            core_.set_property(ov::cache_dir(cache_path.string()));
        }

        compiled_model_ = core_.compile_model(
            model,
            target_device,
            ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
        infer_request_ = compiled_model_.create_infer_request();

        try
        {
            const auto exec_devs = compiled_model_.get_property(ov::execution_devices);
            std::ostringstream oss;
            for (size_t i = 0; i < exec_devs.size(); ++i)
            {
                if (i > 0)
                {
                    oss << ",";
                }
                oss << exec_devs[i];
            }
            info_.execution_devices = oss.str();
        }
        catch (const std::exception &)
        {
            info_.execution_devices = target_device;
        }
    }
    catch (const std::exception &e)
    {
        throw std::runtime_error(
            "Failed to compile OpenVINO model '" + model_path + "' on device '" + target_device + "': " + e.what());
    }

    info_.model_path = model_path;
    info_.metadata_path = resolved_metadata_path;
    info_.device = device;
    info_.input_size = model_input_size;
    info_.num_predictions = num_predictions;
    info_.prediction_channels = prediction_channels;
    info_.mask_channels = mask_channels;
    info_.proto_height = proto_h;
    info_.proto_width = proto_w;
}

void Predictor::load_and_validate_metadata(
    const std::string &metadata_path,
    int &meta_imgsz,
    int &meta_channels)
{
    if (!fs::exists(metadata_path) || !fs::is_regular_file(metadata_path))
    {
        throw std::runtime_error(
            "Failed to load metadata at '" + metadata_path + "': file does not exist or is not a regular file");
    }

    YAML::Node metadata;
    try
    {
        metadata = YAML::LoadFile(metadata_path);
    }
    catch (const std::exception &e)
    {
        throw std::runtime_error(
            "Failed to parse metadata YAML at '" + metadata_path + "': " + e.what());
    }

    if (!metadata || !metadata.IsMap())
    {
        throw std::runtime_error(
            "Invalid metadata at '" + metadata_path + "': root YAML node must be a map");
    }

    const std::string task = metadata["task"] ? metadata["task"].as<std::string>("") : "";
    if (task != "segment")
    {
        throw std::runtime_error(
            "Invalid metadata at '" + metadata_path + "': expected task='segment', got '" + task + "'");
    }

    const YAML::Node names = metadata["names"];
    if (!names || (!names.IsMap() && !names.IsSequence()) || names.size() == 0)
    {
        throw std::runtime_error(
            "Invalid metadata at '" + metadata_path + "': missing or empty 'names' field");
    }

    info_.class_names.clear();
    info_.class_names.reserve(names.size());
    for (size_t i = 0; i < names.size(); ++i)
    {
        YAML::Node label = names.IsSequence() ? names[i] : names[static_cast<int>(i)];
        if (!label || !label.IsScalar())
        {
            throw std::runtime_error(
                "Invalid metadata at '" + metadata_path + "': class IDs in 'names' must be contiguous starting from 0 (missing ID " +
                std::to_string(i) + ")");
        }
        const std::string name_str = label.as<std::string>("");
        if (name_str.empty())
        {
            throw std::runtime_error(
                "Invalid metadata at '" + metadata_path + "': empty class name for ID " + std::to_string(i));
        }
        info_.class_names.push_back(name_str);
    }

    if (const YAML::Node imgsz = metadata["imgsz"])
    {
        if (imgsz.IsSequence() && imgsz.size() == 2)
        {
            const int h = imgsz[0].as<int>(-1);
            const int w = imgsz[1].as<int>(-1);
            if (h <= 0 || w <= 0 || h != w)
            {
                throw std::runtime_error(
                    "Invalid metadata at '" + metadata_path + "': expected square positive imgsz, got [" +
                    std::to_string(h) + ", " + std::to_string(w) + "]");
            }
            meta_imgsz = h;
        }
        else if (imgsz.IsScalar())
        {
            meta_imgsz = imgsz.as<int>(-1);
        }
    }

    if (const YAML::Node channels = metadata["channels"])
    {
        if (channels.IsScalar())
        {
            meta_channels = channels.as<int>(-1);
        }
    }
}

LetterboxInfo Predictor::compute_letterbox(const cv::Size &image_size) const
{
    LetterboxInfo lb;
    if (image_size.width <= 0 || image_size.height <= 0 || info_.input_size <= 0)
    {
        return lb;
    }

    lb.scale = std::min(
        static_cast<float>(info_.input_size) / static_cast<float>(image_size.width),
        static_cast<float>(info_.input_size) / static_cast<float>(image_size.height));

    lb.resized_w = std::clamp(
        static_cast<int>(std::lround(image_size.width * lb.scale)), 1, info_.input_size);
    lb.resized_h = std::clamp(
        static_cast<int>(std::lround(image_size.height * lb.scale)), 1, info_.input_size);
    lb.pad_x = (info_.input_size - lb.resized_w) / 2;
    lb.pad_y = (info_.input_size - lb.resized_h) / 2;
    return lb;
}

cv::Mat Predictor::preprocess(const cv::Mat &frame_bgr, LetterboxInfo &lb)
{
    lb = compute_letterbox(frame_bgr.size());

    const cv::Mat *resized_ptr = &frame_bgr;
    if (lb.resized_w != frame_bgr.cols || lb.resized_h != frame_bgr.rows)
    {
        cv::resize(
            frame_bgr,
            resized_buf_,
            cv::Size(lb.resized_w, lb.resized_h),
            0,
            0,
            cv::INTER_LINEAR);
        resized_ptr = &resized_buf_;
    }

    letterbox_buf_.create(info_.input_size, info_.input_size, CV_8UC3);
    letterbox_buf_.setTo(cv::Scalar(114, 114, 114));
    resized_ptr->copyTo(letterbox_buf_(cv::Rect(lb.pad_x, lb.pad_y, lb.resized_w, lb.resized_h)));

    letterbox_buf_.convertTo(float_buf_, CV_32FC3, 1.0 / 255.0);
    return float_buf_;
}

std::vector<RawDetection> Predictor::predict(const cv::Mat &frame_bgr)
{
    if (frame_bgr.empty() || frame_bgr.type() != CV_8UC3)
    {
        return {};
    }

    LetterboxInfo lb;
    cv::Mat input = preprocess(frame_bgr, lb);

    auto input_tensor = infer_request_.get_input_tensor();
    float *input_data = input_tensor.data<float>();

    const int H = input.rows;
    const int W = input.cols;
    const int HW = H * W;

    // OpenCV BGR -> OpenVINO RGB planar [1, 3, H, W]
    std::vector<cv::Mat> planes = {
        cv::Mat(H, W, CV_32F, input_data + 2 * HW),  // B -> plane 2
        cv::Mat(H, W, CV_32F, input_data + 1 * HW),  // G -> plane 1
        cv::Mat(H, W, CV_32F, input_data)            // R -> plane 0
    };
    cv::split(input, planes);

    infer_request_.infer();

    ov::Tensor detection_output;
    ov::Tensor proto_output;
    for (const auto &output_port : compiled_model_.outputs())
    {
        auto tensor = infer_request_.get_tensor(output_port);
        const auto shape = tensor.get_shape();
        if (shape.size() == 3)
        {
            detection_output = tensor;
        }
        else if (shape.size() == 4)
        {
            proto_output = tensor;
        }
    }

    if (!detection_output || !proto_output)
    {
        return {};
    }

    return postprocess(frame_bgr.size(), detection_output, proto_output, lb);
}

std::vector<RawDetection> Predictor::postprocess(
    const cv::Size &image_size,
    const ov::Tensor &detection_output,
    const ov::Tensor &proto_output,
    const LetterboxInfo &lb) const
{
    std::vector<RawDetection> detections;
    if (image_size.width <= 0 || image_size.height <= 0 || lb.scale <= 0.0f)
    {
        return detections;
    }

    const auto shape = detection_output.get_shape();
    const auto proto_shape = proto_output.get_shape();
    if (shape.size() != 3 || shape[0] != 1 || proto_shape.size() != 4 || proto_shape[0] != 1)
    {
        return detections;
    }

    const int channels = static_cast<int>(shape[1]);
    const int num_predictions = static_cast<int>(shape[2]);
    const int num_classes = static_cast<int>(info_.class_names.size());
    const int num_mask_coeffs = static_cast<int>(proto_shape[1]);
    const int expected_channels = 4 + num_classes + num_mask_coeffs;

    if (channels != expected_channels)
    {
        return detections;
    }

    const float *data = detection_output.data<const float>();
    const float inv_scale = 1.0f / lb.scale;

    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> class_ids;
    std::vector<std::vector<float>> mask_coefficients;

    boxes.reserve(64);
    scores.reserve(64);
    class_ids.reserve(64);
    mask_coefficients.reserve(64);

    const float *cx_ptr = data + 0 * num_predictions;
    const float *cy_ptr = data + 1 * num_predictions;
    const float *w_ptr = data + 2 * num_predictions;
    const float *h_ptr = data + 3 * num_predictions;
    const float *score_ptr = data + 4 * num_predictions;
    const int mask_offset = (4 + num_classes) * num_predictions;

    for (int i = 0; i < num_predictions; ++i)
    {
        int best_class = 0;
        float score = score_ptr[i];
        for (int c = 1; c < num_classes; ++c)
        {
            const float candidate = score_ptr[c * num_predictions + i];
            if (candidate > score)
            {
                score = candidate;
                best_class = c;
            }
        }

        if (score < confidence_)
        {
            continue;
        }

        const float cx = cx_ptr[i];
        const float cy = cy_ptr[i];
        const float w = w_ptr[i];
        const float h = h_ptr[i];

        const float x1 = (cx - w * 0.5f - static_cast<float>(lb.pad_x)) * inv_scale;
        const float y1 = (cy - h * 0.5f - static_cast<float>(lb.pad_y)) * inv_scale;
        const float x2 = (cx + w * 0.5f - static_cast<float>(lb.pad_x)) * inv_scale;
        const float y2 = (cy + h * 0.5f - static_cast<float>(lb.pad_y)) * inv_scale;

        const int ix1 = std::clamp(static_cast<int>(std::lround(x1)), 0, image_size.width);
        const int iy1 = std::clamp(static_cast<int>(std::lround(y1)), 0, image_size.height);
        const int ix2 = std::clamp(static_cast<int>(std::lround(x2)), 0, image_size.width);
        const int iy2 = std::clamp(static_cast<int>(std::lround(y2)), 0, image_size.height);

        if (ix2 <= ix1 || iy2 <= iy1)
        {
            continue;
        }

        boxes.emplace_back(ix1, iy1, ix2 - ix1, iy2 - iy1);
        scores.push_back(score);
        class_ids.push_back(best_class);

        std::vector<float> coeffs(num_mask_coeffs);
        for (int m = 0; m < num_mask_coeffs; ++m)
        {
            coeffs[m] = data[mask_offset + m * num_predictions + i];
        }
        mask_coefficients.push_back(std::move(coeffs));
    }

    if (boxes.empty())
    {
        return detections;
    }

    // Per-class NMS: suppress duplicates within each class while preserving cross-class overlaps
    // for downstream HSV verification & Sky/Earth arbitration.
    std::vector<int> keep;
    for (int c = 0; c < num_classes; ++c)
    {
        std::vector<cv::Rect> class_boxes;
        std::vector<float> class_scores;
        std::vector<int> indices;
        std::vector<int> class_keep;
        for (size_t i = 0; i < boxes.size(); ++i)
        {
            if (class_ids[i] == c)
            {
                class_boxes.push_back(boxes[i]);
                class_scores.push_back(scores[i]);
                indices.push_back(static_cast<int>(i));
            }
        }
        if (!class_boxes.empty())
        {
            cv::dnn::NMSBoxes(class_boxes, class_scores, confidence_, iou_, class_keep);
            for (int k : class_keep)
            {
                keep.push_back(indices[static_cast<size_t>(k)]);
            }
        }
    }

    std::sort(keep.begin(), keep.end(), [&](int a, int b) {
        return scores[static_cast<size_t>(a)] > scores[static_cast<size_t>(b)];
    });

    if (max_detections_ > 0 && keep.size() > max_detections_)
    {
        keep.resize(max_detections_);
    }

    detections.reserve(keep.size());
    for (const int idx : keep)
    {
        const auto uidx = static_cast<size_t>(idx);
        RawDetection det;
        det.class_id = class_ids[uidx];
        det.class_name = info_.class_names.at(static_cast<size_t>(det.class_id));
        det.confidence = scores[uidx];
        det.box = boxes[uidx];
        det.mask = process_mask(
            mask_coefficients[uidx],
            proto_output,
            det.box,
            image_size,
            lb);
        detections.push_back(std::move(det));
    }

    return detections;
}

cv::Mat Predictor::process_mask(
    const std::vector<float> &mask_coefficients,
    const ov::Tensor &proto_output,
    const cv::Rect &box,
    const cv::Size &image_size,
    const LetterboxInfo &lb) const
{
    const auto shape = proto_output.get_shape();
    if (shape.size() != 4 || image_size.width <= 0 || image_size.height <= 0 || lb.scale <= 0.0f)
    {
        return {};
    }

    const int mask_channels = static_cast<int>(shape[1]);
    const int mask_height = static_cast<int>(shape[2]);
    const int mask_width = static_cast<int>(shape[3]);

    if (mask_channels <= 0 || mask_coefficients.size() != static_cast<size_t>(mask_channels))
    {
        return {};
    }

    const cv::Rect image_rect(0, 0, image_size.width, image_size.height);
    const cv::Rect valid_box = box & image_rect;
    if (valid_box.area() <= 0)
    {
        return {};
    }

    cv::Mat final_mask = cv::Mat::zeros(image_size, CV_8UC1);
    const float *proto = proto_output.data<const float>();

    const float proto_sx = static_cast<float>(mask_width) / static_cast<float>(info_.input_size);
    const float proto_sy = static_cast<float>(mask_height) / static_cast<float>(info_.input_size);

    int px1 = static_cast<int>(std::floor((valid_box.x * lb.scale + lb.pad_x) * proto_sx));
    int py1 = static_cast<int>(std::floor((valid_box.y * lb.scale + lb.pad_y) * proto_sy));
    int px2 = static_cast<int>(std::ceil(((valid_box.x + valid_box.width) * lb.scale + lb.pad_x) * proto_sx));
    int py2 = static_cast<int>(std::ceil(((valid_box.y + valid_box.height) * lb.scale + lb.pad_y) * proto_sy));

    px1 = std::clamp(px1, 0, mask_width);
    py1 = std::clamp(py1, 0, mask_height);
    px2 = std::clamp(px2, 0, mask_width);
    py2 = std::clamp(py2, 0, mask_height);

    const int crop_w = px2 - px1;
    const int crop_h = py2 - py1;
    if (crop_w <= 0 || crop_h <= 0)
    {
        return final_mask;
    }

    cv::Mat logits(crop_h, crop_w, CV_32F);
    const size_t plane_stride = static_cast<size_t>(mask_height) * static_cast<size_t>(mask_width);

    for (int y = 0; y < crop_h; ++y)
    {
        float *row_ptr = logits.ptr<float>(y);
        const size_t proto_row_offset = static_cast<size_t>(py1 + y) * static_cast<size_t>(mask_width);
        for (int x = 0; x < crop_w; ++x)
        {
            const size_t pixel_offset = proto_row_offset + static_cast<size_t>(px1 + x);
            float value = 0.0f;
            for (int c = 0; c < mask_channels; ++c)
            {
                value += mask_coefficients[static_cast<size_t>(c)] *
                         proto[static_cast<size_t>(c) * plane_stride + pixel_offset];
            }
            row_ptr[x] = value;
        }
    }

    // Map prototype crop bounds back to unclamped source frame coordinates so resizing
    // preserves exact sub-padding alignment even when letterbox padding is not divisible by 4.
    const int raw_fx1 = static_cast<int>(std::lround((px1 / proto_sx - lb.pad_x) / lb.scale));
    const int raw_fy1 = static_cast<int>(std::lround((py1 / proto_sy - lb.pad_y) / lb.scale));
    const int raw_fx2 = static_cast<int>(std::lround((px2 / proto_sx - lb.pad_x) / lb.scale));
    const int raw_fy2 = static_cast<int>(std::lround((py2 / proto_sy - lb.pad_y) / lb.scale));

    const int frame_w = raw_fx2 - raw_fx1;
    const int frame_h = raw_fy2 - raw_fy1;
    if (frame_w <= 0 || frame_h <= 0)
    {
        return final_mask;
    }

    cv::Mat resized;
    cv::resize(logits, resized, cv::Size(frame_w, frame_h), 0, 0, cv::INTER_LINEAR);

    // sigmoid(x) > 0.5  <=>  x > 0
    cv::Mat binary;
    cv::compare(resized, 0.0f, binary, cv::CMP_GT);

    const cv::Rect frame_rect(raw_fx1, raw_fy1, frame_w, frame_h);
    const cv::Rect inter = frame_rect & valid_box;
    if (inter.area() > 0)
    {
        const cv::Rect binary_rect(
            inter.x - frame_rect.x,
            inter.y - frame_rect.y,
            inter.width,
            inter.height);
        binary(binary_rect).copyTo(final_mask(inter));
    }

    return final_mask;
}

}  // namespace package_vision
