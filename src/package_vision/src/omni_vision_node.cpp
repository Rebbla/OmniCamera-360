#include "package_vision/omni_vision_node.hpp"

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <cv_bridge/cv_bridge.hpp>
#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <diagnostic_msgs/msg/key_value.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace package_vision
{

namespace fs = std::filesystem;

namespace
{

diagnostic_msgs::msg::KeyValue make_kv(const std::string &key, const std::string &value)
{
    diagnostic_msgs::msg::KeyValue kv;
    kv.key = key;
    kv.value = value;
    return kv;
}

std::string format_double(double value, int precision = 2)
{
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << value;
    return oss.str();
}

}  // namespace

OmniVisionNode::OmniVisionNode(const rclcpp::NodeOptions &options)
    : Node("omni_vision_node", options)
{
    // Load default config YAML as fallback when parameters are not overridden via CLI/launch.
    std::string config_file = declare_parameter<std::string>("config_file", "");
    if (config_file.empty())
    {
        try
        {
            const std::string default_cfg =
                ament_index_cpp::get_package_share_directory("package_vision") +
                "/config/omni_vision.yaml";
            if (fs::exists(default_cfg))
            {
                config_file = default_cfg;
            }
        }
        catch (const std::exception &)
        {
            config_file.clear();
        }
    }

    YAML::Node cfg;
    if (!config_file.empty() && fs::exists(config_file))
    {
        try
        {
            cfg = YAML::LoadFile(config_file);
            if (cfg["omni_vision_node"] && cfg["omni_vision_node"]["ros__parameters"])
            {
                cfg = cfg["omni_vision_node"]["ros__parameters"];
            }
        }
        catch (const std::exception &e)
        {
            RCLCPP_WARN(
                get_logger(),
                "Failed to read config YAML '%s': %s (using parameter defaults)",
                config_file.c_str(),
                e.what());
            cfg = YAML::Node();
        }
    }

    // Declare all parameters so ROS 2 CLI overrides and introspection work cleanly.
    declare_parameter<std::string>("image_topic", "/omni/image_raw");
    declare_parameter<std::string>("detections_topic", "/omni/detections");
    declare_parameter<std::string>("detections_json_topic", "/omni/detections_json");
    declare_parameter<std::string>("debug_image_topic", "/omni/debug_image");
    declare_parameter<std::string>("transfer_area_topic", "/omni/transfer_area");

    declare_parameter<std::string>("model_path", "");
    declare_parameter<std::string>("metadata_path", "");
    declare_parameter<std::string>("device", "CPU");
    declare_parameter<double>("conf", 0.50);
    declare_parameter<double>("iou", 0.45);
    declare_parameter<int>("max_detections", 20);

    declare_parameter<std::string>("image_qos", "best_effort");
    declare_parameter<bool>("publish_debug", true);
    declare_parameter<bool>("publish_json", true);
    declare_parameter<std::string>("debug_qos", "reliable");

    declare_parameter<double>("input_timeout_ms", 1000.0);
    declare_parameter<double>("diagnostics_period_ms", 250.0);

    declare_parameter<bool>("hsv_disambiguation.enable", true);
    declare_parameter<int>("hsv_disambiguation.red_h1_max", 10);
    declare_parameter<int>("hsv_disambiguation.red_h2_min", 165);
    declare_parameter<int>("hsv_disambiguation.red_s_min", 70);
    declare_parameter<int>("hsv_disambiguation.red_v_min", 50);
    declare_parameter<int>("hsv_disambiguation.blue_h_min", 95);
    declare_parameter<int>("hsv_disambiguation.blue_h_max", 130);
    declare_parameter<int>("hsv_disambiguation.blue_s_min", 70);
    declare_parameter<int>("hsv_disambiguation.blue_v_min", 50);
    declare_parameter<double>("hsv_disambiguation.sky_min_red_ratio", 0.15);
    declare_parameter<double>("hsv_disambiguation.sky_min_blue_ratio", 0.15);
    declare_parameter<double>("hsv_disambiguation.earth_min_primary_ratio", 0.30);
    declare_parameter<double>("hsv_disambiguation.earth_max_opposite_ratio", 0.08);
    declare_parameter<int>("hsv_disambiguation.min_mask_pixels", 20);
    declare_parameter<double>("hsv_disambiguation.containment_ios_threshold", 0.60);
    declare_parameter<double>("hsv_disambiguation.cross_class_iou_threshold", 0.55);

    declare_parameter<bool>("transfer_area.enable", false);
    declare_parameter<double>("transfer_area.downscale_factor", 0.5);
    declare_parameter<int>("transfer_area.yellow_h_min", 18);
    declare_parameter<int>("transfer_area.yellow_h_max", 35);
    declare_parameter<int>("transfer_area.yellow_s_min", 80);
    declare_parameter<int>("transfer_area.yellow_v_min", 70);
    declare_parameter<double>("transfer_area.min_area_ratio", 0.02);

    const auto &overrides = get_node_parameters_interface()->get_parameter_overrides();
    auto is_overridden = [&](const std::string &name) { return overrides.count(name) > 0; };

    auto str_val = [&](const std::string &name, const std::string &def) -> std::string {
        if (is_overridden(name))
        {
            return get_parameter(name).as_string();
        }
        if (cfg && cfg[name])
        {
            return cfg[name].as<std::string>();
        }
        return def;
    };
    auto int_val = [&](const std::string &name, int def) -> int {
        if (is_overridden(name))
        {
            return static_cast<int>(get_parameter(name).as_int());
        }
        if (cfg && cfg[name])
        {
            return cfg[name].as<int>();
        }
        return def;
    };
    auto dbl_val = [&](const std::string &name, double def) -> double {
        if (is_overridden(name))
        {
            return get_parameter(name).as_double();
        }
        if (cfg && cfg[name])
        {
            return cfg[name].as<double>();
        }
        return def;
    };
    auto bool_val = [&](const std::string &name, bool def) -> bool {
        if (is_overridden(name))
        {
            return get_parameter(name).as_bool();
        }
        if (cfg && cfg[name])
        {
            return cfg[name].as<bool>();
        }
        return def;
    };

    auto nested_bool = [&](const std::string &sec, const std::string &key, bool def) -> bool {
        const std::string full = sec + "." + key;
        if (is_overridden(full))
        {
            return get_parameter(full).as_bool();
        }
        if (cfg && cfg[sec] && cfg[sec][key])
        {
            return cfg[sec][key].as<bool>();
        }
        return def;
    };
    auto nested_int = [&](const std::string &sec, const std::string &key, int def) -> int {
        const std::string full = sec + "." + key;
        if (is_overridden(full))
        {
            return static_cast<int>(get_parameter(full).as_int());
        }
        if (cfg && cfg[sec] && cfg[sec][key])
        {
            return cfg[sec][key].as<int>();
        }
        return def;
    };
    auto nested_dbl = [&](const std::string &sec, const std::string &key, double def) -> double {
        const std::string full = sec + "." + key;
        if (is_overridden(full))
        {
            return get_parameter(full).as_double();
        }
        if (cfg && cfg[sec] && cfg[sec][key])
        {
            return cfg[sec][key].as<double>();
        }
        return def;
    };

    image_topic_ = str_val("image_topic", "/omni/image_raw");
    detections_topic_ = str_val("detections_topic", "/omni/detections");
    detections_json_topic_ = str_val("detections_json_topic", "/omni/detections_json");
    debug_image_topic_ = str_val("debug_image_topic", "/omni/debug_image");
    transfer_area_topic_ = str_val("transfer_area_topic", "/omni/transfer_area");

    std::string model_path = str_val("model_path", "");
    const std::string metadata_path = str_val("metadata_path", "");
    const std::string device = str_val("device", "CPU");
    const double conf = dbl_val("conf", 0.50);
    const double iou = dbl_val("iou", 0.45);
    const int max_detections = std::max(1, int_val("max_detections", 20));

    const std::string image_qos_mode = str_val("image_qos", "best_effort");
    publish_debug_ = bool_val("publish_debug", true);
    publish_json_ = bool_val("publish_json", true);
    const std::string debug_qos_mode = str_val("debug_qos", "reliable");

    input_timeout_ms_ = dbl_val("input_timeout_ms", 1000.0);
    const double diagnostics_period_ms = dbl_val("diagnostics_period_ms", 250.0);
    if (!std::isfinite(input_timeout_ms_) || input_timeout_ms_ <= 0.0)
    {
        throw std::invalid_argument("Parameter 'input_timeout_ms' must be positive");
    }
    if (!std::isfinite(diagnostics_period_ms) || diagnostics_period_ms <= 0.0)
    {
        throw std::invalid_argument("Parameter 'diagnostics_period_ms' must be positive");
    }

    if (model_path.empty())
    {
        model_path =
            ament_index_cpp::get_package_share_directory("package_vision") + "/models/best.xml";
    }

    // Configure HSV Disambiguator (VR-03 & VR-05)
    HsvDisambiguationConfig hsv_cfg;
    hsv_cfg.enable = nested_bool("hsv_disambiguation", "enable", true);
    hsv_cfg.red_h1_max = nested_int("hsv_disambiguation", "red_h1_max", 10);
    hsv_cfg.red_h2_min = nested_int("hsv_disambiguation", "red_h2_min", 165);
    hsv_cfg.red_s_min = nested_int("hsv_disambiguation", "red_s_min", 70);
    hsv_cfg.red_v_min = nested_int("hsv_disambiguation", "red_v_min", 50);
    hsv_cfg.blue_h_min = nested_int("hsv_disambiguation", "blue_h_min", 95);
    hsv_cfg.blue_h_max = nested_int("hsv_disambiguation", "blue_h_max", 130);
    hsv_cfg.blue_s_min = nested_int("hsv_disambiguation", "blue_s_min", 70);
    hsv_cfg.blue_v_min = nested_int("hsv_disambiguation", "blue_v_min", 50);
    hsv_cfg.sky_min_red_ratio = static_cast<float>(nested_dbl("hsv_disambiguation", "sky_min_red_ratio", 0.15));
    hsv_cfg.sky_min_blue_ratio = static_cast<float>(nested_dbl("hsv_disambiguation", "sky_min_blue_ratio", 0.15));
    hsv_cfg.earth_min_primary_ratio = static_cast<float>(nested_dbl("hsv_disambiguation", "earth_min_primary_ratio", 0.30));
    hsv_cfg.earth_max_opposite_ratio = static_cast<float>(nested_dbl("hsv_disambiguation", "earth_max_opposite_ratio", 0.08));
    hsv_cfg.min_mask_pixels = nested_int("hsv_disambiguation", "min_mask_pixels", 20);
    hsv_cfg.containment_ios_threshold = static_cast<float>(nested_dbl("hsv_disambiguation", "containment_ios_threshold", 0.60));
    hsv_cfg.cross_class_iou_threshold = static_cast<float>(nested_dbl("hsv_disambiguation", "cross_class_iou_threshold", 0.55));
    hsv_disambiguator_.set_config(hsv_cfg);

    // Configure optional Transfer Area detector (VR-06 / P2)
    TransferAreaConfig ta_cfg;
    ta_cfg.enable = nested_bool("transfer_area", "enable", false);
    ta_cfg.downscale_factor = nested_dbl("transfer_area", "downscale_factor", 0.5);
    ta_cfg.yellow_h_min = nested_int("transfer_area", "yellow_h_min", 18);
    ta_cfg.yellow_h_max = nested_int("transfer_area", "yellow_h_max", 35);
    ta_cfg.yellow_s_min = nested_int("transfer_area", "yellow_s_min", 80);
    ta_cfg.yellow_v_min = nested_int("transfer_area", "yellow_v_min", 70);
    ta_cfg.min_area_ratio = static_cast<float>(nested_dbl("transfer_area", "min_area_ratio", 0.02));
    transfer_area_enabled_ = ta_cfg.enable;
    transfer_area_detector_.set_config(ta_cfg);

    // Load & validate OpenVINO model + metadata at startup (PRD Sections 5 & 6)
    try
    {
        predictor_ = std::make_unique<Predictor>(
            model_path,
            device,
            static_cast<float>(conf),
            static_cast<float>(iou),
            static_cast<size_t>(max_detections),
            metadata_path);
    }
    catch (const std::exception &e)
    {
        RCLCPP_FATAL(
            get_logger(),
            "Startup model/metadata validation failed (model_path='%s', metadata_path='%s'): %s",
            model_path.c_str(),
            metadata_path.empty() ? "<auto>" : metadata_path.c_str(),
            e.what());
        throw;
    }

    const auto &info = predictor_->model_info();
    std::ostringstream cls_list;
    for (size_t i = 0; i < info.class_names.size(); ++i)
    {
        if (i > 0)
        {
            cls_list << ", ";
        }
        cls_list << i << ":" << info.class_names[i];
    }

    RCLCPP_INFO(get_logger(), "Loaded OpenVINO model: %s", info.model_path.c_str());
    RCLCPP_INFO(get_logger(), "Loaded metadata: %s", info.metadata_path.c_str());
    RCLCPP_INFO(
        get_logger(),
        "Model tensors: input=1x3x%dx%d | predictions=1x%zux%zu | prototypes=1x%zux%zux%zu | device=%s (exec=%s)",
        info.input_size,
        info.input_size,
        info.prediction_channels,
        info.num_predictions,
        info.mask_channels,
        info.proto_height,
        info.proto_width,
        info.device.c_str(),
        info.execution_devices.c_str());
    RCLCPP_INFO(get_logger(), "Classes (%zu): [%s]", info.class_names.size(), cls_list.str().c_str());
    RCLCPP_INFO(
        get_logger(),
        "Topics: in='%s' | out='%s' | debug='%s' (enabled=%s) | transfer_area='%s' (enabled=%s)",
        image_topic_.c_str(),
        detections_topic_.c_str(),
        debug_image_topic_.c_str(),
        publish_debug_ ? "true" : "false",
        transfer_area_topic_.c_str(),
        transfer_area_enabled_ ? "true" : "false");

    // Publishers
    detections_pub_ =
        create_publisher<package_vision::msg::BlockDetectionArray>(detections_topic_, 10);

    if (publish_json_)
    {
        detections_json_pub_ = create_publisher<std_msgs::msg::String>(detections_json_topic_, 10);
    }

    if (publish_debug_)
    {
        rclcpp::QoS debug_qos(rclcpp::KeepLast(1));
        if (debug_qos_mode == "best_effort")
        {
            debug_qos.best_effort();
        }
        else
        {
            debug_qos.reliable();
        }
        debug_pub_ = create_publisher<sensor_msgs::msg::Image>(debug_image_topic_, debug_qos);
    }

    if (transfer_area_enabled_)
    {
        transfer_area_pub_ =
            create_publisher<package_vision::msg::TransferArea>(transfer_area_topic_, 10);
    }

    diagnostics_pub_ = create_publisher<diagnostic_msgs::msg::DiagnosticArray>("/diagnostics", 10);

    // Input Image Subscriber: KeepLast(1) drops stale frames so inference always runs on the newest frame.
    rclcpp::QoS image_qos(rclcpp::KeepLast(1));
    if (image_qos_mode == "reliable")
    {
        image_qos.reliable();
    }
    else
    {
        image_qos.best_effort();
    }
    image_sub_ = create_subscription<sensor_msgs::msg::Image>(
        image_topic_,
        image_qos,
        std::bind(&OmniVisionNode::image_callback, this, std::placeholders::_1));

    // Watchdog timer for camera disconnect diagnostics (PRD Section 6 & Stage 3)
    const auto period = std::chrono::milliseconds(static_cast<int64_t>(std::lround(diagnostics_period_ms)));
    watchdog_timer_ = create_wall_timer(
        period,
        std::bind(&OmniVisionNode::watchdog_callback, this));
}

void OmniVisionNode::image_callback(const sensor_msgs::msg::Image::ConstSharedPtr &msg)
{
    const auto t_start = std::chrono::steady_clock::now();

    cv_bridge::CvImageConstPtr cv_ptr;
    try
    {
        cv_ptr = cv_bridge::toCvShare(msg, sensor_msgs::image_encodings::BGR8);
    }
    catch (const cv_bridge::Exception &e)
    {
        RCLCPP_WARN_THROTTLE(
            get_logger(),
            *get_clock(),
            2000,
            "cv_bridge BGR8 conversion failed on '%s' (encoding='%s'): %s",
            image_topic_.c_str(),
            msg->encoding.c_str(),
            e.what());
        publish_diagnostics(
            diagnostic_msgs::msg::DiagnosticStatus::WARN,
            "CONVERSION_ERROR",
            std::string("Image conversion to BGR8 failed: ") + e.what(),
            -1.0);
        return;
    }

    const cv::Mat &frame = cv_ptr->image;
    if (frame.empty())
    {
        RCLCPP_WARN_THROTTLE(
            get_logger(),
            *get_clock(),
            2000,
            "Received empty image frame on '%s'; skipping detection publication",
            image_topic_.c_str());
        return;
    }

    const bool recovered = stream_stalled_;
    has_received_frame_ = true;
    stream_stalled_ = false;
    last_frame_steady_ = t_start;
    last_frame_header_ = msg->header;
    last_frame_width_ = frame.cols;
    last_frame_height_ = frame.rows;

    if (recovered)
    {
        RCLCPP_INFO(
            get_logger(),
            "Input stream recovered on '%s' (first recovered frame stamp=%d.%09u, %dx%d)",
            image_topic_.c_str(),
            msg->header.stamp.sec,
            msg->header.stamp.nanosec,
            frame.cols,
            frame.rows);
    }

    // 1. Run YOLOv8s-seg OpenVINO inference (VR-01, VR-02)
    const std::vector<RawDetection> raw_dets = predictor_->predict(frame);

    // 2. Per-mask HSV verification & Sky/Earth disambiguation (VR-03, VR-04)
    std::vector<BlockCandidate> candidates;
    candidates.reserve(raw_dets.size());
    for (const auto &rd : raw_dets)
    {
        BlockCandidate c;
        c.box = rd.box;
        c.mask = rd.mask;
        c.class_id = rd.class_id;
        c.class_name = rd.class_name;
        c.confidence = rd.confidence;
        candidates.push_back(std::move(c));
    }
    hsv_disambiguator_.refine(frame, candidates, predictor_->class_names());

    // 3. Build per-frame observations & ROS 2 detection array (including empty list if 0 objects)
    package_vision::msg::BlockDetectionArray out_msg;
    out_msg.header = msg->header;
    out_msg.image_width = static_cast<uint32_t>(frame.cols);
    out_msg.image_height = static_cast<uint32_t>(frame.rows);
    out_msg.locked_track_id = -1;
    out_msg.detections.reserve(candidates.size());

    std::vector<BlockObservation> observations;
    observations.reserve(candidates.size());

    for (const auto &c : candidates)
    {
        const CentroidResult centroid = compute_centroid(c.mask, c.box, frame.size());

        BlockObservation obs;
        obs.class_id = c.class_id;
        obs.class_name = c.class_name;
        obs.original_class_id = c.original_class_id;
        obs.original_class_name = c.original_class_name;
        obs.confidence = c.confidence;
        obs.bbox_px = c.box;
        obs.u_px = centroid.u_px;
        obs.v_px = centroid.v_px;
        obs.centroid_source = centroid.source;
        obs.red_ratio = c.red_ratio;
        obs.blue_ratio = c.blue_ratio;
        obs.relabeled = c.relabeled;
        obs.mask = c.mask;

        package_vision::msg::BlockDetection det_msg;
        det_msg.class_id = obs.class_id;
        det_msg.class_name = obs.class_name;
        det_msg.original_class_id = obs.original_class_id;
        det_msg.original_class_name = obs.original_class_name;
        det_msg.confidence = obs.confidence;
        det_msg.bbox_px.x = obs.bbox_px.x;
        det_msg.bbox_px.y = obs.bbox_px.y;
        det_msg.bbox_px.width = obs.bbox_px.width;
        det_msg.bbox_px.height = obs.bbox_px.height;
        det_msg.u_px = obs.u_px;
        det_msg.v_px = obs.v_px;
        det_msg.centroid_source = obs.centroid_source;
        det_msg.red_ratio = obs.red_ratio;
        det_msg.blue_ratio = obs.blue_ratio;
        det_msg.relabeled = obs.relabeled;
        det_msg.track_id = -1;
        det_msg.is_locked = false;
        det_msg.solidity = 0.0f;
        det_msg.rectangularity = 0.0f;

        out_msg.detections.push_back(std::move(det_msg));
        observations.push_back(std::move(obs));
    }

    detections_pub_->publish(out_msg);

    if (publish_json_ && detections_json_pub_)
    {
        std_msgs::msg::String json_msg;
        json_msg.data = format_detections_json(
            msg->header.stamp.sec,
            msg->header.stamp.nanosec,
            msg->header.frame_id,
            frame.cols,
            frame.rows,
            observations);
        detections_json_pub_->publish(json_msg);
    }

    // 4. Optional VR-06 Transfer Area yellow contour detection
    TransferAreaResult ta_result;
    if (transfer_area_enabled_)
    {
        ta_result = transfer_area_detector_.detect(frame);
        if (transfer_area_pub_)
        {
            package_vision::msg::TransferArea ta_msg;
            ta_msg.header = msg->header;
            ta_msg.detected = ta_result.detected;
            ta_msg.bbox_px.x = ta_result.bbox.x;
            ta_msg.bbox_px.y = ta_result.bbox.y;
            ta_msg.bbox_px.width = ta_result.bbox.width;
            ta_msg.bbox_px.height = ta_result.bbox.height;
            ta_msg.u_px = ta_result.centroid.x;
            ta_msg.v_px = ta_result.centroid.y;
            ta_msg.area_ratio = ta_result.area_ratio;
            transfer_area_pub_->publish(ta_msg);
        }
    }

    const double fps = fps_calculator_.update();
    const auto t_end = std::chrono::steady_clock::now();
    last_latency_ms_ = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    last_detection_count_ = observations.size();

    // 5. Optional VR-05 debug overlay image
    if (publish_debug_ && debug_pub_)
    {
        cv::Mat canvas = frame.clone();
        draw_debug_overlay(canvas, observations, ta_result, fps, last_latency_ms_);
        cv_bridge::CvImage dbg_img(msg->header, sensor_msgs::image_encodings::BGR8, canvas);
        debug_pub_->publish(*dbg_img.toImageMsg());
    }

    if (recovered)
    {
        publish_diagnostics(
            diagnostic_msgs::msg::DiagnosticStatus::OK,
            "RECOVERED",
            "Input stream recovered",
            0.0);
    }
}

void OmniVisionNode::watchdog_callback()
{
    if (!has_received_frame_)
    {
        publish_diagnostics(
            diagnostic_msgs::msg::DiagnosticStatus::WARN,
            "WAITING",
            "Waiting for first input frame on " + image_topic_,
            -1.0);
        return;
    }

    const auto now = std::chrono::steady_clock::now();
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(now - last_frame_steady_).count();

    if (elapsed_ms > input_timeout_ms_)
    {
        if (!stream_stalled_)
        {
            stream_stalled_ = true;
            RCLCPP_WARN(
                get_logger(),
                "Input stream stalled on '%s': %.1f ms since last frame (timeout=%.1f ms). "
                "Stopping /omni/detections publication until a new frame arrives.",
                image_topic_.c_str(),
                elapsed_ms,
                input_timeout_ms_);
        }
        else
        {
            RCLCPP_WARN_THROTTLE(
                get_logger(),
                *get_clock(),
                5000,
                "Input stream still stalled on '%s': %.1f ms since last frame.",
                image_topic_.c_str(),
                elapsed_ms);
        }

        publish_diagnostics(
            diagnostic_msgs::msg::DiagnosticStatus::ERROR,
            "STALLED",
            "Input stream stalled (camera disconnected or no frames within timeout)",
            elapsed_ms);
    }
    else
    {
        publish_diagnostics(
            diagnostic_msgs::msg::DiagnosticStatus::OK,
            "OK",
            "Input stream active",
            elapsed_ms);
    }
}

void OmniVisionNode::publish_diagnostics(
    uint8_t level,
    const std::string &state,
    const std::string &message,
    double ms_since_last_frame)
{
    if (!diagnostics_pub_)
    {
        return;
    }

    diagnostic_msgs::msg::DiagnosticArray diag_arr;
    diag_arr.header.stamp = now();

    diagnostic_msgs::msg::DiagnosticStatus status;
    status.level = level;
    status.name = "package_vision/omni_vision_node";
    status.message = message;
    status.hardware_id = image_topic_;

    status.values.push_back(make_kv("state", state));
    status.values.push_back(make_kv("input_topic", image_topic_));
    status.values.push_back(make_kv("input_timeout_ms", format_double(input_timeout_ms_, 1)));
    status.values.push_back(make_kv("ms_since_last_frame", format_double(ms_since_last_frame, 1)));
    status.values.push_back(make_kv("fps", format_double(fps_calculator_.value(), 1)));
    status.values.push_back(make_kv("last_latency_ms", format_double(last_latency_ms_, 2)));
    status.values.push_back(make_kv("last_detection_count", std::to_string(last_detection_count_)));
    status.values.push_back(
        make_kv("resolution", std::to_string(last_frame_width_) + "x" + std::to_string(last_frame_height_)));
    status.values.push_back(make_kv("last_frame_stamp_sec", std::to_string(last_frame_header_.stamp.sec)));
    status.values.push_back(make_kv("last_frame_stamp_nanosec", std::to_string(last_frame_header_.stamp.nanosec)));
    status.values.push_back(make_kv("publish_debug", publish_debug_ ? "true" : "false"));

    diag_arr.status.push_back(std::move(status));
    diagnostics_pub_->publish(diag_arr);
}

}  // namespace package_vision
