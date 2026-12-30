#include <gtest/gtest.h>

#include "package_vision/predictor.hpp"

#include <opencv2/core.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace package_vision
{

struct PredictorTestAccess
{
    static std::vector<RawDetection> decode(
        const Predictor &predictor,
        const cv::Size &image_size,
        const ov::Tensor &boxes,
        const ov::Tensor &proto)
    {
        const LetterboxInfo lb = predictor.compute_letterbox(image_size);
        return predictor.postprocess(image_size, boxes, proto, lb);
    }
};

namespace
{

std::filesystem::path write_temp_yaml(const std::string &filename, const std::string &content)
{
    const auto path = std::filesystem::temp_directory_path() / filename;
    std::ofstream ofs(path);
    ofs << content;
    ofs.close();
    return path;
}

TEST(PredictorTest, LoadsExportedModelAndValidatesTensors)
{
    Predictor predictor(TEST_MODEL_PATH, "CPU", 0.5f, 0.45f, 20, TEST_METADATA_PATH);

    const auto &info = predictor.model_info();
    EXPECT_EQ(info.input_size, 640);
    EXPECT_EQ(info.prediction_channels, 39u);
    EXPECT_EQ(info.num_predictions, 8400u);
    EXPECT_EQ(info.mask_channels, 32u);
    EXPECT_EQ(info.proto_height, 160u);
    EXPECT_EQ(info.proto_width, 160u);
    EXPECT_EQ(
        predictor.class_names(),
        (std::vector<std::string>{"eart_block_biru", "eart_block_merah", "skyblock"}));

    cv::Mat blank(480, 640, CV_8UC3, cv::Scalar(30, 30, 30));
    EXPECT_NO_THROW((void)predictor.predict(blank));
}

TEST(PredictorTest, FailsWithPathAndReasonWhenModelMissing)
{
    const std::string missing = "/tmp/nonexistent_package_vision_model_12345.xml";
    try
    {
        Predictor predictor(missing);
        FAIL() << "Expected exception for missing model path";
    }
    catch (const std::runtime_error &e)
    {
        const std::string msg = e.what();
        EXPECT_NE(msg.find(missing), std::string::npos);
    }
}

TEST(PredictorTest, FailsWithPathAndReasonWhenMetadataMissing)
{
    const std::string missing_meta = "/tmp/nonexistent_package_vision_metadata_12345.yaml";
    try
    {
        Predictor predictor(TEST_MODEL_PATH, "CPU", 0.5f, 0.45f, 20, missing_meta);
        FAIL() << "Expected exception for missing metadata";
    }
    catch (const std::runtime_error &e)
    {
        const std::string msg = e.what();
        EXPECT_NE(msg.find(missing_meta), std::string::npos);
    }
}

TEST(PredictorTest, FailsWithPathAndReasonWhenMetadataClassCountMismatches)
{
    const auto bad_meta = write_temp_yaml(
        "pv_bad_classes.yaml",
        "task: segment\n"
        "imgsz: [640, 640]\n"
        "channels: 3\n"
        "names:\n"
        "  0: only_one_class\n");

    try
    {
        Predictor predictor(TEST_MODEL_PATH, "CPU", 0.5f, 0.45f, 20, bad_meta.string());
        std::filesystem::remove(bad_meta);
        FAIL() << "Expected exception for mismatched class count";
    }
    catch (const std::runtime_error &e)
    {
        const std::string msg = e.what();
        EXPECT_NE(msg.find(bad_meta.string()), std::string::npos);
        EXPECT_NE(msg.find("mismatch"), std::string::npos);
    }
    std::filesystem::remove(bad_meta);
}

TEST(PredictorTest, FailsWithPathAndReasonWhenMetadataImgszMismatches)
{
    const auto bad_meta = write_temp_yaml(
        "pv_bad_imgsz.yaml",
        "task: segment\n"
        "imgsz: [320, 320]\n"
        "channels: 3\n"
        "names:\n"
        "  0: eart_block_biru\n"
        "  1: eart_block_merah\n"
        "  2: skyblock\n");

    try
    {
        Predictor predictor(TEST_MODEL_PATH, "CPU", 0.5f, 0.45f, 20, bad_meta.string());
        std::filesystem::remove(bad_meta);
        FAIL() << "Expected exception for mismatched imgsz";
    }
    catch (const std::runtime_error &e)
    {
        const std::string msg = e.what();
        EXPECT_NE(msg.find(bad_meta.string()), std::string::npos);
        EXPECT_NE(msg.find("imgsz"), std::string::npos);
    }
    std::filesystem::remove(bad_meta);
}

TEST(PredictorTest, MapsBoxesAndMasksAccuratelyOnRectangularImages)
{
    Predictor predictor(TEST_MODEL_PATH, "CPU", 0.5f, 0.45f, 20, TEST_METADATA_PATH);

    // Test multiple rectangular aspect ratios including 1280x700 (pad_y=145, not divisible by 4)
    const std::vector<cv::Size> sizes = {
        cv::Size(1280, 720),
        cv::Size(1280, 700),
        cv::Size(640, 480)
    };

    for (const auto &sz : sizes)
    {
        const LetterboxInfo lb = predictor.compute_letterbox(sz);

        // Place a synthetic target box in source image coordinates
        const cv::Rect gt_box(sz.width / 4, sz.height / 5, sz.width / 4, sz.height / 3);
        const float cx_lb = (gt_box.x + gt_box.width * 0.5f) * lb.scale + lb.pad_x;
        const float cy_lb = (gt_box.y + gt_box.height * 0.5f) * lb.scale + lb.pad_y;
        const float w_lb = gt_box.width * lb.scale;
        const float h_lb = gt_box.height * lb.scale;

        ov::Tensor boxes(ov::element::f32, {1, 39, 1});
        std::fill_n(boxes.data<float>(), boxes.get_size(), 0.0f);
        float *b = boxes.data<float>();
        b[0] = cx_lb;
        b[1] = cy_lb;
        b[2] = w_lb;
        b[3] = h_lb;
        b[4 + 1] = 0.92f;  // eart_block_merah
        b[7] = 1.0f;       // mask coeff 0

        // Activate prototype channel 0 inside the exact letterboxed box region
        ov::Tensor proto(ov::element::f32, {1, 32, 160, 160});
        std::fill_n(proto.data<float>(), proto.get_size(), -2.0f);
        float *p0 = proto.data<float>();
        const float psx = 160.0f / 640.0f;
        const float psy = 160.0f / 640.0f;
        const int px1 = static_cast<int>(std::floor((cx_lb - w_lb * 0.5f) * psx));
        const int py1 = static_cast<int>(std::floor((cy_lb - h_lb * 0.5f) * psy));
        const int px2 = static_cast<int>(std::ceil((cx_lb + w_lb * 0.5f) * psx));
        const int py2 = static_cast<int>(std::ceil((cy_lb + h_lb * 0.5f) * psy));
        for (int y = std::max(0, py1); y < std::min(160, py2); ++y)
        {
            for (int x = std::max(0, px1); x < std::min(160, px2); ++x)
            {
                p0[y * 160 + x] = 4.0f;
            }
        }

        const auto dets = PredictorTestAccess::decode(predictor, sz, boxes, proto);
        ASSERT_EQ(dets.size(), 1u);
        EXPECT_EQ(dets[0].class_id, 1);
        EXPECT_EQ(dets[0].class_name, "eart_block_merah");
        EXPECT_NEAR(dets[0].box.x, gt_box.x, 2);
        EXPECT_NEAR(dets[0].box.y, gt_box.y, 2);
        EXPECT_NEAR(dets[0].box.width, gt_box.width, 2);
        EXPECT_NEAR(dets[0].box.height, gt_box.height, 2);
        EXPECT_EQ(dets[0].mask.size(), sz);

        const int total_mask_px = cv::countNonZero(dets[0].mask);
        const int box_mask_px = cv::countNonZero(dets[0].mask(dets[0].box));
        EXPECT_GT(total_mask_px, gt_box.area() * 0.8);
        EXPECT_EQ(total_mask_px, box_mask_px);
    }
}

TEST(PredictorTest, PreservesCrossClassOverlapAndSuppressesSameClassDuplicates)
{
    Predictor predictor(TEST_MODEL_PATH, "CPU", 0.5f, 0.45f, 20, TEST_METADATA_PATH);
    constexpr int kCandidates = 4;
    ov::Tensor boxes(ov::element::f32, {1, 39, kCandidates});
    std::fill_n(boxes.data<float>(), boxes.get_size(), 0.0f);
    auto set = [&](int ch, int idx, float v) {
        boxes.data<float>()[ch * kCandidates + idx] = v;
    };

    for (int i = 0; i < kCandidates; ++i)
    {
        set(0, i, 320.0f);
        set(1, i, 320.0f);
        set(2, i, 160.0f);
        set(3, i, 160.0f);
        set(4 + (i % 3), i, i == 3 ? 0.80f : 0.95f);
        set(7, i, 1.0f);
    }

    ov::Tensor proto(ov::element::f32, {1, 32, 160, 160});
    std::fill_n(proto.data<float>(), proto.get_size(), 1.0f);

    const auto result = PredictorTestAccess::decode(predictor, cv::Size(640, 480), boxes, proto);
    ASSERT_EQ(result.size(), 3u);

    std::vector<int> classes;
    for (const auto &d : result)
    {
        classes.push_back(d.class_id);
        EXPECT_FLOAT_EQ(d.confidence, 0.95f);
    }
    std::sort(classes.begin(), classes.end());
    EXPECT_EQ(classes, (std::vector<int>{0, 1, 2}));
}

}  // namespace
}  // namespace package_vision
