#include <gtest/gtest.h>

#include "package_vision/hsv_disambiguation.hpp"

#include <opencv2/imgproc.hpp>

#include <chrono>
#include <string>
#include <vector>

namespace package_vision
{
namespace
{

const std::vector<std::string> kModelNames = {
    "eart_block_biru",
    "eart_block_merah",
    "skyblock"
};

cv::Mat make_mask(const cv::Size &size, const cv::Rect &box)
{
    cv::Mat mask = cv::Mat::zeros(size, CV_8UC1);
    cv::rectangle(mask, box, cv::Scalar(255), cv::FILLED);
    return mask;
}

TEST(HsvDisambiguationTest, SolidBlueMislabeledAsSkyRelabelsToBlue)
{
    cv::Mat frame(480, 640, CV_8UC3, cv::Scalar(40, 40, 40));
    const cv::Rect box(200, 150, 100, 100);
    cv::rectangle(frame, box, cv::Scalar(220, 40, 20), cv::FILLED);

    BlockCandidate c;
    c.box = box;
    c.mask = make_mask(frame.size(), box);
    c.class_id = 2;
    c.class_name = "skyblock";
    c.confidence = 0.85f;

    std::vector<BlockCandidate> candidates{c};
    HsvDisambiguator disambiguator;
    disambiguator.refine(frame, candidates, kModelNames);

    ASSERT_EQ(candidates.size(), 1u);
    EXPECT_EQ(candidates[0].class_id, 0);
    EXPECT_EQ(candidates[0].class_name, "eart_block_biru");
    EXPECT_EQ(candidates[0].original_class_id, 2);
    EXPECT_EQ(candidates[0].original_class_name, "skyblock");
    EXPECT_TRUE(candidates[0].relabeled);
    EXPECT_GT(candidates[0].blue_ratio, 0.90f);
    EXPECT_LT(candidates[0].red_ratio, 0.05f);
}

TEST(HsvDisambiguationTest, SolidRedMislabeledAsSkyRelabelsToRed)
{
    cv::Mat frame(480, 640, CV_8UC3, cv::Scalar(40, 40, 40));
    const cv::Rect box(200, 150, 100, 100);
    cv::rectangle(frame, box, cv::Scalar(20, 30, 220), cv::FILLED);

    BlockCandidate c;
    c.box = box;
    c.mask = make_mask(frame.size(), box);
    c.class_id = 2;
    c.class_name = "skyblock";
    c.confidence = 0.82f;

    std::vector<BlockCandidate> candidates{c};
    HsvDisambiguator disambiguator;
    disambiguator.refine(frame, candidates, kModelNames);

    ASSERT_EQ(candidates.size(), 1u);
    EXPECT_EQ(candidates[0].class_id, 1);
    EXPECT_EQ(candidates[0].class_name, "eart_block_merah");
    EXPECT_EQ(candidates[0].original_class_id, 2);
    EXPECT_TRUE(candidates[0].relabeled);
    EXPECT_GT(candidates[0].red_ratio, 0.90f);
    EXPECT_LT(candidates[0].blue_ratio, 0.05f);
}

TEST(HsvDisambiguationTest, DualColorMislabeledAsEarthRelabelsToSky)
{
    cv::Mat frame(480, 640, CV_8UC3, cv::Scalar(40, 40, 40));
    const cv::Rect box(150, 150, 200, 100);
    cv::rectangle(frame, cv::Rect(150, 150, 100, 100), cv::Scalar(20, 30, 220), cv::FILLED);
    cv::rectangle(frame, cv::Rect(250, 150, 100, 100), cv::Scalar(220, 40, 20), cv::FILLED);

    BlockCandidate c;
    c.box = box;
    c.mask = make_mask(frame.size(), box);
    c.class_id = 0;
    c.class_name = "eart_block_biru";
    c.confidence = 0.78f;

    std::vector<BlockCandidate> candidates{c};
    HsvDisambiguator disambiguator;
    disambiguator.refine(frame, candidates, kModelNames);

    ASSERT_EQ(candidates.size(), 1u);
    EXPECT_EQ(candidates[0].class_id, 2);
    EXPECT_EQ(candidates[0].class_name, "skyblock");
    EXPECT_EQ(candidates[0].original_class_id, 0);
    EXPECT_TRUE(candidates[0].relabeled);
    EXPECT_GT(candidates[0].red_ratio, 0.40f);
    EXPECT_GT(candidates[0].blue_ratio, 0.40f);
}

TEST(HsvDisambiguationTest, EmptyOrSmallMaskRetainsOriginalYoloLabel)
{
    cv::Mat frame(480, 640, CV_8UC3, cv::Scalar(40, 40, 40));
    const cv::Rect box(200, 150, 100, 100);
    // Solid red background inside box, but YOLO said skyblock (ID 2)
    cv::rectangle(frame, box, cv::Scalar(20, 30, 220), cv::FILLED);

    // Case 1: completely empty mask
    BlockCandidate empty_mask_cand;
    empty_mask_cand.box = box;
    empty_mask_cand.class_id = 2;
    empty_mask_cand.class_name = "skyblock";
    empty_mask_cand.confidence = 0.80f;

    // Case 2: mask smaller than min_mask_pixels (20)
    BlockCandidate tiny_mask_cand;
    tiny_mask_cand.box = cv::Rect(350, 150, 100, 100);
    cv::rectangle(frame, tiny_mask_cand.box, cv::Scalar(20, 30, 220), cv::FILLED);
    tiny_mask_cand.mask = cv::Mat::zeros(frame.size(), CV_8UC1);
    cv::rectangle(tiny_mask_cand.mask, cv::Rect(360, 160, 3, 3), cv::Scalar(255), cv::FILLED);  // 9 px
    tiny_mask_cand.class_id = 0;
    tiny_mask_cand.class_name = "eart_block_biru";
    tiny_mask_cand.confidence = 0.75f;

    std::vector<BlockCandidate> candidates{empty_mask_cand, tiny_mask_cand};
    HsvDisambiguator disambiguator;
    disambiguator.refine(frame, candidates, kModelNames);

    ASSERT_EQ(candidates.size(), 2u);
    EXPECT_EQ(candidates[0].class_id, 2);
    EXPECT_FALSE(candidates[0].relabeled);
    EXPECT_FALSE(candidates[0].hsv_verified);

    EXPECT_EQ(candidates[1].class_id, 0);
    EXPECT_FALSE(candidates[1].relabeled);
    EXPECT_FALSE(candidates[1].hsv_verified);
}

TEST(HsvDisambiguationTest, AmbiguousColorRatiosRetainOriginalYoloLabel)
{
    cv::Mat frame(480, 640, CV_8UC3, cv::Scalar(120, 120, 120));  // gray/neutral
    const cv::Rect box(200, 150, 100, 100);
    // 20% red, 10% blue -> fails Sky (blue<15%) and fails Earth (red<30% and opposite>=8%)
    cv::rectangle(frame, cv::Rect(200, 150, 20, 100), cv::Scalar(20, 30, 220), cv::FILLED);
    cv::rectangle(frame, cv::Rect(220, 150, 10, 100), cv::Scalar(220, 40, 20), cv::FILLED);

    BlockCandidate c;
    c.box = box;
    c.mask = make_mask(frame.size(), box);
    c.class_id = 2;
    c.class_name = "skyblock";
    c.confidence = 0.77f;

    std::vector<BlockCandidate> candidates{c};
    HsvDisambiguator disambiguator;
    disambiguator.refine(frame, candidates, kModelNames);

    ASSERT_EQ(candidates.size(), 1u);
    EXPECT_EQ(candidates[0].class_id, 2);
    EXPECT_FALSE(candidates[0].relabeled);
    EXPECT_TRUE(candidates[0].hsv_verified);
    EXPECT_NEAR(candidates[0].red_ratio, 0.20f, 0.02f);
    EXPECT_NEAR(candidates[0].blue_ratio, 0.10f, 0.02f);
}

TEST(HsvDisambiguationTest, SingleSkyBlockSuppressesContainedRedAndBlueHalves)
{
    cv::Mat frame(480, 640, CV_8UC3, cv::Scalar(40, 40, 40));
    const cv::Rect sky_box(150, 150, 200, 100);
    const cv::Rect red_half(150, 150, 100, 100);
    const cv::Rect blue_half(250, 150, 100, 100);
    cv::rectangle(frame, red_half, cv::Scalar(20, 30, 220), cv::FILLED);
    cv::rectangle(frame, blue_half, cv::Scalar(220, 40, 20), cv::FILLED);

    BlockCandidate sky;
    sky.box = sky_box;
    sky.mask = make_mask(frame.size(), sky_box);
    sky.class_id = 2;
    sky.confidence = 0.80f;

    BlockCandidate blue_dup;
    blue_dup.box = blue_half;
    blue_dup.mask = make_mask(frame.size(), blue_half);
    blue_dup.class_id = 0;
    blue_dup.confidence = 0.92f;

    BlockCandidate red_dup;
    red_dup.box = red_half;
    red_dup.mask = make_mask(frame.size(), red_half);
    red_dup.class_id = 1;
    red_dup.confidence = 0.88f;

    std::vector<BlockCandidate> candidates{blue_dup, sky, red_dup};
    HsvDisambiguator disambiguator;
    disambiguator.refine(frame, candidates, kModelNames);

    ASSERT_EQ(candidates.size(), 1u);
    EXPECT_EQ(candidates[0].class_id, 2);
    EXPECT_EQ(candidates[0].box, sky_box);
}

TEST(HsvDisambiguationTest, TwoTouchingEarthBlocksSideBySideRemainTwoDetections)
{
    cv::Mat frame(480, 640, CV_8UC3, cv::Scalar(40, 40, 40));
    const cv::Rect red_box(150, 150, 100, 100);
    const cv::Rect blue_box(250, 150, 100, 100);
    cv::rectangle(frame, red_box, cv::Scalar(20, 30, 220), cv::FILLED);
    cv::rectangle(frame, blue_box, cv::Scalar(220, 40, 20), cv::FILLED);

    BlockCandidate red_block;
    red_block.box = red_box;
    red_block.mask = make_mask(frame.size(), red_box);
    red_block.class_id = 1;
    red_block.confidence = 0.90f;

    BlockCandidate blue_block;
    blue_block.box = blue_box;
    blue_block.mask = make_mask(frame.size(), blue_box);
    blue_block.class_id = 0;
    blue_block.confidence = 0.88f;

    std::vector<BlockCandidate> candidates{red_block, blue_block};
    HsvDisambiguator disambiguator;
    disambiguator.refine(frame, candidates, kModelNames);

    ASSERT_EQ(candidates.size(), 2u);
    EXPECT_EQ(candidates[0].class_id, 1);
    EXPECT_EQ(candidates[1].class_id, 0);
}

TEST(HsvDisambiguationTest, TwoTouchingEarthBlocksStackedRemainTwoDetections)
{
    cv::Mat frame(480, 640, CV_8UC3, cv::Scalar(40, 40, 40));
    const cv::Rect top_red(200, 100, 100, 100);
    const cv::Rect bottom_blue(200, 200, 100, 100);
    cv::rectangle(frame, top_red, cv::Scalar(20, 30, 220), cv::FILLED);
    cv::rectangle(frame, bottom_blue, cv::Scalar(220, 40, 20), cv::FILLED);

    BlockCandidate red_block;
    red_block.box = top_red;
    red_block.mask = make_mask(frame.size(), top_red);
    red_block.class_id = 1;
    red_block.confidence = 0.89f;

    BlockCandidate blue_block;
    blue_block.box = bottom_blue;
    blue_block.mask = make_mask(frame.size(), bottom_blue);
    blue_block.class_id = 0;
    blue_block.confidence = 0.87f;

    std::vector<BlockCandidate> candidates{red_block, blue_block};
    HsvDisambiguator disambiguator;
    disambiguator.refine(frame, candidates, kModelNames);

    ASSERT_EQ(candidates.size(), 2u);
    EXPECT_EQ(candidates[0].class_id, 1);
    EXPECT_EQ(candidates[1].class_id, 0);
}

TEST(TransferAreaTest, DetectsYellowRegionAndBlockInsideWhenEnabled)
{
    cv::Mat frame(480, 640, CV_8UC3, cv::Scalar(30, 30, 30));
    const cv::Rect yellow_zone(100, 260, 400, 180);
    cv::rectangle(frame, yellow_zone, cv::Scalar(20, 220, 220), cv::FILLED);

    TransferAreaConfig cfg;
    cfg.enable = true;
    TransferAreaDetector detector(cfg);
    const TransferAreaResult res = detector.detect(frame);

    EXPECT_TRUE(res.detected);
    EXPECT_GT(res.area_ratio, 0.20f);
    EXPECT_NEAR(res.centroid.x, 300.0f, 10.0f);
    EXPECT_NEAR(res.centroid.y, 350.0f, 10.0f);
    EXPECT_TRUE(TransferAreaDetector::is_block_in_transfer_area(cv::Rect(250, 280, 80, 80), res));
    EXPECT_FALSE(TransferAreaDetector::is_block_in_transfer_area(cv::Rect(20, 20, 60, 60), res));
}

TEST(HsvDisambiguationTest, LightweightLatencyUnderBudget)
{
    cv::Mat frame(480, 640, CV_8UC3, cv::Scalar(40, 40, 40));
    const cv::Rect box(200, 150, 120, 100);
    cv::rectangle(frame, box, cv::Scalar(220, 40, 20), cv::FILLED);

    BlockCandidate c;
    c.box = box;
    c.mask = make_mask(frame.size(), box);
    c.class_id = 2;
    c.confidence = 0.85f;

    HsvDisambiguator disambiguator;

    {
        auto warmup = std::vector<BlockCandidate>{c};
        disambiguator.refine(frame, warmup, kModelNames);
    }

    constexpr int kRuns = 20;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kRuns; ++i)
    {
        auto tmp = std::vector<BlockCandidate>{c};
        disambiguator.refine(frame, tmp, kModelNames);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double avg_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(kRuns);

    EXPECT_LT(avg_ms, 5.0);
}

}  // namespace
}  // namespace package_vision
