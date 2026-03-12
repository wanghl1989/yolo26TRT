// Copyright 2025 YOLO26 TensorRT Inference Project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "yolo26/engine.h"
#include "yolo26/types.h"

#include <gtest/gtest.h>

namespace yolo26 {
namespace {

// Test fixture for Engine tests.
class EngineTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Set up test data paths.
    test_image_path_ = "assets/test.jpg";
    onnx_path_ = "assets/yolo26x.onnx";
    engine_path_ = "assets/yolo26x.engine";
  }

  std::string test_image_path_;
  std::string onnx_path_;
  std::string engine_path_;
};

// ============================================================================
// Detection Tests
// ============================================================================

TEST_F(EngineTest, DetectionLoad) {
  EngineConfig config(onnx_path_, engine_path_, ModelType::kDetect);
  Engine engine(config);
  EXPECT_TRUE(engine.Load());
  EXPECT_TRUE(engine.IsReady());
}

TEST_F(EngineTest, DetectionInference) {
  Engine engine(onnx_path_, engine_path_, ModelType::kDetect);
  ASSERT_TRUE(engine.Load());

  cv::Mat image = cv::imread(test_image_path_);
  ASSERT_FALSE(image.empty());

  DetectionList detections = engine.Detect(image, 0.25f);
  EXPECT_FALSE(detections.empty());
}

// ============================================================================
// Type Tests
// ============================================================================

TEST(DetectionTest, DefaultConstruction) {
  Detection det;
  EXPECT_FLOAT_EQ(det.x1, 0.0f);
  EXPECT_FLOAT_EQ(det.y1, 0.0f);
  EXPECT_FLOAT_EQ(det.x2, 0.0f);
  EXPECT_FLOAT_EQ(det.y2, 0.0f);
  EXPECT_FLOAT_EQ(det.conf, 0.0f);
  EXPECT_EQ(det.class_id, 0);
}

TEST(DetectionTest, Center) {
  Detection det;
  det.x1 = 10.0f;
  det.y1 = 20.0f;
  det.x2 = 30.0f;
  det.y2 = 40.0f;

  cv::Point2f center = det.Center();
  EXPECT_FLOAT_EQ(center.x, 20.0f);
  EXPECT_FLOAT_EQ(center.y, 30.0f);
}

TEST(DetectionTest, WidthAndHeight) {
  Detection det;
  det.x1 = 10.0f;
  det.y1 = 20.0f;
  det.x2 = 30.0f;
  det.y2 = 40.0f;

  EXPECT_FLOAT_EQ(det.Width(), 20.0f);
  EXPECT_FLOAT_EQ(det.Height(), 20.0f);
}

TEST(DetectionTest, Area) {
  Detection det;
  det.x1 = 10.0f;
  det.y1 = 20.0f;
  det.x2 = 30.0f;
  det.y2 = 40.0f;

  EXPECT_FLOAT_EQ(det.Area(), 400.0f);
}

TEST(DetectionTest, IsValid) {
  Detection det;
  EXPECT_FALSE(det.IsValid());

  det.x1 = 10.0f;
  det.y1 = 20.0f;
  det.x2 = 30.0f;
  det.y2 = 40.0f;
  EXPECT_TRUE(det.IsValid());

  det.x2 = 5.0f;  // Invalid: x2 < x1
  EXPECT_FALSE(det.IsValid());
}

TEST(DetectionTest, ClipToImage) {
  Detection det;
  det.x1 = -10.0f;
  det.y1 = -5.0f;
  det.x2 = 110.0f;
  det.y2 = 105.0f;

  det.ClipToImage(100, 100);

  EXPECT_GE(det.x1, 0.0f);
  EXPECT_GE(det.y1, 0.0f);
  EXPECT_LE(det.x2, 99.0f);
  EXPECT_LE(det.y2, 99.0f);
}

// ============================================================================
// KeyPoint Tests
// ============================================================================

TEST(KeyPointTest, DefaultConstruction) {
  KeyPoint kp;
  EXPECT_FLOAT_EQ(kp.x, 0.0f);
  EXPECT_FLOAT_EQ(kp.y, 0.0f);
  EXPECT_FLOAT_EQ(kp.conf, 0.0f);
}

TEST(KeyPointTest, ParameterizedConstruction) {
  KeyPoint kp(10.0f, 20.0f, 0.5f);
  EXPECT_FLOAT_EQ(kp.x, 10.0f);
  EXPECT_FLOAT_EQ(kp.y, 20.0f);
  EXPECT_FLOAT_EQ(kp.conf, 0.5f);
}

// ============================================================================
// ModelType Tests
// ============================================================================

TEST(ModelTypeTest, Values) {
  EXPECT_EQ(static_cast<int>(ModelType::kDetect), 0);
  EXPECT_EQ(static_cast<int>(ModelType::kPose), 1);
  EXPECT_EQ(static_cast<int>(ModelType::kObb), 2);
  EXPECT_EQ(static_cast<int>(ModelType::kSeg), 3);
}

}  // namespace
}  // namespace yolo26

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
