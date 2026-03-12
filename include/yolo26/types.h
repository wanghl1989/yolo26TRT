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

#ifndef YOLO26_TYPES_H_
#define YOLO26_TYPES_H_

#include <opencv2/opencv.hpp>
#include <memory>
#include <vector>

// Export macros for dynamic library
#ifdef YOLO26_EXPORTS
#define YOLO26_API __attribute__((visibility("default")))
#else
#define YOLO26_API
#endif

namespace yolo26 {

// Supported YOLO26 model types.
enum class ModelType {
  kDetect = 0,  // Object detection
  kPose = 1,    // Human pose estimation
  kObb = 2,     // Oriented bounding box detection
  kSeg = 3      // Instance segmentation
};

// Represents a single 2D keypoint for pose estimation.
struct KeyPoint {
  float x;        // X coordinate in original image space.
  float y;        // Y coordinate in original image space.
  float conf;     // Confidence score [0, 1].

  KeyPoint() : x(0.0f), y(0.0f), conf(0.0f) {}
  KeyPoint(float x_, float y_, float conf_) : x(x_), y(y_), conf(conf_) {}
};

// Represents a single detection result from YOLO26 inference.
// All coordinates are in the original image space (not normalized).
struct Detection {
  // Bounding box corners (x1, y1) is top-left, (x2, y2) is bottom-right.
  float x1;
  float y1;
  float x2;
  float y2;

  float conf;        // Confidence score [0, 1].
  int class_id;      // Class ID (0-79 for COCO).

  // For OBB: rotation angle in radians.
  float rotation = 0.0f;

  // For pose: 17 COCO keypoints.
  std::vector<KeyPoint> keypoints;

  // For segmentation: instance mask.
  cv::Mat mask;
  bool has_mask = false;

  Detection() : x1(0.0f), y1(0.0f), x2(0.0f), y2(0.0f), conf(0.0f), class_id(0) {}

  // Gets the center point of the bounding box.
  // @return cv::Point2f The center coordinates.
  cv::Point2f Center() const {
    return cv::Point2f((x1 + x2) / 2.0f, (y1 + y2) / 2.0f);
  }

  // Gets the width of the bounding box.
  // @return float The width in pixels.
  float Width() const { return x2 - x1; }

  // Gets the height of the bounding box.
  // @return float The height in pixels.
  float Height() const { return y2 - y1; }

  // Gets the area of the bounding box.
  // @return float The area in square pixels.
  float Area() const { return Width() * Height(); }

  // Clips the bounding box coordinates to be within image bounds.
  // @param width Image width.
  // @param height Image height.
  void ClipToImage(int width, int height) {
    x1 = std::max(0.0f, std::min(x1, static_cast<float>(width - 1)));
    y1 = std::max(0.0f, std::min(y1, static_cast<float>(height - 1)));
    x2 = std::max(0.0f, std::min(x2, static_cast<float>(width - 1)));
    y2 = std::max(0.0f, std::min(y2, static_cast<float>(height - 1)));
  }

  // Checks if the bounding box is valid (has positive area).
  // @return bool True if valid, false otherwise.
  bool IsValid() const { return x2 > x1 && y2 > y1; }
};

// Vector of detections.
using DetectionList = std::vector<Detection>;

}  // namespace yolo26

#endif  // YOLO26_TYPES_H_
