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

#include "yolo26/api.h"
#include "yolo26/engine.h"
#include "yolo26/types.h"

#include <memory>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/opencv.hpp>
#include <spdlog/spdlog.h>
#include <string>
#include <vector>

namespace yolo26 {

InferenceAPI::InferenceAPI(const std::string& model_path, ModelType task_type,
                       int input_width, int input_height)
    : model_path_(model_path),
      task_type_(task_type),
      input_width_(input_width),
      input_height_(input_height),
      loaded_(false) {
  // Derive engine path from model path
  if (model_path.find(".onnx") != std::string::npos) {
    engine_path_ = model_path.substr(0, model_path.find_last_of('.')) + ".engine";
  } else {
    engine_path_ = model_path;  // Assume it's already an engine file
  }

  engine_ = std::make_unique<Engine>(model_path_, engine_path_,
                                     task_type_, input_width_, input_height_);
}

InferenceAPI::~InferenceAPI() {
  engine_.reset();
}

bool InferenceAPI::Load() {
  if (loaded_) {
    SPDLOG_WARN("Model already loaded");
    return true;
  }

  if (!engine_) {
    SPDLOG_ERROR("Engine not initialized");
    return false;
  }

  loaded_ = engine_->Load();
  return loaded_;
}

std::vector<DetectResult> InferenceAPI::Detect(const std::string& image_path,
                                             float conf_threshold) {
  std::vector<DetectResult> results;

  if (!loaded_) {
    SPDLOG_ERROR("Model not loaded. Call Load() first.");
    return results;
  }

  if (task_type_ != ModelType::kDetect) {
    SPDLOG_ERROR("Invalid task type for detection. Expected kDetect.");
    return results;
  }

  cv::Mat image = cv::imread(image_path);
  if (image.empty()) {
    SPDLOG_ERROR("Failed to read image: {}", image_path);
    return results;
  }

  DetectionList detections = engine_->Detect(image, conf_threshold);

  for (const auto& det : detections) {
    DetectResult result;
    result.class_id = det.class_id;
    result.confidence = det.conf;
    result.x1 = det.x1;
    result.y1 = det.y1;
    result.x2 = det.x2;
    result.y2 = det.y2;
    results.push_back(result);
  }

  return results;
}

std::vector<PoseResult> InferenceAPI::EstimatePose(const std::string& image_path,
                                                  float conf_threshold) {
  std::vector<PoseResult> results;

  if (!loaded_) {
    SPDLOG_ERROR("Model not loaded. Call Load() first.");
    return results;
  }

  if (task_type_ != ModelType::kPose) {
    SPDLOG_ERROR("Invalid task type for pose estimation. Expected kPose.");
    return results;
  }

  cv::Mat image = cv::imread(image_path);
  if (image.empty()) {
    SPDLOG_ERROR("Failed to read image: {}", image_path);
    return results;
  }

  DetectionList detections = engine_->Detect(image, conf_threshold);

  for (const auto& det : detections) {
    PoseResult result;
    result.class_id = det.class_id;
    result.confidence = det.conf;
    result.x1 = det.x1;
    result.y1 = det.y1;
    result.x2 = det.x2;
    result.y2 = det.y2;
    result.keypoints = det.keypoints;
    results.push_back(result);
  }

  return results;
}

std::vector<ObbResult> InferenceAPI::DetectOBB(const std::string& image_path,
                                              float conf_threshold) {
  std::vector<ObbResult> results;

  if (!loaded_) {
    SPDLOG_ERROR("Model not loaded. Call Load() first.");
    return results;
  }

  if (task_type_ != ModelType::kObb) {
    SPDLOG_ERROR("Invalid task type for OBB detection. Expected kObb.");
    return results;
  }

  cv::Mat image = cv::imread(image_path);
  if (image.empty()) {
    SPDLOG_ERROR("Failed to read image: {}", image_path);
    return results;
  }

  DetectionList detections = engine_->Detect(image, conf_threshold);

  for (const auto& det : detections) {
    ObbResult result;
    result.class_id = det.class_id;
    result.confidence = det.conf;

    // OBB format: center (cx, cy), width, height, rotation
    cv::Point2f center = det.Center();
    result.cx = center.x;
    result.cy = center.y;
    result.w = det.Width();
    result.h = det.Height();
    result.rotation = det.rotation;

    // Corner coordinates
    result.x1 = det.x1;
    result.y1 = det.y1;
    result.x2 = det.x2;
    result.y2 = det.y2;

    results.push_back(result);
  }

  return results;
}

std::vector<SegResult> InferenceAPI::Segment(const std::string& image_path,
                                            float conf_threshold) {
  std::vector<SegResult> results;

  if (!loaded_) {
    SPDLOG_ERROR("Model not loaded. Call Load() first.");
    return results;
  }

  if (task_type_ != ModelType::kSeg) {
    SPDLOG_ERROR("Invalid task type for segmentation. Expected kSeg.");
    return results;
  }

  cv::Mat image = cv::imread(image_path);
  if (image.empty()) {
    SPDLOG_ERROR("Failed to read image: {}", image_path);
    return results;
  }

  DetectionList detections = engine_->Detect(image, conf_threshold);

  for (const auto& det : detections) {
    SegResult result;
    result.class_id = det.class_id;
    result.confidence = det.conf;
    result.x1 = det.x1;
    result.y1 = det.y1;
    result.x2 = det.x2;
    result.y2 = det.y2;
    if (det.has_mask) {
      result.mask = det.mask.clone();
    }
    results.push_back(result);
  }

  return results;
}

}  // namespace yolo26
