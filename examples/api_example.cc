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

#include <spdlog/spdlog.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <iostream>

int main(int argc, char** argv) {
  // Initialize logger
  auto console = spdlog::stdout_color_mt("console");
  spdlog::set_default_logger(console);
  spdlog::set_level(spdlog::level::info);
  spdlog::set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%^%l%$] %v");

  SPDLOG_INFO("========================================");
  SPDLOG_INFO("YOLO26 API Example");
  SPDLOG_INFO("========================================");

  if (argc < 3) {
    std::printf("Usage: %s <image_path> <model_path> <task_type>\n", argv[0]);
    std::printf("\nTask types: detect, pose, obb, seg\n");
    std::printf("\nExamples:\n");
    std::printf("  %s test.jpg yolo26x.onnx detect\n", argv[0]);
    std::printf("  %s test.jpg yolo26x-pose.onnx pose\n", argv[0]);
    std::printf("  %s plane.png yolo26x-obb.onnx obb\n", argv[0]);
    return 1;
  }

  std::string image_path = argv[1];
  std::string model_path = argv[2];
  std::string task_type_str = (argc >= 4) ? argv[3] : "detect";

  // Parse task type
  yolo26::ModelType task_type = yolo26::ModelType::kDetect;
  if (task_type_str == "detect" || task_type_str == "det") {
    task_type = yolo26::ModelType::kDetect;
  } else if (task_type_str == "pose") {
    task_type = yolo26::ModelType::kPose;
  } else if (task_type_str == "obb") {
    task_type = yolo26::ModelType::kObb;
  } else if (task_type_str == "seg" || task_type_str == "segment") {
    task_type = yolo26::ModelType::kSeg;
  } else {
    SPDLOG_ERROR("Unknown task type: {}", task_type_str);
    return 1;
  }

  // Determine input size
  int input_w = 640, input_h = 640;
  if (task_type == yolo26::ModelType::kObb) {
    input_w = 1024;
    input_h = 1024;
  }

  SPDLOG_INFO("Creating API instance...");
  SPDLOG_INFO("  Model: {}", model_path);
  SPDLOG_INFO("  Task: {}", task_type_str);
  SPDLOG_INFO("  Input size: {} x {}", input_w, input_h);

  // Create API instance
  yolo26::InferenceAPI api(model_path, task_type, input_w, input_h);

  // Load model
  SPDLOG_INFO("Loading model...");
  if (!api.Load()) {
    SPDLOG_ERROR("Failed to load model");
    return 1;
  }
  SPDLOG_INFO("Model loaded successfully");

  // Run inference based on task type
  SPDLOG_INFO("Running inference on: {}", image_path);

  switch (task_type) {
    case yolo26::ModelType::kDetect: {
      auto results = api.Detect(image_path, 0.25f);
      SPDLOG_INFO("Detected {} objects:", results.size());
      for (const auto& r : results) {
        SPDLOG_INFO("  - Class {}: {:.2f} at ({:.1f}, {:.1f}, {:.1f}, {:.1f})",
                   r.class_id, r.confidence, r.x1, r.y1, r.x2, r.y2);
      }
      break;
    }
    case yolo26::ModelType::kPose: {
      auto results = api.EstimatePose(image_path, 0.25f);
      SPDLOG_INFO("Estimated {} poses:", results.size());
      for (const auto& r : results) {
        SPDLOG_INFO("  - Class {}: {:.2f} at ({:.1f}, {:.1f}, {:.1f}, {:.1f}) with {} keypoints",
                   r.class_id, r.confidence, r.x1, r.y1, r.x2, r.y2, r.keypoints.size());
      }
      break;
    }
    case yolo26::ModelType::kObb: {
      auto results = api.DetectOBB(image_path, 0.25f);
      SPDLOG_INFO("Detected {} OBB objects:", results.size());
      for (const auto& r : results) {
        float rotation_deg = r.rotation * 180.0f / M_PI;
        SPDLOG_INFO("  - Class {}: {:.2f} at center ({:.1f}, {:.1f}) size {:.1f}x{:.1f} rotation {:.1f} deg",
                   r.class_id, r.confidence, r.cx, r.cy, r.w, r.h, rotation_deg);
      }
      break;
    }
    case yolo26::ModelType::kSeg: {
      auto results = api.Segment(image_path, 0.25f);
      SPDLOG_INFO("Segmented {} objects:", results.size());
      for (const auto& r : results) {
        bool has_mask = !r.mask.empty();
        SPDLOG_INFO("  - Class {}: {:.2f} at ({:.1f}, {:.1f}, {:.1f}, {:.1f}) with{} mask",
                   r.class_id, r.confidence, r.x1, r.y1, r.x2, r.y2, has_mask ? "" : "out");
      }
      break;
    }
  }

  SPDLOG_INFO("========================================");
  SPDLOG_INFO("API example complete!");
  SPDLOG_INFO("========================================");

  return 0;
}
