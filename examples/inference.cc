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

#include <opencv2/opencv.hpp>
#include <spdlog/spdlog.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <chrono>
#include <string>
#include <cstring>

void PrintUsage(const char* program) {
  std::printf(
      "Usage: %s <image_path> <model_path> <task_type> [output_path]\n"
      "\n"
      "Arguments:\n"
      "  image_path   Path to input image\n"
      "  model_path   Path to ONNX or TensorRT engine file\n"
      "  task_type    Type of task: detect, pose, obb, seg\n"
      "  output_path  Optional path for output image (default: output.jpg)\n"
      "\n"
      "Examples:\n"
      "  %s test.jpg yolo26x.onnx detect\n"
      "  %s test.jpg yolo26x-pose.onnx pose output_pose.jpg\n"
      "  %s plane.png yolo26x-obb.onnx obb\n",
      program, program, program, program);
}

yolo26::ModelType ParseTaskType(const char* task_type) {
  if (strcmp(task_type, "detect") == 0 || strcmp(task_type, "det") == 0) {
    return yolo26::ModelType::kDetect;
  } else if (strcmp(task_type, "pose") == 0) {
    return yolo26::ModelType::kPose;
  } else if (strcmp(task_type, "obb") == 0) {
    return yolo26::ModelType::kObb;
  } else if (strcmp(task_type, "seg") == 0 || strcmp(task_type, "segment") == 0) {
    return yolo26::ModelType::kSeg;
  }
  SPDLOG_ERROR("Unknown task type: {}", task_type);
  SPDLOG_ERROR("Supported types: detect, pose, obb, seg");
  return yolo26::ModelType::kDetect;
}

std::string TaskTypeToString(yolo26::ModelType type) {
  switch (type) {
    case yolo26::ModelType::kDetect: return "Detection";
    case yolo26::ModelType::kPose: return "Pose";
    case yolo26::ModelType::kObb: return "OBB";
    case yolo26::ModelType::kSeg: return "Segmentation";
    default: return "Unknown";
  }
}

void DrawResults(cv::Mat& image, const yolo26::DetectionList& detections,
                 yolo26::ModelType task_type,
                 const std::vector<cv::Scalar>& colors) {
  for (const auto& det : detections) {
    cv::Scalar color = colors[det.class_id % colors.size()];

    switch (task_type) {
      case yolo26::ModelType::kPose:
        yolo26::visualization::DrawPose(image, det, color);
        // Draw bounding box
        {
          float x1 = std::max(0.0f, std::min(det.x1, static_cast<float>(image.cols - 1)));
          float y1 = std::max(0.0f, std::min(det.y1, static_cast<float>(image.rows - 1)));
          float x2 = std::max(0.0f, std::min(det.x2, static_cast<float>(image.cols - 1)));
          float y2 = std::max(0.0f, std::min(det.y2, static_cast<float>(image.rows - 1)));
          if (x2 > x1 && y2 > y1) {
            cv::rectangle(image,
                         cv::Point(static_cast<int>(x1), static_cast<int>(y1)),
                         cv::Point(static_cast<int>(x2), static_cast<int>(y2)),
                         color, 2);
          }
        }
        break;

      case yolo26::ModelType::kObb:
        yolo26::visualization::DrawObb(image, det, color);
        // Draw label at center
        {
          cv::Point2f center = det.Center();
          std::string label = yolo26::kCocoClassNames[det.class_id] + ": " +
                             std::to_string(static_cast<int>(det.conf * 100)) + "%";
          cv::putText(image, label, center, cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 2);
        }
        break;

      case yolo26::ModelType::kDetect:
      default:
        yolo26::visualization::DrawDetections(image, {det}, colors);
        break;
    }
  }
}

int main(int argc, char** argv) {
  // Initialize logger
  auto console = spdlog::stdout_color_mt("console");
  spdlog::set_default_logger(console);
  spdlog::set_level(spdlog::level::info);
  spdlog::set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%^%l%$] %v");

  SPDLOG_INFO("========================================");
  SPDLOG_INFO("YOLO26 TensorRT Inference");
  SPDLOG_INFO("========================================");

  // Parse command line arguments
  if (argc < 4) {
    PrintUsage(argv[0]);
    return 1;
  }

  std::string image_path = argv[1];
  std::string model_path = argv[2];
  yolo26::ModelType task_type = ParseTaskType(argv[3]);
  std::string output_path = (argc >= 5) ? argv[4] : "output.jpg";

  SPDLOG_INFO("Image: {}", image_path);
  SPDLOG_INFO("Model: {}", model_path);
  SPDLOG_INFO("Task: {}", TaskTypeToString(task_type));
  SPDLOG_INFO("Output: {}", output_path);

  // Read image
  SPDLOG_INFO("Reading image...");
  cv::Mat image = cv::imread(image_path);
  if (image.empty()) {
    SPDLOG_ERROR("Failed to read image: {}", image_path);
    return 1;
  }
  SPDLOG_INFO("Image size: {} x {}", image.cols, image.rows);

  // Determine input size based on task type
  int input_w = 640;
  int input_h = 640;
  if (task_type == yolo26::ModelType::kObb) {
    input_w = 1024;
    input_h = 1024;
  }

  // Create engine
  std::string engine_path = model_path;
  // If ONNX file, derive engine path
  if (model_path.find(".onnx") != std::string::npos) {
    engine_path = model_path.substr(0, model_path.find_last_of('.')) + ".engine";
  }

  SPDLOG_INFO("Loading engine...");
  yolo26::Engine engine(model_path, engine_path, task_type, input_w, input_h);

  if (!engine.Load()) {
    SPDLOG_ERROR("Failed to load engine");
    return 1;
  }

  // Run inference
  SPDLOG_INFO("Running inference...");
  auto start = std::chrono::high_resolution_clock::now();
  yolo26::DetectionList detections = engine.Detect(image, 0.25f);
  auto end = std::chrono::high_resolution_clock::now();
  auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

  SPDLOG_INFO("Inference time: {} ms", duration.count());
  SPDLOG_INFO("Detected {} objects", detections.size());

  // Print detection results
  for (const auto& det : detections) {
    if (task_type == yolo26::ModelType::kPose && !det.keypoints.empty()) {
      SPDLOG_INFO("  - {}: {:.2f} at ({:.1f}, {:.1f}, {:.1f}, {:.1f}) with {} keypoints",
                 yolo26::kCocoClassNames[det.class_id], det.conf,
                 det.x1, det.y1, det.x2, det.y2, det.keypoints.size());
    } else if (task_type == yolo26::ModelType::kObb) {
      float rotation_deg = det.rotation * 180.0f / M_PI;
      SPDLOG_INFO("  - {}: {:.2f} at ({:.1f}, {:.1f}, {:.1f}, {:.1f}) rotation={:.1f} deg",
                 yolo26::kCocoClassNames[det.class_id], det.conf,
                 det.x1, det.y1, det.x2, det.y2, rotation_deg);
    } else {
      SPDLOG_INFO("  - {}: {:.2f} at ({:.1f}, {:.1f}, {:.1f}, {:.1f})",
                 yolo26::kCocoClassNames[det.class_id], det.conf,
                 det.x1, det.y1, det.x2, det.y2);
    }
  }

  // Draw results and save
  SPDLOG_INFO("Drawing results...");
  auto colors = yolo26::visualization::GenerateColors(80);
  cv::Mat result = image.clone();
  DrawResults(result, detections, task_type, colors);

  if (cv::imwrite(output_path, result)) {
    SPDLOG_INFO("Result saved to: {}", output_path);
  } else {
    SPDLOG_ERROR("Failed to save output image");
    return 1;
  }

  SPDLOG_INFO("========================================");
  SPDLOG_INFO("Inference complete!");
  SPDLOG_INFO("========================================");

  return 0;
}
