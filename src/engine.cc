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
#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "spdlog.h"
#include "yolo26/logger.h"
#include "yolo26/types.h"

#include <NvInfer.h>
#include <NvInferRuntime.h>
#include <NvOnnxParser.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <ios>
#include <math.h>
#include <memory>
#include <opencv2/core.hpp>
#include <opencv2/core/hal/interface.h>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/matx.hpp>
#include <opencv2/core/types.hpp>
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err__ = (call);                                                \
    if (err__ != cudaSuccess) {                                                \
      SPDLOG_ERROR(                                                            \
          "CUDA operation failed with code: {} ({}), with message: {}",        \
          static_cast<int>(err__), cudaGetErrorName(err__),                    \
          cudaGetErrorString(err__));                                          \
      std::abort();                                                            \
    }                                                                          \
  } while (0)

namespace yolo26 {

namespace {

// Number of keypoints for COCO pose estimation.
constexpr int kNumPoseKeypoints = 17;

// Number of output values per detection for each model type.
constexpr int kDetectOutputSize = 6; // [x1, y1, x2, y2, score, class]
constexpr int kPoseOutputSize =
    57; // [x1, y1, x2, y2, score, class, 51 kp values]
constexpr int kObbOutputSize = 7; // [cx, cy, w, h, score, class, rotation]

// Computes letterbox scale and padding.
void ComputeLetterbox(int src_w, int src_h, int dst_w, int dst_h, float *scale,
                      int *pad_w, int *pad_h) {
  *scale = std::min(static_cast<float>(dst_w) / src_w,
                    static_cast<float>(dst_h) / src_h);
  int new_w = static_cast<int>(src_w * *scale);
  int new_h = static_cast<int>(src_h * *scale);
  *pad_w = (dst_w - new_w) / 2;
  *pad_h = (dst_h - new_h) / 2;
}

// Converts rotation from radians to degrees.
float RadToDeg(float radians) { return radians * 180.0f / M_PI; }

} // namespace

// ============================================================================
// COCO dataset constants
// ============================================================================

const std::vector<std::string> kCocoClassNames = {
    "person",        "bicycle",      "car",
    "motorcycle",    "airplane",     "bus",
    "train",         "truck",        "boat",
    "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench",        "bird",
    "cat",           "dog",          "horse",
    "sheep",         "cow",          "elephant",
    "bear",          "zebra",        "giraffe",
    "backpack",      "umbrella",     "handbag",
    "tie",           "suitcase",     "frisbee",
    "skis",          "snowboard",    "sports ball",
    "kite",          "baseball bat", "baseball glove",
    "skateboard",    "surfboard",    "tennis racket",
    "bottle",        "wine glass",   "cup",
    "fork",          "knife",        "spoon",
    "bowl",          "banana",       "apple",
    "sandwich",      "orange",       "broccoli",
    "carrot",        "hot dog",      "pizza",
    "donut",         "cake",         "chair",
    "couch",         "potted plant", "bed",
    "dining table",  "toilet",       "tv",
    "laptop",        "mouse",        "remote",
    "keyboard",      "cell phone",   "microwave",
    "oven",          "toaster",      "sink",
    "refrigerator",  "book",         "clock",
    "vase",          "scissors",     "teddy bear",
    "hair drier",    "toothbrush"};

const std::vector<std::string> kCocoPoseKeypoints = {
    "nose",        "left_eye",      "right_eye",      "left_ear",
    "right_ear",   "left_shoulder", "right_shoulder", "left_elbow",
    "right_elbow", "left_wrist",    "right_wrist",    "left_hip",
    "right_hip",   "left_knee",     "right_knee",     "left_ankle",
    "right_ankle"};

const std::vector<std::pair<int, int>> kPoseSkeleton = {
    {0, 1},   {0, 2},   {1, 3},   {2, 4},           // head
    {5, 6},   {5, 7},   {7, 9},   {6, 8},  {8, 10}, // arms
    {5, 11},  {6, 12},  {11, 12},                   // torso
    {11, 13}, {13, 15}, {12, 14}, {14, 16}          // legs
};

// ============================================================================
// Engine implementation
// ============================================================================

Engine::Engine(const EngineConfig &config) : config_(config) {
  // Set output parameters based on model type.
  switch (config_.model_type) {
  case ModelType::kDetect:
    output_size_ = kDetectOutputSize;
    break;
  case ModelType::kPose:
    output_size_ = kPoseOutputSize;
    break;
  case ModelType::kObb:
    output_size_ = kObbOutputSize;
    config_.input_width = 1024;
    config_.input_height = 1024;
    break;
  case ModelType::kSeg:
    output_size_ = 38; // [x1, y1, x2, y2, score, class, 32 mask weights]
    proto_channels_ = 32;
    proto_height_ = 160;
    proto_width_ = 160;
    break;
  }
}

Engine::Engine(const std::string &onnx_path, const std::string &engine_path,
               ModelType model_type, int input_width, int input_height)
    : Engine(EngineConfig(onnx_path, engine_path, model_type)) {
  config_.input_width = input_width;
  config_.input_height = input_height;
}

Engine::~Engine() {
  if (gpu_input_buffer_)
    CUDA_CHECK(cudaFree(gpu_input_buffer_));
  if (gpu_output_buffer_)
    CUDA_CHECK(cudaFree(gpu_output_buffer_));
  if (gpu_proto_buffer_)
    CUDA_CHECK(cudaFree(gpu_proto_buffer_));
  if (cpu_output_buffer_)
    free(cpu_output_buffer_);
  if (cpu_proto_buffer_)
    free(cpu_proto_buffer_);
}

bool Engine::Load() {
  // Check if engine file exists.
  std::ifstream engine_file(config_.engine_path, std::ios::binary);
  if (engine_file.good()) {
    SPDLOG_INFO("Loading existing engine from: {}", config_.engine_path);
    engine_file.seekg(0, std::ios::end);
    size_t engine_size = engine_file.tellg();
    engine_file.seekg(0, std::ios::beg);
    std::vector<char> engine_data(engine_size);
    engine_file.read(engine_data.data(), engine_size);
    engine_file.close();

    Logger logger;
    runtime_ = std::unique_ptr<nvinfer1::IRuntime>(
        nvinfer1::createInferRuntime(logger));
    if (!runtime_) {
      SPDLOG_ERROR("Failed to create TensorRT runtime");
      return false;
    }

    engine_ = std::unique_ptr<nvinfer1::ICudaEngine>(
        runtime_->deserializeCudaEngine(engine_data.data(), engine_size));
    if (!engine_) {
      SPDLOG_ERROR("Failed to deserialize engine");
      return false;
    }
  } else {
    // Build engine from ONNX.
    if (!BuildEngineFromOnnx()) {
      return false;
    }
  }

  context_ = std::unique_ptr<nvinfer1::IExecutionContext>(
      engine_->createExecutionContext());
  if (!context_) {
    SPDLOG_ERROR("Failed to create execution context");
    return false;
  }

  return AllocateGpuMemory();
}

bool Engine::AllocateGpuMemory() {
  const int input_size =
      config_.input_width * config_.input_height * 3 * sizeof(float);
  const int output_size = max_det_ * output_size_ * sizeof(float);

  CUDA_CHECK(cudaMalloc(&gpu_input_buffer_, input_size));
  CUDA_CHECK(cudaMalloc(&gpu_output_buffer_, output_size));
  cpu_output_buffer_ = malloc(output_size);

  if (config_.model_type == ModelType::kSeg) {
    const int proto_size =
        proto_channels_ * proto_height_ * proto_width_ * sizeof(float);
    CUDA_CHECK(cudaMalloc(&gpu_proto_buffer_, proto_size));
    cpu_proto_buffer_ = malloc(proto_size);
  }

  SPDLOG_INFO("Engine loaded successfully (type: {})",
              static_cast<int>(config_.model_type));
  return true;
}

bool Engine::BuildEngineFromOnnx() {
  SPDLOG_INFO("Building engine from ONNX: {}", config_.onnx_path);

  Logger logger;
  runtime_ =
      std::unique_ptr<nvinfer1::IRuntime>(nvinfer1::createInferRuntime(logger));
  if (!runtime_) {
    SPDLOG_ERROR("Failed to create TensorRT runtime");
    return false;
  }

  auto builder =
      std::unique_ptr<nvinfer1::IBuilder>(nvinfer1::createInferBuilder(logger));
  if (!builder) {
    SPDLOG_ERROR("Failed to create builder");
    return false;
  }

  const auto explicitBatch =
      1U << static_cast<uint32_t>(
          nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
  auto network = std::unique_ptr<nvinfer1::INetworkDefinition>(
      builder->createNetworkV2(explicitBatch));
  if (!network) {
    SPDLOG_ERROR("Failed to create network");
    return false;
  }

  auto config =
      std::unique_ptr<nvinfer1::IBuilderConfig>(builder->createBuilderConfig());
  if (!config) {
    SPDLOG_ERROR("Failed to create config");
    return false;
  }

  auto parser = std::unique_ptr<nvonnxparser::IParser>(
      nvonnxparser::createParser(*network, logger));
  if (!parser) {
    SPDLOG_ERROR("Failed to create parser");
    return false;
  }

  if (!parser->parseFromFile(
          config_.onnx_path.c_str(),
          static_cast<int>(nvinfer1::ILogger::Severity::kINFO))) {
    SPDLOG_ERROR("Failed to parse ONNX file");
    return false;
  }

  // Enable FP16 if available.
  if (config_.use_fp16 && builder->platformHasFastFp16()) {
    config->setFlag(nvinfer1::BuilderFlag::kFP16);
    SPDLOG_INFO("Using FP16 mode");
  }

  config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1U << 30);

  engine_ = std::unique_ptr<nvinfer1::ICudaEngine>(
      builder->buildEngineWithConfig(*network, *config));
  if (!engine_) {
    SPDLOG_ERROR("Failed to build engine");
    return false;
  }

  // Save engine to file.
  std::ofstream engine_file(config_.engine_path, std::ios::binary);
  if (!engine_file) {
    SPDLOG_ERROR("Failed to open engine file for writing");
    return false;
  }

  nvinfer1::IHostMemory *engine_serialized = engine_->serialize();
  if (!engine_serialized) {
    SPDLOG_ERROR("Failed to serialize engine");
    return false;
  }

  engine_file.write(static_cast<const char *>(engine_serialized->data()),
                    engine_serialized->size());
  engine_file.close();
  delete engine_serialized;

  SPDLOG_INFO("Engine saved to: {}", config_.engine_path);
  return true;
}

cv::Mat Engine::Preprocess(const cv::Mat &image, float *scale, int *pad_w,
                           int *pad_h, float *affine_matrix) {
  ComputeLetterbox(image.cols, image.rows, config_.input_width,
                   config_.input_height, scale, pad_w, pad_h);

  // Store affine transformation for coordinate mapping.
  if (affine_matrix) {
    affine_matrix[0] = *scale; // a
    affine_matrix[1] = 0.0f;   // b
    affine_matrix[2] = *pad_w; // tx
    affine_matrix[3] = 0.0f;   // c
    affine_matrix[4] = *scale; // d
    affine_matrix[5] = *pad_h; // ty
  }

  // Resize with letterbox.
  cv::Mat resized;
  int new_w = static_cast<int>(image.cols * *scale);
  int new_h = static_cast<int>(image.rows * *scale);
  cv::resize(image, resized, cv::Size(new_w, new_h));

  cv::Mat padded(config_.input_height, config_.input_width, CV_8UC3,
                 cv::Scalar(114, 114, 114));
  resized.copyTo(padded(cv::Rect(*pad_w, *pad_h, new_w, new_h)));

  // Convert BGR to RGB.
  cv::Mat rgb;
  cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);

  // Convert HWC to CHW and normalize to [0, 1].
  std::vector<cv::Mat> channels(3);
  cv::split(rgb, channels);

  std::vector<cv::Mat> float_channels(3);
  for (int c = 0; c < 3; ++c) {
    channels[c].convertTo(float_channels[c], CV_32FC1, 1.0 / 255.0);
  }

  cv::Mat result;
  cv::vconcat(float_channels[0], float_channels[1], result);
  cv::vconcat(result, float_channels[2], result);

  return result;
}

DetectionList Engine::PostprocessDetect(const float *output, float scale,
                                        int pad_w, int pad_h,
                                        float conf_threshold) {
  DetectionList detections;

  for (int i = 0; i < max_det_; ++i) {
    const float *det = output + i * output_size_;

    float x1 = det[0];
    float y1 = det[1];
    float x2 = det[2];
    float y2 = det[3];
    float score = det[4];
    int class_id = static_cast<int>(det[5]);

    if (score < conf_threshold)
      continue;

    Detection detection;
    detection.x1 = (x1 - pad_w) / scale;
    detection.y1 = (y1 - pad_h) / scale;
    detection.x2 = (x2 - pad_w) / scale;
    detection.y2 = (y2 - pad_h) / scale;
    detection.conf = score;
    detection.class_id = class_id;

    detections.push_back(detection);
  }

  return detections;
}

DetectionList Engine::PostprocessPose(const float *output, float scale,
                                      int pad_w, int pad_h,
                                      float conf_threshold) {
  DetectionList detections;

  for (int i = 0; i < max_det_; ++i) {
    const float *det = output + i * output_size_;

    float x1 = det[0];
    float y1 = det[1];
    float x2 = det[2];
    float y2 = det[3];
    float score = det[4];
    int class_id = static_cast<int>(det[5]);

    if (score < conf_threshold)
      continue;

    Detection detection;
    detection.x1 = (x1 - pad_w) / scale;
    detection.y1 = (y1 - pad_h) / scale;
    detection.x2 = (x2 - pad_w) / scale;
    detection.y2 = (y2 - pad_h) / scale;
    detection.conf = score;
    detection.class_id = class_id;

    // Parse keypoints (17 keypoints, each with x, y, conf).
    detection.keypoints.resize(kNumPoseKeypoints);
    const float *kp_data = det + 6;
    for (int k = 0; k < kNumPoseKeypoints; ++k) {
      detection.keypoints[k].x = (kp_data[k * 3 + 0] - pad_w) / scale;
      detection.keypoints[k].y = (kp_data[k * 3 + 1] - pad_h) / scale;
      detection.keypoints[k].conf = kp_data[k * 3 + 2];
    }

    detections.push_back(detection);
  }

  return detections;
}

DetectionList Engine::PostprocessObb(const float *output, float scale,
                                     int pad_w, int pad_h,
                                     float conf_threshold) {
  DetectionList detections;

  for (int i = 0; i < max_det_; ++i) {
    const float *det = output + i * output_size_;

    // OBB format: [cx, cy, w, h, score, class, rotation]
    float cx = det[0];
    float cy = det[1];
    float w = det[2];
    float h = det[3];
    float score = det[4];
    int class_id = static_cast<int>(det[5]);
    float rotation = det[6];

    if (score < conf_threshold)
      continue;

    // Convert center format to corner format.
    float orig_cx = (cx - pad_w) / scale;
    float orig_cy = (cy - pad_h) / scale;
    float orig_w = w / scale;
    float orig_h = h / scale;

    Detection detection;
    detection.x1 = orig_cx - orig_w / 2;
    detection.y1 = orig_cy - orig_h / 2;
    detection.x2 = orig_cx + orig_w / 2;
    detection.y2 = orig_cy + orig_h / 2;
    detection.conf = score;
    detection.class_id = class_id;
    detection.rotation = rotation;

    detections.push_back(detection);
  }

  return detections;
}

DetectionList Engine::Detect(const cv::Mat &image, float conf_threshold) {
  float scale;
  int pad_w, pad_h;
  float affine_matrix[6];

  cv::Mat preprocessed =
      Preprocess(image, &scale, &pad_w, &pad_h, affine_matrix);

  // Copy input to GPU.
  const int input_size =
      config_.input_width * config_.input_height * 3 * sizeof(float);
  CUDA_CHECK(cudaMemcpy(gpu_input_buffer_, preprocessed.ptr<float>(),
                        input_size, cudaMemcpyHostToDevice));

  // Run inference.
  std::vector<void *> bindings = {gpu_input_buffer_, gpu_output_buffer_};
  if (config_.model_type == ModelType::kSeg) {
    bindings.push_back(gpu_proto_buffer_);
  }

  context_->executeV2(bindings.data());

  // Copy output to CPU.
  const int output_size = max_det_ * output_size_ * sizeof(float);
  CUDA_CHECK(cudaMemcpy(cpu_output_buffer_, gpu_output_buffer_, output_size,
                        cudaMemcpyDeviceToHost));

  // Postprocess based on model type.
  switch (config_.model_type) {
  case ModelType::kDetect:
    return PostprocessDetect(static_cast<const float *>(cpu_output_buffer_),
                             scale, pad_w, pad_h, conf_threshold);
  case ModelType::kPose:
    return PostprocessPose(static_cast<const float *>(cpu_output_buffer_),
                           scale, pad_w, pad_h, conf_threshold);
  case ModelType::kObb:
    return PostprocessObb(static_cast<const float *>(cpu_output_buffer_), scale,
                          pad_w, pad_h, conf_threshold);
  case ModelType::kSeg:
    // Segmentation not yet fully implemented.
    return PostprocessDetect(static_cast<const float *>(cpu_output_buffer_),
                             scale, pad_w, pad_h, conf_threshold);
  default:
    return DetectionList();
  }
}

// ============================================================================
// Visualization utilities
// ============================================================================

namespace visualization {

std::vector<cv::Scalar> GenerateColors(int num_classes) {
  std::vector<cv::Scalar> colors;
  cv::RNG rng(12345);
  for (int i = 0; i < num_classes; ++i) {
    colors.emplace_back(rng.uniform(0, 256), rng.uniform(0, 256),
                        rng.uniform(0, 256));
  }
  return colors;
}

void DrawDetections(cv::Mat &image, const DetectionList &detections,
                    const std::vector<cv::Scalar> &colors) {
  for (const auto &det : detections) {
    cv::Scalar color = colors[det.class_id % colors.size()];

    // Clip coordinates to image bounds.
    float x1 =
        std::max(0.0f, std::min(det.x1, static_cast<float>(image.cols - 1)));
    float y1 =
        std::max(0.0f, std::min(det.y1, static_cast<float>(image.rows - 1)));
    float x2 =
        std::max(0.0f, std::min(det.x2, static_cast<float>(image.cols - 1)));
    float y2 =
        std::max(0.0f, std::min(det.y2, static_cast<float>(image.rows - 1)));

    if (x2 <= x1 || y2 <= y1)
      continue;

    // Draw bounding box.
    cv::rectangle(image, cv::Point(static_cast<int>(x1), static_cast<int>(y1)),
                  cv::Point(static_cast<int>(x2), static_cast<int>(y2)), color,
                  2);

    // Draw label.
    std::ostringstream label_ss;
    label_ss << kCocoClassNames[det.class_id] << ": "
             << static_cast<int>(det.conf * 100) << "%";
    std::string label = label_ss.str();

    int base_line;
    cv::Size label_size =
        cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &base_line);

    int y = std::max(static_cast<int>(det.y1), label_size.height);
    cv::rectangle(
        image,
        cv::Point(static_cast<int>(det.x1), y - label_size.height - base_line),
        cv::Point(static_cast<int>(det.x1) + label_size.width, y + base_line),
        color, cv::FILLED);

    cv::putText(image, label, cv::Point(static_cast<int>(det.x1), y),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
  }
}

void DrawPose(cv::Mat &image, const Detection &detection,
              const cv::Scalar &color) {
  // Draw keypoints.
  for (const auto &kp : detection.keypoints) {
    if (kp.conf > 0.5f) {
      cv::circle(image,
                 cv::Point(static_cast<int>(kp.x), static_cast<int>(kp.y)), 4,
                 color, -1);
    }
  }

  // Draw skeleton connections.
  for (const auto &connection : kPoseSkeleton) {
    int idx1 = connection.first;
    int idx2 = connection.second;

    if (idx1 >= static_cast<int>(detection.keypoints.size()) ||
        idx2 >= static_cast<int>(detection.keypoints.size())) {
      continue;
    }

    const auto &kp1 = detection.keypoints[idx1];
    const auto &kp2 = detection.keypoints[idx2];

    if (kp1.conf > 0.5f && kp2.conf > 0.5f) {
      cv::line(image,
               cv::Point(static_cast<int>(kp1.x), static_cast<int>(kp1.y)),
               cv::Point(static_cast<int>(kp2.x), static_cast<int>(kp2.y)),
               color, 2);
    }
  }
}

void DrawObb(cv::Mat &image, const Detection &detection,
             const cv::Scalar &color) {
  cv::Point2f center = detection.Center();
  cv::Size2f size(detection.Width(), detection.Height());
  cv::RotatedRect box(center, size, RadToDeg(detection.rotation));

  cv::Point2f vertices[4];
  box.points(vertices);

  for (int i = 0; i < 4; ++i) {
    cv::line(image, vertices[i], vertices[(i + 1) % 4], color, 2);
  }
}

void ApplyMask(cv::Mat &image, const Detection &detection,
               const cv::Scalar &color) {
  if (!detection.has_mask || detection.mask.empty())
    return;

  int mask_w = static_cast<int>(detection.Width());
  int mask_h = static_cast<int>(detection.Height());

  if (mask_w <= 0 || mask_h <= 0)
    return;

  cv::Mat resized_mask;
  cv::resize(detection.mask, resized_mask, cv::Size(mask_w, mask_h));

  cv::Rect roi(static_cast<int>(detection.x1), static_cast<int>(detection.y1),
               mask_w, mask_h);

  if (roi.x < 0 || roi.y < 0 || roi.x + roi.width > image.cols ||
      roi.y + roi.height > image.rows) {
    return;
  }

  cv::Mat overlay = image(roi);

  for (int y = 0; y < mask_h; ++y) {
    for (int x = 0; x < mask_w; ++x) {
      uint8_t mask_val = resized_mask.at<uint8_t>(y, x);
      if (mask_val > 127) {
        float alpha = (mask_val / 255.0f) * 0.5f;
        cv::Vec3b &pixel = overlay.at<cv::Vec3b>(y, x);
        pixel[0] =
            static_cast<uint8_t>(pixel[0] * (1 - alpha) + color[0] * alpha);
        pixel[1] =
            static_cast<uint8_t>(pixel[1] * (1 - alpha) + color[1] * alpha);
        pixel[2] =
            static_cast<uint8_t>(pixel[2] * (1 - alpha) + color[2] * alpha);
      }
    }
  }
}

} // namespace visualization

} // namespace yolo26
