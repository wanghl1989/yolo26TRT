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

#ifndef YOLO26_ENGINE_H_
#define YOLO26_ENGINE_H_

#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <opencv2/opencv.hpp>
#include <memory>
#include <string>

#include "yolo26/types.h"

namespace yolo26 {

// Configuration for YOLO26 engine.
struct EngineConfig {
  std::string onnx_path;           // Path to ONNX model file.
  std::string engine_path;          // Path to TensorRT engine file.
  ModelType model_type = ModelType::kDetect;
  int input_width = 640;           // Input width (640 for detect/pose, 1024 for OBB).
  int input_height = 640;          // Input height.
  float conf_threshold = 0.25f;    // Confidence threshold for filtering.
  bool use_fp16 = true;            // Use FP16 precision if available.

  EngineConfig() = default;
  EngineConfig(const std::string& onnx, const std::string& engine,
               ModelType type = ModelType::kDetect)
      : onnx_path(onnx), engine_path(engine), model_type(type) {}
};

// YOLO26 TensorRT inference engine.
// Supports object detection, pose estimation, and oriented bounding box detection.
class Engine {
 public:
  // Creates a new YOLO26 engine with the specified configuration.
  // @param config Engine configuration.
  explicit Engine(const EngineConfig& config);

  // Creates a new YOLO26 engine with simplified parameters.
  // @param onnx_path Path to ONNX model file.
  // @param engine_path Path to TensorRT engine file.
  // @param model_type Model type (detection, pose, OBB, etc.).
  // @param input_width Input image width.
  // @param input_height Input image height.
  Engine(const std::string& onnx_path, const std::string& engine_path,
         ModelType model_type = ModelType::kDetect,
         int input_width = 640, int input_height = 640);

  ~Engine();

  // Disallow copy and move.
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;
  Engine(Engine&&) = delete;
  Engine& operator=(Engine&&) = delete;

  // Loads or builds the TensorRT engine.
  // @return true if successful, false otherwise.
  bool Load();

  // Runs inference on a single image.
  // @param image Input image (BGR format).
  // @param conf_threshold Confidence threshold for filtering detections.
  // @return List of detections.
  DetectionList Detect(const cv::Mat& image,
                      float conf_threshold = 0.25f);

  // Gets the engine configuration.
  // @return const reference to the configuration.
  const EngineConfig& GetConfig() const { return config_; }

  // Gets the model type.
  // @return The model type.
  ModelType GetModelType() const { return config_.model_type; }

  // Checks if the engine is loaded and ready for inference.
  // @return true if ready, false otherwise.
  bool IsReady() const { return context_ != nullptr; }

 private:
  EngineConfig config_;

  // TensorRT components.
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;

  // GPU memory buffers.
  void* gpu_input_buffer_ = nullptr;
  void* gpu_output_buffer_ = nullptr;
  void* gpu_proto_buffer_ = nullptr;  // For segmentation.

  // CPU memory buffers.
  void* cpu_output_buffer_ = nullptr;
  void* cpu_proto_buffer_ = nullptr;

  // Output dimensions.
  int max_det_ = 300;
  int output_size_ = 0;
  int proto_channels_ = 32;
  int proto_height_ = 160;
  int proto_width_ = 160;

  // Builds TensorRT engine from ONNX model.
  // @return true if successful, false otherwise.
  bool BuildEngineFromOnnx();

  // Allocates GPU memory for inference.
  // @return true if successful, false otherwise.
  bool AllocateGpuMemory();

  // Preprocesses image for inference.
  // @param image Input image.
  // @param scale Output scale factor.
  // @param pad_w Output horizontal padding.
  // @param pad_h Output vertical padding.
  // @param affine_matrix Output affine transformation matrix (6 elements).
  // @return Preprocessed float array in CHW format.
  cv::Mat Preprocess(const cv::Mat& image, float* scale, int* pad_w, int* pad_h,
                    float* affine_matrix);

  // Postprocesses detection model output.
  // @param output Raw output from GPU.
  // @param scale Scale factor from preprocessing.
  // @param pad_w Horizontal padding from preprocessing.
  // @param pad_h Vertical padding from preprocessing.
  // @param conf_threshold Confidence threshold.
  // @return List of detections.
  DetectionList PostprocessDetect(const float* output, float scale,
                                 int pad_w, int pad_h, float conf_threshold);

  // Postprocesses pose model output.
  // @param output Raw output from GPU.
  // @param scale Scale factor from preprocessing.
  // @param pad_w Horizontal padding from preprocessing.
  // @param pad_h Vertical padding from preprocessing.
  // @param conf_threshold Confidence threshold.
  // @return List of detections with keypoints.
  DetectionList PostprocessPose(const float* output, float scale,
                                int pad_w, int pad_h, float conf_threshold);

  // Postprocesses OBB model output.
  // @param output Raw output from GPU.
  // @param scale Scale factor from preprocessing.
  // @param pad_w Horizontal padding from preprocessing.
  // @param pad_h Vertical padding from preprocessing.
  // @param conf_threshold Confidence threshold.
  // @return List of detections with rotation.
  DetectionList PostprocessObb(const float* output, float scale,
                               int pad_w, int pad_h, float conf_threshold);
};

// Utility functions for visualization.
namespace visualization {

// Generates random colors for visualization.
// @param num_classes Number of colors to generate.
// @return Vector of BGR colors.
std::vector<cv::Scalar> GenerateColors(int num_classes);

// Draws detection results on an image.
// @param image Input/output image.
// @param detections List of detections to draw.
// @param colors Colors for each class.
void DrawDetections(cv::Mat& image, const DetectionList& detections,
                   const std::vector<cv::Scalar>& colors);

// Draws pose keypoints and skeleton on an image.
// @param image Input/output image.
// @param detection Detection with keypoints.
// @param color Drawing color.
void DrawPose(cv::Mat& image, const Detection& detection,
             const cv::Scalar& color);

// Draws oriented bounding box on an image.
// @param image Input/output image.
// @param detection Detection with rotation.
// @param color Drawing color.
void DrawObb(cv::Mat& image, const Detection& detection,
            const cv::Scalar& color);

// Applies segmentation mask to an image.
// @param image Input/output image.
// @param detection Detection with mask.
// @param color Mask color.
void ApplyMask(cv::Mat& image, const Detection& detection,
              const cv::Scalar& color);

}  // namespace visualization

// COCO dataset class names (80 classes).
extern const std::vector<std::string> kCocoClassNames;

// COCO pose keypoints (17 keypoints).
extern const std::vector<std::string> kCocoPoseKeypoints;

// Pose skeleton connections for visualization.
extern const std::vector<std::pair<int, int>> kPoseSkeleton;

}  // namespace yolo26

#endif  // YOLO26_ENGINE_H_
