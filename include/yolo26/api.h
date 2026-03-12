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

#ifndef YOLO26_API_H_
#define YOLO26_API_H_

#include "yolo26/types.h"
#include <string>
#include <memory>

namespace yolo26 {

// Forward declaration
class Engine;

// Result structure for detection task
struct DetectResult {
  int class_id;
  float confidence;
  float x1, y1, x2, y2;  // Bounding box coordinates
};

// Result structure for pose task
struct PoseResult {
  int class_id;
  float confidence;
  float x1, y1, x2, y2;  // Bounding box coordinates
  std::vector<KeyPoint> keypoints;  // 17 COCO keypoints
};

// Result structure for OBB task
struct ObbResult {
  int class_id;
  float confidence;
  float cx, cy;  // Center coordinates
  float w, h;    // Width and height
  float rotation;  // Rotation angle in radians
  float x1, y1, x2, y2;  // Corner coordinates (computed)
};

// Result structure for segmentation task
struct SegResult {
  int class_id;
  float confidence;
  float x1, y1, x2, y2;  // Bounding box coordinates
  cv::Mat mask;  // Segmentation mask
};

// YOLO26 Inference API
class InferenceAPI {
 public:
  // Constructor with model path and task type
  InferenceAPI(const std::string& model_path, ModelType task_type,
               int input_width = 640, int input_height = 640);

  ~InferenceAPI();

  // Load model (returns true if successful)
  bool Load();

  // Run detection inference
  std::vector<DetectResult> Detect(const std::string& image_path,
                                   float conf_threshold = 0.25f);

  // Run pose estimation inference
  std::vector<PoseResult> EstimatePose(const std::string& image_path,
                                       float conf_threshold = 0.25f);

  // Run OBB detection inference
  std::vector<ObbResult> DetectOBB(const std::string& image_path,
                                   float conf_threshold = 0.25f);

  // Run segmentation inference
  std::vector<SegResult> Segment(const std::string& image_path,
                                float conf_threshold = 0.25f);

  // Get model type
  ModelType GetTaskType() const { return task_type_; }

  // Get input size
  void GetInputSize(int* width, int* height) const {
    *width = input_width_;
    *height = input_height_;
  }

 private:
  std::string model_path_;
  std::string engine_path_;
  ModelType task_type_;
  int input_width_;
  int input_height_;
  std::unique_ptr<Engine> engine_;
  bool loaded_;
};

}  // namespace yolo26

#endif  // YOLO26_API_H_
