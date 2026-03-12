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

#ifndef YOLO26_LOGGER_H_
#define YOLO26_LOGGER_H_

#include <NvInfer.h>
#include <spdlog/spdlog.h>

namespace yolo26 {

// TensorRT logger implementation that integrates with spdlog.
// Logs TensorRT messages at WARNING level and above.
class Logger : public nvinfer1::ILogger {
 public:
  Logger() = default;
  ~Logger() override = default;

  // Logs a message from TensorRT.
  // @param severity The severity level of the message.
  // @param msg The message content.
  void log(Severity severity, const char* msg) noexcept override;

 private:
  Logger(const Logger&) = delete;
  Logger& operator=(const Logger&) = delete;
};

}  // namespace yolo26

#endif  // YOLO26_LOGGER_H_
