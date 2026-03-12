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

#include "yolo26/logger.h"

namespace yolo26 {

void Logger::log(Severity severity, const char *msg) noexcept {
  // Only log warnings and errors to avoid spam
  if (severity <= Severity::kWARNING) {
    SPDLOG_INFO("[TensorRT] {}", msg);
  }
}

} // namespace yolo26
