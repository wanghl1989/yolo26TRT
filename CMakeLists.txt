# Copyright 2025 YOLO26 TensorRT Inference Project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

cmake_minimum_required(VERSION 3.16)
project(yolo26 VERSION 1.0.0 LANGUAGES CXX)

# ============ Project Options =============
option(BUILD_TESTS "Build unit tests" OFF)
option(BUILD_EXAMPLES "Build example programs" ON)
option(BUILD_SHARED_LIBS "Build shared libraries" OFF)
option(ENABLE_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

# ============ C++ Standards =============
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ============ Build Type =============
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "RelWithDebInfo" "MinSizeRel")
endif()

# ============ Compiler Flags =============
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -Wpedantic")
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g -O0")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -DNDEBUG")

if(ENABLE_WARNINGS_AS_ERRORS)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Werror")
endif()

# ============ Dependencies =============
find_package(OpenCV 4.0 REQUIRED)
find_package(CUDA REQUIRED)
find_package(spdlog REQUIRED)

# ============ YOLO26 Library =============
add_library(yolo26_core
  src/logger.cc
  src/engine.cc
  src/api.cc
)

target_include_directories(yolo26_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
    ${OpenCV_INCLUDE_DIRS}
    /usr/local/cuda/include
    /usr/include/x86_64-linux-gnu
  PRIVATE
    ${CUDA_INCLUDE_DIRS}
)

target_link_libraries(yolo26_core
  PUBLIC
    ${OpenCV_LIBS}
    nvinfer
    nvonnxparser
    ${CUDA_LIBRARIES}
    spdlog::spdlog
)

target_compile_definitions(yolo26_core
  PRIVATE
    SPDLOG_ACTIVE_LEVEL=SPDLOG_LEVEL_DEBUG
    YOLO26_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
    YOLO26_VERSION_MINOR=${PROJECT_VERSION_MINOR}
    YOLO26_VERSION_PATCH=${PROJECT_VERSION_PATCH}
)

# Alias for the library
add_library(yolo26::core ALIAS yolo26_core)

# ============ Examples =============
if(BUILD_EXAMPLES)
  # Unified inference example (outputs annotated image)
  add_executable(yolo26_inference
    examples/inference.cc
  )
  target_include_directories(yolo26_inference PRIVATE /usr/local/cuda/include)
  target_link_libraries(yolo26_inference yolo26_core)

  # API example (demonstrates library interface)
  add_executable(yolo26_api_example
    examples/api_example.cc
  )
  target_include_directories(yolo26_api_example PRIVATE /usr/local/cuda/include)
  target_link_libraries(yolo26_api_example yolo26_core)
endif()

# ============ Tests =============
if(BUILD_TESTS)
  enable_testing()
  find_package(GTest REQUIRED)

  add_executable(yolo26_tests
    tests/engine_test.cc
  )
  target_include_directories(yolo26_tests PRIVATE /usr/local/cuda/include)
  target_link_libraries(yolo26_tests yolo26_core GTest::gtest GTest::gtest_main GTest::gmock GTest::gmock_main)

  add_test(NAME all_tests COMMAND yolo26_tests)
endif()

# ============ Installation =============
include(GNUInstallDirs)

install(TARGETS yolo26_core
  EXPORT yolo26Targets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

install(DIRECTORY include/
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  FILES_MATCHING PATTERN "*.h"
)

install(EXPORT yolo26Targets
  FILE yolo26Targets.cmake
  NAMESPACE yolo26::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/yolo26
)

# Create package config
include(CMakePackageConfigHelpers)
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/yolo26ConfigVersion.cmake"
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY AnyNewerVersion
)

configure_package_config_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/yolo26Config.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/yolo26Config.cmake"
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/yolo26
)

install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/yolo26Config.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/yolo26ConfigVersion.cmake"
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/yolo26
)

# ============ Documentation =============
find_package(Doxygen)
if(DOXYGEN_FOUND)
  set(DOXYGEN_IN ${CMAKE_CURRENT_SOURCE_DIR}/docs/Doxyfile.in)
  set(DOXYGEN_OUT ${CMAKE_CURRENT_BINARY_DIR}/Doxyfile)

  configure_file(${DOXYGEN_IN} ${DOXYGEN_OUT})

  add_custom_target(docs
    COMMAND ${DOXYGEN_EXECUTABLE} ${DOXYGEN_OUT}
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    COMMENT "Generating API documentation with Doxygen"
    VERBATIM
  )
endif()

# ============ CPack =============
set(CPACK_PACKAGE_NAME "${PROJECT_NAME}")
set(CPACK_PACKAGE_VERSION ${PROJECT_VERSION})
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "YOLO26 TensorRT Inference Library")
set(CPACK_PACKAGE_VENDOR "YOLO26 Project")
set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
set(CPACK_RESOURCE_FILE_README "${CMAKE_CURRENT_SOURCE_DIR}/README.md")

include(CPack)
