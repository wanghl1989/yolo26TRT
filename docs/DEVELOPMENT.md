# YOLO26 Project

## Overview
YOLO26 TensorRT inference library for real-time object detection, pose estimation, and OBB detection.

## Quick Start
```bash
mkdir build && cd build
cmake ..
make -j$(nproc)
./examples/yolo26_demo ../assets/test.jpg
```

## Project Status
- ✅ Core engine implementation
- ✅ Detection, Pose, OBB support
- ✅ Example programs
- ✅ Unit tests
- 🚧 Segmentation (partial)

## Key Files
- `include/yolo26/` - Public headers
- `src/` - Implementation
- `examples/` - Example programs
- `tests/` - Unit tests
- `assets/` - Model files (not in repo)

## Development
Follows Google C++ Style Guide. Run `clang-format` before committing.

## Documentation
See README.md for full documentation.
