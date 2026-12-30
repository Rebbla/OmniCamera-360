cmake_minimum_required(VERSION 3.8)
project(package_vision)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Ensure installed executables/libraries retain RPATH to external OpenVINO runtime
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# ============================================================
# ROS 2 Dependencies
# ============================================================
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(rclcpp REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(OpenCV REQUIRED)

# ============================================================
# OpenVINO Discovery
# ============================================================
if(OpenVINO_DIR AND NOT EXISTS "${OpenVINO_DIR}/OpenVINOConfig.cmake")
  message(WARNING "OpenVINO_DIR does not contain OpenVINOConfig.cmake: ${OpenVINO_DIR}")
  unset(OpenVINO_DIR CACHE)
  unset(OpenVINO_DIR)
endif()

if(NOT OpenVINO_DIR AND DEFINED ENV{INTEL_OPENVINO_DIR})
  if(EXISTS "$ENV{INTEL_OPENVINO_DIR}/runtime/cmake/OpenVINOConfig.cmake")
    set(OpenVINO_DIR "$ENV{INTEL_OPENVINO_DIR}/runtime/cmake" CACHE PATH
        "OpenVINO CMake configuration directory" FORCE)
  endif()
endif()

if(NOT OpenVINO_DIR)
  file(GLOB _ov_candidates
    "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/openvino/runtime/cmake"
    "$ENV{HOME}/intel/openvino*/runtime/cmake"
    "/opt/intel/openvino*/runtime/cmake"
    "$ENV{HOME}/.local/lib/python3.*/site-packages/openvino/cmake"
    "/usr/local/lib/cmake/openvino"
    "/usr/lib/cmake/openvino"
  )
  foreach(_cand IN LISTS _ov_candidates)
    if(EXISTS "${_cand}/OpenVINOConfig.cmake")
      set(OpenVINO_DIR "${_cand}" CACHE PATH "OpenVINO CMake configuration directory" FORCE)
      break()
    endif()
  endforeach()
endif()

find_package(OpenVINO REQUIRED)
message(STATUS "OpenVINO directory: ${OpenVINO_DIR}")
message(STATUS "OpenCV version: ${OpenCV_VERSION}")

# ============================================================
# ROS 2 Interfaces
# ============================================================
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/BBoxPx.msg"
  "msg/BlockDetection.msg"
  "msg/BlockDetectionArray.msg"
  "msg/LockedTarget.msg"
  "msg/TransferArea.msg"
  DEPENDENCIES std_msgs
)
rosidl_get_typesupport_target(cpp_typesupport_target "${PROJECT_NAME}" "rosidl_typesupport_cpp")

# ============================================================
# Core Vision Library (reusable by node & unit tests)
# ============================================================
add_library(package_vision_core SHARED
  src/predictor.cpp
  src/hsv_disambiguation.cpp
  src/vision_utils.cpp
)
target_include_directories(package_vision_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(package_vision_core PUBLIC
  ${OpenCV_LIBS}
  openvino::runtime
  yaml-cpp
)

# ============================================================
# ROS 2 Node Library & Executable
# ============================================================
add_library(omni_vision_node_lib SHARED
  src/omni_vision_node.cpp
)
target_include_directories(omni_vision_node_lib PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${OpenCV_INCLUDE_DIRS}
)
ament_target_dependencies(omni_vision_node_lib PUBLIC
  rclcpp
  ament_index_cpp
  std_msgs
  sensor_msgs
  diagnostic_msgs
  cv_bridge
)
target_link_libraries(omni_vision_node_lib PUBLIC
  package_vision_core
  yaml-cpp
  "${cpp_typesupport_target}"
)

add_executable(omni_vision_node src/main.cpp)
target_link_libraries(omni_vision_node
  omni_vision_node_lib
)

# ============================================================
# Install
# ============================================================
install(TARGETS omni_vision_node
  DESTINATION lib/${PROJECT_NAME}
)

install(PROGRAMS
  scripts/omni_vision_gpu_node.py
  scripts/hybrid_vision_core.py
  DESTINATION lib/${PROJECT_NAME}
)

install(TARGETS package_vision_core omni_vision_node_lib
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(DIRECTORY include/
  DESTINATION include
)

install(DIRECTORY config launch models
  DESTINATION share/${PROJECT_NAME}
)

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(
  rclcpp
  ament_index_cpp
  std_msgs
  sensor_msgs
  diagnostic_msgs
  cv_bridge
  rosidl_default_runtime
  OpenCV
  OpenVINO
  yaml-cpp
)

# ============================================================
# Tests
# ============================================================
if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)

  ament_add_gtest(test_predictor test/test_predictor.cpp)
  target_link_libraries(test_predictor package_vision_core)
  target_compile_definitions(test_predictor PRIVATE
    TEST_MODEL_PATH="${CMAKE_CURRENT_SOURCE_DIR}/models/best.xml"
    TEST_METADATA_PATH="${CMAKE_CURRENT_SOURCE_DIR}/models/metadata.yaml"
  )

  ament_add_gtest(test_hsv_disambiguation test/test_hsv_disambiguation.cpp)
  target_link_libraries(test_hsv_disambiguation package_vision_core)

  ament_add_gtest(test_vision_utils test/test_vision_utils.cpp)
  target_link_libraries(test_vision_utils package_vision_core)

  ament_add_gtest(test_omni_vision_node test/test_omni_vision_node.cpp)
  target_link_libraries(test_omni_vision_node omni_vision_node_lib)
  target_compile_definitions(test_omni_vision_node PRIVATE
    TEST_MODEL_PATH="${CMAKE_CURRENT_SOURCE_DIR}/models/best.xml"
    TEST_METADATA_PATH="${CMAKE_CURRENT_SOURCE_DIR}/models/metadata.yaml"
  )
endif()

ament_package()
