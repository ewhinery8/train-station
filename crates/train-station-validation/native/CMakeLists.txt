cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(train_station_reference LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CTest)

find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

add_library(train_station_reference SHARED src/abi.cpp src/abi_run.cpp src/abi_tensor.cpp src/abi_timed.cpp src/abi_timed_observation.cpp src/recipes.cpp src/recipes_select.cpp src/recipes_int.cpp src/recipes_construction.cpp src/recipes_workload.cpp src/recipes_workload_conv.cpp src/recipes_workload_norm.cpp src/recipes_workload_attention.cpp)
target_include_directories(train_station_reference PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_sources(train_station_reference PRIVATE src/recipes_workload_regression.cpp)
target_sources(train_station_reference PRIVATE src/recipes_workload_bce.cpp)
target_sources(train_station_reference PRIVATE src/recipes_workload_kl.cpp)
target_sources(train_station_reference PRIVATE src/recipes_workload_embedding.cpp)
target_sources(train_station_reference PRIVATE src/recipes_workload_group_norm.cpp)
target_sources(train_station_reference PRIVATE src/recipes_workload_rnn.cpp)
target_sources(train_station_reference PRIVATE src/recipes_workload_gru.cpp)
target_sources(train_station_reference PRIVATE src/recipes_workload_lstm.cpp)
target_sources(train_station_reference PRIVATE src/recipes_view.cpp)
target_sources(train_station_reference PRIVATE src/recipes_conv.cpp)
target_sources(train_station_reference PRIVATE src/recipes_training.cpp)
target_sources(train_station_reference PRIVATE src/recipes_optimizer.cpp)
target_sources(train_station_reference PRIVATE src/recipes_graph.cpp)
target_sources(train_station_reference PRIVATE src/recipes_reduce.cpp)
target_sources(train_station_reference PRIVATE src/recipes_elementwise.cpp)
target_sources(train_station_reference PRIVATE src/recipes_reduction.cpp)
target_sources(train_station_reference PRIVATE src/recipes_view_index.cpp)
target_link_libraries(train_station_reference "${TORCH_LIBRARIES}")

if(BUILD_TESTING)
  add_executable(cross_entropy_probability_tests tests/cross_entropy_probability.cpp)
  target_link_libraries(cross_entropy_probability_tests "${TORCH_LIBRARIES}")
  add_test(NAME cross_entropy_probability_gradients COMMAND cross_entropy_probability_tests)
  add_executable(half_matmul_batch_tests tests/half_matmul_batch.cpp)
  target_link_libraries(half_matmul_batch_tests "${TORCH_LIBRARIES}")
  add_test(NAME half_matmul_batch_gradients COMMAND half_matmul_batch_tests)
endif()
set_target_properties(
  train_station_reference
  PROPERTIES CXX_STANDARD 20
             POSITION_INDEPENDENT_CODE ON
             BUILD_RPATH "${TORCH_INSTALL_PREFIX}/lib"
             INSTALL_RPATH "${TORCH_INSTALL_PREFIX}/lib")

if(MSVC)
  file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
  add_custom_command(
    TARGET train_station_reference
    POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${TORCH_DLLS} $<TARGET_FILE_DIR:train_station_reference>)
endif()
