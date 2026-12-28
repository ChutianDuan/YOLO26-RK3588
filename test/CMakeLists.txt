cmake_minimum_required(VERSION 3.20)
get_filename_component(YOLO_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../yolo_run" ABSOLUTE)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    # Existing board scripts can still configure from test/ and obtain bin/.
    project(yolo_validation LANGUAGES CXX)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_subdirectory("${YOLO_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/runtime")
    enable_testing()
else()
    # In the daily build all tests link the same runtime targets as production.
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()

add_test(NAME dual_cli_help COMMAND camera_multi_live --help)
add_test(NAME prepared_bench_help COMMAND dual_inference_bench --help)
set_tests_properties(dual_cli_help PROPERTIES PASS_REGULAR_EXPRESSION "--web-fps")
set_tests_properties(prepared_bench_help PROPERTIES PASS_REGULAR_EXPRESSION "MEASUREMENT_SECONDS")
set_tests_properties(dual_cli_help prepared_bench_help PROPERTIES LABELS cpu TIMEOUT 10)
add_test(NAME dual_preflight COMMAND /usr/bin/python3 -B ${CMAKE_CURRENT_SOURCE_DIR}/python/dual_cli_test.py
    $<TARGET_FILE:camera_multi_live> $<TARGET_FILE:dual_inference_bench>)
set_tests_properties(dual_preflight PROPERTIES LABELS cpu TIMEOUT 45)

function(add_cpu_check name library)
    add_executable(yolo_${name}_test cpp/${name}_test.cpp)
    target_link_libraries(yolo_${name}_test PRIVATE ${library})
    target_compile_options(yolo_${name}_test PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME ${name} COMMAND yolo_${name}_test)
    set_tests_properties(${name} PROPERTIES LABELS cpu TIMEOUT 30)
endfunction()

add_cpu_check(osnet_layout yolo_reid)
add_cpu_check(coco_e2e yolo_core)
target_compile_definitions(yolo_coco_e2e_test PRIVATE
    COCO_E2E_CONFIG="${CMAKE_CURRENT_SOURCE_DIR}/../configs/models/coco_e2e.yaml")
add_cpu_check(video_detection yolo_core)
add_cpu_check(multi_eof yolo_multi_video)
add_cpu_check(dual_timing yolo_dual_live)
add_cpu_check(dual_concurrency yolo_dual_live)
add_cpu_check(dual_tracking yolo_dual_live)
add_cpu_check(assignment yolo_core)
add_cpu_check(web_frames yolo_live_media)
add_cpu_check(source_timing yolo_live)

add_cpu_check(yuyv_summary yolo_camera)

function(add_disconnect_check name library)
    add_executable(yolo_${name}_test cpp/camera_disconnect_test.cpp)
    target_link_libraries(yolo_${name}_test PRIVATE ${library})
    target_compile_options(yolo_${name}_test PRIVATE -Wall -Wextra -Wpedantic)
    target_link_options(yolo_${name}_test PRIVATE -Wl,--wrap=ioctl)
    add_test(NAME ${name} COMMAND yolo_${name}_test)
    set_tests_properties(${name} PROPERTIES LABELS "hardware;camera" TIMEOUT 30
        RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
endfunction()

add_disconnect_check(camera_disconnect yolo_live_media)
add_disconnect_check(yuyv_disconnect yolo_camera)
target_compile_definitions(yolo_yuyv_disconnect_test PRIVATE YOLO_TEST_YUYV=1)

add_executable(yolo_dma_chain_test cpp/dma_chain_test.cpp)
target_link_libraries(yolo_dma_chain_test PRIVATE yolo_live_media)
# librga 1.10.6 exposes the 10-argument improcess overload with C++ linkage.
set(RGA_SYNC_SYMBOL _Z9improcess12rga_buffer_tS_S_7im_rectS0_S0_iPiP6im_opti)
target_compile_definitions(yolo_dma_chain_test PRIVATE YOLO_SOURCE_DIR="${YOLO_SOURCE_DIR}"
    RGA_SYNC_SYMBOL="${RGA_SYNC_SYMBOL}")
target_compile_options(yolo_dma_chain_test PRIVATE -Wall -Wextra -Wpedantic)
target_link_options(yolo_dma_chain_test PRIVATE
    -Wl,--wrap=ioctl,--wrap=mpp_packet_init_with_buffer,--wrap=mpp_frame_get_buffer,--wrap=${RGA_SYNC_SYMBOL}
    -Wl,--wrap=rknn_create_mem_from_fd,--wrap=rknn_set_io_mem,--wrap=rknn_destroy_mem,--wrap=rknn_inputs_set)
add_test(NAME dma_chain_replay COMMAND yolo_dma_chain_test)
add_test(NAME dma_chain_camera COMMAND yolo_dma_chain_test --camera)
set_tests_properties(dma_chain_replay dma_chain_camera PROPERTIES TIMEOUT 35 RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
set_tests_properties(dma_chain_replay PROPERTIES LABELS "hardware;replay")
set_tests_properties(dma_chain_camera PROPERTIES LABELS "hardware;camera")

# Link the unmodified two-source runtime to SDK observers in this test only.
set(RGA_IMPORT_SYMBOL _Z15importbuffer_fdii)
add_executable(yolo_dual_bindings_test cpp/dual_bindings_test.cpp)
target_link_libraries(yolo_dual_bindings_test PRIVATE yolo_dual_live)
target_compile_definitions(yolo_dual_bindings_test PRIVATE YOLO_SOURCE_DIR="${YOLO_SOURCE_DIR}"
    RGA_SYNC_SYMBOL="${RGA_SYNC_SYMBOL}" RGA_IMPORT_SYMBOL="${RGA_IMPORT_SYMBOL}")
target_compile_options(yolo_dual_bindings_test PRIVATE -Wall -Wextra -Wpedantic)
target_link_options(yolo_dual_bindings_test PRIVATE
    -Wl,--wrap=${RGA_IMPORT_SYMBOL},--wrap=releasebuffer_handle,--wrap=${RGA_SYNC_SYMBOL}
    -Wl,--wrap=mpp_meta_set_frame,--wrap=mpp_frame_get_buffer
    -Wl,--wrap=rknn_set_core_mask,--wrap=rknn_create_mem_from_fd,--wrap=rknn_set_io_mem,--wrap=rknn_inputs_set
    -Wl,--wrap=rknn_run,--wrap=rknn_outputs_release,--wrap=rknn_destroy_mem,--wrap=rknn_destroy)
foreach(policy shared dedicated)
    add_test(NAME dual_bindings_${policy} COMMAND yolo_dual_bindings_test ${policy})
    set_tests_properties(dual_bindings_${policy} PROPERTIES LABELS "hardware;replay" TIMEOUT 45
        RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
endforeach()

add_executable(yolo_mpp_completion_test cpp/mpp_completion_test.cpp)
target_link_libraries(yolo_mpp_completion_test PRIVATE yolo_live_media)
target_compile_options(yolo_mpp_completion_test PRIVATE -Wall -Wextra -Wpedantic)
target_link_options(yolo_mpp_completion_test PRIVATE -Wl,--wrap=mpp_create)
add_test(NAME mpp_completion COMMAND yolo_mpp_completion_test)
add_test(NAME replay_deadline COMMAND /usr/bin/python3 -B ${CMAKE_CURRENT_SOURCE_DIR}/python/replay_deadline_test.py
    $<TARGET_FILE:camera_live>)
add_test(NAME replay_backpressure COMMAND /usr/bin/python3 -B ${CMAKE_CURRENT_SOURCE_DIR}/python/replay_backpressure_test.py
    $<TARGET_FILE:camera_live>)
add_executable(yolo_replay_ordered_stop_test cpp/replay_ordered_stop_test.cpp)
target_link_libraries(yolo_replay_ordered_stop_test PRIVATE yolo_live)
target_compile_options(yolo_replay_ordered_stop_test PRIVATE -Wall -Wextra -Wpedantic)
target_compile_definitions(yolo_replay_ordered_stop_test PRIVATE
    YOLO_STOP_CONFIG="${CMAKE_CURRENT_SOURCE_DIR}/../yolo_run/config/camera_coco640.yaml")
add_test(NAME replay_ordered_stop COMMAND yolo_replay_ordered_stop_test)
set_tests_properties(mpp_completion replay_deadline replay_backpressure replay_ordered_stop
    PROPERTIES LABELS "hardware;replay" TIMEOUT 35
    RUN_SERIAL TRUE SKIP_RETURN_CODE 77)

add_executable(yolo_encoder_timeout_test cpp/encoder_timeout_test.cpp)
target_link_libraries(yolo_encoder_timeout_test PRIVATE yolo_stream)
target_compile_options(yolo_encoder_timeout_test PRIVATE -Wall -Wextra -Wpedantic)
target_link_options(yolo_encoder_timeout_test PRIVATE -Wl,--wrap=mpp_create,--wrap=mpp_destroy)
add_test(NAME encoder_timeout COMMAND yolo_encoder_timeout_test --confirmed)
add_test(NAME encoder_quarantine COMMAND yolo_encoder_timeout_test --quarantine)
set_tests_properties(encoder_timeout encoder_quarantine PROPERTIES
    LABELS "hardware;stream" TIMEOUT 30 RUN_SERIAL TRUE)
# 只注入 reset 失败的独立子进程才允许保留注册。常规超时必须完成回收。
set_tests_properties(encoder_timeout PROPERTIES
    FAIL_REGULAR_EXPRESSION "cleaning leaked buffer;found [1-9][0-9]* used buffer")

# The board uses system OpenCV with Qt. Do not open a real desktop window.
if(EXISTS "/usr/lib/aarch64-linux-gnu/qt5/plugins/platforms/libqoffscreen.so")
    add_executable(yolo_preview_window_test cpp/preview_window_test.cpp)
    target_link_libraries(yolo_preview_window_test PRIVATE yolo_core opencv_highgui)
    target_compile_options(yolo_preview_window_test PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME preview_window COMMAND yolo_preview_window_test)
    set_tests_properties(preview_window PROPERTIES LABELS "hardware;preview" TIMEOUT 15
        RUN_SERIAL TRUE SKIP_RETURN_CODE 77 ENVIRONMENT "QT_QPA_PLATFORM=offscreen")
endif()

add_executable(edge_model_probe tools/model_probe.cpp)
target_link_libraries(edge_model_probe PRIVATE yolo_reid)
target_compile_options(edge_model_probe PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME model_inventory COMMAND /usr/bin/python3 -B -m edgevision.models probe
    --binary $<TARGET_FILE:edge_model_probe>)
set_tests_properties(model_inventory PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/.."
    LABELS "hardware;models" TIMEOUT 120 RUN_SERIAL TRUE)

add_executable(dual_live_test cpp/dual_live_test.cpp)
target_link_libraries(dual_live_test PRIVATE yolo_dual_live)
target_compile_options(dual_live_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME dual_live_core COMMAND dual_live_test)
set_tests_properties(dual_live_core PROPERTIES LABELS cpu TIMEOUT 20)
add_executable(stabilization_test cpp/stabilization_test.cpp)
target_link_libraries(stabilization_test PRIVATE yolo_live_media)
target_compile_definitions(stabilization_test PRIVATE YOLO_SOURCE_DIR="${YOLO_SOURCE_DIR}")
target_compile_options(stabilization_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME stabilization_core COMMAND stabilization_test)
set_tests_properties(stabilization_core PROPERTIES TIMEOUT 45)
add_test(NAME stabilization_media COMMAND stabilization_test --hardware)
set_tests_properties(stabilization_media PROPERTIES TIMEOUT 30 LABELS hardware RUN_SERIAL TRUE)
add_executable(coco_model_test cpp/coco_model_test.cpp)
target_link_libraries(coco_model_test PRIVATE yolo_core)
target_compile_definitions(coco_model_test PRIVATE YOLO_SOURCE_DIR="${YOLO_SOURCE_DIR}")
target_compile_options(coco_model_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME coco_core COMMAND coco_model_test)
add_test(NAME coco_hardware COMMAND coco_model_test --hardware)
set_tests_properties(coco_core PROPERTIES TIMEOUT 15)
set_tests_properties(coco_hardware PROPERTIES TIMEOUT 60 LABELS "hardware;coco" RUN_SERIAL TRUE)
add_executable(stream_media_test cpp/stream_media_test.cpp)
target_link_libraries(stream_media_test PRIVATE yolo_stream)
add_test(NAME stream_media COMMAND /usr/bin/python3 -B ${CMAKE_CURRENT_SOURCE_DIR}/python/stream_media_test.py $<TARGET_FILE:stream_media_test>)
set_tests_properties(stream_media PROPERTIES TIMEOUT 90 LABELS "hardware;stream" RUN_SERIAL TRUE)
add_test(NAME stream_publisher COMMAND /usr/bin/python3 -B ${CMAKE_CURRENT_SOURCE_DIR}/python/publisher_test.py
    ${YOLO_SOURCE_DIR}/deploy/publish_rtsp.py)
add_test(NAME stream_rtsp COMMAND /usr/bin/python3 -B ${CMAKE_CURRENT_SOURCE_DIR}/python/stream_rtsp_test.py
    $<TARGET_FILE:camera_live> $<TARGET_FILE:camera_live_fault>
    ${YOLO_SOURCE_DIR}/../tools/mediamtx/v1.21.2/mediamtx
    ${YOLO_SOURCE_DIR}/deploy/publish_rtsp.py ${YOLO_SOURCE_DIR}/deploy/mediamtx.yml
    ${CMAKE_CURRENT_SOURCE_DIR}/results/stream_implementation)
set_tests_properties(stream_rtsp PROPERTIES TIMEOUT 180 LABELS "hardware;camera;stream" RUN_SERIAL TRUE)
add_test(NAME coco_stream COMMAND /usr/bin/python3 -B ${CMAKE_CURRENT_SOURCE_DIR}/python/stream_rtsp_test.py
    $<TARGET_FILE:camera_live> $<TARGET_FILE:camera_live_fault>
    ${YOLO_SOURCE_DIR}/../tools/mediamtx/v1.21.2/mediamtx
    ${YOLO_SOURCE_DIR}/deploy/publish_rtsp.py ${YOLO_SOURCE_DIR}/deploy/mediamtx.yml
    ${CMAKE_CURRENT_SOURCE_DIR}/results/coco_stream ${YOLO_SOURCE_DIR}/config/camera_coco640.yaml)
set_tests_properties(coco_stream PROPERTIES TIMEOUT 180 LABELS "hardware;camera;stream;coco" RUN_SERIAL TRUE)
add_test(NAME historical_paths COMMAND /usr/bin/python3 -B ${CMAKE_CURRENT_SOURCE_DIR}/python/paths_test.py)
add_test(NAME split_benchmark_accounting COMMAND /usr/bin/python3 -B ${CMAKE_CURRENT_SOURCE_DIR}/python/split_benchmark_test.py)
add_executable(benchmark_video tools/benchmark_video.cpp)
target_link_libraries(benchmark_video PRIVATE yolo_core)
add_executable(live_fixture tools/live_fixture.cpp support/fixture_recorder.cpp)
target_link_libraries(live_fixture PRIVATE yolo_live_media)
target_include_directories(live_fixture PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/support")
add_test(NAME coco_live COMMAND /usr/bin/python3 -B ${CMAKE_CURRENT_SOURCE_DIR}/python/coco_live_test.py
    $<TARGET_FILE:camera_live> $<TARGET_FILE:live_fixture> ${YOLO_SOURCE_DIR})
set_tests_properties(coco_live PROPERTIES TIMEOUT 90 LABELS "hardware;coco" RUN_SERIAL TRUE)
add_executable(camera_validation cpp/camera_validation.cpp)
target_link_libraries(camera_validation PRIVATE yolo_camera)
target_compile_definitions(camera_validation PRIVATE YOLO_SOURCE_DIR="${YOLO_SOURCE_DIR}")
add_test(NAME camera_validation COMMAND camera_validation)
set_tests_properties(camera_validation PROPERTIES TIMEOUT 30 LABELS "hardware;camera" RUN_SERIAL TRUE)

add_executable(live_core_test cpp/live_core_test.cpp)
target_link_libraries(live_core_test PRIVATE yolo_core)
add_test(NAME live_core COMMAND live_core_test)
add_executable(live_npu_test cpp/live_npu_test.cpp)
target_link_libraries(live_npu_test PRIVATE yolo_live_media)
target_compile_definitions(live_npu_test PRIVATE YOLO_SOURCE_DIR="${YOLO_SOURCE_DIR}")
add_test(NAME live_npu COMMAND live_npu_test)
set_tests_properties(live_npu PROPERTIES TIMEOUT 90 LABELS hardware RUN_SERIAL TRUE)
add_executable(camera_live_fault support/live_fault_main.cpp)
target_link_libraries(camera_live_fault PRIVATE yolo_live)
target_compile_definitions(camera_live_fault PRIVATE YOLO_SOURCE_DIR="${YOLO_SOURCE_DIR}")
add_test(NAME live_cli COMMAND /usr/bin/python3 -B ${CMAKE_CURRENT_SOURCE_DIR}/python/live_cli_test.py
    $<TARGET_FILE:camera_live> $<TARGET_FILE:camera_live_fault> $<TARGET_FILE:live_fixture> ${YOLO_SOURCE_DIR})
set_tests_properties(live_cli PROPERTIES TIMEOUT 180 LABELS hardware RUN_SERIAL TRUE)
add_executable(live_media_test cpp/live_media_test.cpp)
target_link_libraries(live_media_test PRIVATE yolo_live_media)
add_test(NAME live_media COMMAND live_media_test)
set_tests_properties(live_media PROPERTIES TIMEOUT 45 LABELS hardware RUN_SERIAL TRUE)
add_executable(camera_dma_test cpp/camera_dma_test.cpp)
target_link_libraries(camera_dma_test PRIVATE yolo_live_media)
target_link_options(camera_dma_test PRIVATE -Wl,--wrap=ioctl)
target_compile_options(camera_dma_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME camera_dma COMMAND camera_dma_test)
set_tests_properties(camera_dma PROPERTIES TIMEOUT 30 LABELS "hardware;camera" RUN_SERIAL TRUE)
add_executable(camera_test cpp/camera_test.cpp)
target_link_libraries(camera_test PRIVATE yolo_camera)
target_compile_options(camera_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME camera_preprocess COMMAND camera_test)
set_tests_properties(camera_preprocess PROPERTIES TIMEOUT 30 LABELS hardware RUN_SERIAL TRUE)
add_executable(camera_run_fault ${YOLO_SOURCE_DIR}/camera/single/main.cpp support/camera_ioctl_fault.cpp)
target_link_libraries(camera_run_fault PRIVATE yolo_camera)
target_compile_definitions(camera_run_fault PRIVATE YOLO_SOURCE_DIR="${YOLO_SOURCE_DIR}")
target_compile_options(camera_run_fault PRIVATE -Wall -Wextra -Wpedantic)
target_link_options(camera_run_fault PRIVATE -Wl,--wrap=ioctl)
add_test(NAME camera_cli COMMAND /usr/bin/python3 -B ${CMAKE_CURRENT_SOURCE_DIR}/python/camera_cli_test.py
    $<TARGET_FILE:camera_run> $<TARGET_FILE:camera_run_fault> $<TARGET_FILE:camera_test>)
set_tests_properties(camera_cli PROPERTIES TIMEOUT 90 LABELS "hardware;camera" RUN_SERIAL TRUE)
add_executable(core_test cpp/core_test.cpp)
target_link_libraries(core_test PRIVATE yolo_core)
target_compile_definitions(core_test PRIVATE YOLO_SOURCE_DIR="${YOLO_SOURCE_DIR}")
target_compile_options(core_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME core COMMAND core_test)
set_tests_properties(core PROPERTIES TIMEOUT 45 LABELS hardware RUN_SERIAL TRUE)
add_executable(hardware_test cpp/hardware_test.cpp)
target_link_libraries(hardware_test PRIVATE yolo_core)
target_link_options(hardware_test PRIVATE
    -Wl,--wrap=rknn_create_mem_from_fd,--wrap=rknn_destroy_mem,--wrap=rknn_run,--wrap=rknn_wait)
target_compile_definitions(hardware_test PRIVATE YOLO_SOURCE_DIR="${YOLO_SOURCE_DIR}")
target_compile_options(hardware_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME hardware COMMAND hardware_test)
set_tests_properties(hardware PROPERTIES TIMEOUT 60 LABELS hardware RUN_SERIAL TRUE)
add_executable(yolo_perf_test cpp/yolo_perf_test.cpp)
target_link_libraries(yolo_perf_test PRIVATE yolo_core)
target_compile_definitions(yolo_perf_test PRIVATE YOLO_SOURCE_DIR="${YOLO_SOURCE_DIR}")
target_compile_options(yolo_perf_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME yolo_perf COMMAND yolo_perf_test --warmup 1 --iterations 3)
set_tests_properties(yolo_perf PROPERTIES TIMEOUT 90 LABELS "hardware;performance" RUN_SERIAL TRUE)
add_test(NAME cli COMMAND /usr/bin/python3 -B ${CMAKE_CURRENT_SOURCE_DIR}/python/cli_test.py $<TARGET_FILE:yolo_run> ${YOLO_SOURCE_DIR} $<TARGET_FILE:core_test>)
set_tests_properties(cli PROPERTIES TIMEOUT 120 LABELS hardware RUN_SERIAL TRUE)

add_executable(multi_scheduler_test cpp/multi_scheduler_test.cpp)
target_link_libraries(multi_scheduler_test PRIVATE yolo_core)
add_test(NAME multi_scheduler COMMAND multi_scheduler_test)
set_tests_properties(multi_scheduler PROPERTIES TIMEOUT 30)
add_executable(h264_source_test cpp/h264_source_test.cpp)
target_link_libraries(h264_source_test PRIVATE yolo_multi_video)
target_compile_options(h264_source_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME h264_source COMMAND h264_source_test)
set_tests_properties(h264_source PROPERTIES TIMEOUT 240 LABELS "hardware;multi" RUN_SERIAL TRUE SKIP_RETURN_CODE 77)
add_executable(multi_reference tools/multi_reference.cpp)
target_link_libraries(multi_reference PRIVATE yolo_core)
add_executable(yolo_multi_fault support/multi_fault_main.cpp)
target_link_libraries(yolo_multi_fault PRIVATE yolo_multi_video)
add_test(NAME multi_video COMMAND /usr/bin/python3 -B -m test.python.multi_video_test
    $<TARGET_FILE:yolo_multi> $<TARGET_FILE:multi_reference> $<TARGET_FILE:yolo_multi_fault> ${YOLO_SOURCE_DIR})
set_tests_properties(multi_video PROPERTIES TIMEOUT 240 LABELS "hardware;multi" RUN_SERIAL TRUE
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/..")
add_executable(multi_recorder_test cpp/multi_recorder_test.cpp)
target_link_libraries(multi_recorder_test PRIVATE yolo_multi_video)
add_test(NAME multi_recorder COMMAND multi_recorder_test)
set_tests_properties(multi_recorder PROPERTIES TIMEOUT 30)
add_executable(multi_prediction_test cpp/multi_prediction_test.cpp)
target_link_libraries(multi_prediction_test PRIVATE yolo_core)
target_compile_options(multi_prediction_test PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME multi_prediction COMMAND multi_prediction_test)
set_tests_properties(multi_prediction PROPERTIES TIMEOUT 30)

add_test(NAME single_trace_format COMMAND /usr/bin/python3 -B ${CMAKE_CURRENT_SOURCE_DIR}/python/single_trace_test.py)
set_tests_properties(single_trace_format PROPERTIES LABELS cpu)
if(YOLO_ENABLE_TRACE)
    add_test(NAME single_trace_live COMMAND /usr/bin/python3 -B ${CMAKE_CURRENT_SOURCE_DIR}/python/single_trace_test.py
        $<TARGET_FILE:camera_live> $<TARGET_FILE:camera_live_fault>)
    set_tests_properties(single_trace_live PROPERTIES LABELS "hardware;performance" RUN_SERIAL TRUE TIMEOUT 150 SKIP_RETURN_CODE 77)
endif()

# Keep the daily entry point in sync as CPU-only regression coverage grows.
# These tests use local files/software codecs or simulated subprocesses only.
set_tests_properties(
    historical_paths split_benchmark_accounting live_core coco_core
    stabilization_core multi_scheduler multi_recorder multi_prediction stream_publisher
    PROPERTIES LABELS cpu)

# Physical cameras and optional local replay assets must be selected explicitly.
set_tests_properties(camera_validation camera_dma camera_cli stream_rtsp coco_stream
    coco_live live_cli multi_video PROPERTIES SKIP_RETURN_CODE 77)
