cmake_minimum_required(VERSION 3.20)

if(NOT CMAKE_TOOLCHAIN_FILE)
  set(CMAKE_TOOLCHAIN_FILE ${CMAKE_CURRENT_SOURCE_DIR}/cmake/arm-none-eabi.cmake)
endif()

project(virtedge_fw C CXX ASM)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE MinSizeRel)
endif()
set(CMAKE_C_FLAGS_MINSIZEREL "-Os")
set(CMAKE_CXX_FLAGS_MINSIZEREL "-Os")

set(TP ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
if(NOT EXISTS ${TP}/tflm)
  message(FATAL_ERROR "third_party missing: run firmware/scripts/fetch_deps.sh first")
endif()

# ---------------------------------------------------------------- 设备层 (CMSIS)
set(DEV ${TP}/cmsis_device_f4)
add_library(device STATIC
  ${DEV}/Source/Templates/gcc/startup_stm32f407xx.s
  ${DEV}/Source/Templates/system_stm32f4xx.c
)
target_include_directories(device PUBLIC
  ${DEV}/Include
  ${TP}/tflm/third_party/cmsis/CMSIS/Core/Include
)
target_compile_definitions(device PUBLIC STM32F407xx)

# ---------------------------------------------------------------- CMSIS-DSP（只编译 1024 点 RFFT 需要的部分）
set(DSP ${TP}/CMSIS-DSP)
add_library(cmsis_dsp STATIC
  ${DSP}/Source/TransformFunctions/arm_rfft_fast_f32.c
  ${DSP}/Source/TransformFunctions/arm_rfft_fast_init_f32.c
  ${DSP}/Source/TransformFunctions/arm_cfft_f32.c
  ${DSP}/Source/TransformFunctions/arm_cfft_init_f32.c
  ${DSP}/Source/TransformFunctions/arm_cfft_radix8_f32.c
  ${DSP}/Source/TransformFunctions/arm_bitreversal2.c
  ${DSP}/Source/CommonTables/arm_common_tables.c
  ${DSP}/Source/CommonTables/arm_const_structs.c
  ${DSP}/Source/ComplexMathFunctions/arm_cmplx_mag_squared_f32.c
)
target_include_directories(cmsis_dsp PUBLIC ${DSP}/Include ${DSP}/PrivateInclude)
target_link_libraries(cmsis_dsp PUBLIC device)
target_compile_definitions(cmsis_dsp PUBLIC ARM_MATH_CM4)
target_compile_options(cmsis_dsp PRIVATE -O3)

# ---------------------------------------------------------------- TFLite Micro + CMSIS-NN
set(TFLM ${TP}/tflm)
file(GLOB_RECURSE TFLM_SRCS
  ${TFLM}/tensorflow/*.cc
  ${TFLM}/tensorflow/*.c
  ${TFLM}/third_party/cmsis_nn/Source/*.c
)
file(GLOB_RECURSE CMSIS_NN_SRCS
  ${TFLM}/third_party/cmsis_nn/Source/*.c
)
# 自己提供计时实现；不使用 signal 库
list(FILTER TFLM_SRCS EXCLUDE REGEX ".*/cortex_m_generic/micro_time\\.cc$")
add_library(tflm STATIC ${TFLM_SRCS})
set_source_files_properties(${CMSIS_NN_SRCS} PROPERTIES COMPILE_OPTIONS "-O3")
target_include_directories(tflm PUBLIC
  ${TFLM}
  ${TFLM}/third_party/flatbuffers/include
  ${TFLM}/third_party/cmsis_nn
  ${TFLM}/third_party/cmsis_nn/Include
  ${TFLM}/third_party/cmsis/CMSIS/Core/Include
)
target_compile_definitions(tflm PUBLIC
  TF_LITE_STATIC_MEMORY
  TF_LITE_MCU_DEBUG_LOG
  TFLM_REMOVE_VIRTUAL_DELETE
  TF_LITE_DISABLE_X86_NEON
  FLATBUFFERS_LOCALE_INDEPENDENT=0
  FLATBUFFERS_PREFER_PRINTF=1
  TFLITE_SINGLE_ROUNDING=1
  CMSIS_NN_USE_SINGLE_ROUNDING=1
  CMSIS_NN
  NDEBUG
  TF_LITE_STRIP_ERROR_STRINGS
)
target_compile_options(tflm PRIVATE -w -fsigned-char)

# ---------------------------------------------------------------- 应用
option(VE_SKIP_SELFTEST "Skip embedded self-test and enter UART RX streaming mode immediately" OFF)
option(VE_HW_PLL_168MHZ "Configure STM32F407 PLL to 168 MHz (HSE 8 MHz / HSI fallback) for real hardware" OFF)
option(VE_HW_IWDG "Enable STM32F407 Independent Watchdog (~4 s timeout) for real hardware" OFF)

set(APP_SRCS
  src/main.cc
  src/board.c
  src/features.c
  src/inference.cc
  src/threshold.c
  src/persist.c
  src/syscalls.c
  model/model_data.cc
)
if(NOT VE_SKIP_SELFTEST)
  list(APPEND APP_SRCS model/test_vectors.c)
endif()

add_executable(virtedge.elf ${APP_SRCS})
set_source_files_properties(src/features.c PROPERTIES COMPILE_OPTIONS "-O3")
if(VE_SKIP_SELFTEST)
  target_compile_definitions(virtedge.elf PRIVATE VE_SKIP_SELFTEST=1)
endif()
if(VE_HW_PLL_168MHZ)
  target_compile_definitions(virtedge.elf PRIVATE VE_HW_PLL_168MHZ=1)
endif()
if(VE_HW_IWDG)
  target_compile_definitions(virtedge.elf PRIVATE VE_HW_IWDG=1)
endif()
execute_process(COMMAND git describe --always --dirty
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  OUTPUT_VARIABLE VE_GIT_VERSION OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT VE_GIT_VERSION)
  set(VE_GIT_VERSION "dev")
endif()
target_compile_definitions(virtedge.elf PRIVATE VE_FW_VERSION="${VE_GIT_VERSION}")
target_include_directories(virtedge.elf PRIVATE src model)
target_compile_options(virtedge.elf PRIVATE -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(virtedge.elf PRIVATE tflm cmsis_dsp device m)
target_link_options(virtedge.elf PRIVATE
  -T${CMAKE_CURRENT_SOURCE_DIR}/linker/stm32f407vg.ld
  -Wl,-Map=${CMAKE_CURRENT_BINARY_DIR}/virtedge.map
  -Wl,--print-memory-usage
)
add_custom_command(TARGET virtedge.elf POST_BUILD
  COMMAND ${CMAKE_SIZE} --format=berkeley virtedge.elf
  COMMAND ${CMAKE_OBJCOPY} -O binary virtedge.elf virtedge.bin
)
