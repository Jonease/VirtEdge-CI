#!/usr/bin/env bash
# 拉取固件依赖（固定 commit，保证可复现），并生成带 CMSIS-NN 优化内核的 TFLM 源码树。
# 输出目录 firmware/third_party/ 不入库；CI 中按本脚本哈希缓存。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TP="${HERE}/third_party"
PYTHON="${PYTHON:-python3}"

TFLM_REPO=https://github.com/tensorflow/tflite-micro.git
TFLM_COMMIT=0afb6241d6e1e08e2f09efc4db2ba9eda538794c
DSP_REPO=https://github.com/ARM-software/CMSIS-DSP.git
DSP_COMMIT=6c27d38bd524ad829e20b2f95d6e792bea6b9b52
DEV_REPO=https://github.com/STMicroelectronics/cmsis_device_f4.git
DEV_COMMIT=8c79dcf2f1d866d139a5d66240083ae6194b6dd1

fetch() {  # fetch <url> <commit> <dir>
  local url=$1 commit=$2 dir=$3
  if [[ -d "${dir}/.git" ]] && [[ "$(git -C "${dir}" rev-parse HEAD)" == "${commit}" ]]; then
    return
  fi
  rm -rf "${dir}"
  git init -q "${dir}"
  git -C "${dir}" remote add origin "${url}"
  git -C "${dir}" fetch -q --depth 1 origin "${commit}"
  git -C "${dir}" checkout -q FETCH_HEAD
}

mkdir -p "${TP}"
fetch "${DSP_REPO}" "${DSP_COMMIT}" "${TP}/CMSIS-DSP"
fetch "${DEV_REPO}" "${DEV_COMMIT}" "${TP}/cmsis_device_f4"

if [[ ! -f "${TP}/tflm/.stamp-${TFLM_COMMIT}" ]]; then
  SRC="${TP}/.tflite-micro-src"
  fetch "${TFLM_REPO}" "${TFLM_COMMIT}" "${SRC}"
  rm -rf "${TP}/tflm"
  (cd "${SRC}" && "${PYTHON}" tensorflow/lite/micro/tools/project_generation/create_tflm_tree.py \
      --makefile_options="TARGET=cortex_m_generic TARGET_ARCH=cortex-m4+fp OPTIMIZED_KERNEL_DIR=cmsis_nn" \
      "${TP}/tflm")
  # create_tflm_tree.py 漏拷 CMSIS 6 的 m-profile/ 子目录头文件
  cp -r "${SRC}/tensorflow/lite/micro/tools/make/downloads/cmsis/CMSIS/Core/Include/m-profile" \
      "${TP}/tflm/third_party/cmsis/CMSIS/Core/Include/"
  touch "${TP}/tflm/.stamp-${TFLM_COMMIT}"
  rm -rf "${SRC}"
fi

echo "third_party ready: ${TP}"
