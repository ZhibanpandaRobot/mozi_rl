#!/usr/bin/env bash
# ============================================================================
# Environment installer for mozi_rl.
#
# Installation stages
# Find Conda or install Miniconda without an interactive prompt.
# Select a PyTorch CUDA build for the detected NVIDIA architecture and driver.
# Supports RTX 20 through 50 series, V100, A100, L40, H100 and CPU-only machines.
# Create the isolated mozi_train environment with Python 3.12.
# Pin the training stack including PyTorch, mjlab, MuJoCo Warp, RSL-RL and BAM.
# Install replay, export and sibling runtime test/deploy dependencies (urdf2xml, ONNX Runtime, Gymnasium, pytest, ahrs, fastapi, httpx).
# Install activation hooks for MOZI Python interpreters and headless rendering.
# Verify the installation using real GPU tensor and Warp kernel operations.
#
# Usage
#   bash tools/set_up.sh
#   bash tools/set_up.sh --env-name mozi_train
#   bash tools/set_up.sh --cuda auto            # auto | cu128 | cu126 | cu130 | cpu
#   bash tools/set_up.sh --bam-src /path/to/bam
#   bash tools/set_up.sh --skip-retarget        # Omit optional motion retargeting dependencies.
#   bash tools/set_up.sh --recreate             # Rebuild an existing environment.
#   bash tools/set_up.sh --dry-run              # Print the installation plan.
# ============================================================================

set -Eeuo pipefail

# Defaults
ENV_NAME="mozi_train"
PYTHON_VERSION="3.12"
CUDA_MODE="auto"            # auto | cu128 | cu126 | cu130 | cpu
BAM_SRC="${MOZI_BAM_SRC:-}"
SKIP_BAM=0
WITH_RETARGET=1             # Include the dependencies of tools/motion_retarget.py in the training environment.
RECREATE=0
DRY_RUN=0
CONDA_INSTALL_DIR="${HOME}/miniconda3"
PIP_MIRROR="${MOZI_PIP_MIRROR:-auto}"   # Select a measured mirror, the official index or a custom URL.

# Limit uv download concurrency and extend the timeout for intermittent connections.
export UV_CONCURRENT_DOWNLOADS="${UV_CONCURRENT_DOWNLOADS:-8}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-120}"

# Pins shared with rl/requirements-training.txt.
TORCH_VER="2.9.1"
TORCHVISION_VER="0.24.1"
MUJOCO_VER="3.10.0"
MUJOCO_WARP_VER="3.8.1"
WARP_LANG_VER="1.12.0"
MJLAB_VER="1.3.0"
MJVISER_VER="0.0.14"    # mjviser >=0.0.17 pulls mujoco-core >=4.0.1 and conflicts with MuJoCo 3.10.0 plugins.
RSL_RL_VER="5.0.1"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
START_TS="$(date +%s)"
TMP_DIR="$(mktemp -d -t mozi_setup_XXXXXX)"
CURRENT_STEP="初始化"

# Terminal styling
if [[ -t 1 && "${TERM:-dumb}" != "dumb" ]]; then
  C_RESET=$'\033[0m'
  C_BOLD=$'\033[1m'
  C_DIM=$'\033[2m'
  C_RED=$'\033[31m'
  C_GREEN=$'\033[32m'
  C_YELLOW=$'\033[33m'
  C_BLUE=$'\033[34m'
  C_CYAN=$'\033[36m'
else
  C_RESET="" C_BOLD="" C_DIM="" C_RED="" C_GREEN="" C_YELLOW="" C_BLUE="" C_CYAN=""
fi

hr()    { printf "%s%s%s\n" "${C_DIM}" "────────────────────────────────────────────────────────────────────────" "${C_RESET}"; }
step()  { CURRENT_STEP="$2"; printf "\n%s%s[%s]%s %s%s%s\n" "${C_BOLD}" "${C_BLUE}" "$1" "${C_RESET}" "${C_BOLD}" "$2" "${C_RESET}"; hr; }
info()  { printf "  %sℹ%s %s\n" "${C_CYAN}" "${C_RESET}" "$*"; }
ok()    { printf "  %s✔%s %s\n" "${C_GREEN}" "${C_RESET}" "$*"; }
warn()  { printf "  %s⚠%s %s%s%s\n" "${C_YELLOW}" "${C_RESET}" "${C_YELLOW}" "$*" "${C_RESET}"; }
err()   { printf "  %s✖%s %s%s%s\n" "${C_RED}" "${C_RESET}" "${C_RED}" "$*" "${C_RESET}" >&2; }

cleanup() {
  rm -rf "${TMP_DIR}" 2>/dev/null || true
}
on_error() {
  local exit_code=$?
  local line_no="${1:-?}"
  printf "\n" >&2
  hr >&2
  err "部署在阶段「${CURRENT_STEP}」中断（第 ${line_no} 行，退出码 ${exit_code}）。"
  err "请查看上方报错信息；修复后可直接重新运行本脚本（支持幂等续跑）。"
  hr >&2
  exit "${exit_code}"
}
trap cleanup EXIT
trap 'on_error $LINENO' ERR

usage() {
  cat <<EOF
${C_BOLD}mozi_rl 一键 Conda 环境安装脚本${C_RESET}

用法:
  bash tools/set_up.sh [选项]

选项:
  -n, --env-name <name>     指定 Conda 环境名（默认: ${ENV_NAME}）
      --cuda <mode>         PyTorch CUDA 版本: auto | cu128 | cu126 | cu130 | cpu（默认: auto）
      --bam-src <path>      指定 better-actuator-models (Rhoban/bam) 本地源码目录
      --skip-bam            跳过 BAM 安装（仅用于纯工具/先建基础环境）
      --with-retarget       安装舞蹈动作重定向依赖（默认已开启，保留兼容参数）
      --skip-retarget       跳过舞蹈动作重定向依赖（PyRoki / JAX / GVHMR）
      --recreate            若环境已存在，先删除再全新重建
      --conda-dir <path>    全新安装 Miniconda 的目标目录（默认: ${CONDA_INSTALL_DIR}）
      --pip-mirror <mode>   PyPI 源: auto(默认自动测速优选) | official | 自定义镜像 URL
      --dry-run             仅执行环境/显卡/依赖检测并展示安装计划，不实际安装
  -h, --help                显示本帮助信息
EOF
}

# Parse arguments
while [[ $# -gt 0 ]]; do
  case "$1" in
    -n|--env-name)     ENV_NAME="${2:?缺少 --env-name 参数}"; shift 2 ;;
    --cuda)            CUDA_MODE="${2:?缺少 --cuda 参数}"; shift 2 ;;
    --bam-src)         BAM_SRC="${2:?缺少 --bam-src 参数}"; shift 2 ;;
    --skip-bam)        SKIP_BAM=1; shift ;;
    --with-retarget)   WITH_RETARGET=1; shift ;;
    --skip-retarget)   WITH_RETARGET=0; shift ;;
    --recreate)        RECREATE=1; shift ;;
    --conda-dir)       CONDA_INSTALL_DIR="${2:?缺少 --conda-dir 参数}"; shift 2 ;;
    --pip-mirror)      PIP_MIRROR="${2:?缺少 --pip-mirror 参数}"; shift 2 ;;
    --dry-run)         DRY_RUN=1; shift ;;
    -h|--help)         usage; exit 0 ;;
    *)                 err "未知参数: $1"; usage; exit 2 ;;
  esac
done

case "${CUDA_MODE}" in
  auto|cu128|cu126|cu130|cpu) ;;
  *) err "不支持的 --cuda 值: ${CUDA_MODE}（可选: auto, cu128, cu126, cu130, cpu）"; exit 2 ;;
esac

# Utilities
ver_to_int() {
  # "12.8" -> 1208, "13.2" -> 1302, "8.9" -> 809
  local major="${1%%.*}"
  local minor="${1#*.}"
  minor="${minor%%.*}"
  [[ "${minor}" == "$1" || -z "${minor}" ]] && minor=0
  printf "%d" $(( 10#${major} * 100 + 10#${minor} ))
}

detect_conda_bin() {
  if command -v conda >/dev/null 2>&1; then
    command -v conda
    return 0
  fi
  local candidates=(
    "${CONDA_EXE:-}"
    "${CONDA_INSTALL_DIR}/bin/conda"
    "${HOME}/miniconda3/bin/conda"
    "${HOME}/anaconda3/bin/conda"
    "${HOME}/miniforge3/bin/conda"
    "/opt/conda/bin/conda"
    "/opt/miniconda3/bin/conda"
  )
  local c
  for c in "${candidates[@]}"; do
    if [[ -n "${c}" && -x "${c}" ]]; then
      printf "%s" "${c}"
      return 0
    fi
  done
  return 1
}

detect_uv_bin() {
  if command -v uv >/dev/null 2>&1; then
    command -v uv
    return 0
  fi
  if [[ -x "${HOME}/.local/bin/uv" ]]; then
    printf "%s" "${HOME}/.local/bin/uv"
    return 0
  fi
  return 1
}

download_file() {
  local url="$1" dest="$2"
  if command -v curl >/dev/null 2>&1; then
    curl -fL --progress-bar --connect-timeout 15 --retry 2 -o "${dest}" "${url}"
  elif command -v wget >/dev/null 2>&1; then
    wget --show-progress --timeout=15 --tries=2 -O "${dest}" "${url}"
  elif command -v python3 >/dev/null 2>&1; then
    python3 -c "import urllib.request, sys; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" "${url}" "${dest}"
  else
    err "系统未安装 curl / wget / python3，无法下载 Miniconda 安装包。"
    return 1
  fi
}

select_pip_mirror() {
  # Return two lines containing the selected URL and its display label.
  if [[ "${PIP_MIRROR}" == "official" ]]; then
    printf "https://pypi.org/simple\n官方源 (--pip-mirror official)\n"
    return 0
  fi
  if [[ -n "${PIP_MIRROR}" && "${PIP_MIRROR}" != "auto" ]]; then
    printf "%s\n用户指定镜像 (--pip-mirror)\n" "${PIP_MIRROR}"
    return 0
  fi
  # Benchmark Aliyun, Tsinghua and PyPI concurrently and use the fastest reachable index.
  if command -v python3 >/dev/null 2>&1; then
    python3 - <<'PYEOF'
import concurrent.futures, time, urllib.request

candidates = [
    ("阿里云镜像", "https://mirrors.aliyun.com/pypi/simple/"),
    ("清华镜像", "https://pypi.tuna.tsinghua.edu.cn/simple"),
    ("PyPI 官方", "https://pypi.org/simple"),
]

def probe(item):
    label, base = item
    url = base.rstrip("/") + "/mujoco/"
    t0 = time.monotonic()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "mozi-setup/1.0"})
        with urllib.request.urlopen(req, timeout=3.5) as resp:
            if resp.status == 200:
                resp.read(8192)
                return (time.monotonic() - t0, label, base)
    except Exception:
        pass
    return None

with concurrent.futures.ThreadPoolExecutor(max_workers=len(candidates)) as ex:
    results = [r for r in ex.map(probe, candidates) if r is not None]

if results:
    results.sort(key=lambda x: x[0])
    dt, label, base = results[0]
    print(base)
    print(f"{label} ({dt:.2f}s)")
else:
    print("https://pypi.org/simple")
    print("PyPI 官方 (测速超时，默认回退)")
PYEOF
  else
    printf "https://pypi.org/simple\nPyPI 官方\n"
  fi
}

detect_bam_src() {
  if [[ -n "${BAM_SRC}" ]]; then
    if [[ -d "${BAM_SRC}" && ( -f "${BAM_SRC}/pyproject.toml" || -f "${BAM_SRC}/setup.py" ) ]]; then
      printf "%s" "$(cd "${BAM_SRC}" && pwd)"
      return 0
    fi
    err "指定的 --bam-src 无效（未找到 pyproject.toml/setup.py）: ${BAM_SRC}"
    return 1
  fi
  local candidates=(
    "${REPO_ROOT}/vendor/bam"
    "${REPO_ROOT}/../vendor/bam"
  )
  local c
  for c in "${candidates[@]}"; do
    if [[ -d "${c}" && ( -f "${c}/pyproject.toml" || -f "${c}/setup.py" ) ]]; then
      printf "%s" "$(cd "${c}" && pwd)"
      return 0
    fi
  done
  return 1
}

# Welcome banner
OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"
if [[ "${OS_NAME}" != "Linux" ]]; then
  warn "检测到当前系统为 ${OS_NAME}；mjlab / MuJoCo Warp GPU 训练主要面向 Linux，其余工具仍可继续。"
fi

printf "\n%s%s╔══════════════════════════════════════════════════════════════════════╗%s\n" "${C_BOLD}" "${C_CYAN}" "${C_RESET}"
printf "%s%s║              MOZI RL 训练环境一键部署 (tools/set_up.sh)              ║%s\n" "${C_BOLD}" "${C_CYAN}" "${C_RESET}"
printf "%s%s╚══════════════════════════════════════════════════════════════════════╝%s\n" "${C_BOLD}" "${C_CYAN}" "${C_RESET}"
info "仓库根目录 : ${REPO_ROOT}"
info "目标环境   : ${C_BOLD}${ENV_NAME}${C_RESET} (Python ${PYTHON_VERSION})"
info "系统架构   : ${OS_NAME} / ${ARCH_NAME}"
[[ "${DRY_RUN}" -eq 1 ]] && warn "当前处于 --dry-run 预演模式，仅做检测并展示计划，不会修改系统或环境。"

# Step 1 of 6. Find or install Conda.
step "1/6" "检测 / 安装 Conda"

CONDA_BIN=""
if CONDA_BIN="$(detect_conda_bin)"; then
  CONDA_VER="$("${CONDA_BIN}" --version 2>&1 || true)"
  ok "已检测到现成 Conda: ${CONDA_BIN} (${CONDA_VER})"
else
  info "未检测到 Conda，准备自动安装 Miniconda 到: ${CONDA_INSTALL_DIR}"
  case "${ARCH_NAME}" in
    x86_64|amd64)   MC_FILE="Miniconda3-latest-Linux-x86_64.sh" ;;
    aarch64|arm64)  MC_FILE="Miniconda3-latest-Linux-aarch64.sh" ;;
    *) err "暂不支持自动下载此 CPU 架构的 Miniconda: ${ARCH_NAME}"; exit 1 ;;
  esac

  if [[ "${DRY_RUN}" -eq 1 ]]; then
    info "[dry-run] 将下载 ${MC_FILE} 并静默安装至 ${CONDA_INSTALL_DIR}"
    CONDA_BIN="${CONDA_INSTALL_DIR}/bin/conda"
  else
    MC_INSTALLER="${TMP_DIR}/${MC_FILE}"
    MC_URLS=(
      "https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/${MC_FILE}"
      "https://repo.anaconda.com/miniconda/${MC_FILE}"
    )
    downloaded=0
    for url in "${MC_URLS[@]}"; do
      info "尝试下载: ${url}"
      if download_file "${url}" "${MC_INSTALLER}"; then
        downloaded=1
        break
      fi
      warn "下载失败，切换备用源..."
    done
    if [[ "${downloaded}" -ne 1 ]]; then
      err "所有 Miniconda 下载源均失败，请检查网络连接或手动安装 Miniconda 后重跑。"
      exit 1
    fi
    info "正在静默安装 Miniconda..."
    bash "${MC_INSTALLER}" -b -u -p "${CONDA_INSTALL_DIR}"
    CONDA_BIN="${CONDA_INSTALL_DIR}/bin/conda"
    "${CONDA_BIN}" config --set auto_activate_base false >/dev/null 2>&1 || true
    "${CONDA_BIN}" config --set auto_activate false >/dev/null 2>&1 || true
    "${CONDA_BIN}" init bash >/dev/null 2>&1 || true
    ok "Miniconda 安装完成: ${CONDA_BIN} ($("${CONDA_BIN}" --version))"
    warn "首次安装 Conda 后，请在新终端或执行 'source ~/.bashrc' 后使用 conda 命令。"
  fi
fi

# Step 2 of 6. Detect the GPU and select CUDA.
step "2/6" "检测显卡与 CUDA 适配方案"

GPU_LIST=""
DRIVER_VER=""
DRIVER_CUDA=""
MAX_COMPUTE_CAP="0.0"
HAS_NVIDIA_GPU=0

if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  HAS_NVIDIA_GPU=1
  DRIVER_CUDA="$(nvidia-smi | grep -oE 'CUDA Version:[[:space:]]*[0-9]+\.[0-9]+' | head -n1 | grep -oE '[0-9]+\.[0-9]+' || true)"
  while IFS=',' read -r gname gcap gdrv; do
    gname="$(echo "${gname}" | xargs)"
    gcap="$(echo "${gcap}" | xargs)"
    gdrv="$(echo "${gdrv}" | xargs)"
    [[ -z "${gname}" ]] && continue
    DRIVER_VER="${gdrv}"
    info "发现 GPU   : ${C_BOLD}${gname}${C_RESET} (算力 sm_${gcap//./}, 驱动 ${gdrv}, 最高支持 CUDA ${DRIVER_CUDA:-unknown})"
    if (( $(ver_to_int "${gcap}") > $(ver_to_int "${MAX_COMPUTE_CAP}") )); then
      MAX_COMPUTE_CAP="${gcap}"
    fi
    GPU_LIST+="${gname}; "
  done < <(nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader 2>/dev/null || true)
else
  info "未检测到可用的 NVIDIA GPU / nvidia-smi。"
fi

SELECTED_CUDA=""
if [[ "${CUDA_MODE}" == "auto" ]]; then
  if [[ "${HAS_NVIDIA_GPU}" -eq 0 ]]; then
    SELECTED_CUDA="cpu"
    warn "未检测到 NVIDIA 显卡，自动选择 PyTorch CPU 版（仍可用于 urdf2xml、MuJoCo CPU 回放与单测）。"
  else
    drv_cuda_int="$(ver_to_int "${DRIVER_CUDA:-0.0}")"
    cap_int="$(ver_to_int "${MAX_COMPUTE_CAP}")"
    if (( cap_int >= 1000 )); then
      # Blackwell (RTX 50 sm_120 or B200 sm_100) requires CUDA 12.8 or later.
      if (( drv_cuda_int >= 1208 )); then
        SELECTED_CUDA="cu128"
        ok "自动选择 ${C_BOLD}cu128${C_RESET}（适配 RTX 50 / Blackwell 及 20/30/40/A100/H100，与 warp-lang ${WARP_LANG_VER} 实测最稳）"
      else
        err "检测到 Blackwell / RTX 50 系显卡 (sm_${MAX_COMPUTE_CAP//./})，但当前驱动仅支持 CUDA ${DRIVER_CUDA:-unknown}。"
        err "请先将 NVIDIA 驱动升级至 >= 570.26（支持 CUDA >= 12.8）后再运行本脚本。"
        exit 1
      fi
    else
      # Volta / Turing / Ampere / Ada / Hopper (sm_70 ~ sm_90)
      if (( drv_cuda_int >= 1208 )); then
        SELECTED_CUDA="cu128"
        ok "自动选择 ${C_BOLD}cu128${C_RESET}（当前驱动支持 CUDA ${DRIVER_CUDA}；覆盖 RTX 20/30/40/50 系及 V100/A100/H100）"
      elif (( drv_cuda_int >= 1206 )); then
        SELECTED_CUDA="cu126"
        ok "自动选择 ${C_BOLD}cu126${C_RESET}（适配当前驱动 CUDA ${DRIVER_CUDA}，支持 RTX 20/30/40 系及 A100/H100）"
      else
        err "当前 NVIDIA 驱动仅支持 CUDA ${DRIVER_CUDA:-unknown}，低于 PyTorch ${TORCH_VER} 最低要求 (CUDA >= 12.6 / 驱动 >= 560)。"
        err "建议升级 NVIDIA 驱动至 >= 560（推荐 >= 570）；如仅需 CPU 工具与回放，可运行: bash tools/set_up.sh --cuda cpu"
        exit 1
      fi
    fi
  fi
else
  SELECTED_CUDA="${CUDA_MODE}"
  info "按用户指定使用 PyTorch 版本通道: ${C_BOLD}${SELECTED_CUDA}${C_RESET}"
fi

PYTORCH_INDEX_URL="https://download.pytorch.org/whl/${SELECTED_CUDA}"

# Resolve the BAM source and package installer before presenting the plan.
RESOLVED_BAM_SRC=""
if [[ "${SKIP_BAM}" -eq 0 ]]; then
  if RESOLVED_BAM_SRC="$(detect_bam_src)"; then
    ok "检测到 BAM 执行器源码: ${RESOLVED_BAM_SRC}"
  else
    warn "未在默认路径找到 vendor/bam（better-actuator-models 源码，官方仓库 Rhoban/bam）。"
    warn "mozi_rl 的训练和回放需要该包；如更换了机器，请传入 --bam-src /path/to/bam，或加 --skip-bam 跳过。"
    if [[ "${DRY_RUN}" -eq 0 ]]; then
      err "缺少 BAM 源码路径，已中止安装（避免静默装错不兼容版本）。"
      exit 1
    fi
  fi
else
  warn "已指定 --skip-bam，本次将跳过 better-actuator-models 安装。"
fi

UV_BIN=""
if UV_BIN="$(detect_uv_bin)"; then
  ok "检测到高速包管理器 uv: ${UV_BIN}（并发上限 UV_CONCURRENT_DOWNLOADS=${UV_CONCURRENT_DOWNLOADS}）"
else
  info "未检测到 uv，将使用环境内 pip 进行安装。"
fi

# Select a responsive Python package index.
MIRROR_OUT="$(select_pip_mirror)"
RESOLVED_PIP_MIRROR="$(printf "%s\n" "${MIRROR_OUT}" | sed -n '1p')"
RESOLVED_PIP_LABEL="$(printf "%s\n" "${MIRROR_OUT}" | sed -n '2p')"
ok "PyPI 镜像源: ${C_BOLD}${RESOLVED_PIP_LABEL}${C_RESET} -> ${RESOLVED_PIP_MIRROR}"

# Print the installation summary.
printf "\n%s  安装计划总览:%s\n" "${C_BOLD}" "${C_RESET}"
printf "    • Conda 环境   : %s (Python %s, recreate=%s)\n" "${ENV_NAME}" "${PYTHON_VERSION}" "${RECREATE}"
printf "    • PyTorch      : torch==%s, torchvision==%s (%s)\n" "${TORCH_VER}" "${TORCHVISION_VER}" "${SELECTED_CUDA}"
printf "    • PyPI 源      : %s (%s)\n" "${RESOLVED_PIP_LABEL}" "${RESOLVED_PIP_MIRROR}"
printf "    • 仿真 & RL    : mujoco==%s, mujoco-warp==%s, warp-lang==%s, mjlab==%s, rsl-rl-lib==%s\n" \
  "${MUJOCO_VER}" "${MUJOCO_WARP_VER}" "${WARP_LANG_VER}" "${MJLAB_VER}" "${RSL_RL_VER}"
printf "    • BAM 执行器   : %s\n" "$([[ "${SKIP_BAM}" -eq 1 ]] && echo "跳过 (--skip-bam)" || echo "${RESOLVED_BAM_SRC:-未找到}")"
printf "    • 舞蹈重定向   : %s\n" "$([[ "${WITH_RETARGET}" -eq 1 ]] && echo "包含 (PyRoki + jaxls + JAX + GVHMR / OpenCV)" || echo "跳过 (--skip-retarget)")"
printf "    • 运行时测试   : ahrs==0.4.0, fastapi>=0.115,<1, httpx>=0.27,<1 (供同级 mozi_runtime 测试与部署脚本共用)\n"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  printf "\n"
  ok "预演检测全部通过！去掉 --dry-run 即可正式安装。"
  exit 0
fi

# Step 3 of 6. Create the Conda environment.
step "3/6" "创建 / 校验 Conda 环境 (${ENV_NAME})"

env_exists() {
  "${CONDA_BIN}" env list | awk '{print $1}' | grep -Fxq "${ENV_NAME}"
}

if env_exists; then
  if [[ "${RECREATE}" -eq 1 ]]; then
    warn "检测到已有环境 ${ENV_NAME}，按 --recreate 先删除重建..."
    "${CONDA_BIN}" env remove -y -n "${ENV_NAME}"
  else
    EXIST_PY_VER="$("${CONDA_BIN}" run -n "${ENV_NAME}" python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || echo "unknown")"
    if [[ "${EXIST_PY_VER}" != "${PYTHON_VERSION}" ]]; then
      err "已有环境 ${ENV_NAME} 的 Python 为 ${EXIST_PY_VER}，需要 ${PYTHON_VERSION}；请加 --recreate 重建。"
      exit 1
    fi
    ok "复用已有环境 ${ENV_NAME} (Python ${EXIST_PY_VER})，将按锁版清单同步依赖。"
  fi
fi

if ! env_exists; then
  info "正在通过 conda-forge 创建 ${ENV_NAME} (Python ${PYTHON_VERSION})..."
  "${CONDA_BIN}" create -y -n "${ENV_NAME}" "python=${PYTHON_VERSION}" -c conda-forge --override-channels
  ok "Conda 环境 ${ENV_NAME} 创建成功。"
fi

ENV_PREFIX="$("${CONDA_BIN}" run -n "${ENV_NAME}" python -c 'import sys; print(sys.prefix)')"
ENV_PYTHON="${ENV_PREFIX}/bin/python"
if [[ ! -x "${ENV_PYTHON}" ]]; then
  err "无法定位环境 Python 解释器: ${ENV_PYTHON}"
  exit 1
fi
ok "环境路径   : ${ENV_PREFIX}"

# Prefer uv and fall back to pip with the selected mirror.
pkg_install() {
  if [[ -n "${UV_BIN}" ]]; then
    "${UV_BIN}" pip install --python "${ENV_PYTHON}" --default-index "${RESOLVED_PIP_MIRROR}" "$@"
  else
    "${ENV_PYTHON}" -m pip install -i "${RESOLVED_PIP_MIRROR}" "$@"
  fi
}

# Step 4 of 6. Install PyTorch and the training dependencies.
step "4/6" "安装 PyTorch (${SELECTED_CUDA}) 与核心训练栈"

EXISTING_TORCH="$("${ENV_PYTHON}" -c 'import importlib.metadata as m; print(m.version("torch"))' 2>/dev/null || true)"
EXISTING_TV="$("${ENV_PYTHON}" -c 'import importlib.metadata as m; print(m.version("torchvision"))' 2>/dev/null || true)"
EXPECTED_TORCH="${TORCH_VER}+${SELECTED_CUDA}"
EXPECTED_TV="${TORCHVISION_VER}+${SELECTED_CUDA}"

if [[ "${EXISTING_TORCH}" == "${EXPECTED_TORCH}" && "${EXISTING_TV}" == "${EXPECTED_TV}" ]]; then
  ok "步骤 4.1/3: 检测到已安装 ${EXISTING_TORCH} / ${EXISTING_TV}，跳过重复下载。"
else
  info "步骤 4.1/3: 安装 torch==${TORCH_VER} 与 torchvision==${TORCHVISION_VER} (${SELECTED_CUDA})..."
  if [[ -n "${UV_BIN}" ]]; then
    "${UV_BIN}" pip install --python "${ENV_PYTHON}" \
      --index-url "${PYTORCH_INDEX_URL}" \
      "torch==${TORCH_VER}" "torchvision==${TORCHVISION_VER}"
  else
    "${ENV_PYTHON}" -m pip install -i "${RESOLVED_PIP_MIRROR}" --upgrade pip wheel "setuptools>=77.0"
    "${ENV_PYTHON}" -m pip install \
      --index-url "${PYTORCH_INDEX_URL}" \
      "torch==${TORCH_VER}" "torchvision==${TORCHVISION_VER}"
  fi
fi

# Pin the installed torch and torchvision versions, including the CUDA or CPU build suffix,
# so installing mjlab and rsl-rl-lib preserves the selected PyTorch build.
INSTALLED_TORCH="$("${ENV_PYTHON}" -c 'import importlib.metadata as m; print(m.version("torch"))')"
INSTALLED_TV="$("${ENV_PYTHON}" -c 'import importlib.metadata as m; print(m.version("torchvision"))')"
ok "已锁定 PyTorch: torch==${INSTALLED_TORCH}, torchvision==${INSTALLED_TV}"

CONSTRAINTS_FILE="${TMP_DIR}/constraints.txt"
cat > "${CONSTRAINTS_FILE}" <<EOF
torch==${INSTALLED_TORCH}
torchvision==${INSTALLED_TV}
mujoco==${MUJOCO_VER}
mujoco-warp==${MUJOCO_WARP_VER}
warp-lang==${WARP_LANG_VER}
mjlab==${MJLAB_VER}
mjviser==${MJVISER_VER}
rsl-rl-lib==${RSL_RL_VER}
numpy>=2.2,<3
EOF

# Pin the NVIDIA runtime libraries used by PyTorch before installing JAX.
"${ENV_PYTHON}" - >> "${CONSTRAINTS_FILE}" <<'PYEOF'
import importlib.metadata as md
for d in md.distributions():
    name = d.metadata.get("Name", "")
    if name.startswith("nvidia-") and name.endswith("-cu12"):
        print(f"{name}=={d.version}")
PYEOF

# Remove conflicting mujoco-core 4.x left by mjviser and restore the pinned MuJoCo build.
if "${ENV_PYTHON}" -c 'import importlib.metadata as m; m.version("mujoco-core")' >/dev/null 2>&1; then
  warn "检测到冲突包 mujoco-core（会覆盖 mujoco ${MUJOCO_VER} 动态库），正在自动清理并修复..."
  if [[ -n "${UV_BIN}" ]]; then
    "${UV_BIN}" pip uninstall --python "${ENV_PYTHON}" mujoco-core mujoco
  else
    "${ENV_PYTHON}" -m pip uninstall -y mujoco-core mujoco
  fi
fi

# The GPU wheel supplies CUDA and CPU providers for simulation and YOLOX detection.
ORT_PKG="onnxruntime"
if [[ "${SELECTED_CUDA}" != "cpu" && "${WITH_RETARGET}" -eq 1 ]]; then
  ORT_PKG="onnxruntime-gpu>=1.20,<1.24"
  if "${ENV_PYTHON}" -c 'import importlib.metadata as m; m.version("onnxruntime")' >/dev/null 2>&1; then
    info "检测到 CPU 版 onnxruntime，切换为 CUDA 12 版 ${ORT_PKG}（兼容 sim2sim 与 YOLOX GPU 推理）..."
    if [[ -n "${UV_BIN}" ]]; then
      "${UV_BIN}" pip uninstall --python "${ENV_PYTHON}" onnxruntime
    else
      "${ENV_PYTHON}" -m pip uninstall -y onnxruntime
    fi
  fi
fi

info "步骤 4.2/3: 从 ${RESOLVED_PIP_LABEL} 安装 mjlab / MuJoCo / MuJoCo Warp / RSL-RL 与工具链..."
CORE_PKGS=(
  "mujoco==${MUJOCO_VER}"
  "mujoco-warp==${MUJOCO_WARP_VER}"
  "warp-lang==${WARP_LANG_VER}"
  "mjlab==${MJLAB_VER}"
  "mjviser==${MJVISER_VER}"
  "rsl-rl-lib==${RSL_RL_VER}"
  "numpy>=2.2,<3"
  "scipy"
  "onnx"
  "${ORT_PKG}"
  "gymnasium"
  "pytest"
  "tensorboard"
  "pyyaml"
  "colorama"
  "tyro"
  # Sibling mozi_runtime host tests and tools/deploy_policy.py (pure-Python, preserves ORT_PKG).
  "ahrs==0.4.0"
  "fastapi>=0.115,<1"
  "httpx>=0.27,<1"
)

# Install from the selected PyPI mirror. Torch and torchvision are already constrained.
pkg_install -c "${CONSTRAINTS_FILE}" "${CORE_PKGS[@]}"
ok "核心仿真、训练与回放依赖安装完成。"

if [[ "${WITH_RETARGET}" -eq 1 ]]; then
  info "步骤 4.3/3: 安装舞蹈/视频重定向工具依赖 (tools/motion_retarget.py: PyRoki + JAX + GVHMR)..."
  RETARGET_PKGS=(
    "jax>=0.6.0"
    "jaxlib>=0.6.0"
    "jaxlie>=1.0.0"
    "jax-dataclasses>=1.6.2"
    "jaxtyping"
    "loguru"
    "yourdfpy>=0.0.56"
    "lxml"
    "robot-descriptions"
    "pyliblzfse"
    "trimesh>=4.0"
    "shapely"
    "rtree"
    "manifold3d"
    "vhacdx"
    "mapbox-earcut"
    "svg-path"
    "opencv-python-headless>=4.9"
    "pillow>=10.0"
    "imageio>=2.34"
    "imageio-ffmpeg>=0.5"
    "termcolor"
    "rich>=13.0.0"
    "tqdm"
    "coloredlogs"
    "einops"
    "timm"
    "hydra-core"
    "hydra-zen"
    "yacs"
    "colorlog"
    "pytorch-lightning"
    "smplx==0.1.28"  # GVHMR body-model utilities
    "huggingface-hub"
  )
  if [[ "${SELECTED_CUDA}" != "cpu" ]]; then
    # Reuse the installed PyTorch CUDA libraries and add the JAX CUDA 12 plugin and nvcc.
    RETARGET_PKGS+=(
      "jax-cuda12-plugin"
      "jax-cuda12-pjrt"
      "nvidia-cuda-nvcc-cu12>=12.6.85"
      "nvidia-curand-cu12>=10.3"
    )
  fi
  pkg_install -c "${CONSTRAINTS_FILE}" "${RETARGET_PKGS[@]}"

  # Install rtmlib for YOLOX without replacing the GPU runtime with its CPU wheel.
  pkg_install --no-deps "rtmlib>=0.0.13"

  # Install missing jaxls and PyRoki packages with retries for intermittent connections.
  install_gh_pkg() {
    local mod="$1" pkg="$2" repo="$3"
    if "${ENV_PYTHON}" -c "import ${mod}" >/dev/null 2>&1; then
      ok "已检测到 ${pkg}，跳过重复拉取。"
      return 0
    fi
    local attempt url
    for attempt in 1 2 3; do
      for url in \
        "git+https://github.com/${repo}.git" \
        "https://github.com/${repo}/archive/refs/heads/main.tar.gz"; do
        if GIT_HTTP_VERSION=HTTP/1.1 pkg_install --no-deps "${pkg} @ ${url}"; then
          return 0
        fi
        warn "${pkg} 拉取失败（第 ${attempt} 次，源: ${url}），正在重试..."
        sleep 2
      done
    done
    err "无法从 GitHub 安装 ${pkg} (${repo})，请检查网络代理或手动安装后重试。"
    return 1
  }
  install_gh_pkg "jaxls" "jaxls" "brentyi/jaxls"
  install_gh_pkg "pyroki" "pyroki" "chungmin99/pyroki"

  ok "舞蹈与 MP4 视频重定向依赖安装完成。"
else
  info "步骤 4.3/3: 已跳过舞蹈重定向依赖 (--skip-retarget)。"
fi

# Step 5 of 6. Install BAM and the environment hooks.
step "5/6" "安装 BAM 执行器与 Conda 激活钩子"

if [[ "${SKIP_BAM}" -eq 0 && -n "${RESOLVED_BAM_SRC}" ]]; then
  info "以 --no-deps 安装 better-actuator-models（保留已锁定的 mujoco ${MUJOCO_VER} / mujoco-warp ${MUJOCO_WARP_VER}）..."
  pkg_install --no-deps "${RESOLVED_BAM_SRC}"
  ok "better-actuator-models 安装完成。"
fi

# Configure activate.d and deactivate.d for the training environment.
ACT_DIR="${ENV_PREFIX}/etc/conda/activate.d"
DEACT_DIR="${ENV_PREFIX}/etc/conda/deactivate.d"
mkdir -p "${ACT_DIR}" "${DEACT_DIR}"

cat > "${ACT_DIR}/mozi_env.sh" <<'EOF'
# Generated by mozi_rl/tools/set_up.sh. Configure training and replay interpreters on activation.
export _MOZI_PREV_TRAIN_PYTHON="${MOZI_TRAIN_PYTHON-__UNSET__}"
export _MOZI_PREV_REPLAY_PYTHON="${MOZI_REPLAY_PYTHON-__UNSET__}"
export _MOZI_PREV_RETARGET_PYTHON="${MOZI_RETARGET_PYTHON-__UNSET__}"
export _MOZI_PREV_MUJOCO_GL="${MUJOCO_GL-__UNSET__}"

export MOZI_TRAIN_PYTHON="${CONDA_PREFIX}/bin/python"
export MOZI_REPLAY_PYTHON="${CONDA_PREFIX}/bin/python"
export MOZI_RETARGET_PYTHON="${CONDA_PREFIX}/bin/python"

# Disable JAX preallocation so retargeting can share a GPU with PyTorch.
export _MOZI_PREV_XLA_PREALLOC="${XLA_PYTHON_CLIENT_PREALLOCATE-__UNSET__}"
export XLA_PYTHON_CLIENT_PREALLOCATE="false"

# Default to EGL on headless hosts. Preserve an explicit renderer and desktop viewer settings.
if [ -z "${MUJOCO_GL:-}" ] && [ -z "${DISPLAY:-}" ]; then
  export MUJOCO_GL="egl"
fi
EOF

cat > "${DEACT_DIR}/mozi_env.sh" <<'EOF'
# Generated by mozi_rl/tools/set_up.sh. Restore variables on deactivation.
_mozi_restore_var() {
  local name="$1" prev="$2"
  if [ "${prev}" = "__UNSET__" ]; then
    unset "${name}"
  else
    export "${name}=${prev}"
  fi
}
_mozi_restore_var "MOZI_TRAIN_PYTHON" "${_MOZI_PREV_TRAIN_PYTHON-__UNSET__}"
_mozi_restore_var "MOZI_REPLAY_PYTHON" "${_MOZI_PREV_REPLAY_PYTHON-__UNSET__}"
_mozi_restore_var "MOZI_RETARGET_PYTHON" "${_MOZI_PREV_RETARGET_PYTHON-__UNSET__}"
_mozi_restore_var "MUJOCO_GL" "${_MOZI_PREV_MUJOCO_GL-__UNSET__}"
_mozi_restore_var "XLA_PYTHON_CLIENT_PREALLOCATE" "${_MOZI_PREV_XLA_PREALLOC-__UNSET__}"
unset _MOZI_PREV_TRAIN_PYTHON _MOZI_PREV_REPLAY_PYTHON _MOZI_PREV_RETARGET_PYTHON _MOZI_PREV_MUJOCO_GL _MOZI_PREV_XLA_PREALLOC
unset -f _mozi_restore_var
EOF

ok "已写入环境激活钩子: ${ACT_DIR}/mozi_env.sh"

# Step 6 of 6. Validate the installation.
step "6/6" "全链路自检（依赖版本 / BAM / GPU Kernel / 工具入口）"

"${ENV_PYTHON}" - "${REPO_ROOT}" "${SELECTED_CUDA}" "${SKIP_BAM}" "${WITH_RETARGET}" <<'PYEOF'
import importlib
import importlib.metadata as md
import os
import sys
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
repo_root = Path(sys.argv[1])
selected_cuda = sys.argv[2]
skip_bam = int(sys.argv[3])
with_retarget = int(sys.argv[4])

print(f"  Python      : {sys.version.split()[0]} ({sys.executable})")
assert sys.version_info[:2] == (3, 12), f"Expected Python 3.12, got {sys.version}"

def _dist_ver(*names: str) -> tuple[str, str]:
    for n in names:
        try:
            return n, md.version(n)
        except md.PackageNotFoundError:
            pass
    raise md.PackageNotFoundError(names[0])

pkgs = [
    (("torch",), "torch"),
    (("torchvision",), "torchvision"),
    (("mujoco",), "mujoco"),
    (("mujoco-warp",), "mujoco_warp"),
    (("warp-lang",), "warp"),
    (("mjlab",), "mjlab"),
    (("rsl-rl-lib",), "rsl_rl"),
    (("numpy",), "numpy"),
    (("scipy",), "scipy"),
    (("onnx",), "onnx"),
    (("onnxruntime-gpu", "onnxruntime"), "onnxruntime"),
    (("gymnasium",), "gymnasium"),
    (("pytest",), "pytest"),
    (("ahrs",), "ahrs"),
    (("fastapi",), "fastapi"),
    (("httpx",), "httpx"),
]
if with_retarget:
    pkgs.extend([
        (("jax",), "jax"),
        (("pyroki",), "pyroki"),
        (("jaxls",), "jaxls"),
        (("yourdfpy",), "yourdfpy"),
        (("opencv-python-headless", "opencv-python"), "cv2"),
        (("rtmlib",), "rtmlib"),
        (("einops",), "einops"),
        (("timm",), "timm"),
        (("hydra-core",), "hydra"),
    ])
if not skip_bam:
    pkgs.append((("better-actuator-models",), "bam"))

for dist_candidates, mod_name in pkgs:
    importlib.import_module(mod_name)
    dname, dver = _dist_ver(*dist_candidates)
    print(f"  [OK] {dname:24s} == {dver}")

# Load the repository's HD1910M calibration with BAM.
if not skip_bam:
    bam_json = repo_root / "bam" / "hd1910M.json"
    if bam_json.is_file():
        sys.path.insert(0, str(repo_root))
        import rl.core.bam_hd1910m  # registers the hd1910M actuator key
        from bam.model import load_model
        load_model(str(bam_json))
        print(f"  [OK] BAM 模型加载成功          : {bam_json.name}")

# Exercise GPU tensor computation and initialize Warp and JAX CUDA backends.
import torch
if selected_cuda != "cpu":
    if not torch.cuda.is_available():
        raise RuntimeError("已安装 CUDA 版 PyTorch，但 torch.cuda.is_available() 返回 False！")
    dev_name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    a = torch.randn((64, 64), device="cuda")
    b = torch.randn((64, 64), device="cuda")
    c = (a @ b).sum().item()
    assert abs(c) >= 0.0
    print(f"  [OK] PyTorch CUDA Kernel 通过  : {dev_name} (sm_{cap[0]}{cap[1]}, CUDA {torch.version.cuda})")

    import warp as wp
    wp.config.quiet = True
    wp.init()
    wp_dev = wp.get_cuda_device(0)
    print(f"  [OK] Warp CUDA 初始化通过      : {wp_dev}")

    if with_retarget:
        import jax
        import onnxruntime as ort
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls(cuda=True, cudnn=True)
            except Exception:
                pass
        print(f"  [OK] JAX 设备就绪              : {jax.devices()}")
        print(f"  [OK] ONNXRuntime Providers     : {ort.get_available_providers()}")
else:
    print("  [OK] CPU 模式运行验证通过")
PYEOF

if [[ -f "${REPO_ROOT}/tools/urdf2xml.py" ]]; then
  "${ENV_PYTHON}" "${REPO_ROOT}/tools/urdf2xml.py" --help >/dev/null
  ok "tools/urdf2xml.py 入口验证通过。"
fi
if [[ "${WITH_RETARGET}" -eq 1 && -f "${REPO_ROOT}/tools/motion_retarget.py" ]]; then
  "${ENV_PYTHON}" "${REPO_ROOT}/tools/motion_retarget.py" --help >/dev/null
  ok "tools/motion_retarget.py 入口验证通过。"
fi

# Installation summary
ELAPSED=$(( $(date +%s) - START_TS ))
printf "\n%s%s╔══════════════════════════════════════════════════════════════════════╗%s\n" "${C_BOLD}" "${C_GREEN}" "${C_RESET}"
printf "%s%s║                ✔ MOZI 训练环境部署完成！ (耗时 %3ds)                ║%s\n" "${C_BOLD}" "${C_GREEN}" "${ELAPSED}" "${C_RESET}"
printf "%s%s╚══════════════════════════════════════════════════════════════════════╝%s\n" "${C_BOLD}" "${C_GREEN}" "${C_RESET}"
printf "\n  接下来在终端执行：\n\n"
printf "    %sconda activate %s%s\n" "${C_BOLD}${C_CYAN}" "${ENV_NAME}" "${C_RESET}"
printf "    %scd %s%s\n" "${C_DIM}" "${REPO_ROOT}" "${C_RESET}"
printf "    %spython tools/urdf2xml.py%s          # Generate the MOZI XML\n" "${C_DIM}" "${C_RESET}"
printf "    %s./rl/scripts/run.sh train --help%s  # Check the training entry point\n\n" "${C_DIM}" "${C_RESET}"
