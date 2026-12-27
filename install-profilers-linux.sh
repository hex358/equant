#!/usr/bin/env bash
set -euo pipefail

tool_path() {
    local name="$1"
    local path
    path="$(command -v "$name" 2>/dev/null || true)"
    if [[ -z "$path" ]]; then
        path="$(find /opt/nvidia /usr/local -type f -name "$name" -perm /111 -print -quit 2>/dev/null || true)"
    fi
    printf '%s' "$path"
}

run_root() {
    if (( EUID == 0 )); then
        "$@"
    elif command -v sudo >/dev/null 2>&1; then
        sudo "$@"
    else
        echo "[setup] root privileges are required to install Nsight tools" >&2
        return 1
    fi
}

nsys_path="$(tool_path nsys)"
ncu_path="$(tool_path ncu)"

if [[ -z "$nsys_path" || -z "$ncu_path" ]]; then
    if [[ "$(uname -s)" != "Linux" || ! -r /etc/os-release ]]; then
        echo "[setup] automatic profiler installation requires Ubuntu Linux" >&2
        exit 1
    fi
    . /etc/os-release
    if [[ "${ID:-}" != "ubuntu" ]]; then
        echo "[setup] automatic profiler installation requires Ubuntu Linux" >&2
        exit 1
    fi

    run_root env DEBIAN_FRONTEND=noninteractive apt-get update
    run_root env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates gnupg wget
    temporary_directory="$(mktemp -d)"
    trap 'rm -rf "$temporary_directory"' EXIT

    if [[ -z "$nsys_path" ]] && ! apt-cache show nsight-systems-cli >/dev/null 2>&1; then
        wget -qO "$temporary_directory/nvidia.pub" \
            https://developer.download.nvidia.com/compute/cuda/repos/ubuntu1804/x86_64/7fa2af80.pub
        gpg --dearmor --output "$temporary_directory/nvidia-devtools-keyring.gpg" \
            "$temporary_directory/nvidia.pub"
        run_root install -m 0644 "$temporary_directory/nvidia-devtools-keyring.gpg" \
            /usr/share/keyrings/nvidia-devtools-keyring.gpg
        distribution="ubuntu${VERSION_ID//./}"
        architecture="$(dpkg --print-architecture)"
        printf 'deb [signed-by=/usr/share/keyrings/nvidia-devtools-keyring.gpg] https://developer.download.nvidia.com/devtools/repos/%s/%s/ /\n' \
            "$distribution" "$architecture" > "$temporary_directory/nvidia-devtools.list"
        run_root install -m 0644 "$temporary_directory/nvidia-devtools.list" \
            /etc/apt/sources.list.d/nvidia-devtools.list
        run_root env DEBIAN_FRONTEND=noninteractive apt-get update
    fi

    ncu_package="${NCU_APT_PACKAGE:-cuda-nsight-compute-12-8}"
    if [[ -z "$ncu_path" ]] && ! apt-cache show "$ncu_package" >/dev/null 2>&1; then
        case "$(dpkg --print-architecture)" in
            amd64) cuda_repository_architecture=x86_64 ;;
            arm64) cuda_repository_architecture=sbsa ;;
            *)
                echo "[setup] unsupported architecture for the CUDA repository" >&2
                exit 1
                ;;
        esac
        distribution="ubuntu${VERSION_ID//./}"
        wget -qO "$temporary_directory/cuda-keyring.deb" \
            "https://developer.download.nvidia.com/compute/cuda/repos/$distribution/$cuda_repository_architecture/cuda-keyring_1.1-1_all.deb"
        run_root dpkg -i "$temporary_directory/cuda-keyring.deb"
        run_root env DEBIAN_FRONTEND=noninteractive apt-get update
    fi

    packages=()
    if [[ -z "$nsys_path" ]]; then
        packages+=(nsight-systems-cli)
    fi
    if [[ -z "$ncu_path" ]]; then
        if ! apt-cache show "$ncu_package" >/dev/null 2>&1; then
            echo "[setup] apt package $ncu_package is unavailable" >&2
            exit 1
        fi
        packages+=("$ncu_package")
    fi
    run_root env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        "${packages[@]}"

    nsys_path="$(tool_path nsys)"
    ncu_path="$(tool_path ncu)"
fi

if [[ -z "$nsys_path" || -z "$ncu_path" ]]; then
    echo "[setup] Nsight installation completed without nsys and ncu executables" >&2
    exit 1
fi

export PATH="$(dirname "$nsys_path"):$(dirname "$ncu_path"):$PATH"
nsys_version="$(nsys --version)"
ncu_version="$(ncu --version)"
printf '[setup] %s\n' "${nsys_version%%$'\n'*}"
printf '[setup] %s\n' "${ncu_version%%$'\n'*}"
