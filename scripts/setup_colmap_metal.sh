#!/usr/bin/env bash
# Install only the calibrated X4 mapper. Keep package and compiler paths local.
set -euo pipefail
cd "$(dirname "$0")/.."

dep="$PWD/.tools/colmap-metal-deps"
exe="$dep/build/src/colmap/exe/colmap"
source_dir="$PWD/.tools/colmap-metal"
revision=ec53d61c34472dc1ed1ff3ffb454eb50a875ea17
lock="$PWD/scripts/colmap-metal-osx-arm64.lock"

check_mapper() {
    local binary=$1 info
    info=$("$binary" -h 2>&1) || return 1
    [[ "$info" == *"with Metal"* ]] || return 1
    "$binary" global_mapper -h >/dev/null 2>&1 || return 1
    "$binary" rig_configurator -h >/dev/null 2>&1 || return 1
    printf '%s\n' "${info%%$'\n'*}"
}

if [[ -n "${SCENE_COLMAP_METAL:-}" ]]; then
    check_mapper "$SCENE_COLMAP_METAL" || {
        echo 'Set SCENE_COLMAP_METAL to the executable of a working COLMAP-Metal build.' >&2
        exit 1
    }
    exit 0
fi
if [[ -x "$exe" ]] && check_mapper "$exe"; then
    exit 0
fi
if [[ "$(uname -sm)" != 'Darwin arm64' ]]; then
    echo 'This installer targets Apple Silicon. For Linux use scripts/colab/run_linux.sh.' >&2
    exit 1
fi
xcrun metal --version >/dev/null
if ! command -v cmake >/dev/null && [[ -x .venv/bin/cmake ]]; then
    export PATH="$PWD/.venv/bin:$PATH"
fi
command -v cmake >/dev/null || { echo 'Run scripts/setup_mlx.sh --x4 to install CMake first.' >&2; exit 1; }
mkdir -p "$dep/bin"
temp=$(mktemp -d "$dep/installer.XXXXXXXX")
trap 'rm -rf -- "$temp"' EXIT
if [[ ! -e "$source_dir" ]]; then
    git init -q "$temp/src"
    git -C "$temp/src" fetch --quiet --depth=1 https://github.com/lanxinger/colmap-metal.git "$revision"
    git -C "$temp/src" checkout -q --detach FETCH_HEAD
    mv "$temp/src" "$source_dir"
fi
if [[ "$(git -C "$source_dir" rev-parse HEAD)" != "$revision" ]] || ! git -C "$source_dir" diff --quiet HEAD --; then
    echo "Existing COLMAP sources differ from $revision. Keep them or use SCENE_COLMAP_METAL for a separate build." >&2
    exit 1
fi

# Pin the package manager separately. Verify the archive before extracting it.
mamba="$dep/bin/micromamba"
if [[ ! -x "$mamba" ]]; then
    curl --proto '=https' --proto-redir '=https' -fsSL --retry 3 \
        https://conda.anaconda.org/conda-forge/osx-arm64/micromamba-2.10.0-1.tar.bz2 \
        -o "$temp/mamba.tar.bz2"
    printf '%s  %s\n' 9288bb5412a65b1f71ee0651292750fe53c91bd49561707a5d4d164d6afdeb6f "$temp/mamba.tar.bz2" | shasum -a 256 -c -
    tar -xjf "$temp/mamba.tar.bz2" -C "$temp" bin/micromamba
    mv "$temp/bin/micromamba" "$mamba"
fi
export MAMBA_ROOT_PREFIX="$dep/mamba"
key=$(shasum -a 256 "$lock" | cut -c1-16)
prefix="$dep/env-$key"
if [[ ! -f "$prefix/.ready" ]]; then
    command_name=create
    if [[ -f "$prefix/conda-meta/history" ]]; then command_name=install; fi
    "$mamba" "$command_name" --no-rc --yes --prefix "$prefix" --file "$lock"
    grep '^https://' "$lock" | LC_ALL=C sort >"$temp/expected"
    "$mamba" list --no-rc --offline --prefix "$prefix" --explicit --sha256 \
        | grep '^https://' | LC_ALL=C sort >"$temp/installed"
    cmp "$temp/expected" "$temp/installed"
    touch "$prefix/.ready"
fi

# Avoid linking OpenMP from another package manager, even if it is on PATH.
omp="-Xpreprocessor -fopenmp -I\"$prefix/include\""
cmake -S "$source_dir" -B "$dep/build" -G Ninja \
    -DCMAKE_MAKE_PROGRAM="$prefix/bin/ninja" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_BUILD_RPATH="$prefix/lib" \
    -DCMAKE_IGNORE_PREFIX_PATH="/opt/homebrew;/usr/local" \
    -DGLEW_INCLUDE_DIR_HINTS="$prefix/include" -DGLEW_LIBRARY_DIR_HINTS="$prefix/lib" \
    -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 \
    -DOpenMP_C_FLAGS="$omp" -DOpenMP_CXX_FLAGS="$omp" \
    -DOpenMP_C_LIB_NAMES=omp -DOpenMP_CXX_LIB_NAMES=omp \
    -DOpenMP_omp_LIBRARY="$prefix/lib/libomp.dylib" \
    -DMETAL_ENABLED=ON -DCUDA_ENABLED=OFF -DGUI_ENABLED=OFF \
    -DOPENGL_ENABLED=OFF -DMVS_ENABLED=OFF -DCGAL_ENABLED=OFF \
    -DONNX_ENABLED=OFF -DIPO_ENABLED=OFF -DFETCH_FAISS=OFF
cmake --build "$dep/build" --target colmap_main --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-6}"
check_mapper "$exe"
