# shellcheck shell=bash

set -euo pipefail

DW_SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [ -f "$DW_SRC/.release-source.json" ]; then
    DW_MAIN=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["origin"])' "$DW_SRC/.release-source.json")
else
    DW_MAIN=$(cd "$(git -C "$DW_SRC" rev-parse --path-format=absolute --git-common-dir)/.." && pwd)
fi
DW_NAME=$(basename "$DW_SRC")
DW_VERSION=$(python3 "$DW_SRC/packaging/release_version.py")
DW_BUILD_ROOT=$(python3 "$DW_SRC/packaging/build_root.py")
if [ "$DW_SRC" = "$DW_MAIN" ] || [ -f "$DW_SRC/.release-source.json" ]; then
    DW_CHECKOUT_ROOT=$DW_BUILD_ROOT
else
    DW_CHECKOUT_ROOT=$DW_BUILD_ROOT/worktrees/$DW_NAME
fi
DW_JOBS=${JOBS:-$(sysctl -n hw.ncpu 2> /dev/null || getconf _NPROCESSORS_ONLN)}
DW_HOMEBREW=${HOMEBREW_PREFIX:-/opt/homebrew}
DW_MAC_SDK=${DEWARPER_MAC_SDK:-$DW_MAIN/output/dependencies/macos-dist-$(uname -m)}
DW_OPENCV_DIR=${DEWARPER_OPENCV_DIR:-$DW_MAC_SDK/lib/cmake/opencv5}
DW_DAWN_PREFIX=${DEWARPER_DAWN_PREFIX:-$DW_MAC_SDK}
DW_COLIMA_PROFILE=${DEWARPER_COLIMA_PROFILE:-dewarper-build}
DW_LINUX_IMAGE=dewarper-linux-check:arm64
DW_LINUX_JOBS=${DEWARPER_LINUX_JOBS:-6}
DW_NOTARY_PROFILE=${DEWARPER_NOTARY_PROFILE:-Notarize}

dw_usage() { printf 'usage: %s %s\n' "${0##*/}" "$1"; }

dw_say() { printf '\n== %s\n' "$*" >&2; }

dw_die() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

dw_run() {
    printf '+' >&2
    printf ' %q' "$@" >&2
    printf '\n' >&2
    if [ "${DW_DRY_RUN:-0}" != 1 ]; then "$@"; fi
}

dw_need() {
    local tool
    for tool in "$@"; do
        command -v "$tool" > /dev/null 2>&1 ||
            dw_die "$tool is missing: install it first"
    done
}

dw_require_main() {
    [ "$DW_SRC" = "$DW_MAIN" ] || [ -f "$DW_SRC/.release-source.json" ] ||
        dw_die "run $(basename "$0") from the main checkout ($DW_MAIN/scripts), after merging"
}

dw_require_signing_identity() {
    [ -n "${DEWARPER_SIGNING_IDENTITY:-}" ] ||
        dw_die "set DEWARPER_SIGNING_IDENTITY to the Developer ID Application identity that signs the release"
}

dw_require_updates() {
    [ -n "${DEWARPER_UPDATE_PUBLIC_KEY:-}" ] && [ -n "${DEWARPER_UPDATE_REPOSITORY:-}" ] ||
        dw_die "set DEWARPER_UPDATE_PUBLIC_KEY and DEWARPER_UPDATE_REPOSITORY (docs/UPDATES.md), or pass --no-updates for programs that never update"
    dw_say "Checking the update key in the keychain (Always Allow its prompts)"
    dw_run python3 "$DW_SRC/packaging/appcast.py" check
}

dw_find_python() {
    local candidate
    for candidate in "${DEWARPER_TEST_PYTHON:-}" "$DW_SRC/.venv/bin/python" \
        "$DW_MAIN/.venv/bin/python"; do
        if [ -n "$candidate" ] && [ -x "$candidate" ]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    return 1
}

dw_make_fixtures() {
    local folder=$1 force=${2:-0} python fixture name
    python=$(dw_find_python) ||
        dw_die "no Python for the tests: install tests/requirements.txt in $DW_MAIN/.venv or set DEWARPER_TEST_PYTHON"
    for fixture in synthetic:make_physical_fixtures.py facing:make_facing_fixtures.py; do
        name=${fixture%%:*}
        if [ "$force" = 1 ] || [ ! -d "$folder/$name" ]; then
            dw_say "Making the $name fixtures"
            dw_run rm -rf "$folder/$name.partial"
            dw_run "$python" "$DW_SRC/tests/${fixture#*:}" "$folder/$name.partial" > /dev/null
            dw_run rm -rf "$folder/$name"
            dw_run mv "$folder/$name.partial" "$folder/$name"
        fi
    done
}

dw_tsan_onetbb() {
    local pin version sha256 archive work=$DW_CHECKOUT_ROOT/onetbb-tsan-work
    local prefix=$DW_CHECKOUT_ROOT/onetbb-tsan
    if [ ! -f "$prefix/lib/cmake/TBB/TBBConfig.cmake" ]; then
        pin=$(python3 -c 'import ast, sys
for node in ast.parse(open(sys.argv[1]).read()).body:
    if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "PACKAGES":
        tbb = ast.literal_eval(node.value)["tbb"]
        print(tbb["version"], tbb["sha256"])' "$DW_SRC/packaging/macos/build-support.py")
        read -r version sha256 <<< "$pin"
        archive=$DW_MAIN/output/dependency-sources/tbb-$version.tar.gz
        [ -f "$archive" ] || dw_die "no $archive (packaging/macos/build-support.py downloads it)"
        [ "$(shasum -a 256 "$archive" | cut -d ' ' -f 1)" = "$sha256" ] ||
            dw_die "$archive is not the pinned oneTBB $version"
        dw_say "Building oneTBB $version with ThreadSanitizer"
        mkdir -p "$work/source"
        [ -f "$work/source/CMakeLists.txt" ] ||
            tar -xzf "$archive" -C "$work/source" --strip-components=1
        cmake -S "$work/source" -B "$work/build" -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
            "-DCMAKE_INSTALL_PREFIX=$prefix.partial" -DCMAKE_CXX_FLAGS=-fsanitize=thread \
            -DCMAKE_SHARED_LINKER_FLAGS=-fsanitize=thread -DTBB_TEST=OFF -DTBB_EXAMPLES=OFF \
            -DTBB_STRICT=OFF -DTBBMALLOC_BUILD=OFF -DTBB_DISABLE_HWLOC_AUTOMATIC_SEARCH=ON \
            > "$work.log" 2>&1 &&
            cmake --build "$work/build" --parallel "$DW_JOBS" >> "$work.log" 2>&1 &&
            cmake --install "$work/build" >> "$work.log" 2>&1 ||
            dw_die "oneTBB with ThreadSanitizer did not build: see $work.log"
        mv "$prefix.partial" "$prefix"
    fi
    printf '%s\n' "$prefix"
}

dw_dev_build_dir() {
    if [ -n "${DEWARPER_DEV_BUILD:-}" ]; then
        printf '%s\n' "$DEWARPER_DEV_BUILD"
    elif [ "$DW_SRC" = "$DW_MAIN" ] && [ -e "$DW_SRC/build-gui" ]; then
        printf '%s\n' "$DW_SRC/build-gui"
    else
        printf '%s\n' "$DW_CHECKOUT_ROOT/build-gui"
    fi
}

dw_sparkle_framework() {
    local checkout framework
    if [ -n "${DEWARPER_SPARKLE_FRAMEWORK:-}" ]; then
        printf '%s\n' "$DEWARPER_SPARKLE_FRAMEWORK"
        return 0
    fi
    for checkout in "$DW_SRC" "$DW_MAIN"; do
        framework=$(python3 "$DW_SRC/packaging/updater_sources.py" sparkle --path \
            --output "$checkout/output")/Sparkle.framework
        if [ -d "$framework" ]; then
            printf '%s\n' "$framework"
            return 0
        fi
    done
    return 1
}

dw_configure_mac() {
    local source=$1 build=$2 python sparkle fresh=()
    shift 2
    dw_need cmake ninja python3 pkgconf
    [ -f "$DW_OPENCV_DIR/OpenCVConfig.cmake" ] ||
        dw_die "no release SDK in $DW_MAC_SDK: build it with packaging/macos/build-primary.sh"
    if [ -f "$build/CMakeCache.txt" ] &&
        ! grep -qxF "DEWARPER_DEV_SDK:PATH=$DW_MAC_SDK" "$build/CMakeCache.txt"; then
        fresh=(--fresh)
    fi
    dw_run python3 "$DW_SRC/packaging/macos/system-pkgconfig.py" "$build/system-sdk"
    export PKG_CONFIG_PATH="$build/system-sdk/lib/pkgconfig:$DW_MAC_SDK/lib/pkgconfig"
    export PKG_CONFIG_LIBDIR=$PKG_CONFIG_PATH
    local args=("${fresh[@]}" -S "$source" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release
        -DDEWARPER_BUILD_GUI=ON "-DDEWARPER_DEV_SDK:PATH=$DW_MAC_SDK" -DCMAKE_FIND_FRAMEWORK=LAST
        "-DCMAKE_IGNORE_PREFIX_PATH=$DW_HOMEBREW" "-DPKG_CONFIG_EXECUTABLE=$DW_HOMEBREW/bin/pkgconf"
        "-DOpenCV_DIR=$DW_OPENCV_DIR" "-DwxWidgets_CONFIG_EXECUTABLE=$DW_MAC_SDK/bin/wx-config"
        -DDEWARPER_ACKNOWLEDGMENTS_HEADER=)
    if [ -f "$DW_DAWN_PREFIX/share/dawn-onnxruntime/link-libraries.txt" ]; then
        args+=(-DDEWARPER_GPU=ON "-DDEWARPER_ML=${DEWARPER_ML:-OFF}" "-DCMAKE_PREFIX_PATH=$DW_MAC_SDK;$DW_DAWN_PREFIX"
            -DDEWARPER_EMBED_MODELS=OFF)
    else
        printf 'note: no Dawn and ONNX Runtime in %s: no GPU acceleration. Build them with\n  DEWARPER_MACOS_ARCH=%s packaging/macos/build-primary.sh dawn-onnxruntime\n' \
            "$DW_DAWN_PREFIX" "$(uname -m)" >&2
        args+=(-DDEWARPER_GPU=OFF -DDEWARPER_ML=OFF "-DCMAKE_PREFIX_PATH=$DW_MAC_SDK")
    fi
    if sparkle=$(dw_sparkle_framework); then
        args+=("-DDEWARPER_SPARKLE_FRAMEWORK=$sparkle")
    else
        args+=(-DDEWARPER_SPARKLE_FRAMEWORK=)
    fi
    args+=(-DDEWARPER_UPDATE_FEED_URL= -DDEWARPER_UPDATE_PUBLIC_KEY=)
    if python=$(dw_find_python); then args+=("-DDEWARPER_TEST_PYTHON=$python"); fi
    if [ -n "${DEWARPER_EIGEN_ARCHIVE:-}" ]; then args+=("-DDEWARPER_EIGEN_ARCHIVE=$DEWARPER_EIGEN_ARCHIVE"); fi
    if [ -n "${DEWARPER_CERES_ARCHIVE:-}" ]; then args+=("-DDEWARPER_CERES_ARCHIVE=$DEWARPER_CERES_ARCHIVE"); fi
    dw_run cmake "${args[@]}" "$@"
}

dw_wine_environment() {
    export WINEPREFIX=$1 WINEDEBUG=-all
    export WINEDLLOVERRIDES="winemac.drv=d;winemenubuilder.exe=d;mscoree=;mshtml="
}

dw_wine_prefix() {
    dw_wine_environment "$1"
    [ ! -f "$WINEPREFIX/.headless" ] || return 0
    dw_need wine wineboot wineserver timeout
    dw_say "Preparing the Wine prefix $WINEPREFIX"
    mkdir -p "$WINEPREFIX"
    { timeout 600 wineboot --init &&
        timeout 120 wine reg add 'HKCU\Software\Wine\Drivers' /v Graphics /d null /f &&
        timeout 120 wine reg add 'HKCU\Software\Wine\WineDbg' /v ShowCrashDialog /t REG_DWORD /d 0 /f &&
        timeout 120 wineserver --wait; } > "$WINEPREFIX.log" 2>&1 ||
        dw_die "the Wine prefix $WINEPREFIX could not be prepared: see $WINEPREFIX.log"
    touch "$WINEPREFIX/.headless"
}

dw_docker() {
    dw_need colima docker
    export DOCKER_CONFIG=$DW_MAIN/output/cross-build/docker-config
    export DOCKER_HOST=unix://$HOME/.colima/$DW_COLIMA_PROFILE/docker.sock
    unset DOCKER_CONTEXT
    if [ ! -f "$DOCKER_CONFIG/config.json" ]; then
        mkdir -p "$DOCKER_CONFIG"
        printf '{\n  "cliPluginsExtraDirs": ["%s/lib/docker/cli-plugins"]\n}\n' "$DW_HOMEBREW" \
            > "$DOCKER_CONFIG/config.json"
    fi
    if ! colima status "$DW_COLIMA_PROFILE" > /dev/null 2>&1; then
        dw_say "Starting the Colima VM $DW_COLIMA_PROFILE"
        dw_run colima start "$DW_COLIMA_PROFILE"
    fi
}

dw_tar_for_linux() {
    COPYFILE_DISABLE=1 tar --no-xattrs --no-mac-metadata -C "$1" -cf - "${@:2}"
}

dw_linux_image() {
    local packages=$DW_BUILD_ROOT/linux-image
    if [ "${DW_DRY_RUN:-0}" = 1 ] || docker image inspect "$DW_LINUX_IMAGE" > /dev/null 2>&1; then return; fi
    dw_say "Building the image $DW_LINUX_IMAGE, with the PPA's Dawn and ONNX Runtime package (half an hour)"
    dw_run python3 "$DW_SRC/packaging/linux/source-packages.py" deb --output "$packages"
    dw_run docker buildx build --load --platform linux/arm64 --tag "$DW_LINUX_IMAGE" \
        --file "$DW_SRC/packaging/linux/Dockerfile" "$packages/ppa"
}

dw_linux_build() {
    local name=$1 source=$2 path paths=()
    shift 2
    dw_linux_image
    DW_LINUX_RUN=(docker run --rm --interactive --platform linux/arm64
        --mount "type=volume,src=dewarper-$name-$(printf '%s' "$DW_NAME" | tr -c 'A-Za-z0-9_.-' '-'),dst=/work"
        --env "JOBS=$DW_LINUX_JOBS" "$DW_LINUX_IMAGE")
    for path in VERSION COPYING CMakeLists.txt cmake include packaging po resources scripts src tests third_party; do
        [ ! -e "$source/$path" ] || paths+=("$path")
    done
    dw_say "Compiling $source in $DW_LINUX_IMAGE"
    dw_run "${DW_LINUX_RUN[@]}" bash -c '
        set -e
        rm -rf /work/source
        mkdir /work/source
        tar -C /work/source --no-same-owner -xf -
        cmake -S /work/source -B /work/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_PREFIX_PATH=/usr/lib/dewarper-dawn-onnxruntime -DDEWARPER_EMBED_MODELS=OFF "$@"
        cmake --build /work/build --parallel "$JOBS"' build "$@" \
        < <([ "${DW_DRY_RUN:-0}" = 1 ] || dw_tar_for_linux "$source" --exclude __pycache__ "${paths[@]}")
}
