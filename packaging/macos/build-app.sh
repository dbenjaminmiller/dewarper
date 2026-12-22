#!/bin/bash
set -euo pipefail
project_root=$(cd "$(dirname "$0")/../.." && pwd)
build_arch=${DEWARPER_MACOS_ARCH:-arm64}
case "$build_arch" in arm64|x86_64) ;; *) echo 'DEWARPER_MACOS_ARCH must be arm64 or x86_64' >&2; exit 2 ;; esac
minimum_macos=$(python3 "$project_root/packaging/macos/deployment_targets.py" "$build_arch")
sdk=macos-dist-$build_arch
install_root="$project_root/output/dependencies/$sdk"
app_build="$(python3 "$project_root/packaging/build_root.py")/build-$sdk"
job_count=${DEWARPER_BUILD_JOBS:-4}
export MACOSX_DEPLOYMENT_TARGET="$minimum_macos"
python3 "$project_root/packaging/macos/system-pkgconfig.py" "$app_build/system-sdk"
export PKG_CONFIG_PATH="$app_build/system-sdk/lib/pkgconfig:$install_root/lib/pkgconfig"
export PKG_CONFIG_LIBDIR="$PKG_CONFIG_PATH"
availability_flags="-Werror=unguarded-availability -Werror=unguarded-availability-new"
configuration=(-S "$project_root" -B "$app_build" -G Ninja
 -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_DEPLOYMENT_TARGET="$minimum_macos"
 -DCMAKE_OSX_ARCHITECTURES="$build_arch" -DCMAKE_FIND_FRAMEWORK=LAST
 -DCMAKE_CXX_FLAGS="$availability_flags" -DCMAKE_OBJCXX_FLAGS="$availability_flags"
 -DCMAKE_PREFIX_PATH="$install_root" -DCMAKE_IGNORE_PREFIX_PATH=/opt/homebrew
 -DOpenCV_DIR="$install_root/lib/cmake/opencv5"
 -DPKG_CONFIG_EXECUTABLE=/opt/homebrew/bin/pkgconf
 -DDEWARPER_GPU=ON -DDEWARPER_ML=OFF)
if [ -n "${DEWARPER_EIGEN_ARCHIVE:-}" ]; then configuration+=("-DDEWARPER_EIGEN_ARCHIVE=$DEWARPER_EIGEN_ARCHIVE"); fi
if [ -n "${DEWARPER_CERES_ARCHIVE:-}" ]; then configuration+=("-DDEWARPER_CERES_ARCHIVE=$DEWARPER_CERES_ARCHIVE"); fi
sparkle=$(python3 "$project_root/packaging/updater_sources.py" sparkle)
cmake "${configuration[@]}" -DwxWidgets_CONFIG_EXECUTABLE="$install_root/bin/wx-config" \
 -DDEWARPER_BUILD_GUI=ON -DBUILD_TESTING=OFF -DDEWARPER_EMBED_MODELS=OFF \
 -DDEWARPER_ACKNOWLEDGMENTS_HEADER= \
 -DDEWARPER_SPARKLE_FRAMEWORK="$sparkle/Sparkle.framework" \
 -DDEWARPER_UPDATE_FEED_URL="$(python3 "$project_root/packaging/update_hosting.py" appcast-macos.xml)" \
 -DDEWARPER_UPDATE_PUBLIC_KEY="${DEWARPER_UPDATE_PUBLIC_KEY:-}"
cmake --build "$app_build" --parallel "$job_count" --target autodewarp autodewarp-batch Dewarper
