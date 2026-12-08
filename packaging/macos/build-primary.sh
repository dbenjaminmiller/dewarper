#!/bin/bash
set -euo pipefail
project_root=$(cd "$(dirname "$0")/../.." && pwd)
python3 "$project_root/packaging/macos/fetch-primary-sources.py"
output_root=$(cd "$project_root/output" && pwd -P)
source_root="$output_root/dependency-sources/unpacked"
build_arch=${DEWARPER_MACOS_ARCH:-arm64}
case "$build_arch" in arm64|x86_64) ;; *) echo 'DEWARPER_MACOS_ARCH must be arm64 or x86_64' >&2; exit 2 ;; esac
minimum_macos=$(python3 "$project_root/packaging/macos/deployment_targets.py" "$build_arch")
sdk=$(python3 "$project_root/packaging/macos/linkage.py" "$build_arch")
install_root="$output_root/dependencies/$sdk"
build_root="$output_root/dependency-build/$sdk"
job_count=${DEWARPER_BUILD_JOBS:-4}
if [ "${DEWARPER_MACOS_LINKAGE:-shared}" = static ]; then
 shared=OFF
 library_kind=(--enable-static --disable-shared)
else
 shared=ON
 library_kind=(--enable-shared --disable-static)
fi
export MACOSX_DEPLOYMENT_TARGET="$minimum_macos"
target_flags="-arch $build_arch -mmacosx-version-min=$minimum_macos"
export PKG_CONFIG_PATH="$install_root/lib/pkgconfig"
export PKG_CONFIG_LIBDIR="$install_root/lib/pkgconfig"
mkdir -p "$build_root" "$install_root"
python3 "$project_root/packaging/macos/system-pkgconfig.py" "$install_root"
cmake_options=(-G Ninja -DCMAKE_BUILD_TYPE=Release
 -DCMAKE_OSX_DEPLOYMENT_TARGET="$minimum_macos" -DCMAKE_OSX_ARCHITECTURES="$build_arch"
 -DCMAKE_INSTALL_PREFIX="$install_root" -DCMAKE_PREFIX_PATH="$install_root"
 -DCMAKE_INSTALL_RPATH="$install_root/lib" -DBUILD_SHARED_LIBS=$shared
 -DCMAKE_FIND_FRAMEWORK=LAST
 -DCMAKE_IGNORE_PREFIX_PATH=/opt/homebrew
 -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF
 -DPKG_CONFIG_EXECUTABLE=/opt/homebrew/bin/pkgconf)
case "${1:?Choose ceres, opencv, wxwidgets, libheif, imagemagick, or dawn-onnxruntime}" in
ceres)
 cmake -S "$source_root/ceres-solver-2.2.0" -B "$build_root/ceres" "${cmake_options[@]}" \
  -DEigen3_DIR=/opt/homebrew/share/eigen3/cmake \
  -Dglog_DIR="$install_root/lib/cmake/glog" -Dgflags_DIR="$install_root/lib/cmake/gflags" \
  -DSUITESPARSE=OFF -DLAPACK=OFF -DEIGENSPARSE=OFF -DEIGENMETIS=OFF \
  -DUSE_CUDA=OFF -DACCELERATESPARSE=OFF -DBUILD_TESTING=OFF \
  -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF
 cmake --build "$build_root/ceres" -j "$job_count"
 cmake --install "$build_root/ceres"
 ;;
opencv)
 if grep -qs 'CMAKE_SYSTEM_PROCESSOR "' "$build_root"/opencv/CMakeFiles/*/CMakeSystem.cmake &&
  ! grep -qs "CMAKE_SYSTEM_PROCESSOR \"$build_arch\"" "$build_root"/opencv/CMakeFiles/*/CMakeSystem.cmake; then
  rm -rf "$build_root/opencv"
 fi
 opencv_cpu=()
 if [ "$build_arch" = x86_64 ]; then
  opencv_cpu=(-DCMAKE_SYSTEM_NAME=Darwin -DCMAKE_SYSTEM_PROCESSOR=x86_64
   -DCPU_BASELINE=SSE3 "-DCPU_DISPATCH=SSE4_1;SSE4_2;AVX;FP16;AVX2" -DWITH_IPP=OFF)
 fi
 cmake -S "$source_root/opencv-5.0.0" -B "$build_root/opencv" "${cmake_options[@]}" \
  ${opencv_cpu[@]+"${opencv_cpu[@]}"} \
  -DBUILD_LIST=core,imgproc,imgcodecs,calib,geometry -DBUILD_TESTS=OFF \
  -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF \
  -DBUILD_opencv_python3=OFF -DBUILD_JAVA=OFF -DWITH_LAPACK=OFF \
  -DWITH_OPENVINO=OFF -DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF \
  -DWITH_VTK=OFF -DWITH_QT=OFF -DWITH_GTK=OFF -DWITH_CUDA=OFF \
  -DWITH_KLEIDICV=OFF -DWITH_ITT=OFF -DWITH_TBB=ON -DWITH_OPENEXR=ON -DWITH_JASPER=OFF \
  -DBUILD_OPENJPEG=OFF -DBUILD_OPENEXR=OFF -DBUILD_JPEG=OFF -DBUILD_PNG=OFF \
  -DBUILD_TIFF=OFF -DBUILD_WEBP=OFF -DBUILD_ZLIB=OFF -DBUILD_PROTOBUF=OFF \
  -DOPENCV_GENERATE_PKGCONFIG=ON
 cmake --build "$build_root/opencv" -j "$job_count"
 cmake --install "$build_root/opencv"
 ;;
libheif)
 cmake -S "$source_root/libheif-1.23.4" -B "$build_root/libheif" "${cmake_options[@]}" \
  -DENABLE_PLUGIN_LOADING=OFF -DWITH_X265=OFF -DWITH_KVAZAAR=OFF \
  -DWITH_RAV1E=OFF -DWITH_SvtEnc=OFF -DWITH_X264=OFF -DWITH_JPEG_ENCODER=OFF \
  -DWITH_LIBDE265=ON -DWITH_AOM_DECODER=ON -DWITH_AOM_ENCODER=OFF \
  -DWITH_DAV1D=OFF -DWITH_EXAMPLES=OFF -DWITH_GDK_PIXBUF=OFF \
  -DBUILD_TESTING=OFF -DBUILD_DOCUMENTATION=OFF
 cmake --build "$build_root/libheif" -j "$job_count"
 cmake --install "$build_root/libheif"
 ;;
wxwidgets)
 if [ "$shared" = OFF ]; then
  echo 'The static SDK is for the command-line programs, which do not use wxWidgets.' >&2; exit 2
 fi
 wx_source="$source_root/wxWidgets-3.3.3"
 mkdir -p "$build_root/wxwidgets"
 cd "$build_root/wxwidgets"
 CPPFLAGS="-I$install_root/include" \
 LDFLAGS="$target_flags -L$install_root/lib -Wl,-rpath,$install_root/lib" \
 CFLAGS="$target_flags" CXXFLAGS="$target_flags" \
 OBJCFLAGS="$target_flags" OBJCXXFLAGS="$target_flags" \
 "$wx_source/configure" --prefix="$install_root" --host="$build_arch-apple-darwin" --with-macosx-version-min="$minimum_macos" \
  --with-osx_cocoa --enable-clipboard --enable-controls --enable-dataviewctrl \
  --enable-display --enable-dnd --enable-graphics_ctx --enable-svg \
  --enable-webviewwebkit --with-expat=sys --with-libjpeg=sys --with-libpng=sys \
  --with-libtiff=sys --with-libwebp=sys --with-regex=sys --with-zlib=sys \
  --with-opengl --with-libiconv --disable-tests --disable-precomp-headers \
  --disable-monolithic
 make -j "$job_count"
 make install
 for library in "$install_root"/lib/libwx*-"$build_arch"-apple-darwin.dylib; do
  [ -e "$library" ] || continue
  alias_name="${library%-${build_arch}-apple-darwin.dylib}.dylib"
  ln -sf "$(basename "$library")" "$alias_name"
 done
 ;;
imagemagick)
 mkdir -p "$build_root/imagemagick"
 cd "$build_root/imagemagick"
 magick_static=()
 if [ "$shared" = OFF ]; then
  LIBS="$(pkgconf --static --libs libheif libtiff-4 libpng16 libjpeg libwebpmux \
   libwebpdemux libwebp libopenjp2 OpenEXR freetype2 libzip lcms2 libzstd liblzma \
   libxml-2.0 zlib) -lc++"
  export LIBS
  magick_static=(--enable-zero-configuration)
 fi
 CPPFLAGS="-I$install_root/include" \
 LDFLAGS="$target_flags -L$install_root/lib -Wl,-rpath,$install_root/lib" \
 CFLAGS="$target_flags" CXXFLAGS="$target_flags" \
 OBJCFLAGS="$target_flags" OBJCXXFLAGS="$target_flags" \
 lt_cv_sys_max_cmd_len=262144 "$source_root/ImageMagick-7.1.2-31/configure" \
  --prefix="$install_root" --host="$build_arch-apple-darwin" "${library_kind[@]}" --without-modules \
  ${magick_static[@]+"${magick_static[@]}"} \
  --with-quantum-depth=16 --enable-hdri --without-magick-plus-plus --without-perl \
  --without-x --without-djvu --without-fftw --without-gslib --without-gvc \
  --without-jbig --without-lqr --without-pango --without-raw --without-rsvg \
  --without-wmf --without-jxl --without-raqm --without-fontconfig --disable-openmp
 make -j "$job_count"
 make install
 ;;
dawn-onnxruntime)
 if [ "${DEWARPER_MACOS_LINKAGE:-shared}" = static ]; then
  python3 "$project_root/packaging/build-dawn-onnxruntime.py" --target "macos-$build_arch" \
   --prefix "$install_root" --work "$output_root/dependency-build/dawn-onnxruntime/macos-$build_arch" \
   --cache "$output_root/dependency-sources/dawn-onnxruntime" --jobs "$job_count"
 else
  python3 "$project_root/packaging/build-dawn-onnxruntime.py" --target "macos-$build_arch" --shared \
   --prefix "$install_root" --work "$output_root/dependency-build/dawn-onnxruntime/macos-$build_arch-shared" \
   --cache "$output_root/dependency-sources/dawn-onnxruntime" --jobs "$job_count"
 fi
 ;;
*) echo "Unknown component: $1" >&2; exit 2 ;;
esac
