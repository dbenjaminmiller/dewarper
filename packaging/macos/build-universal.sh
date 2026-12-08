#!/bin/bash
set -euo pipefail
if [ -n "${DEWARPER_NOTARY_PROFILE:-}" ] && [ -z "${DEWARPER_SIGNING_IDENTITY:-}" ]; then
 echo "error: notarizing needs DEWARPER_SIGNING_IDENTITY, the Developer ID Application identity" >&2
 exit 1
fi
project_root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$project_root"
job_count=${DEWARPER_BUILD_JOBS:-4}
build_root=$(python3 packaging/build_root.py)
stage_root=${DEWARPER_MACOS_STAGE:-"$build_root/packages/macos-universal-$(date +%Y%m%d-%H%M%S)"}
archive_root=${DEWARPER_MACOS_ARCHIVE_DIR:-"$project_root/dist"}
mkdir -p "$stage_root"
for build_arch in arm64 x86_64; do
 export DEWARPER_MACOS_ARCH="$build_arch" DEWARPER_BUILD_JOBS="$job_count"
 if [ "${DEWARPER_BUILD_DEPENDENCIES:-0}" = 1 ]; then
  python3 packaging/macos/build-codecs.py
  python3 packaging/macos/build-support.py --jobs "$job_count"
  for component in ceres opencv wxwidgets libheif imagemagick dawn-onnxruntime; do
   bash packaging/macos/build-primary.sh "$component"
  done
 fi
 install_root="$project_root/output/dependencies/macos-dist-$build_arch"
 python3 packaging/macos/sanitize-rpaths.py --prefix "$install_root"
 bash packaging/macos/build-app.sh
 python3 packaging/macos/package.py --build "$build_root/build-macos-dist-$build_arch" \
  --output "$stage_root/$build_arch" --archive-dir "$stage_root/thin-archives" \
  --magick "$install_root/bin/magick"
done
signing=(--identity "${DEWARPER_SIGNING_IDENTITY:--}")
if [ -n "${DEWARPER_NOTARY_PROFILE:-}" ]; then
 signing+=(--notary-profile "$DEWARPER_NOTARY_PROFILE")
fi
python3 packaging/macos/package-universal.py --arm64 "$stage_root/arm64" \
 --x86-64 "$stage_root/x86_64" --output "$stage_root/universal" --archive-dir "$archive_root" \
 "${signing[@]}"
printf '%s\n' "Universal app: $stage_root/universal"
