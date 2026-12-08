#!/usr/bin/env bash
source "$(dirname "$0")/lib.sh"

arches="amd64 arm64"
sdk=0
target_check_only=0
while [ $# -gt 0 ]; do
    case "$1" in
        amd64 | arm64) arches=$1 ;;
        all) arches="amd64 arm64" ;;
        --sdk) sdk=1 ;;
        --target-check-only) target_check_only=1 ;;
        -h | --help)
            dw_usage '[amd64|arm64|all] [--sdk] [--target-check-only]'
            exit 0
            ;;
        *) dw_die "unknown argument $1 (see --help)" ;;
    esac
    shift
done
dw_require_main
dw_need cmake ninja python3 makensis 7zz
if [ "$target_check_only" = 0 ]; then dw_need wine magick; fi
cd "$DW_SRC"
checks=$DW_BUILD_ROOT/release/$DW_VERSION
for arch in $arches; do
    export DEWARPER_WINDOWS_ARCH=$arch
    for linkage in static shared; do
        export DEWARPER_WINDOWS_LINKAGE=$linkage
        if [ "$sdk" = 1 ]; then
            dw_say "Windows $arch: the $linkage SDK"
            dw_run python3 packaging/windows/build-cross-sdk.py
        fi
        dw_say "Windows $arch ($linkage): notices, programs and package"
        dw_run python3 packaging/windows/build-cross-app.py
        dw_run python3 packaging/windows/package-cross.py
    done
done
unset DEWARPER_WINDOWS_LINKAGE
for arch in $arches; do
    for kind in portable setup; do
        work=$checks/windows-verify-$arch-$kind-$(date +%Y%m%d-%H%M%S)
        package=$DW_SRC/dist/dewarper-$DW_VERSION-windows-$arch-$kind
        dw_say "Windows $arch $kind: checks ($work)"
        verify_args=(--arch "$arch" --work "$work")
        if [ "$kind" = portable ]; then verify_args+=(--archive "$package.zip"); else verify_args+=(--installer "$package.exe"); fi
        if [ "$arch" = arm64 ] || [ "$target_check_only" = 1 ]; then
            verify_args+=(--target-check-only)
        fi
        dw_run python3 packaging/windows/verify.py "${verify_args[@]}"
    done
done
if [ "$arches" = "amd64 arm64" ]; then
    dw_run python3 packaging/appcast.py windows --dist "$DW_SRC/dist"
fi
for arch in $arches; do
    printf 'Windows %s packages: %s\n' "$arch" "$DW_SRC/dist/dewarper-$DW_VERSION-windows-$arch-{portable.zip,setup.exe}"
done
