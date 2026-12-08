#!/usr/bin/env bash
source "$(dirname "$0")/lib.sh"

arguments=("$@")
arches=amd64
wine=0
test=0
fixtures=0
while [ $# -gt 0 ]; do
    case "$1" in
        amd64 | arm64) arches=$1 ;;
        all) arches="amd64 arm64" ;;
        --wine) wine=1 ;;
        --test) test=1 ;;
        --fixtures) fixtures=1 ;;
        --installed) export DEWARPER_WINDOWS_LINKAGE=shared ;;
        -h | --help)
            dw_usage '[amd64|arm64|all] [--wine | --test [--fixtures]] [--installed]'
            exit 0
            ;;
        *) dw_die "unknown argument $1 (see --help)" ;;
    esac
    shift
done
if [ "$test" = 1 ] && [ "${DW_DRY_RUN:-0}" != 1 ] && [ "${DEWARPER_WINDOWS_TEST_LOCKED:-0}" != 1 ]; then
    dw_need lockf
    mkdir -p "$DW_CHECKOUT_ROOT/windows-test"
    exec lockf -k "$DW_CHECKOUT_ROOT/windows-test/wine-prefix.lock" env DEWARPER_WINDOWS_TEST_LOCKED=1 \
        bash "$DW_SRC/scripts/check-windows.sh" ${arguments[@]+"${arguments[@]}"}
fi
dw_need cmake ninja python3
cd "$DW_SRC"
if [ "$DW_SRC" != "$DW_MAIN" ]; then
    export DEWARPER_BUILD_ROOT=$DW_CHECKOUT_ROOT
    mkdir -p "$DEWARPER_BUILD_ROOT" output/cross-build
fi
for arch in $arches; do
    work=output/cross-build/windows-$arch
    if [ "${DEWARPER_WINDOWS_LINKAGE:-static}" = shared ]; then work=$work-shared; fi
    if [ ! -e "$work" ] && [ -e "$DW_MAIN/$work" ]; then
        dw_run ln -s "$(cd "$DW_MAIN/$work" && pwd -P)" "$work"
    fi
    [ -d "$work/sdk" ] && [ -d "$work/toolchain" ] ||
        dw_die "no Windows $arch SDK in $work: scripts/release-windows.sh --sdk $arch builds it"
    export DEWARPER_WINDOWS_ARCH=$arch
    with_tests=()
    if [ "$test" = 1 ] && [ "$arch" = amd64 ]; then
        dw_need wine wineserver timeout
        prefix=$DW_CHECKOUT_ROOT/windows-test/wine-prefix
        with_tests=(env DEWARPER_TEST_TARGETS=all
            "DEWARPER_TEST_LAUNCHER=$DW_SRC/scripts/wine-test.sh;$prefix")
    elif [ "$test" = 1 ]; then
        printf 'note: Wine runs only amd64 programs: arm64 has no tests\n' >&2
    fi
    dw_say "Windows $arch: compiling"
    dw_run ${with_tests[@]+"${with_tests[@]}"} python3 packaging/windows/build-cross-app.py
    build=$(cd packaging/windows && python3 -c \
        'import sys; from windows_targets import build_directory; print(build_directory(sys.argv[1]))' \
        "$arch")
    dw_say "Windows $arch: imports and the Windows 10 target"
    dw_run python3 packaging/windows/check-target.py --arch "$arch" \
        "$build/autodewarp.exe" "$build/autodewarp-batch.exe" "$build/dewarper.exe"
    if [ "$wine" = 1 ]; then
        if [ "$arch" = amd64 ]; then
            dw_need wine magick
            dw_say "Windows amd64: the programs under Wine"
            dw_run python3 packaging/windows/verify.py --arch amd64 \
                --work "$DW_CHECKOUT_ROOT/windows-verify/amd64-$(date +%Y%m%d-%H%M%S)"
        else
            printf 'note: Wine runs only amd64 programs; arm64 had the target check alone\n' >&2
        fi
    fi
    if [ ${#with_tests[@]} -gt 0 ]; then
        dw_make_fixtures "$build/checks" "$fixtures"
        dw_say "Windows amd64: the tests under Wine"
        dw_run "$DW_SRC/scripts/wine-test.sh" "$prefix" --start
        trap 'dw_run "$DW_SRC/scripts/wine-test.sh" "$prefix" --stop' EXIT
        excluded="gpu-analysis|i18n-strings"
        printf 'note: left out: %s\n' "${excluded//|/, }" >&2
        results=$build/Testing/results.xml
        status=0
        dw_run ctest --test-dir "$build" --output-on-failure --parallel "${CTEST_PARALLEL_LEVEL:-4}" \
            --timeout 3600 --exclude-regex "^($excluded)\$" --output-junit "$results" || status=$?
        if [ -f "$results" ]; then python3 "$DW_SRC/scripts/ctest-skipped.py" "$results"; fi
        dw_say "Windows amd64: wildcards under Wine"
        wildcards=$DW_CHECKOUT_ROOT/windows-test/wildcards
        dw_run rm -rf "$wildcards"
        dw_run "$(dw_find_python)" "$DW_SRC/tests/check_windows_wildcards.py" --build "$build" \
            --work "$wildcards" --wine wine || status=$?
        [ "$status" = 0 ] || dw_die "Windows amd64: tests failed"
    fi
    printf '\nWindows %s programs: %s\n' "$arch" "$build"
done
