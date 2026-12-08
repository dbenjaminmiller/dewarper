#!/usr/bin/env bash
source "$(dirname "$0")/lib.sh"
original_arguments=("$@")

zoom_ui=0
build_only=0
installed=0
platform=macos
pseudo_locale=0
patch=${DEWARPER_SELFTEST_PATCH:-}
name=""
while [ $# -gt 0 ]; do
    case "$1" in
        --zoom-ui) zoom_ui=1 ;;
        --build-only) build_only=1 ;;
        --pseudo-locale) pseudo_locale=1 ;;
        --windows) platform=windows ;;
        --installed) installed=1 ;;
        --linux) platform=linux ;;
        --patch | --name)
            [ $# -ge 2 ] || dw_die "$1 needs a value"
            if [ "$1" = --patch ]; then patch=$2; else name=$2; fi
            shift
            ;;
        -h | --help)
            dw_usage '[--build-only] [--windows [--installed] | --linux] [--patch FILE] [--zoom-ui] [--pseudo-locale] [--name NAME]'
            exit 0
            ;;
        *) dw_die "unknown argument $1 (see --help)" ;;
    esac
    shift
done
case "$platform" in
    macos) [ -n "$name" ] || name=$DW_NAME-$(date +%Y%m%d-%H%M%S) ;;
    windows) [ -n "$name" ] || name=$DW_NAME-windows-$(date +%Y%m%d-%H%M%S) ;;
    linux) [ -n "$name" ] || name=$DW_NAME-linux-$(date +%Y%m%d-%H%M%S) ;;
esac
dw_need git python3 lockf timeout
[ -z "$patch" ] || [ -f "$patch" ] || dw_die "no self-test harness at $patch"
[ "$installed" = 0 ] || [ "$platform" = windows ] || dw_die "--installed goes with --windows"
tests=$DW_BUILD_ROOT/selftest-guifix
report=$tests/$name
[ ! -e "$report" ] || dw_die "$report exists: choose another --name"
source_copy=$DW_CHECKOUT_ROOT/gui-selftest-src
build=$DW_CHECKOUT_ROOT/gui-selftest-build
[ "$platform" != windows ] || source_copy=$DW_CHECKOUT_ROOT/gui-selftest-windows-src
windows_root=$DW_CHECKOUT_ROOT/gui-selftest-windows

if [ "${DW_DRY_RUN:-0}" != 1 ] && [ "${DEWARPER_SELFTEST_LOCKED:-0}" != 1 ]; then
    mkdir -p "$DW_BUILD_ROOT"
    exec lockf -k "$DW_BUILD_ROOT/gui-selftest.lock" env DEWARPER_SELFTEST_LOCKED=1 \
        bash "$DW_SRC/scripts/gui-selftest.sh" "${original_arguments[@]}"
fi

if [ -z "$patch" ]; then
    patch=$DW_BUILD_ROOT/gui-selftest-default.patch
    dw_run python3 "$DW_SRC/tests/gui/make_patch.py" --output "$patch"
fi

dw_say "Copying the source to $source_copy and applying $(basename "$patch")"
keep=()
[ "$platform" != windows ] || keep=(--keep output)
[ "${DW_DRY_RUN:-0}" = 1 ] || python3 "$DW_SRC/scripts/mirror-selftest.py" \
    ${keep[@]+"${keep[@]}"} "$DW_SRC" "$source_copy" "$patch"

limit=1800
status=0
started=$(date +%s)
mkdir -p "$tests"
language=${DEWARPER_LANGUAGE:-en_US}
[ "$pseudo_locale" = 0 ] || language=en_XA
case "$platform" in
    macos)
        dw_say "Building the self-test application in $build"
        SOURCE_DATE_EPOCH=$(git -C "$DW_SRC" log -1 --format=%ct)
        export SOURCE_DATE_EPOCH
        dw_configure_mac "$source_copy" "$build" -DBUILD_TESTING=OFF -DDEWARPER_GUI_SELF_TEST=ON
        dw_run cmake --build "$build" --parallel "$DW_JOBS" --target Dewarper
        [ "$pseudo_locale" = 0 ] || dw_run cmake --build "$build" --target dewarper-pseudo-locale
        binary=$build/Dewarper.app/Contents/MacOS/Dewarper
        [ "$build_only" = 0 ] || exit 0
        [ "${DW_DRY_RUN:-0}" = 1 ] && exit 0
        grep -qa 'SELF-TEST %s' "$binary" || dw_die "the self-test is not compiled into $binary"

        variables=("DEWARPER_SELF_TEST=$report" "DEWARPER_LANGUAGE=$language")
        [ "$pseudo_locale" = 0 ] || variables+=("DEWARPER_LOCALEDIR=$build/locale")
        input_images=("$tests"/inputs/*.tif)
        if [ -f "${input_images[0]}" ]; then
            variables+=("DEWARPER_SELF_TEST_IMAGES=$(printf '%s\n' "${input_images[@]}")")
        fi
        if [ "$zoom_ui" = 1 ]; then
            limit=600
            variables+=(DEWARPER_SELF_TEST_ZOOMUI=1)
        fi
        dw_say "Running the self-test (waits for any other one); report $report"
        started=$(date +%s)
        (cd "$tests" && env "${variables[@]}" \
            timeout "$limit" "$binary" -NSAppSleepDisabled YES) > "$report.log" 2>&1 || status=$?
        ;;
    windows)
        dw_need wine wineserver
        linkage=static sdk_name=windows-amd64 build=$windows_root/build-windows-amd64
        if [ "$installed" = 1 ]; then
            linkage=shared sdk_name=windows-amd64-shared build=$build-installed
        fi
        sdk=$DW_SRC/output/cross-build/$sdk_name
        [ -d "$sdk/sdk" ] || sdk=$DW_MAIN/output/cross-build/$sdk_name
        [ -d "$sdk/sdk" ] && [ -d "$sdk/toolchain" ] ||
            dw_die "no Windows amd64 SDK in $sdk: scripts/release-windows.sh --sdk amd64 builds it"
        if [ "${DW_DRY_RUN:-0}" != 1 ] && [ ! -e "$source_copy/output/cross-build/$sdk_name" ]; then
            mkdir -p "$source_copy/output/cross-build"
            ln -s "$(cd "$sdk" && pwd -P)" "$source_copy/output/cross-build/$sdk_name"
        fi
        dw_say "Building the self-test application in $build"
        dw_run env DEWARPER_BUILD_ROOT="$windows_root" DEWARPER_WINDOWS_ARCH=amd64 \
            DEWARPER_WINDOWS_LINKAGE="$linkage" JOBS="$DW_JOBS" \
            python3 "$source_copy/packaging/windows/build-cross-app.py"
        [ "$pseudo_locale" = 0 ] ||
            dw_run cmake --build "$build" --target dewarper-pseudo-locale
        binary=$build/dewarper.exe
        if [ "$installed" = 1 ] && [ "${DW_DRY_RUN:-0}" != 1 ]; then
            for library in "$sdk"/sdk/bin/*.dll "$sdk"/sdk/lib/*.dll \
                "$sdk"/toolchain/x86_64-w64-mingw32/bin/*.dll; do
                [ -e "$build/$(basename "$library")" ] || ln -s "$library" "$build/"
            done
        fi
        [ "$build_only" = 0 ] || exit 0
        [ "${DW_DRY_RUN:-0}" = 1 ] && exit 0
        grep -qa 'SELF-TEST %s' "$binary" || dw_die "the self-test is not compiled into $binary"

        dw_wine_prefix "$windows_root/wine-prefix"
        variables=("DEWARPER_SELF_TEST=Z:$(printf '%s' "$report" | tr / '\\')"
            DEWARPER_SELF_TEST_HIDDEN=1)
        if [ "$language" = en_US ]; then
            variables+=(LC_ALL=en_US.UTF-8)
        else
            variables+=("DEWARPER_LANGUAGE=$language")
        fi
        [ "$pseudo_locale" = 0 ] || variables+=(
            "DEWARPER_LOCALEDIR=Z:$(printf '%s' "$build/locale" | tr / '\\')")
        dw_say "Running the self-test under Wine; report $report"
        started=$(date +%s)
        (cd "$tests" && env "${variables[@]}" timeout "$limit" wine "$binary") > "$report.log" 2>&1 ||
            status=$?
        timeout 120 wineserver -k > /dev/null 2>&1 || true
        ;;
    linux)
        dw_docker
        dw_linux_build gui-selftest-linux "$source_copy" -DBUILD_TESTING=OFF -DDEWARPER_GUI_SELF_TEST=ON
        [ "$pseudo_locale" = 0 ] ||
            dw_run "${DW_LINUX_RUN[@]}" cmake --build /work/build --target dewarper-pseudo-locale
        [ "$build_only" = 0 ] || exit 0
        [ "${DW_DRY_RUN:-0}" = 1 ] && exit 0
        variables=("DEWARPER_SELF_TEST=/work/reports/$name" "DEWARPER_LANGUAGE=$language"
            GSETTINGS_BACKEND=memory)
        [ "$pseudo_locale" = 0 ] || variables+=(DEWARPER_LOCALEDIR=/work/build/locale)
        for variable in $(compgen -e); do
            case "$variable" in DEWARPER_SELF_TEST_*) variables+=("$variable=${!variable}") ;; esac
        done
        dw_say "Running the self-test on a private display; report $report"
        started=$(date +%s)
        "${DW_LINUX_RUN[@]}" bash -c '
            grep -qa "SELF-TEST %s" /work/build/dewarper || exit 1
            mkdir -p /work/reports && cd /work/reports && exec env "$@"' selftest "${variables[@]}" \
            timeout "$limit" xvfb-run -a -s "-screen 0 1600x1200x24 -nolisten tcp" /work/build/dewarper \
            < /dev/null > "$report.log" 2>&1 || status=$?
        mkdir -p "$report"
        "${DW_LINUX_RUN[@]}" tar -C "/work/reports/$name" -cf - . < /dev/null | tar -C "$report" -xf - ||
            printf 'note: no report folder came back from the container\n' >&2
        ;;
esac
printf 'exit status %s after %s s; log %s.log\n' "$status" "$(($(date +%s) - started))" "$report"
grep -E 'SELF-TEST|FAIL' "$report.log" || tail -n 25 "$report.log"
[ "$status" = 0 ] || exit "$status"
grep -q 'SELF-TEST PASSED' "$report.log"
