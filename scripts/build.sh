#!/usr/bin/env bash
source "$(dirname "$0")/lib.sh"

all=0
targets=()
while [ $# -gt 0 ]; do
    case "$1" in
        --all) all=1 ;;
        --target)
            [ $# -ge 2 ] || dw_die "--target needs a name"
            targets+=("$2")
            shift
            ;;
        -h | --help)
            dw_usage '[--all | --target NAME...]'
            exit 0
            ;;
        *) dw_die "unknown argument $1 (see --help)" ;;
    esac
    shift
done

build=$(dw_dev_build_dir)
dw_say "Configuring $build"
dw_configure_mac "$DW_SRC" "$build" -DBUILD_TESTING=ON
dw_say "Building"
if [ "$all" = 1 ]; then
    dw_run cmake --build "$build" --parallel "$DW_JOBS"
else
    [ ${#targets[@]} -gt 0 ] || targets=(autodewarp autodewarp-batch Dewarper)
    dw_run cmake --build "$build" --parallel "$DW_JOBS" --target "${targets[@]}"
fi
if [ "${DW_DRY_RUN:-0}" != 1 ] && [ -x "$build/autodewarp" ]; then
    printf '\nBuilt in %s:\n  %s\n' "$build" "$("$build/autodewarp" --version 2>&1 | head -n 1)"
    if [ -d "$build/Dewarper.app" ]; then
        printf '  %s\n' "$build/Dewarper.app (open it with: open \"$build/Dewarper.app\")"
    fi
fi
