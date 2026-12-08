#!/usr/bin/env bash
source "$(dirname "$0")/lib.sh"

original_arguments=("$@")
test=0
fixtures_again=0
while [ $# -gt 0 ]; do
    case "$1" in
        --test) test=1 ;;
        --fixtures) fixtures_again=1 ;;
        -h | --help)
            dw_usage '[--test [--fixtures]]'
            exit 0
            ;;
        *) dw_die "unknown argument $1 (see --help)" ;;
    esac
    shift
done
if [ "${DW_DRY_RUN:-0}" != 1 ] && [ "${DEWARPER_LINUX_CHECK_LOCKED:-0}" != 1 ]; then
    dw_need lockf
    mkdir -p "$DW_CHECKOUT_ROOT"
    exec lockf -k "$DW_CHECKOUT_ROOT/linux-check.lock" env DEWARPER_LINUX_CHECK_LOCKED=1 \
        bash "$DW_SRC/scripts/check-linux.sh" "${original_arguments[@]}"
fi
dw_docker
dw_linux_build linux-check "$DW_SRC" -DBUILD_TESTING=ON -DDEWARPER_TEST_PYTHON=/usr/bin/python3
if [ "$test" = 0 ]; then
    dw_run "${DW_LINUX_RUN[@]}" /work/build/autodewarp --version
    exit
fi
fixtures=$DW_CHECKOUT_ROOT/test-fixtures
dw_make_fixtures "$fixtures" "$fixtures_again"
dw_say "Testing in $DW_LINUX_IMAGE"
dw_run "${DW_LINUX_RUN[@]}" bash /work/source/scripts/linux-check-in-container.sh \
    < <([ "${DW_DRY_RUN:-0}" = 1 ] || dw_tar_for_linux "$fixtures" synthetic facing)
