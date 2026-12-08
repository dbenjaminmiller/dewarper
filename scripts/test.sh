#!/usr/bin/env bash
source "$(dirname "$0")/lib.sh"

full=0
fixtures=0
sanitize=""
ctest_args=()
while [ $# -gt 0 ]; do
    case "$1" in
        --full) full=1 ;;
        --fixtures) fixtures=1 ;;
        --sanitize=address | --sanitize=thread) sanitize=${1#--sanitize=} ;;
        --sanitize*) dw_die "use --sanitize=address or --sanitize=thread" ;;
        -h | --help)
            dw_usage '[--full] [--fixtures] [--sanitize=address|thread] [CTEST-ARGUMENT...]'
            exit 0
            ;;
        *) ctest_args+=("$1") ;;
    esac
    shift
done

environment=()
if [ -z "$sanitize" ]; then
    build=$(dw_dev_build_dir)
    "$DW_SRC/scripts/build.sh" --all
else
    suppressions=$DW_SRC/tests/sanitizers
    environment=(MallocNanoZone=0)
    if [ "$sanitize" = address ]; then
        build=$DW_CHECKOUT_ROOT/build-asan
        sanitizers=address,undefined
        asan="halt_on_error=1:abort_on_error=0:detect_stack_use_after_return=1:strict_string_checks=1"
        environment+=("ASAN_OPTIONS=$asan:color=never:suppressions=\"$suppressions/asan.supp\"${ASAN_OPTIONS:+:$ASAN_OPTIONS}"
            "UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1:color=never:suppressions=\"$suppressions/ubsan.supp\"${UBSAN_OPTIONS:+:$UBSAN_OPTIONS}")
    else
        build=$DW_CHECKOUT_ROOT/build-tsan
        sanitizers=thread
        environment+=("TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1:color=never:suppressions=\"$suppressions/tsan.supp\"${TSAN_OPTIONS:+:$TSAN_OPTIONS}")
        tbb=$(dw_tsan_onetbb)
        sanitized=("-DTBB_DIR=$tbb/lib/cmake/TBB")
    fi
    dw_say "Configuring $build"
    dw_configure_mac "$DW_SRC" "$build" -DBUILD_TESTING=ON "-DDEWARPER_SANITIZE=$sanitizers" \
        ${sanitized[@]+"${sanitized[@]}"}
    dw_say "Building"
    dw_run cmake --build "$build" --parallel "$DW_JOBS"
fi
dw_make_fixtures "${DEWARPER_TEST_WORK:-$build/checks}" "$fixtures"
args=(--test-dir "$build" --output-on-failure --parallel "${CTEST_PARALLEL_LEVEL:-8}")
if [ "$full" = 0 ]; then args+=(--exclude-regex '^gpu-analysis$'); fi
dw_say "Testing"
status=0
dw_run ${environment[@]+env "${environment[@]}"} ctest "${args[@]}" ${ctest_args[@]+"${ctest_args[@]}"} || status=$?
grep -s '^skipped: ' "$build/Testing/Temporary/LastTest.log" || true
exit "$status"
