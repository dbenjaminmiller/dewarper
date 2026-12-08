#!/usr/bin/env bash
source "$(dirname "$0")/lib.sh"

release_arguments=("$@")
notarize=0
allow_uncommitted=0
windows_args=(all)
macos_first=0
updates=1
while [ $# -gt 0 ]; do
    case "$1" in
        --notarize) notarize=1 ;;
        --allow-uncommitted) allow_uncommitted=1 ;;
        --target-check-only) windows_args+=(--target-check-only) ;;
        --macos-first) macos_first=1 ;;
        --no-updates) updates=0 ;;
        -h | --help)
            dw_usage '--notarize [--allow-uncommitted] [--target-check-only] [--macos-first] [--no-updates]'
            exit 0
            ;;
        *) dw_die "unknown argument $1 (see --help)" ;;
    esac
    shift
done
[ "$notarize" = 1 ] || dw_die "a release is notarized: pass --notarize (see --help)"
dw_require_signing_identity
dw_require_main
if [ "$updates" = 1 ]; then
    dw_require_updates
else
    unset DEWARPER_UPDATE_PUBLIC_KEY DEWARPER_UPDATE_REPOSITORY
fi
cd "$DW_SRC"
if [ ! -f "$DW_SRC/.release-source.json" ] && [ "$allow_uncommitted" = 0 ] && [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    dw_die "tracked files have uncommitted changes: a release is built from a commit (or --allow-uncommitted)"
fi
if [ "${DW_DRY_RUN:-0}" != 1 ] && [ ! -f "$DW_SRC/.release-source.json" ]; then
    exec python3 "$DW_SRC/scripts/release_snapshot.py" "${release_arguments[@]}"
fi
logs=$DW_BUILD_ROOT/release/$DW_VERSION
[ "${DW_DRY_RUN:-0}" = 1 ] || mkdir -p "$logs"
stage=$DW_BUILD_ROOT/packages/macos-universal-$(date +%Y%m%d-%H%M%S)
printf 'Release %s from %s; logs in %s\n' "$DW_VERSION" "$DW_SRC" "$logs"

failed=()
step() {
    local name=$1
    shift
    printf '%s %s ...\n' "$(date '+%F %T')" "$name"
    if [ "${DW_DRY_RUN:-0}" = 1 ]; then
        case "$1" in "$DW_SRC"/scripts/*) "$@" ;; *) dw_run "$@" ;; esac
    elif "$@" > "$logs/$name.log" 2>&1; then
        printf '%s %s done\n' "$(date '+%F %T')" "$name"
    else
        printf '%s %s FAILED (%s)\n' "$(date '+%F %T')" "$name" "$logs/$name.log"
        failed+=("$name")
        return 1
    fi
}

release_macos() {
    local macos=0
    export DEWARPER_MACOS_STAGE=$stage
    step macos "$DW_SRC/scripts/release-macos.sh" --notarize || macos=1
    if [ "$macos" = 0 ]; then
        step macos-verify python3 packaging/macos/verify.py "$stage/universal" \
            --architectures arm64 x86_64 --work "$logs/macos-verify-$(date +%H%M%S)" || true
    fi
}

[ "$macos_first" = 0 ] || release_macos
step windows "$DW_SRC/scripts/release-windows.sh" "${windows_args[@]}" || true
[ "$macos_first" = 1 ] || release_macos
dw_say "verify complete release"
if [ "${DW_DRY_RUN:-0}" = 1 ]; then
    dw_run python3 packaging/finalize-dist.py --verify
else
    if [ ${#failed[@]} -eq 0 ]; then
        python3 scripts/release_snapshot.py --verify || failed+=(source-verification)
    fi
    if [ ${#failed[@]} -eq 0 ]; then
        python3 packaging/finalize-dist.py --seal --receipt "$logs/release.json" \
            | tee "$logs/finalize-verification.log" || failed+=(release-verification)
    fi
fi
if [ ${#failed[@]} -gt 0 ]; then
    printf '\nFAILED: %s (logs in %s)\n' "${failed[*]}" "$logs" >&2
    exit 1
fi
printf '\nRelease %s verified in %s/dist; promotion is a separate step.\n' "$DW_VERSION" "$DW_SRC"
