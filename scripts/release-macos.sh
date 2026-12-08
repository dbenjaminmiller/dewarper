#!/usr/bin/env bash
source "$(dirname "$0")/lib.sh"

mode=""
dependencies=0
dist=""
while [ $# -gt 0 ]; do
    case "$1" in
        --notarize) mode=notarize ;;
        --adhoc) mode=adhoc ;;
        --dependencies) dependencies=1 ;;
        --dist)
            [ $# -ge 2 ] || dw_die "--dist needs a folder"
            case "$2" in /*) dist=$2 ;; *) dist=$PWD/$2 ;; esac
            shift
            ;;
        -h | --help)
            dw_usage '--notarize | --adhoc [--dependencies] [--dist DIR]'
            exit 0
            ;;
        *) dw_die "unknown argument $1 (see --help)" ;;
    esac
    shift
done
[ -n "$mode" ] || dw_die "choose --notarize (a release) or --adhoc (a trial); see --help"
[ "$mode" = adhoc ] || dw_require_signing_identity
dw_require_main
dw_need python3 cmake ninja pkg-config xcrun codesign
cd "$DW_SRC"
if [ "$dependencies" = 0 ]; then
    for arch in arm64 x86_64; do
        [ -e "output/dependencies/macos-dist-$arch" ] ||
            dw_die "no SDK in output/dependencies/macos-dist-$arch: add --dependencies"
    done
fi
stage=${DEWARPER_MACOS_STAGE:-$DW_BUILD_ROOT/packages/macos-universal-$(date +%Y%m%d-%H%M%S)}
[ -n "$dist" ] || [ "$mode" = notarize ] || dist=$stage/archives
variables=("DEWARPER_BUILD_JOBS=${DEWARPER_BUILD_JOBS:-8}" "DEWARPER_MACOS_STAGE=$stage")
if [ -n "$dist" ]; then
    [ "${DW_DRY_RUN:-0}" = 1 ] || mkdir -p "$dist"
    variables+=("DEWARPER_MACOS_ARCHIVE_DIR=$dist")
fi
if [ "$dependencies" = 1 ]; then variables+=(DEWARPER_BUILD_DEPENDENCIES=1); fi
if [ "$mode" = notarize ]; then
    dw_say "Checking the notary profile $DW_NOTARY_PROFILE"
    dw_run xcrun notarytool history --keychain-profile "$DW_NOTARY_PROFILE" > /dev/null ||
        dw_die "the keychain profile $DW_NOTARY_PROFILE does not work: store it again with xcrun notarytool store-credentials $DW_NOTARY_PROFILE"
    variables+=("DEWARPER_NOTARY_PROFILE=$DW_NOTARY_PROFILE")
else
    variables+=(DEWARPER_SIGNING_IDENTITY= DEWARPER_NOTARY_PROFILE=)
fi
dw_say "Building macOS $DW_VERSION ($mode) in $stage"
dw_run env "${variables[@]}" bash packaging/macos/build-universal.sh
if [ "$mode" = notarize ]; then
    dw_run python3 packaging/appcast.py macos --dist "${dist:-$DW_SRC/dist}"
fi
printf '\nmacOS packages: %s\nStage: %s/universal\n' "${dist:-$DW_SRC/dist}" "$stage"
