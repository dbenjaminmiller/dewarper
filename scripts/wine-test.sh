#!/usr/bin/env bash
source "$(dirname "$0")/lib.sh"

[ $# -ge 2 ] || {
    echo "usage: scripts/wine-test.sh PREFIX --start | --stop | PROGRAM [ARGUMENT...]" >&2
    exit 2
}
dw_wine_environment "$1"
export MVK_CONFIG_LOG_LEVEL=1
server=$(realpath "$(command -v wineserver)")
shift
case "$1" in
    --start)
        dw_wine_prefix "$WINEPREFIX"
        "$server" --persistent >> "$WINEPREFIX/wine.log" 2>&1
        ;;
    --stop) "$server" --kill ;;
    *)
        program=$1
        shift
        arguments=()
        for argument in "$@"; do
            case "$argument" in /*) argument=Z:$argument ;; esac
            arguments+=("$argument")
        done
        output=$(mktemp -t dewarper-wine-test)
        status=0
        wine "$program" ${arguments[@]+"${arguments[@]}"} > "$output" 2>&1 < /dev/null || status=$?
        cat "$output"
        rm -f "$output"
        exit "$status"
        ;;
esac
