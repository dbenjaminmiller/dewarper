#!/usr/bin/env bash
set -euo pipefail

build=/work/build
excluded="gpu-analysis|release-snapshot|build-scripts|linux-packages|windows-target|windows-package|i18n-strings|native-cli"
mkdir -p "$build/checks" "$build/Testing"
tar -C "$build/checks" --no-same-owner -xf -
useradd --create-home dewarper-test
chown -R dewarper-test: "$build/checks" "$build/Testing"
printf 'note: left out: %s\n' "${excluded//|/, }" >&2
results=$build/Testing/results.xml
rm -f "$results"
status=0
runuser -u dewarper-test -- xvfb-run --auto-servernum --server-args="-screen 0 1280x1024x24" \
    ctest --test-dir "$build" --output-on-failure --parallel "$JOBS" \
    --exclude-regex "^($excluded)\$" --output-junit "$results" || status=$?
if [ -f "$results" ]; then python3 "$(dirname "$0")/ctest-skipped.py" "$results"; fi
exit "$status"
