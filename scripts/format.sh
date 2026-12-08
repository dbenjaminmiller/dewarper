#!/usr/bin/env bash
set -euo pipefail

major=23
root=$(cd "$(dirname "$0")/.." && pwd)

check=0
files=()
while [ $# -gt 0 ]; do
    case "$1" in
        --check) check=1 ;;
        -h | --help)
            echo 'usage: format.sh [--check | FILE...]'
            exit 0
            ;;
        -*)
            printf 'error: unknown argument %s (see --help)\n' "$1" >&2
            exit 2
            ;;
        /*) files+=("$1") ;;
        *) files+=("$PWD/$1") ;;
    esac
    shift
done

formatter=""
for candidate in "${CLANG_FORMAT:-}" /opt/homebrew/opt/clang-format/bin/clang-format \
    "clang-format-$major" clang-format; do
    [ -n "$candidate" ] && command -v "$candidate" > /dev/null 2>&1 || continue
    case "$("$candidate" --version 2> /dev/null || true)" in
        *"version $major."*)
            formatter=$(command -v "$candidate")
            break
            ;;
    esac
done
if [ -z "$formatter" ]; then
    if [ "$check" = 1 ]; then
        echo "SKIP: clang-format $major is not installed (brew install clang-format)"
        exit 77
    fi
    printf 'error: clang-format %s is not installed (brew install clang-format)\n' "$major" >&2
    exit 1
fi

cd "$root"
if [ ${#files[@]} -eq 0 ]; then
    if git rev-parse --is-inside-work-tree > /dev/null 2>&1; then
        while IFS= read -r file; do files+=("$file"); done < <(
            git ls-files -- 'src/*.cpp' 'src/*.hpp' 'src/*.h' 'src/*.mm' 'include/*.hpp' \
                'tests/*.cpp' 'tests/*.hpp' 'tests/*.h' 'tests/*.mm')
    else
        while IFS= read -r file; do files+=("$file"); done < <(
            find src include tests -type f \( -name '*.cpp' -o -name '*.hpp' -o -name '*.h' \
                -o -name '*.mm' \) | sort)
    fi
fi

if [ "$check" = 0 ]; then
    "$formatter" --style=file -i "${files[@]}"
    exit 0
fi
unformatted=0
for file in "${files[@]}"; do
    if ! "$formatter" --style=file "$file" | cmp -s - "$file"; then
        printf '%s\n' "$file"
        unformatted=$((unformatted + 1))
    fi
done
if [ "$unformatted" -gt 0 ]; then
    printf '%d of %d sources need formatting: scripts/format.sh\n' "$unformatted" "${#files[@]}"
    exit 1
fi
printf 'All %d sources are formatted (clang-format %s)\n' "${#files[@]}" "$major"
