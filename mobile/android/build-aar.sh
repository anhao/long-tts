#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 || $1 != *.aar ]]; then
    echo "Usage: ANDROID_NDK_HOME=/path/to/ndk $0 output.aar [mobile-source-dir]" >&2
    exit 2
fi
ndk=${ANDROID_NDK_HOME:-${ANDROID_NDK_ROOT:-}}
if [[ ! -f "$ndk/build/cmake/android.toolchain.cmake" ]]; then
    echo "Set ANDROID_NDK_HOME to an Android NDK installation." >&2
    exit 2
fi

here=$(cd "$(dirname "$0")" && pwd -P)
mobile=$(cd "${2:-$here/..}" && pwd -P)
src="$mobile/android"
mkdir -p "$(dirname "$1")"
out=$(cd "$(dirname "$1")" && pwd -P)/$(basename "$1")
tmp=$(mktemp -d "$(dirname "$out")/.longtts.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
export TMPDIR="$tmp"
mkdir -p "$tmp/aar" "$tmp/classes"

cmake -S "$mobile" -B "$tmp/build" -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="$ndk/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-21 -DANDROID_STL=c++_static \
    -DCMAKE_BUILD_TYPE=Release
cmake --build "$tmp/build" --target longtts
cmake --install "$tmp/build" --strip --component longtts_aar --prefix "$tmp/aar"
test -s "$tmp/aar/jni/arm64-v8a/liblongtts.so"

javac --release 8 -encoding UTF-8 -d "$tmp/classes" \
    "$src/src/main/java/io/github/anhao/longtts/LongTts.java"
licenses="$tmp/classes/META-INF/long-tts"
mkdir -p "$licenses"
cp "$mobile/../"{NOTICE,Apache-2.0.txt,pypinyin-MIT.txt,pinyin-data-MIT.txt,phrase-pinyin-data-MIT.txt,web/LLVM-LICENSE.txt} "$licenses/"
jar cMf "$tmp/aar/classes.jar" -C "$tmp/classes" .
cp "$src/src/main/AndroidManifest.xml" "$src/proguard.txt" "$tmp/aar/"
: > "$tmp/aar/R.txt"
jar cMf "$tmp/library.aar" -C "$tmp/aar" .
mv "$tmp/library.aar" "$out"
echo "$out"
