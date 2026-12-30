#!/bin/sh
set -eu

if [ "$#" -ne 1 ] || [ -z "$1" ]; then
    echo "Usage: $0 <output-directory>" >&2
    exit 2
fi

mobile=$(cd "$(dirname "$0")/.." && pwd -P)
mkdir -p "$1"
output=$(cd "$1" && pwd -P)/LongTTS.xcframework
if [ -e "$output" ] || [ -L "$output" ]; then
    echo "Already exists: $output. Choose a new output directory." >&2
    exit 1
fi

build=$(mktemp -d "$(dirname "$output")/.long-tts.XXXXXXXX")
trap 'rm -rf "$build"' EXIT
export TMPDIR="$build"
mkdir "$build/Headers"
cp "$mobile/include/long_tts.h" "$build/Headers/"
cat > "$build/Headers/module.modulemap" <<'EOF'
module LongTTS {
    header "long_tts.h"
    export *
    link "c++"
    link "z"
}
EOF

build_slice() {
    sdk=$1
    target=$2
    dir="$build/$sdk"
    mkdir "$dir"
    xcrun --sdk "$sdk" clang++ -target "$target" -isysroot "$(xcrun --sdk "$sdk" --show-sdk-path)" \
        -std=c++17 -O3 -ffp-contract=fast -DNDEBUG -ffile-prefix-map="$mobile"=. \
        -I "$mobile/include" -c "$mobile/src/long_tts.cpp" -o "$dir/long_tts.o"
    xcrun --sdk "$sdk" libtool -static -D -o "$dir/libLongTTS.a" "$dir/long_tts.o"
}

build_slice iphoneos arm64-apple-ios15.0
build_slice iphonesimulator arm64-apple-ios15.0-simulator
xcrun xcodebuild -create-xcframework \
    -library "$build/iphoneos/libLongTTS.a" -headers "$build/Headers" \
    -library "$build/iphonesimulator/libLongTTS.a" -headers "$build/Headers" \
    -output "$build/LongTTS.xcframework"
mv "$build/LongTTS.xcframework" "$output"
echo "$output"
