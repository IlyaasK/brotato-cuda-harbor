#!/usr/bin/env bash
# Build standalone Brotato Fast WebAssembly demo (Emscripten + Raylib 5.5).
# Usage:
#   ./ocean/brotato_fast/web_build.sh [OUT_DIR]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PUF_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PUF_DIR"

OUT_DIR="${1:-$PUF_DIR/build/web/brotato_fast}"
mkdir -p "$OUT_DIR"

RAYLIB_NAME="raylib-5.5_webassembly"
if [ ! -d "$RAYLIB_NAME" ]; then
    echo "Downloading $RAYLIB_NAME..."
    curl -sL "https://github.com/raysan5/raylib/releases/download/5.5/${RAYLIB_NAME}.zip" -o "${RAYLIB_NAME}.zip"
    unzip -q "${RAYLIB_NAME}.zip"
    rm -f "${RAYLIB_NAME}.zip"
fi

PRELOAD_ARGS=()
ASSET_DIR="${BROTATO_WEB_ASSETS:-$PUF_DIR/build/brotato_web_assets}"
if [ -d "$ASSET_DIR" ]; then
    echo "Preloading retail assets + policy from $ASSET_DIR..."
    PRELOAD_ARGS+=(--preload-file "$ASSET_DIR@resources/brotato_web")
else
    echo "Note: $ASSET_DIR not found; building vector-art fallback WASM."
fi

EMCC_BIN="$(command -v em++ || echo /usr/lib/emscripten/em++)"
nice -n 19 "$EMCC_BIN" \
    ocean/brotato_fast/brotato_fast_web.cpp \
    -o "$OUT_DIR/game.html" \
    -O3 -std=c++17 -Wall -Wno-unused-function \
    -I"$PUF_DIR/$RAYLIB_NAME/include" \
    -I"$PUF_DIR/ocean/brotato_fast" \
    -I"$PUF_DIR/ocean/brotato" \
    "$PUF_DIR/$RAYLIB_NAME/lib/libraylib.a" \
    -DPLATFORM_WEB -DGRAPHICS_API_OPENGL_ES3 \
    -sUSE_GLFW=3 -sUSE_WEBGL2=1 \
    -sFILESYSTEM=1 -sFORCE_FILESYSTEM=1 \
    -sINITIAL_MEMORY=134217728 -sALLOW_MEMORY_GROWTH=1 -sSTACK_SIZE=2097152 \
    -sEXPORTED_RUNTIME_METHODS='["ccall","cwrap"]' \
    --shell-file ocean/brotato_fast/web_shell.html \
    "${PRELOAD_ARGS[@]}"

sed -i 's/src="game\.js"/src="game.js?v=20261211heroes"/g' "$OUT_DIR/game.html"

ls -lh "$OUT_DIR"/game.*
echo "Built Brotato Fast WebAssembly demo -> $OUT_DIR/game.html"
