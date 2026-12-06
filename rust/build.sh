#!/usr/bin/env bash
# Build small static Linux binaries (for Daytona) and a wasm module.
#
#   ./build.sh                 # optimised release profile (recommended)
#   PROFILE=small ./build.sh   # smallest binaries (slower)
#
# Outputs to ./dist:
#   splat-mesh-linux-x86_64
#   splat-mesh-linux-aarch64
#   splatmesh.wasm
set -euo pipefail
cd "$(dirname "$0")"

# Homebrew's rustc can shadow the rustup toolchain (which carries the musl std).
if [ -x "$HOME/.cargo/bin/rustc" ]; then
  export PATH="$HOME/.cargo/bin:$PATH"
fi

PROFILE="${PROFILE:-release}"
OUT_DIR="${OUT_DIR:-dist}"
TARGETS=(x86_64-unknown-linux-musl aarch64-unknown-linux-musl)
WASM_TARGET=wasm32-unknown-unknown

if command -v rustup >/dev/null 2>&1; then
  rustup target add "${TARGETS[@]}" "$WASM_TARGET" >/dev/null 2>&1 || true
fi

# On macOS, link the static musl targets with Rust's bundled LLD.
MUSL_FLAGS=""
if [ "$(uname -s)" = "Darwin" ]; then
  SYSROOT="$(rustc --print sysroot)"
  RUST_LLD="$(find "$SYSROOT" -name rust-lld | head -1)"
  if [ -n "$RUST_LLD" ]; then
    MUSL_FLAGS="-C linker-flavor=ld.lld -C linker=$RUST_LLD"
  fi
fi

mkdir -p "$OUT_DIR"

for target in "${TARGETS[@]}"; do
  echo "== building $target ($PROFILE)"
  if [ -n "$MUSL_FLAGS" ]; then
    RUSTFLAGS="$MUSL_FLAGS" cargo build --profile "$PROFILE" --target "$target"
  else
    cargo build --profile "$PROFILE" --target "$target"
  fi
done

echo "== building $WASM_TARGET ($PROFILE)"
cargo build -p splatmesh-wasm --profile "$PROFILE" --target "$WASM_TARGET"

for target in "${TARGETS[@]}"; do
  case "$target" in
    x86_64-*) arch=x86_64 ;;
    aarch64-*) arch=aarch64 ;;
    *) arch="$target" ;;
  esac
  cp "target/$target/$PROFILE/splat-mesh" "$OUT_DIR/splat-mesh-linux-$arch"
done
cp "target/$WASM_TARGET/$PROFILE/splatmesh_wasm.wasm" "$OUT_DIR/splatmesh.wasm"

if command -v python3 >/dev/null 2>&1 && command -v wasm-bindgen >/dev/null 2>&1; then
  echo "== building offline browser demo"
  python3 tools/make_browser_demo.py \
    --wasm "target/$WASM_TARGET/$PROFILE/splatmesh_wasm.wasm" \
    --out "$OUT_DIR/browser/index.html" \
    || echo "warning: could not build browser demo"
else
  echo "note: install wasm-bindgen-cli to also build dist/browser/index.html"
fi

echo "== artifacts in $OUT_DIR"
ls -lh "$OUT_DIR"
