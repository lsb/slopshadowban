#!/bin/sh
# Build the wasm module and its JS bindings into web/pkg (ES module, `--target web`: loads in
# browsers and in Node via initSync).
set -e
cd "$(dirname "$0")/.."
# rustup was installed without touching the shell profile (RESEARCH_LOG step 0).
command -v cargo >/dev/null || . "$HOME/.cargo/env"
cargo build -p slopweb --release --target wasm32-unknown-unknown
wasm-bindgen --target web --out-dir web/pkg target/wasm32-unknown-unknown/release/slopweb.wasm
ls -l web/pkg/slopweb_bg.wasm
