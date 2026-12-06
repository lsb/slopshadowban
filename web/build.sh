#!/bin/sh
# Build the wasm module and its JS bindings into web/pkg (ES module, `--target web`: loads in
# browsers and in Node via initSync).
# The function-name section (a quarter of the module) is dropped; for named stacks in a
# profiler, build with NAMES=1.
set -e
cd "$(dirname "$0")/.."
# rustup was installed without touching the shell profile (RESEARCH_LOG step 0).
command -v cargo >/dev/null || . "$HOME/.cargo/env"
cargo build -p slopweb --release --target wasm32-unknown-unknown
strip="--remove-name-section --remove-producers-section"
[ -n "$NAMES" ] && strip=""
wasm-bindgen --target web $strip --out-dir web/pkg target/wasm32-unknown-unknown/release/slopweb.wasm
ls -l web/pkg/slopweb_bg.wasm
