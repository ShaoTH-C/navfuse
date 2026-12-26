#!/usr/bin/env bash
# release wheel without the paths of this machine: tools/wheel.sh [FOLDER]
set -e
cd "$(dirname "$0")/.."
python=${PY:-python}
cargo=${CARGO_HOME:-$HOME/.cargo}
[[ $OSTYPE == msys* ]] && cargo=$(cygpath -w "$cargo")
# not RUSTFLAGS, that one splits at spaces
export CARGO_ENCODED_RUSTFLAGS="--remap-path-prefix=$cargo=cargo"
"$python" -m maturin build --release -i "$python" --out "${1:-dist}"
