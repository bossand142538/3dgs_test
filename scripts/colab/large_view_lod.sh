#!/usr/bin/env bash
# Build Spark's CPU-only RAD converter once on the Colab VM.
set -euo pipefail
destination=$1
mkdir -p "$(dirname "$destination")"
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
curl --retry 2 -fsSL https://codeload.github.com/sparkjsdev/spark/tar.gz/refs/tags/v2.4.0 -o "$stage/spark.tgz"
echo "1d9371ce10ac37ad5082839c362e29307d9545f338a7592c6972f9ca1ee326aa  $stage/spark.tgz" | sha256sum -c -
tar -xzf "$stage/spark.tgz" -C "$stage" spark-2.4.0/rust
if ! command -v cargo >/dev/null || ! rustc --version | python3 -c 'import sys; a=sys.stdin.read().split()[1].split("."); sys.exit(tuple(map(int,a[:2])) < (1,91))'; then
  # This is invoked only for Linux Colab GPU VMs.
  export RUSTUP_HOME=/content/splat-rustup CARGO_HOME=/content/splat-cargo
  export PATH="$CARGO_HOME/bin:$PATH"
  if ! command -v rustup >/dev/null; then
    root=https://static.rust-lang.org/rustup/archive/1.28.2/x86_64-unknown-linux-gnu
    curl -fsSL --retry 2 "$root/rustup-init" -o "$stage/rustup-init"
    curl -fsSL --retry 2 "$root/rustup-init.sha256" -o "$stage/checksum"
    echo "$(cut -d ' ' -f 1 "$stage/checksum")  $stage/rustup-init" | sha256sum -c -
    chmod +x "$stage/rustup-init"
    "$stage/rustup-init" -y --no-modify-path --profile minimal --default-toolchain 1.91.1
  else
    rustup toolchain install 1.91.1 --profile minimal
  fi
  export RUSTUP_TOOLCHAIN=1.91.1
fi
cargo build --release --locked --no-default-features --manifest-path "$stage/spark-2.4.0/rust/build-lod/Cargo.toml" -j 4
install -m 755 "$stage/spark-2.4.0/rust/target/release/build-lod" "${destination}.partial"
mv "${destination}.partial" "$destination"
