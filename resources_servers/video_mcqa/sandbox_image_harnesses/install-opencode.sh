#!/usr/bin/env bash
# Install the checksummed Linux x64 releases used by Gym's borrowed sandboxes.
set -Eeuo pipefail
context=${1:?build context}
root=/opt/harness-runtimes/opencode
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export PATH=/opt/harness-runtimes/node/bin:$PATH npm_config_cache=$work/npm
mkdir -p "$root" "$work/opencode"
install_release() {
    local version=$1 archive_sha=$2 binary_sha=$3 output=$4 dir=$root/$1
    curl -fsSL --retry 2 "https://github.com/anomalyco/opencode/releases/download/v$version/opencode-linux-x64-baseline.tar.gz" -o "$work/release.tar.gz"
    printf '%s  %s\n' "$archive_sha" "$work/release.tar.gz" | sha256sum -c -
    mkdir -p "$dir"
    tar --no-same-owner -xzf "$work/release.tar.gz" -C "$dir" opencode
    printf '%s  %s\n' "$binary_sha" "$dir/opencode" | sha256sum -c -
    test "$("$dir/opencode" --version)" = "$output"
}
install_release 1.19.6 8443113b3f3dfebf8b0fa91c4377e5519a62b9231732d9344a5df001e4a852b3 \
    aab0a58cd7fc5a1f17495b76c08e79989d331653d8b63156aca2f6e9e36d1173 1.19.6
install_release 2.3.2 563b5d663637226b6e3bb4bb6803281bc39b0d2cd88db06d674b6420aab009b0 \
    e6543f6e5c39c40971ba38afd1819ac852c29ac735b5a89065d3d148d47f27ad 'opencode v2.3.2'
cp "$context/opencode/package.json" "$context/opencode/package-lock.json" "$work/opencode/"
(cd "$work/opencode" && npm ci --ignore-scripts --no-audit --no-fund)
tar -C "$work/opencode" --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner \
    --mode=u+rwX,go+rX,go-w --hard-dereference --format=gnu -cf - package.json package-lock.json node_modules \
    | gzip -n -9 > "$root/1.19.6/plugin-dependencies.tar.gz"
mkdir -p "$root/2.3.2/video-tools"
install -m 644 "$context/opencode2/index.js" "$root/2.3.2/video-tools/index.js"
