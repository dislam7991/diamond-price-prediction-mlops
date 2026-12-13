#!/usr/bin/env bash
# Stage 10: install the pinned Terraform into a folder, checked against HashiCorp's SHA256 sums.
# Usage from diamond-mlops/: bash scripts/install_terraform.sh [folder]   (default ~/.local/bin)
# CI uses it too, so the laptop and the runner run the same Terraform build.
set -euo pipefail
version=1.16.5
target=${1:-$HOME/.local/bin}
case "$(uname -m)" in
    x86_64 | amd64) arch=amd64 ;;
    aarch64 | arm64) arch=arm64 ;;
    *) echo "Unsupported CPU: $(uname -m)" >&2; exit 2 ;;
esac
os=$(uname -s | tr '[:upper:]' '[:lower:]')
zip=terraform_${version}_${os}_${arch}.zip
base=https://releases.hashicorp.com/terraform/$version

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
curl -sSfL -o "$work/$zip" "$base/$zip"
curl -sSfL -o "$work/SHA256SUMS" "$base/terraform_${version}_SHA256SUMS"
# The sums file lists every platform; check only ours. A mismatch stops the install.
(cd "$work" && grep " $zip\$" SHA256SUMS | sha256sum -c -)
mkdir -p "$target"
python3 -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extract("terraform", sys.argv[2])' \
    "$work/$zip" "$target"
chmod +x "$target/terraform"
"$target/terraform" version | sed -n '1p'
case ":$PATH:" in
    *":$target:"*) ;;
    *) echo "Add $target to PATH, or call $target/terraform." >&2 ;;
esac
