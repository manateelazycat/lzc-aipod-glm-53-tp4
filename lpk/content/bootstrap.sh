#!/bin/sh
set -eu
export SSL_CERT_FILE=/lzcapp/pkg/content/ca-certificates.crt
# This exception fetches only the frozen control plane. Models, inference
# images and runtime caches are always downloaded by Host Aria2.
. /lzcapp/pkg/content/control-lock.env
[ "${CONTROL_RELEASE_READY:-false}" = true ] || {
  echo 'Control-plane publication has not passed both public source gates' >&2
  exit 2
}
case "$(uname -m)" in
  x86_64) arch=amd64 ;;
  aarch64) arch=arm64 ;;
  *) echo 'Unsupported control-plane architecture' >&2; exit 2 ;;
esac
case "$arch" in
  amd64) size=$CONTROL_AMD64_SIZE; sha=$CONTROL_AMD64_SHA256; bin_size=$CONTROL_AMD64_BINARY_SIZE; bin_sha=$CONTROL_AMD64_BINARY_SHA256; ms=$CONTROL_AMD64_MODELSCOPE; hf=$CONTROL_AMD64_HUGGINGFACE ;;
  arm64) size=$CONTROL_ARM64_SIZE; sha=$CONTROL_ARM64_SHA256; bin_size=$CONTROL_ARM64_BINARY_SIZE; bin_sha=$CONTROL_ARM64_BINARY_SHA256; ms=$CONTROL_ARM64_MODELSCOPE; hf=$CONTROL_ARM64_HUGGINGFACE ;;
esac
state=${LZC_AGENT_DATA_DIR:-/lzcapp/var/glm-53-exlr8-k4-tp4}
destination=$state/control/$sha
mkdir -p "$state/control"
verify_archive() {
  [ "$(wc -c < "$1" | tr -d ' ')" = "$size" ] &&
  [ "$(sha256sum "$1" | cut -d ' ' -f 1)" = "$sha" ]
}
verify_binary() {
  [ -x "$1/bin/controller" ] &&
  [ "$(wc -c < "$1/bin/controller" | tr -d ' ')" = "$bin_size" ] &&
  [ "$(sha256sum "$1/bin/controller" | cut -d ' ' -f 1)" = "$bin_sha" ]
}
if [ ! -f "$destination/.verified" ] || ! verify_binary "$destination"; then
  temporary=$state/control/.install-$sha-$$
  mkdir "$temporary"
  cleanup() { rm -rf "$temporary"; }
  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  if [ "${CONTROL_PROVIDER:-modelscope}" = huggingface ]; then first=$hf; second=$ms; else first=$ms; second=$hf; fi
  succeeded=false
  for source in "$first" "$second"; do
    case "$source" in https://huggingface.co/*|https://modelscope.cn/*) ;; *) exit 2 ;; esac
    if wget -q -T 180 -O "$temporary/control.tar.gz" "$source" && verify_archive "$temporary/control.tar.gz"; then
      succeeded=true
      break
    fi
    rm -f "$temporary/control.tar.gz"
    echo 'Frozen control source failed verification; trying the other pinned source' >&2
  done
  [ "$succeeded" = true ] || { echo 'Both frozen control sources failed' >&2; exit 1; }
  tar -tzf "$temporary/control.tar.gz" > "$temporary/paths"
  if grep -Eq '(^/|(^|/)\.\.(/|$))' "$temporary/paths"; then exit 2; fi
  mkdir "$temporary/unpacked"
  tar -xzf "$temporary/control.tar.gz" -C "$temporary/unpacked"
  verify_binary "$temporary/unpacked"
  printf '%s\n' "$sha" > "$temporary/unpacked/.verified"
  if [ -e "$destination" ]; then
    mv "$destination" "$destination.failed-$$"
  fi
  mv "$temporary/unpacked" "$destination"
  cleanup
  trap - EXIT
fi
verify_binary "$destination" || { echo 'Frozen control binary failed verification' >&2; exit 1; }
export SSL_CERT_FILE=/lzcapp/pkg/content/ca-certificates.crt
exec "$destination/bin/controller"
