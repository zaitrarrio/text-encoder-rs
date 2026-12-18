#!/bin/sh
# Collect every ELF dependency by its loader path, without copying the OS.
# cudarc loads libcublas by name. The host injects NVIDIA driver libraries.
set -eu
export LD_LIBRARY_PATH=/gpu:${LD_LIBRARY_PATH:-}
mkdir -p /rootfs/tmp /rootfs/models /rootfs/etc
chmod 1777 /rootfs/tmp
chown 10001:10001 /rootfs/models
for file in "$@"; do
    report=$(ldd "$file" 2>&1) || {
        case "$report" in
            *'not a dynamic executable'*|*'statically linked'*) continue ;;
            *) echo "$report" >&2; exit 1 ;;
        esac
    }
    case "$report" in *'not found'*) echo "$report" >&2; exit 1 ;; esac
    printf '%s\n' "$report" | awk '$2 == "=>" && $3 ~ /^\// { print $3 } $1 ~ /^\// { print $1 }' |
    while read -r so; do
        case "$so" in /gpu/*) continue ;; esac
        install -Dm755 "$so" "/rootfs$so"
    done
done
# Some driver components dlopen these at runtime.
for name in libdl.so.2 libpthread.so.0 librt.so.1 libm.so.6 libstdc++.so.6 libz.so.1; do
    lib=/lib/x86_64-linux-gnu/$name
    if [ -f "$lib" ] && [ ! -f "/rootfs/usr$lib" ]; then
        install -Dm755 "$lib" "/rootfs$lib"
    fi
done
printf 'hosts: files dns\n' > /rootfs/etc/nsswitch.conf
if [ -d /tools ]; then
    mkdir /rootfs/evidence
    cp /tools/weights /tools/curl /rootfs/evidence/
fi
