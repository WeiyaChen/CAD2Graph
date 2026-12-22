#!/bin/sh
# Install in <runtime>/bin/vfs_python. Forward all Python arguments unchanged.
vfs_launcher_dir="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$vfs_launcher_dir/../envs/cad2graph-vfs-v2/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$vfs_launcher_dir/../envs/cad2graph-vfs-v2/bin/python" "$@"
