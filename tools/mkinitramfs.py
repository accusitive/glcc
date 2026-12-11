#!/usr/bin/env python3
"""Pack a newc initramfs: fixed entries plus dev/console (5:1).

Usage: mkinitramfs.py OUT FILE:DEST:MODE [FILE:DEST:MODE ...]
MODE is octal, e.g. 755. DEST is the path inside the archive.
"""
import sys


def hdr(ino, mode, size, rmajor=0, rminor=0, namesize=0):
    vals = [ino, mode, 0, 0, 1, 0, size, 0, 0, rmajor, rminor, namesize, 0]
    return b"070701" + b"".join(b"%08x" % v for v in vals)


def entry(name, data, mode, ino, rmajor=0, rminor=0):
    out = hdr(ino, mode, len(data), rmajor, rminor, len(name) + 1)
    out += name.encode() + b"\0"
    while len(out) % 4:
        out += b"\0"
    out += data
    while len(out) % 4:
        out += b"\0"
    return out


def main():
    out_path = sys.argv[1]
    out = b""
    ino = 1
    made_dirs = set()
    for spec in sys.argv[2:]:
        src, dest, mode = spec.rsplit(":", 2)
        # Emit parent directory entries: the kernel initramfs unpacker
        # does not reliably create intermediate directories for nested
        # DESTs like kselftest/core/close_range_test.
        parts = dest.strip("/").split("/")[:-1]
        for i in range(len(parts)):
            parent = "/".join(parts[: i + 1])
            if parent not in made_dirs:
                out += entry(parent, b"", 0o040755, ino)
                ino += 1
                made_dirs.add(parent)
        with open(src, "rb") as f:
            data = f.read()
        out += entry(dest, data, 0o100000 | int(mode, 8), ino)
        ino += 1
    out += entry("dev", b"", 0o040755, ino)
    ino += 1
    out += entry("dev/console", b"", 0o020600, ino, rmajor=5, rminor=1)
    ino += 1
    out += entry("TRAILER!!!", b"", 0, ino)
    while len(out) % 512:
        out += b"\0"
    with open(out_path, "wb") as f:
        f.write(out)


if __name__ == "__main__":
    main()
