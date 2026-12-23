"""List the functions SONIQ's scripting DLL exports, to find the real names of calls the manual
does not list (saving or reading a scan's per-point waveforms, for one).

    .\\.venv\\Scripts\\python scripts\\soniq_exports.py
    .\\.venv\\Scripts\\python scripts\\soniq_exports.py --dll "C:\\Program Files (x86)\\Soniq\\SoniqClient64.dll"

Prints the names that look scan- or waveform-related and writes every name to
soniq_exports.txt beside this script's working folder. Reads the file only; loads nothing.
"""
from __future__ import annotations

import argparse
import re
import struct
from pathlib import Path

SEARCH = [Path(r"C:\Program Files (x86)\Soniq"), Path(r"C:\Program Files\Soniq"),
          Path(r"C:\Program Files (x86)\Onda"), Path(r"C:\Program Files\Onda")]
KEYWORDS = r"scan|wf|waveform|save|file|export|record|buffer|array"


def find_dll() -> Path:
    for root in SEARCH:
        if root.is_dir():
            hits = sorted(root.rglob("SoniqClient64.dll")) or sorted(root.rglob("SoniqClient*.dll"))
            if hits:
                return hits[0]
    raise SystemExit("SoniqClient64.dll not found under the SONIQ program folders; pass --dll")


def exports(path: Path) -> list[str]:
    """Names in a PE file's export table (32- or 64-bit)."""
    b = path.read_bytes()
    pe = struct.unpack_from("<I", b, 0x3C)[0]
    if b[pe:pe + 4] != b"PE\0\0":
        raise SystemExit(f"{path} is not a PE file")
    n_sec, opt_size = struct.unpack_from("<H", b, pe + 6)[0], struct.unpack_from("<H", b, pe + 20)[0]
    opt = pe + 24
    magic = struct.unpack_from("<H", b, opt)[0]
    dirs = opt + (112 if magic == 0x20B else 96)
    exp_rva = struct.unpack_from("<I", b, dirs)[0]
    if not exp_rva:
        return []
    secs = []
    for i in range(n_sec):
        s = opt + opt_size + 40 * i
        vsize, va, rsize, raw = struct.unpack_from("<IIII", b, s + 8)
        secs.append((va, max(vsize, rsize), raw))

    def off(rva: int) -> int:
        for va, size, raw in secs:
            if va <= rva < va + size:
                return rva - va + raw
        raise ValueError(f"RVA {rva:#x} outside every section")

    e = off(exp_rva)
    n_names, _, names_rva = struct.unpack_from("<III", b, e + 24)
    out = []
    for i in range(n_names):
        p = off(struct.unpack_from("<I", b, off(names_rva) + 4 * i)[0])
        out.append(b[p:b.index(b"\0", p)].decode("ascii", "replace"))
    return sorted(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dll", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("soniq_exports.txt"))
    a = ap.parse_args()
    dll = a.dll or find_dll()
    names = exports(dll)
    a.out.write_text("\n".join(names) + "\n", encoding="utf-8")
    hits = [n for n in names if re.search(KEYWORDS, n, re.I)]
    print(f"{dll}: {len(names)} exported functions; all written to {a.out.resolve()}")
    print(f"{len(hits)} look scan- or waveform-related:")
    for n in hits:
        print("  " + n)


if __name__ == "__main__":
    main()
