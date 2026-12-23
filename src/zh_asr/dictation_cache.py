"""Windows-only verified weight fingerprints for the desktop listener."""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path


def _protect(data: bytes, *, read=False) -> bytes:
    """Bind the cached verification to the Windows account with DPAPI."""
    class Blob(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("data", ctypes.c_void_p)]

    buffer = ctypes.create_string_buffer(data)
    source, result = Blob(len(data), ctypes.addressof(buffer)), Blob()
    api = ctypes.windll.crypt32
    operation = api.CryptUnprotectData if read else api.CryptProtectData
    if not operation(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(result)):
        raise ctypes.WinError()
    try:
        return ctypes.string_at(result.data, result.size)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(result.data))


def _fingerprint(path: Path, contract: str) -> bytes:
    import msvcrt

    with path.open("rb") as stream:
        stat = os.fstat(stream.fileno())
        handle = ctypes.c_void_p(msvcrt.get_osfhandle(stream.fileno()))
        # FILE_BASIC_INFO.ChangeTime also changes when LastWriteTime is restored.
        basic = (ctypes.c_int64 * 5)()
        if not ctypes.windll.kernel32.GetFileInformationByHandleEx(
                handle, 0, ctypes.byref(basic), ctypes.sizeof(basic)):
            raise ctypes.WinError()
        if not stat.st_ino or not basic[3]:
            raise OSError("File change identity unavailable")
        fields = (str(path), stat.st_dev, stat.st_ino, stat.st_size,
                  stat.st_mtime_ns, basic[3], contract)
        return hashlib.sha256(repr(fields).encode()).digest()


def verify_weight(path: Path, expected: str, cache_dir: Path, config: str, hash_file) -> str:
    """Only cache successful comparisons. Any cache failure costs a full read."""
    cache = cache_dir / (path.name + ".verified")
    contract = expected + config
    try:
        stamp = _fingerprint(path, contract)
    except OSError:
        return hash_file(path)
    try:
        if _protect(cache.read_bytes(), read=True) == stamp:
            return expected
    except OSError:
        pass
    actual = hash_file(path)
    if actual == expected:
        try:
            if stamp != _fingerprint(path, contract):
                raise RuntimeError(f"Model file changed during verification: {path.name}")
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(_protect(stamp))
        except OSError:
            pass
    return actual
