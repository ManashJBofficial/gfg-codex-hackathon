"""Current-user Windows DPAPI provides encrypted storage for provider keys."""
import ctypes
import os
from pathlib import Path
import re

from .config import ConfigurationError, DATA_ROOT


def supported():
    return os.name == "nt"


def credential_path(identifier):
    if not re.fullmatch(r"[0-9a-f]{32}", identifier):
        raise ConfigurationError("The saved provider credential identifier is invalid.")
    return DATA_ROOT / "credentials" / f"{identifier}.dpapi"


def protect(data, *, decrypt=False):
    if not supported():
        raise ConfigurationError("Use an environment key on this platform. Secure app-managed keys require Windows.")
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("value", ctypes.POINTER(ctypes.c_ubyte))]

    buffer = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    source, result = Blob(len(data), buffer), Blob()
    crypt = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    fn = crypt.CryptUnprotectData if decrypt else crypt.CryptProtectData
    fn.argtypes = [ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                   ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob)]
    fn.restype = wintypes.BOOL
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p
    try:
        if not fn(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(result)):
            raise ConfigurationError("Windows could not access the saved credential for this user.")
        return ctypes.string_at(result.value, result.length)
    finally:
        ctypes.memset(buffer, 0, len(data))
        if result.value:
            if decrypt:
                ctypes.memset(result.value, 0, result.length)
            kernel.LocalFree(result.value)


def save(identifier, secret):
    encrypted = protect(secret.encode("utf-8"))
    path = credential_path(identifier)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    try:
        with temporary.open("xb") as file:
            file.write(encrypted)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read(identifier):
    try:
        return protect(credential_path(identifier).read_bytes(), decrypt=True).decode("utf-8")
    except (OSError, ValueError):
        raise ConfigurationError("The secure provider credential is unavailable. Replace it in Settings.") from None


def remove(identifier):
    if identifier:
        credential_path(identifier).unlink(missing_ok=True)
