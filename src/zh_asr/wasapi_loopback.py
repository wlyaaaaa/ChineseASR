"""Shared-mode WASAPI capture on the default render endpoint, never a microphone."""
from contextlib import ExitStack, contextmanager
import ctypes as c
from ctypes import byref, c_uint, c_void_p
from uuid import UUID

import numpy as np


def _iid(value):
    return (c.c_byte * 16).from_buffer_copy(UUID(value).bytes_le)


def _call(obj, slot, *args):
    # COM vtables in mmdeviceapi.h, audioclient.h and endpointvolume.h.
    address = c.cast(obj, c.POINTER(c.POINTER(c_void_p)))[0][slot]
    types = [c.c_int64 if isinstance(a, c.c_int64) else c_uint if isinstance(a, int)
             else c_void_p for a in args]
    result = c.WINFUNCTYPE(c.c_long, c_void_p, *types)(address)(obj, *args)
    if result < 0:
        raise c.WinError(result)
    return result


def _default(devices, stack):
    device, name = c_void_p(), c.c_wchar_p()
    _call(devices, 4, 0, 0, byref(device))  # GetDefaultAudioEndpoint(eRender, eConsole)
    stack.callback(_call, device, 2)
    _call(device, 5, byref(name))
    stack.callback(c.windll.ole32.CoTaskMemFree, name)
    return device, name.value


@contextmanager
def loopback():
    ole = c.oledll.ole32
    with ExitStack() as stack:
        ole.CoInitializeEx(None, 0)
        stack.callback(c.windll.ole32.CoUninitialize)
        devices, client, volume, capture = (c_void_p() for _ in range(4))
        ole.CoCreateInstance(_iid("BCDE0395-E52F-467C-8E3D-C4579291692E"), None, 1,
                             _iid("A95664D2-9614-4F35-A746-DE8DB63617E6"), byref(devices))
        stack.callback(_call, devices, 2)
        device, endpoint = _default(devices, stack)
        for interface, iid in ((client, "1CB9AD4C-DBFA-4C32-B178-C2F568A703B2"),
                               (volume, "5CDF2C82-841E-4546-9722-0CF74078229A")):
            _call(device, 3, _iid(iid), 23, None, byref(interface))
            stack.callback(_call, interface, 2)
        fmt = c_void_p()
        _call(client, 8, byref(fmt))  # GetMixFormat (WAVEFORMATEX / EXTENSIBLE)
        stack.callback(c.windll.ole32.CoTaskMemFree, fmt)
        wave = c.cast(fmt, c.POINTER(c.c_ushort))
        channels, rate = wave[1], c_uint.from_address(fmt.value + 4).value
        tag = wave[12] if wave[0] == 0xFFFE else wave[0]
        if (tag, wave[7]) != (3, 32):
            raise OSError("Expected the shared audio engine's float32 mix")
        _call(client, 3, 0, 0x20000, c.c_int64(2_000_000), c.c_int64(0), fmt, None)
        _call(client, 14, _iid("C8ADBD64-E71E-48A0-A4DE-185C395CD317"), byref(capture))
        stack.callback(_call, capture, 2)
        _call(client, 10)  # Start
        stack.callback(_call, client, 11)  # Stop before releasing the interfaces

        def changed():
            with ExitStack() as check:
                return _default(devices, check)[1] != endpoint

        def read():
            data, frames, flags, mute = c_void_p(), c_uint(), c_uint(), c_uint()
            if _call(capture, 3, byref(data), byref(frames), byref(flags), None, None):
                return None  # AUDCLNT_S_BUFFER_EMPTY
            try:
                _call(volume, 15, byref(mute))
                if flags.value & 2 or mute.value:
                    return np.zeros(frames.value, dtype=np.float32)
                raw = (c.c_float * (frames.value * channels)).from_address(data.value)
                return np.ctypeslib.as_array(raw).reshape(-1, channels).mean(axis=1)
            finally:
                _call(capture, 4, frames.value)

        yield endpoint, rate, channels, read, changed
