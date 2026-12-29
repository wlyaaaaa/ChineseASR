"""Shared-mode WASAPI capture on the default render endpoint, never a microphone."""
from contextlib import ExitStack, contextmanager
import ctypes as c
from ctypes import byref, c_uint, c_void_p
from uuid import UUID

import numpy as np

RPC_E_CHANGED_MODE = -2147417850  # 0x80010106
WAVE_FORMAT_PCM = 1
WAVE_FORMAT_IEEE_FLOAT = 3
WAVE_FORMAT_EXTENSIBLE = 0xFFFE
SUPPORTED_MIX_FORMATS = ((WAVE_FORMAT_IEEE_FLOAT, 32), (WAVE_FORMAT_PCM, 16),
                         (WAVE_FORMAT_PCM, 24), (WAVE_FORMAT_PCM, 32))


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


def _init_com(stack):
    """Initialize COM MTA; tolerate pre-initialized STA without calling CoUninitialize."""
    init = c.windll.ole32.CoInitializeEx
    init.argtypes = (c_void_p, c_uint)
    init.restype = c.c_long
    hr = init(None, 0)
    if hr in (0, 1):
        stack.callback(c.windll.ole32.CoUninitialize)
    elif hr == RPC_E_CHANGED_MODE:
        return
    elif hr < 0:
        raise c.WinError(hr)


def decode_mix_samples(raw_bytes, frames, channels, tag, bits):
    """Convert shared-mode WASAPI mix packets (float32 / PCM16 / PCM24 / PCM32) to mono float32."""
    if frames <= 0:
        return np.empty(0, dtype=np.float32)
    if channels <= 0:
        raise ValueError(f"Invalid channel count: {channels}")
    fmt = (tag, bits)
    if fmt == (WAVE_FORMAT_IEEE_FLOAT, 32):
        samples = np.frombuffer(raw_bytes, dtype="<f4")
    elif fmt == (WAVE_FORMAT_PCM, 16):
        samples = np.frombuffer(raw_bytes, dtype="<i2").astype(np.float32) / 32768.0
    elif fmt == (WAVE_FORMAT_PCM, 24):
        triplets = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(-1, 3)
        padded = np.zeros((triplets.shape[0], 4), dtype=np.uint8)
        padded[:, 1:4] = triplets
        samples = padded.view("<i4").ravel().astype(np.float32) / 2147483648.0
    elif fmt == (WAVE_FORMAT_PCM, 32):
        samples = np.frombuffer(raw_bytes, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise OSError(f"Unsupported shared audio mix format: tag={tag}, bits={bits}")
    return np.ascontiguousarray(samples.reshape(frames, channels).mean(axis=1), dtype=np.float32)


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
        _init_com(stack)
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
        bits = wave[7]
        tag = wave[12] if wave[0] == WAVE_FORMAT_EXTENSIBLE else wave[0]
        if (tag, bits) not in SUPPORTED_MIX_FORMATS:
            raise OSError(f"Unsupported shared audio mix format: tag={tag}, bits={bits}")
        bytes_per_sample = bits // 8
        _call(client, 3, 0, 0x20000, c.c_int64(2_000_000), c.c_int64(0), fmt, None)
        _call(client, 14, _iid("C8ADBD64-E71E-48A0-A4DE-185C395CD317"), byref(capture))
        stack.callback(_call, capture, 2)
        _call(client, 10)  # Start
        stack.callback(_call, client, 11)  # Stop before releasing the interfaces

        def changed():
            with ExitStack() as check:
                return _default(devices, check)[1] != endpoint

        def is_muted():
            mute = c_uint()
            _call(volume, 15, byref(mute))
            return bool(mute.value)

        def read():
            data, frames, flags, mute = c_void_p(), c_uint(), c_uint(), c_uint()
            if _call(capture, 3, byref(data), byref(frames), byref(flags), None, None):
                return None  # AUDCLNT_S_BUFFER_EMPTY
            try:
                _call(volume, 15, byref(mute))
                if flags.value & 2 or mute.value:
                    return np.zeros(frames.value, dtype=np.float32)
                total_bytes = frames.value * channels * bytes_per_sample
                raw = (c.c_ubyte * total_bytes).from_address(data.value)
                return decode_mix_samples(raw, frames.value, channels, tag, bits)
            finally:
                _call(capture, 4, frames.value)

        read.is_muted = is_muted
        yield endpoint, rate, channels, read, changed
