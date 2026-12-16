"""Single-stream complete-page Ogg/Opus encoder and muxer matching Purin's strict validator."""

from __future__ import annotations

import ctypes
import ctypes.util
import math
import secrets
import struct
from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

SAMPLE_RATE = 16000
CHANNELS = 1
FRAME_SAMPLES_20MS = 320  # 20 ms @ 16 kHz
GRANULE_PER_SAMPLE = 3  # 48 kHz Ogg Opus granule rate / 16 kHz input rate
VENDOR_BYTES = b"purin-maixcam"


def _build_ogg_crc_table() -> tuple[int, ...]:
    entries: list[int] = []
    for value in range(256):
        reg = value << 24
        for _ in range(8):
            reg = ((reg << 1) ^ (0x04C11DB7 if (reg & 0x80000000) else 0)) & 0xFFFFFFFF
        entries.append(reg)
    return tuple(entries)


_OGG_CRC = _build_ogg_crc_table()


def ogg_crc32(page: bytes | bytearray | memoryview) -> int:
    crc = 0
    table = _OGG_CRC
    for byte in page:
        crc = ((crc << 8) & 0xFFFFFFFF) ^ table[(crc >> 24) ^ byte]
    return crc


def _packet_lacing(length: int) -> bytes:
    if length <= 0:
        raise ValueError("Opus packet must not be empty")
    full, rem = divmod(length, 255)
    # Note: even when length is an exact multiple of 255, Ogg terminates the packet with a 0 lace.
    return (b"\xff" * full) + bytes((rem,))


class OggOpusMuxer:
    """Mux raw Opus frames into complete-packet Ogg pages compatible with Purin audio.py."""

    def __init__(
        self,
        *,
        pre_skip: int = 312,
        input_sample_rate: int = SAMPLE_RATE,
        serial: int | None = None,
    ) -> None:
        if input_sample_rate != SAMPLE_RATE:
            raise ValueError("Purin audio perception requires 16000 Hz mono Opus")
        if not 0 <= pre_skip <= 0xFFFF:
            raise ValueError("Invalid Opus pre_skip")
        self.pre_skip = pre_skip
        self.serial = (
            serial if serial is not None else int.from_bytes(secrets.token_bytes(4), "little")
        ) & 0xFFFFFFFF
        self._page_seq = 0
        self._out = bytearray()
        self._last_granule = 0
        self._finished = False

        # Page 0: BOS OpusHead (19 bytes, standalone page)
        head = struct.pack(
            "<8sBBHIhB",
            b"OpusHead",
            1,
            CHANNELS,
            self.pre_skip,
            input_sample_rate,
            0,
            0,
        )
        self._emit_page(flags=2, granule=0, packets=[head])

        # Page 1: OpusTags (standalone page)
        tags = (
            b"OpusTags" + struct.pack("<I", len(VENDOR_BYTES)) + VENDOR_BYTES + struct.pack("<I", 0)
        )
        self._emit_page(flags=0, granule=0, packets=[tags])

    def _emit_page(self, *, flags: int, granule: int, packets: Sequence[bytes]) -> None:
        if not packets:
            raise ValueError("Ogg page must contain at least one complete packet")
        if granule < self._last_granule:
            raise ValueError("Ogg granule positions must be monotonically non-decreasing")
        lacing_parts = [_packet_lacing(len(pkt)) for pkt in packets]
        lacing = b"".join(lacing_parts)
        if len(lacing) > 255 or lacing[-1] == 255:
            raise ValueError("Ogg page exceeds 255 segments or ends mid-packet")
        body = b"".join(packets)
        header = struct.pack(
            "<4sBBQIIIB",
            b"OggS",
            0,
            flags,
            granule,
            self.serial,
            self._page_seq,
            0,
            len(lacing),
        )
        page = bytearray(header + lacing + body)
        crc = ogg_crc32(page)
        struct.pack_into("<I", page, 22, crc)
        self._out.extend(page)
        self._page_seq += 1
        self._last_granule = granule

    def mux_packets(
        self,
        packets: Sequence[tuple[bytes, int]],
        *,
        total_input_samples: int,
    ) -> bytes:
        """Write encoded (packet_bytes, samples_48k) pairs and finalize EOS page."""
        if self._finished:
            raise RuntimeError("Muxer already finalized")
        if total_input_samples <= 0 or not packets:
            raise ValueError("At least one audio sample and packet are required")

        final_granule = self.pre_skip + total_input_samples * GRANULE_PER_SAMPLE
        buffered_packets: list[bytes] = []
        buffered_segments = 0
        running_granule = 0

        total_pkts = len(packets)
        for idx, (pkt, step_48k) in enumerate(packets):
            if not pkt:
                raise ValueError("Empty Opus audio packet")
            laces = len(_packet_lacing(len(pkt)))
            is_last = idx == total_pkts - 1
            # Flush intermediate page if segment table would overflow OR exceed ~40 packets,
            # while always keeping at least the final packet for the EOS page.
            if buffered_packets and (
                buffered_segments + laces > 240 or len(buffered_packets) >= 40
            ):
                page_granule = min(running_granule, final_granule)
                self._emit_page(flags=0, granule=page_granule, packets=buffered_packets)
                buffered_packets = []
                buffered_segments = 0
            buffered_packets.append(pkt)
            buffered_segments += laces
            running_granule += step_48k
            if is_last:
                if running_granule < final_granule:
                    raise ValueError(
                        f"Encoded Opus duration ({running_granule}) is shorter than "
                        f"required final granule ({final_granule})"
                    )
                self._emit_page(flags=4, granule=final_granule, packets=buffered_packets)

        self._finished = True
        return bytes(self._out)


class OpusPacketEncoder(Protocol):
    @property
    def pre_skip(self) -> int: ...

    def encode_20ms(self, pcm_320_int16: bytes) -> bytes: ...


_OPUS_APPLICATION_VOIP = 2048
_OPUS_SET_BITRATE_REQUEST = 4002
_OPUS_GET_LOOKAHEAD_REQUEST = 4027


class LibOpusCtypesEncoder:
    """Direct ctypes wrapper around system libopus.so.0 / opus.dll (tiny RAM footprint)."""

    def __init__(self, bitrate: int = 24000) -> None:
        self._state: int | None = None
        lib = self._load_library()
        if lib is None:
            raise OSError("libopus shared library not found")
        self._lib = lib
        self._lib.opus_encoder_create.argtypes = [
            ctypes.c_int32,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        self._lib.opus_encoder_create.restype = ctypes.c_void_p
        self._lib.opus_encoder_destroy.argtypes = [ctypes.c_void_p]
        self._lib.opus_encoder_destroy.restype = None
        self._lib.opus_encode.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int16),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int32,
        ]
        self._lib.opus_encode.restype = ctypes.c_int32

        err = ctypes.c_int(0)
        state = self._lib.opus_encoder_create(
            SAMPLE_RATE, CHANNELS, _OPUS_APPLICATION_VOIP, ctypes.byref(err)
        )
        if not state or err.value != 0:
            raise RuntimeError(f"opus_encoder_create failed with code {err.value}")
        self._state = state

        try:
            self._lib.opus_encoder_ctl(
                ctypes.c_void_p(state),
                ctypes.c_int(_OPUS_SET_BITRATE_REQUEST),
                ctypes.c_int32(bitrate),
            )
            lookahead = ctypes.c_int32(0)
            rc = self._lib.opus_encoder_ctl(
                ctypes.c_void_p(state),
                ctypes.c_int(_OPUS_GET_LOOKAHEAD_REQUEST),
                ctypes.byref(lookahead),
            )
            # Lookahead is returned at encoder sample rate (16 kHz); convert to 48 kHz granules.
            self._pre_skip = int(lookahead.value) * GRANULE_PER_SAMPLE if rc == 0 else 312
        except Exception:
            self._pre_skip = 312

        self._out_buf = (ctypes.c_uint8 * 1275)()

    @staticmethod
    def _load_library() -> ctypes.CDLL | None:
        candidates = [
            ctypes.util.find_library("opus"),
            "libopus.so.0",
            "libopus.so",
            "opus.dll",
            "libopus-0.dll",
        ]
        for name in candidates:
            if not name:
                continue
            try:
                return ctypes.CDLL(name)
            except OSError:
                continue
        return None

    @property
    def pre_skip(self) -> int:
        return self._pre_skip

    def encode_20ms(self, pcm_320_int16: bytes) -> bytes:
        if self._state is None:
            raise RuntimeError("Encoder closed")
        if len(pcm_320_int16) != FRAME_SAMPLES_20MS * 2:
            raise ValueError("Expected exactly 320 int16 PCM samples (640 bytes)")
        pcm_buf = (ctypes.c_int16 * FRAME_SAMPLES_20MS).from_buffer_copy(pcm_320_int16)
        size = int(
            self._lib.opus_encode(
                ctypes.c_void_p(self._state),
                pcm_buf,
                FRAME_SAMPLES_20MS,
                self._out_buf,
                len(self._out_buf),
            )
        )
        if size <= 0:
            raise RuntimeError(f"opus_encode failed with code {size}")
        return bytes(memoryview(self._out_buf)[:size])

    def close(self) -> None:
        if self._state is not None:
            self._lib.opus_encoder_destroy(ctypes.c_void_p(self._state))
            self._state = None

    def __del__(self) -> None:
        self.close()


def _encode_via_pyav(pcm_s16le: bytes, total_samples: int, bitrate: int) -> bytes:
    import av

    codec_ctx = av.CodecContext.create("libopus", "w")
    codec_ctx.sample_rate = SAMPLE_RATE
    codec_ctx.layout = "mono"
    codec_ctx.format = "s16"
    codec_ctx.bit_rate = bitrate
    codec_ctx.open()

    # initial_padding in libopus via FFmpeg is reported at codec time_base (48 kHz or 16 kHz)
    raw_delay = int(getattr(codec_ctx, "delay", 0) or 0)
    tb = codec_ctx.time_base
    if tb is not None and int(tb.denominator) == SAMPLE_RATE:
        pre_skip = raw_delay * GRANULE_PER_SAMPLE
    elif raw_delay > 0:
        pre_skip = raw_delay
    else:
        pre_skip = 312

    drain_samples_16k = math.ceil(pre_skip / GRANULE_PER_SAMPLE)
    needed_total = total_samples + drain_samples_16k
    padded_frames = math.ceil(needed_total / FRAME_SAMPLES_20MS)
    padded_samples = padded_frames * FRAME_SAMPLES_20MS

    samples_arr = np.frombuffer(pcm_s16le[: total_samples * 2], dtype="<i2")
    if len(samples_arr) < padded_samples:
        full_arr: NDArray[np.int16] = np.zeros(padded_samples, dtype="<i2")
        full_arr[: len(samples_arr)] = samples_arr
    else:
        full_arr = samples_arr

    packets: list[tuple[bytes, int]] = []
    pts = 0
    for idx in range(padded_frames):
        chunk = full_arr[idx * FRAME_SAMPLES_20MS : (idx + 1) * FRAME_SAMPLES_20MS]
        frame = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = SAMPLE_RATE
        frame.pts = pts
        pts += FRAME_SAMPLES_20MS
        for pkt in codec_ctx.encode(frame):
            raw_pkt = bytes(pkt)
            if raw_pkt:
                packets.append((raw_pkt, FRAME_SAMPLES_20MS * GRANULE_PER_SAMPLE))
    for pkt in codec_ctx.encode(None):
        raw_pkt = bytes(pkt)
        if raw_pkt:
            packets.append((raw_pkt, FRAME_SAMPLES_20MS * GRANULE_PER_SAMPLE))

    muxer = OggOpusMuxer(pre_skip=pre_skip)
    return muxer.mux_packets(packets, total_input_samples=total_samples)


def encode_pcm16k_to_ogg_opus(pcm_s16le: bytes, *, bitrate: int = 24000) -> tuple[bytes, int]:
    """Encode 16 kHz mono s16le PCM into Purin-validated Ogg/Opus bytes and sample count."""
    if len(pcm_s16le) < 2 or len(pcm_s16le) % 2 != 0:
        raise ValueError("PCM buffer must contain at least one 16-bit sample")
    total_samples = len(pcm_s16le) // 2

    try:
        encoder = LibOpusCtypesEncoder(bitrate=bitrate)
    except OSError:
        return _encode_via_pyav(pcm_s16le, total_samples, bitrate), total_samples

    try:
        pre_skip = encoder.pre_skip
        drain_samples_16k = math.ceil(pre_skip / GRANULE_PER_SAMPLE)
        padded_frames = math.ceil((total_samples + drain_samples_16k) / FRAME_SAMPLES_20MS)
        padded_bytes_len = padded_frames * FRAME_SAMPLES_20MS * 2
        if len(pcm_s16le) < padded_bytes_len:
            buf = pcm_s16le + b"\x00" * (padded_bytes_len - len(pcm_s16le))
        else:
            buf = pcm_s16le

        packets: list[tuple[bytes, int]] = []
        step_bytes = FRAME_SAMPLES_20MS * 2
        for frame_idx in range(padded_frames):
            chunk = buf[frame_idx * step_bytes : (frame_idx + 1) * step_bytes]
            pkt = encoder.encode_20ms(chunk)
            packets.append((pkt, FRAME_SAMPLES_20MS * GRANULE_PER_SAMPLE))
    finally:
        encoder.close()

    muxer = OggOpusMuxer(pre_skip=pre_skip)
    return muxer.mux_packets(packets, total_input_samples=total_samples), total_samples
