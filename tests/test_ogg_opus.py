from __future__ import annotations

import numpy as np

from purin_maixcam.ogg_opus import encode_pcm16k_to_ogg_opus, ogg_crc32


def _verify_purin_ogg_contract(data: bytes, expected_samples: int) -> None:
    """Mirror Purin's strict validate_recording() checks."""
    offset = 0
    page_number = 0
    serial: bytes | None = None
    pre_skip = 0
    last_granule = 0
    ended = False

    while offset < len(data):
        header = data[offset : offset + 27]
        assert len(header) == 27
        assert header[:5] == b"OggS\x00"
        assert not ended
        flags, segments = header[5], header[26]
        assert flags in (0, 2, 4) and segments > 0
        lacing = data[offset + 27 : offset + 27 + segments]
        assert len(lacing) == segments and lacing[-1] != 255
        body_start = offset + 27 + segments
        end = body_start + sum(lacing)
        assert end <= len(data)
        assert int.from_bytes(header[18:22], "little") == page_number

        page = bytearray(data[offset:end])
        checksum = int.from_bytes(page[22:26], "little")
        page[22:26] = b"\x00\x00\x00\x00"
        assert ogg_crc32(page) == checksum

        granule = int.from_bytes(header[6:14], "little")
        body = data[body_start:end]
        if page_number == 0:
            assert flags == 2
            assert lacing == b"\x13"
            assert body[:10] == b"OpusHead\x01\x01"
            assert int.from_bytes(body[12:16], "little") == 16000
            assert body[18] == 0
            assert granule == 0
            serial = header[14:18]
            pre_skip = int.from_bytes(body[10:12], "little")
        elif page_number == 1:
            assert header[14:18] == serial
            assert granule == 0 and flags == 0
            assert body.startswith(b"OpusTags")
        else:
            assert header[14:18] == serial and flags != 2
            assert granule >= last_granule

        ended = flags == 4
        last_granule = granule
        offset = end
        page_number += 1

    assert ended
    assert page_number >= 3
    assert last_granule - pre_skip == expected_samples * 3


def test_encode_ogg_opus_short_and_multipage() -> None:
    t = np.arange(16000 * 3 + 137, dtype=np.float32) / 16000.0
    tone = (np.sin(2.0 * np.pi * 440.0 * t) * 12000.0).astype("<i2").tobytes()
    ogg, samples = encode_pcm16k_to_ogg_opus(tone)
    assert samples == 16000 * 3 + 137
    _verify_purin_ogg_contract(ogg, samples)
