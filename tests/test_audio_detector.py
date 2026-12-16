from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import numpy as np

from purin_maixcam.audio_detector import (
    AudioClassScores,
    MusicAwareSpeechSlicer,
    SpectralSpeechMusicClassifier,
    YamnetMelFrontend,
    YamnetOnnxClassifier,
)
from purin_maixcam.config import AudioConfig


def test_mel_ignores_storage_outside_view_and_maps_music() -> None:
    frontend = YamnetMelFrontend()
    samples = np.zeros(15600, dtype=np.float32)
    before = frontend.extract(samples[:15360])
    samples[15360:] = 1
    assert np.array_equal(before, frontend.extract(samples[:15360]))

    classifier = object.__new__(YamnetOnnxClassifier)
    classifier._input_shape = (1, 1, 96, 64)
    classifier._input_name, classifier._output_name = "x", "y"
    classifier._frontend = frontend
    scores = np.zeros((1, 521), dtype=np.float32)
    classifier._session = Mock()
    classifier._session.run.return_value = [scores]
    for index, expected in [(132, 1.0), (277, 0.0)]:
        scores.fill(0)
        scores[0, index] = 1
        assert classifier.classify(samples).music == expected


class ScriptedClassifier:
    def __init__(self) -> None:
        self.scores = AudioClassScores(speech=0.0, music=0.0, singing=0.0)

    def classify(self, waveform_16k: np.ndarray) -> AudioClassScores:
        return self.scores


def _tone_frame_20ms(amplitude: int, freq_hz: float = 300.0) -> bytes:
    t = np.arange(320, dtype=np.float32) / 16000.0
    pcm = (np.sin(2.0 * np.pi * freq_hz * t) * amplitude).astype("<i2")
    return pcm.tobytes()


def test_discard_clears_pre_roll_and_continuity() -> None:
    model = ScriptedClassifier()
    model.scores = AudioClassScores(1.0, 0, 0)
    slicer = MusicAwareSpeechSlicer(AudioConfig(), model)
    session = slicer.recording_id
    now = datetime.now(UTC)
    for _ in range(40):
        slicer.push_frame(_tone_frame_20ms(3000), now_at=now)
    slicer.discard()
    assert slicer.recording_id != session
    assert not slicer.recording
    for _ in range(20):
        slicer.push_frame(_tone_frame_20ms(4000), now_at=now)
    assert slicer.flush(now_at=now) is None


def test_yamnet_mel_frontend_shape_and_dsp_fallback() -> None:
    frontend = YamnetMelFrontend()
    t = np.arange(16000, dtype=np.float32) / 16000.0
    wave = 0.25 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    patch = frontend.extract(wave)
    assert patch.shape == (96, 64)
    assert np.isfinite(patch).all()

    dsp = SpectralSpeechMusicClassifier()
    steady_chord = (
        0.2 * np.sin(2.0 * np.pi * 110.0 * t)
        + 0.2 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 330.0 * t)
    ).astype(np.float32)
    chord_scores = dsp.classify(steady_chord)
    assert chord_scores.music > chord_scores.speech


def test_external_music_and_singing_rejected_while_speech_over_music_captured() -> None:
    cfg = AudioConfig(
        pre_roll_seconds=0.6,
        onset_confirm_seconds=0.3,
        silence_hangover_seconds=0.8,
        min_segment_seconds=0.5,
        continuous_sound_window_seconds=6.0,
        continuous_duty_cycle_threshold=0.80,
        music_prominence_db=4.5,
    )
    classifier = ScriptedClassifier()
    slicer = MusicAwareSpeechSlicer(cfg, classifier)
    now = datetime(2026, 12, 16, 15, 0, 0, tzinfo=UTC)

    # 1) Play continuous external song with singing vocals for 10 seconds (~ -24 dBFS = amp 2000)
    classifier.scores = AudioClassScores(speech=0.12, music=0.82, singing=0.74)
    music_frame = _tone_frame_20ms(amplitude=2000, freq_hz=260.0)
    for step in range(500):  # 10.0 s
        now += timedelta(milliseconds=20)
        seg = slicer.push_frame(music_frame, now_at=now)
        assert seg is None, f"External music falsely triggered at frame {step}"

    assert slicer.music_suppression_active
    assert slicer.recent_ambient_state() == "music"

    # 2) Quiet distant TV voice at the same RMS as music floor should also be rejected
    classifier.scores = AudioClassScores(speech=0.50, music=0.55, singing=0.20)
    for _ in range(60):  # 1.2 s at same 2000 amplitude (0 dB above music floor < 4.5 dB)
        now += timedelta(milliseconds=20)
        assert slicer.push_frame(music_frame, now_at=now) is None

    # 3) User speaks near the desk (+9.5 dB above music floor, amplitude 6000) for 1.6 seconds
    near_speech_frame = _tone_frame_20ms(amplitude=6000, freq_hz=520.0)
    emitted = []
    for _ in range(80):  # 1.6 s speaking
        now += timedelta(milliseconds=20)
        res = slicer.push_frame(near_speech_frame, now_at=now)
        if res is not None:
            emitted.append(res)

    # Return to background music only -> hangover closes the user's speech segment!
    classifier.scores = AudioClassScores(speech=0.10, music=0.80, singing=0.65)
    for _ in range(55):  # 1.1 s
        now += timedelta(milliseconds=20)
        res = slicer.push_frame(music_frame, now_at=now)
        if res is not None:
            emitted.append(res)

    assert len(emitted) == 1
    seg = emitted[0]
    assert seg.recording_id.startswith("vad-")
    assert seg.sequence == 1
    # Must include 0.6s pre-roll + ~1.6s speech + natural tail (> 2.0s total)
    assert seg.samples >= int(2.0 * 16000)
    assert len(seg.pcm_s16le) == seg.samples * 2


def test_empty_room_suppresses_speaker_audio() -> None:
    cfg = AudioConfig(empty_room_suppress_after_seconds=180.0)
    classifier = ScriptedClassifier()
    classifier.scores = AudioClassScores(speech=0.75, music=0.10, singing=0.0)
    absent_seconds = 240.0
    slicer = MusicAwareSpeechSlicer(
        cfg,
        classifier,
        person_absent_seconds_fn=lambda: absent_seconds,
    )
    now = datetime(2026, 12, 16, 16, 0, 0, tzinfo=UTC)
    loud_frame = _tone_frame_20ms(amplitude=7000)
    for _ in range(150):
        now += timedelta(milliseconds=20)
        assert slicer.push_frame(loud_frame, now_at=now) is None
