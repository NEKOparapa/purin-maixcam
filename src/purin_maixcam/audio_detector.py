"""Zero-enrollment, external-music-resistant audio classification and speech slicer."""

from __future__ import annotations

import logging
import math
import secrets
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from purin_maixcam.config import AudioConfig

AmbientAudioKind = Literal["quiet", "speech", "music"]

# YAMNet / AudioSet 521-class indices
_YAMNET_SPEECH_INDICES = (0, 1, 2, 3)  # Speech, Child speech, Conversation, Narration/monologue
_YAMNET_SINGING_INDICES = tuple(range(24, 33))  # Singing through Humming
_YAMNET_MUSIC_INDICES = tuple(range(132, 277))  # Music through Scary music, excludes Wind

YAMNET_WINDOW_SAMPLES = 95 * 160 + 400  # 96 overlapping 25 ms frames at 10 ms stride


@dataclass(frozen=True, slots=True)
class AudioClassScores:
    speech: float
    music: float
    singing: float


@dataclass(frozen=True, slots=True)
class SpeechSegment:
    recording_id: str
    sequence: int
    start_sample: int
    samples: int
    elapsed_samples: int
    pcm_s16le: bytes
    captured_at: datetime


class AudioClassifier(Protocol):
    def classify(self, waveform_16k: NDArray[np.float32]) -> AudioClassScores: ...


def _hz_to_mel_htk(hz: float | NDArray[np.floating]) -> float | NDArray[np.floating]:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz_htk(mel: NDArray[np.floating]) -> NDArray[np.floating]:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_yamnet_mel_filterbank(
    *,
    sample_rate: int = 16000,
    n_fft: int = 512,
    n_mels: int = 64,
    fmin: float = 125.0,
    fmax: float = 7500.0,
) -> NDArray[np.float32]:
    """Precompute the 257x64 triangular Mel filterbank used by YAMNet (<68 KB RAM)."""
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1)
    mel_min = float(_hz_to_mel_htk(fmin))
    mel_max = float(_hz_to_mel_htk(fmax))
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = _mel_to_hz_htk(mel_points)

    weights = np.zeros((n_fft // 2 + 1, n_mels), dtype=np.float32)
    for m in range(n_mels):
        left, center, right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        up = (fft_freqs - left) / max(center - left, 1e-6)
        down = (right - fft_freqs) / max(right - center, 1e-6)
        weights[:, m] = np.maximum(0.0, np.minimum(up, down)).astype(np.float32)
    return weights


class YamnetMelFrontend:
    """Pure-NumPy 16 kHz -> (96, 64) Log-Mel spectrogram frontend (zero librosa/scipy)."""

    def __init__(self) -> None:
        # Periodic Hann window of 400 samples (25 ms), hop 160 samples (10 ms)
        self._win = (
            0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(400, dtype=np.float32) / 400.0)
        ).astype(np.float32)
        self._mel_fb = build_yamnet_mel_filterbank()

    def extract(self, waveform_16k: NDArray[np.float32]) -> NDArray[np.float32]:
        x = waveform_16k[-YAMNET_WINDOW_SAMPLES:]
        if len(x) < YAMNET_WINDOW_SAMPLES:
            x = np.pad(x, (YAMNET_WINDOW_SAMPLES - len(x), 0))
        frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160]
        windowed = frames * self._win
        mag = np.abs(np.fft.rfft(windowed, n=512, axis=1)).astype(np.float32)
        mel = mag @ self._mel_fb
        return np.log(mel + np.float32(0.001))


class YamnetOnnxClassifier:
    """Lightweight ONNX Runtime wrapper for Google YAMNet (single-thread, <20 MB RAM)."""

    def __init__(self, model_path: Path) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        self._input_shape = tuple(inp.shape)
        self._output_name = self._session.get_outputs()[0].name
        self._frontend = YamnetMelFrontend()

    def classify(self, waveform_16k: NDArray[np.float32]) -> AudioClassScores:
        # Support both raw-waveform YAMNet ONNX exports and (1, 96, 64) log-mel ONNX exports
        feed: NDArray[np.float32]
        if len(self._input_shape) >= 2 and (64 in self._input_shape or 96 in self._input_shape):
            patch = self._frontend.extract(waveform_16k)
            if len(self._input_shape) == 4:
                feed = patch.reshape(1, 1, 96, 64)
            elif len(self._input_shape) == 3:
                feed = patch.reshape(1, 96, 64)
            else:
                feed = patch
        else:
            size = self._input_shape[-1]
            size = size if isinstance(size, int) and size > 0 else YAMNET_WINDOW_SAMPLES
            feed = waveform_16k[-size:].astype(np.float32, copy=False)
            if len(feed) < size:
                feed = np.pad(feed, (size - len(feed), 0))
            if len(self._input_shape) == 2:
                feed = feed.reshape(1, -1)

        raw = self._session.run([self._output_name], {self._input_name: feed})[0]
        probs = np.asarray(raw, dtype=np.float32)
        if probs.shape[-1] != 521 or not np.isfinite(probs).all():
            raise ValueError("Expected finite 521-class YAMNet scores")
        # The pinned Qualcomm export returns logits. Other exports include sigmoid.
        if probs.min() < 0 or probs.max() > 1:
            probs = 1.0 / (1.0 + np.exp(-np.clip(probs, -80, 80)))
        if probs.ndim > 1:
            probs = probs.mean(axis=0)
        probs = probs.ravel()

        speech = float(np.max(probs[list(_YAMNET_SPEECH_INDICES)])) if len(probs) >= 4 else 0.0
        singing = float(np.max(probs[list(_YAMNET_SINGING_INDICES)])) if len(probs) >= 33 else 0.0
        valid_music = [i for i in _YAMNET_MUSIC_INDICES if i < len(probs)]
        music = float(np.max(probs[valid_music])) if valid_music else 0.0
        return AudioClassScores(speech=speech, music=music, singing=singing)


class SpectralSpeechMusicClassifier:
    """Zero-dependency DSP fallback distinguishing conversational speech from music/singing.

    Exploits three physical differences when yamnet.onnx is not installed yet:
    1. Speech has strong 3-8 Hz syllabic envelope modulation; mastered music has compressed RMS.
    2. Music carries sustained sub-bass (<180 Hz) and/or stationary harmonic chords across frames.
    3. Conversational speech exhibits rapid spectral flux (consonant-vowel transitions) vs steady
       sustained singing vowels.
    """

    def __init__(self) -> None:
        self._win = np.hanning(400).astype(np.float32)
        self._freqs = np.fft.rfftfreq(512, d=1.0 / 16000.0)

    def classify(self, waveform_16k: NDArray[np.float32]) -> AudioClassScores:
        if len(waveform_16k) < 3200:
            return AudioClassScores(0.0, 0.0, 0.0)
        rms = float(np.sqrt(np.mean(waveform_16k * waveform_16k)) + 1e-8)
        if rms < 0.003:
            return AudioClassScores(0.0, 0.0, 0.0)

        n_frames = (len(waveform_16k) - 400) // 160 + 1
        stride = waveform_16k.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            waveform_16k, shape=(n_frames, 400), strides=(160 * stride, stride)
        )
        mag = np.abs(np.fft.rfft(frames * self._win, n=512, axis=1)).astype(np.float32) + 1e-7
        power = mag * mag
        total_power = float(np.sum(power)) + 1e-9

        # Band ratios
        bass_mask = (self._freqs >= 40.0) & (self._freqs < 170.0)
        voice_mask = (self._freqs >= 220.0) & (self._freqs <= 3500.0)
        high_consonant_mask = (self._freqs > 2200.0) & (self._freqs <= 5500.0)

        bass_ratio = float(np.sum(power[:, bass_mask])) / total_power
        voice_ratio = float(np.sum(power[:, voice_mask])) / total_power
        consonant_ratio = float(np.sum(power[:, high_consonant_mask])) / total_power

        # Frame-level envelope (100 Hz envelope rate) -> 3-8 Hz syllabic modulation index
        env = np.sqrt(np.mean(frames * frames, axis=1)) + 1e-7
        env_norm = env - float(np.mean(env))
        env_fft = np.abs(np.fft.rfft(env_norm))
        env_freqs = np.fft.rfftfreq(len(env_norm), d=0.01)
        syllabic_mask = (env_freqs >= 2.5) & (env_freqs <= 8.5)
        syllabic_mod = float(np.sqrt(np.sum(env_fft[syllabic_mask] ** 2))) / (
            len(env_norm) * float(np.mean(env)) + 1e-6
        )

        # Spectral flux (frame-to-frame normalized spectrum change): high for speech consonants,
        # low for sustained singing notes & chords.
        norm_mag = mag / (np.linalg.norm(mag, axis=1, keepdims=True) + 1e-7)
        cos_adj = np.sum(norm_mag[1:] * norm_mag[:-1], axis=1)
        spectral_flux = float(1.0 - np.mean(cos_adj))

        # Spectral flatness (Wiener entropy): white/fan noise ~ 0.6+, tonal/voice < 0.25
        geo_mean = np.exp(np.mean(np.log(mag[:, voice_mask]), axis=1))
        arith_mean = np.mean(mag[:, voice_mask], axis=1) + 1e-7
        flatness = float(np.mean(geo_mean / arith_mean))
        if flatness > 0.55:
            return AudioClassScores(0.05, 0.05, 0.0)

        speech_raw = (
            1.6 * min(1.0, syllabic_mod * 2.8)
            + 1.1 * min(1.0, spectral_flux * 5.0)
            + 0.9 * voice_ratio
            + 0.5 * min(1.0, consonant_ratio * 4.0)
            - 1.4 * min(1.0, bass_ratio * 2.5)
        ) / 3.4
        music_raw = (
            1.4 * min(1.0, bass_ratio * 2.8)
            + 1.2 * max(0.0, 1.0 - syllabic_mod * 3.0)
            + 1.0 * max(0.0, 1.0 - spectral_flux * 5.5)
        ) / 3.2
        singing_raw = (
            1.3 * voice_ratio
            + 1.3 * max(0.0, 1.0 - spectral_flux * 6.0)
            + 0.8 * max(0.0, 1.0 - syllabic_mod * 2.8)
        ) / 3.2

        return AudioClassScores(
            speech=float(np.clip(speech_raw, 0.0, 1.0)),
            music=float(np.clip(music_raw, 0.0, 1.0)),
            singing=float(np.clip(singing_raw, 0.0, 1.0)),
        )


def build_default_classifier(yamnet_path: Path | None) -> AudioClassifier:
    if yamnet_path is not None and yamnet_path.is_file():
        try:
            model = YamnetOnnxClassifier(yamnet_path)
            model.classify(np.zeros(YAMNET_WINDOW_SAMPLES, dtype=np.float32))
            return model
        except Exception as exc:
            logging.getLogger(__name__).warning("YAMNet unavailable, using DSP: %s", exc)
    return SpectralSpeechMusicClassifier()


def _frame_dbfs(samples_i16: NDArray[np.int16]) -> float:
    floats = samples_i16.astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(floats * floats)))
    if rms <= 1e-7:
        return -100.0
    return 20.0 * math.log10(rms)


class MusicAwareSpeechSlicer:
    """Stream 20 ms 16 kHz PCM frames and slice human speech while rejecting speaker music."""

    def __init__(
        self,
        config: AudioConfig,
        classifier: AudioClassifier,
        *,
        person_absent_seconds_fn: Callable[[], float | None] | None = None,
        recording_id: str | None = None,
    ) -> None:
        if config.sample_rate != 16000 or config.frame_ms != 20:
            raise ValueError("MusicAwareSpeechSlicer requires 16000 Hz, 20 ms frames")
        self.config = config
        self.classifier = classifier
        self._person_absent_fn = person_absent_seconds_fn
        self.recording_id = recording_id or f"vad-{secrets.token_hex(8)}"

        self._frame_samples = 320
        self._frames_per_sec = 50
        self._pre_roll_frames = max(1, round(config.pre_roll_seconds * self._frames_per_sec))
        self._onset_frames = max(1, round(config.onset_confirm_seconds * self._frames_per_sec))
        self._hangover_frames = max(
            1, round(config.silence_hangover_seconds * self._frames_per_sec)
        )
        self._min_seg_frames = max(1, round(config.min_segment_seconds * self._frames_per_sec))
        self._max_seg_frames = max(
            self._min_seg_frames + 1, round(config.max_segment_seconds * self._frames_per_sec)
        )

        # Rolling buffers
        self._pre_roll: deque[bytes] = deque(maxlen=self._pre_roll_frames)
        self._cls_pcm: deque[NDArray[np.float32]] = deque(maxlen=49)  # 980 ms covers one Mel patch
        self._cls_step_counter = 0
        self._latest_scores = AudioClassScores(0.0, 0.0, 0.0)

        # Duty-cycle & background music floor tracking (24 s @ 50 fps = 1200 frames)
        duty_len = max(100, round(config.continuous_sound_window_seconds * self._frames_per_sec))
        self._active_sound_history: deque[int] = deque(maxlen=duty_len)
        self._music_dbfs_history: deque[float] = deque(maxlen=250)  # 5 s rolling music RMS floor
        self._ambient_history: deque[AmbientAudioKind] = deque(maxlen=300)  # ~72 s ambient summary

        # Recording state
        self._total_samples_seen = 0
        self._sequence = 0
        self._speech_streak = 0
        self._silence_streak = 0
        self._recording = False
        self._seg_start_sample = 0
        self._seg_frames: list[bytes] = []

    def discard(self) -> None:
        """Forget all PCM, VAD history and recording continuity at a privacy boundary."""
        self._pre_roll.clear()
        self._cls_pcm.clear()
        self._seg_frames.clear()
        self._active_sound_history.clear()
        self._music_dbfs_history.clear()
        self._ambient_history.clear()
        self._latest_scores = AudioClassScores(0, 0, 0)
        self._cls_step_counter = self._speech_streak = self._silence_streak = 0
        self._recording = False
        self.recording_id = f"vad-{secrets.token_hex(8)}"
        self._sequence = self._total_samples_seen = self._seg_start_sample = 0

    @property
    def recording(self) -> bool:
        return self._recording

    @property
    def music_suppression_active(self) -> bool:
        maxlen = self._active_sound_history.maxlen or 100
        history = tuple(self._active_sound_history)
        if len(history) < maxlen // 2:
            return False
        duty = sum(history) / len(history)
        return duty >= self.config.continuous_duty_cycle_threshold

    @property
    def latest_scores(self) -> AudioClassScores:
        return self._latest_scores

    def recent_ambient_state(self) -> AmbientAudioKind:
        """Summarize recent ambient audio for camera.presence_span metadata (zero ASR cost)."""
        if not self._ambient_history:
            return "quiet"
        history = tuple(self._ambient_history)
        music_cnt = history.count("music")
        speech_cnt = history.count("speech")
        total = len(history)
        if music_cnt >= max(3, int(total * 0.25)):
            return "music"
        if speech_cnt >= 2:
            return "speech"
        return "quiet"

    def _is_speech_frame(self, dbfs: float) -> bool:
        if dbfs < self.config.min_rms_dbfs:
            return False

        # Empty-room speaker suppression: nobody in camera view for >= 3 min
        if self._person_absent_fn is not None:
            absent_s = self._person_absent_fn()
            if absent_s is not None and absent_s >= self.config.empty_room_suppress_after_seconds:
                return False

        scores = self._latest_scores
        music_like = (
            scores.music >= self.config.music_threshold
            or scores.singing >= self.config.singing_threshold
        )
        duty_suppressed = self.music_suppression_active

        if music_like or duty_suppressed:
            # External music is playing: require clear Speech score AND near-field SNR prominence
            if scores.speech < self.config.speech_over_music_threshold:
                return False
            if len(self._music_dbfs_history) >= 15:
                floor_db = float(np.median(np.fromiter(self._music_dbfs_history, dtype=np.float32)))
                if dbfs < floor_db + self.config.music_prominence_db:
                    return False
            return True

        return scores.speech >= self.config.speech_threshold

    def push_frame(self, pcm_20ms: bytes, *, now_at: datetime) -> SpeechSegment | None:
        """Feed one 20 ms frame (640 bytes, 16 kHz mono s16le); return segment when complete."""
        if len(pcm_20ms) != self._frame_samples * 2:
            raise ValueError("Expected 640 bytes (320 int16 samples @ 16 kHz)")

        samples_i16 = np.frombuffer(pcm_20ms, dtype="<i2")
        dbfs = _frame_dbfs(samples_i16)
        floats = samples_i16.astype(np.float32) / 32768.0

        self._cls_pcm.append(floats)
        self._cls_step_counter += 1
        audible = dbfs >= self.config.min_rms_dbfs

        # Re-evaluate classifier every 12 frames (240 ms) once at least 20 frames (400 ms) exist
        if self._cls_step_counter >= 12:
            self._cls_step_counter = 0
            if audible and len(self._cls_pcm) >= 20:
                window = np.concatenate(list(self._cls_pcm))
                self._latest_scores = self.classifier.classify(window)
            elif not audible:
                self._latest_scores = AudioClassScores(0.0, 0.0, 0.0)

            sc = self._latest_scores
            if (
                sc.music >= self.config.music_threshold
                or sc.singing >= self.config.singing_threshold
            ) and sc.speech < self.config.speech_over_music_threshold:
                self._ambient_history.append("music")
            elif sc.speech >= self.config.speech_threshold and audible:
                self._ambient_history.append("speech")
            else:
                self._ambient_history.append("quiet")

        self._active_sound_history.append(1 if audible else 0)

        speech_now = self._is_speech_frame(dbfs)
        # Update background music floor only during audible non-speech frames
        if audible and not speech_now and not self._recording:
            self._music_dbfs_history.append(dbfs)

        frame_end_sample = self._total_samples_seen + self._frame_samples
        self._total_samples_seen = frame_end_sample

        if not self._recording:
            self._pre_roll.append(pcm_20ms)
            if speech_now:
                self._speech_streak += 1
                if self._speech_streak >= self._onset_frames:
                    self._recording = True
                    self._silence_streak = 0
                    self._seg_frames = list(self._pre_roll)
                    self._seg_start_sample = max(
                        0, frame_end_sample - len(self._seg_frames) * self._frame_samples
                    )
                    self._pre_roll.clear()
            else:
                self._speech_streak = 0
            return None

        # Currently recording a speech segment
        self._seg_frames.append(pcm_20ms)
        if speech_now:
            self._silence_streak = 0
        else:
            self._silence_streak += 1

        if (
            self._silence_streak >= self._hangover_frames
            or len(self._seg_frames) >= self._max_seg_frames
        ):
            return self._finish_segment(now_at)
        return None

    def flush(self, *, now_at: datetime) -> SpeechSegment | None:
        if not self._recording:
            return None
        return self._finish_segment(now_at)

    def _finish_segment(self, now_at: datetime) -> SpeechSegment | None:
        frames = self._seg_frames
        start_sample = self._seg_start_sample
        trailing_silence = self._silence_streak
        self._seg_frames = []
        self._recording = False
        self._speech_streak = 0
        self._silence_streak = 0

        # Trim trailing excess hangover silence (keep ~0.35 s natural tail)
        keep_tail = min(trailing_silence, 18)
        trim = max(0, trailing_silence - keep_tail)
        if trim and trim < len(frames):
            frames = frames[:-trim]

        if len(frames) < self._min_seg_frames:
            return None

        # Purin's audio endpoint bounds start_sample to a 120-min window; roll session cleanly
        max_window_samples = 115 * 60 * self.config.sample_rate
        seg_samples = len(frames) * self._frame_samples
        if start_sample + seg_samples >= max_window_samples:
            self.recording_id = f"vad-{secrets.token_hex(8)}"
            self._sequence = 0
            start_sample = 0
            self._total_samples_seen = seg_samples

        self._sequence += 1
        return SpeechSegment(
            recording_id=self.recording_id,
            sequence=self._sequence,
            start_sample=start_sample,
            samples=seg_samples,
            elapsed_samples=max(self._total_samples_seen, start_sample + seg_samples),
            pcm_s16le=b"".join(frames),
            captured_at=now_at,
        )
