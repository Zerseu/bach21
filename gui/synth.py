"""A small violin synthesizer, so that playback needs nothing but the computer's speakers.

The sound is made the way a violin makes it, in a simplified form:

- The bowed string: a sawtooth-like tone (harmonic k at strength 1/k), read from a wavetable built
  per pitch with only the harmonics below 9 kHz, so high notes do not alias.
- The body: each harmonic is weighted by a fixed resonance curve with the main violin body modes
  (about 280 Hz and 450 Hz, a little near 1 kHz, and the "bridge hill" near 2.8 kHz) and a roll-off
  above 4.5 kHz. Because the curve is fixed in frequency, each pitch gets its own colour.
- The player: a short bow attack with a little noise, accents on the beats, and vibrato that starts
  after a moment (so short notes stay plain), with the slight loudness wobble vibrato causes.
- The room: a stereo reverb (about 1.2 s), made by convolving with a decaying noise impulse response.

Sound is produced in blocks by `Stream`, note by note as they become due, so a piece of any length
starts at once and needs little memory. Only numpy is needed; playback itself is in playback.py.
"""
from functools import lru_cache
from typing import Iterator, Optional, Sequence

import numpy as np

SAMPLE_RATE = 32000          # Hz; the violin has little above 9 kHz
BLOCK = 4096                 # frames per block, 128 ms
TABLE_SIZE = 4096            # samples per wavetable cycle
TICKS_PER_BAR = 32           # 4/4 bars of 32nd-note ticks, as in the GUI

DRY = 0.55                   # level of the direct sound
WET = 0.30                   # level of the reverb
RELEASE = 0.09               # seconds a note takes to die away after the bow stops
VIBRATO_DELAY = 0.15         # seconds before vibrato starts, then it fades in over VIBRATO_RAMP
VIBRATO_RAMP = 0.30
VIBRATO_DEPTH = 0.0085       # +-0.85% in frequency, about 15 cents
REVERB_SECONDS = 1.3


def frequency(midi: float) -> float:
    return 440.0 * 2.0 ** ((midi - 69) / 12)


def body_response(f: np.ndarray) -> np.ndarray:
    """Relative strength the violin body gives to a partial at frequency f (Hz)."""
    octave = np.log2(np.maximum(f, 1.0))
    gain = np.full_like(f, 0.35, dtype=float)
    for center, height, width in ((280, 0.6, 0.18), (450, 0.9, 0.25), (1000, 0.3, 0.30), (2800, 0.75, 0.45)):
        gain += height * np.exp(-0.5 * ((octave - np.log2(center)) / width) ** 2)
    gain /= 1 + (f / 4500.0) ** 4            # bridge and air roll off the top
    gain *= 1 - np.exp(-(f / 180.0) ** 2)    # nothing much below the G string
    return gain


@lru_cache(maxsize=None)
def wavetable(midi: int) -> np.ndarray:
    """One cycle of the tone at this pitch (float32, root mean square 0.3, plus a wrap-around sample)."""
    f0 = frequency(midi)
    k = np.arange(1, max(1, int(9000 // f0)) + 1)
    amplitudes = body_response(k * f0) / k
    phases = np.random.default_rng(7).uniform(0, 2 * np.pi, len(k))   # fixed, so every note is alike
    t = np.arange(TABLE_SIZE) / TABLE_SIZE
    cycle = (amplitudes[:, None] * np.sin(2 * np.pi * k[:, None] * t[None, :] + phases[:, None])).sum(axis=0)
    cycle *= 0.3 / np.sqrt(np.mean(cycle ** 2))
    return np.append(cycle, cycle[0]).astype(np.float32)


def render_note(midi: int, seconds: float, accent: float = 1.0, seed: int = 0) -> np.ndarray:
    """One bowed note lasting `seconds` (onset to the next onset), including its release (mono float32)."""
    bowed = max(seconds * 0.97, seconds - 0.03, 0.02)     # a hair of separation between notes
    n = int((bowed + RELEASE) * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    rng = np.random.default_rng(seed)

    # Vibrato: fades in after a delay; rate and phase differ a little from note to note.
    rate = 5.5 + rng.uniform(-0.3, 0.3)
    ramp = np.clip((t - VIBRATO_DELAY) / VIBRATO_RAMP, 0, 1)
    wobble = ramp * np.sin(2 * np.pi * rate * t + rng.uniform(0, 2 * np.pi))
    f = frequency(midi) * (1 + VIBRATO_DEPTH * wobble)

    # Read the wavetable at the running phase, with linear interpolation.
    position = (np.cumsum(f / SAMPLE_RATE, dtype=np.float64) % 1.0) * TABLE_SIZE
    index = position.astype(np.int64)
    fraction = (position - index).astype(np.float32)
    table = wavetable(midi)
    tone = table[index] * (1 - fraction) + table[index + 1] * fraction

    # Bow envelope: raised-cosine attack, a slight fade while bowing, quick release.
    attack = float(np.clip(seconds * 0.25, 0.012, 0.06))
    envelope = np.where(t < attack, 0.5 - 0.5 * np.cos(np.pi * np.minimum(t / attack, 1)), 1.0)
    envelope *= 1 - 0.08 * np.minimum(t / max(bowed, 0.5), 1)
    after = t - bowed
    envelope = np.where(after > 0, envelope * np.exp(-np.maximum(after, 0) / (RELEASE / 4)), envelope)
    envelope *= 1 + 0.07 * wobble                            # vibrato also wobbles the loudness

    # Bow noise at the start: high-passed noise that dies in about 20 ms.
    noise = np.diff(rng.standard_normal(n + 1)).astype(np.float32)
    scratch = 0.025 * noise * np.exp(-t / 0.02)
    return (accent * (tone * envelope + scratch)).astype(np.float32)


@lru_cache(maxsize=1)
def reverb_spectra(fft_size: int) -> np.ndarray:
    """Spectra (2 x fft_size//2+1) of the left and right impulse responses of a small hall."""
    n = int(REVERB_SECONDS * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    rng = np.random.default_rng(11)
    responses = []
    for side in range(2):
        tail = rng.standard_normal(n) * np.exp(-6.9 * t / 1.2)        # -60 dB after 1.2 s
        tail = np.convolve(tail, np.ones(6) / 6, mode='same')           # darker than white noise
        tail[: int(0.012 * SAMPLE_RATE)] = 0                            # 12 ms before the room answers
        for delay, gain in zip(rng.uniform(0.008, 0.06, 6), np.linspace(0.5, 0.2, 6)):  # first echoes
            tail[int(delay * SAMPLE_RATE) + side * 37] += gain * 8
        responses.append(tail / np.sqrt(np.sum(tail ** 2)))
    return np.fft.rfft(np.array(responses), fft_size)


class Stream:
    """The sound of a list of notes, produced block by block as 16-bit stereo PCM.

    notes are (midi or None for a rest, ticks); `ms_per_tick` sets the tempo and `first_tick` is where
    the first note falls in its bar (for the accents). A note is rendered when the block it starts in
    is due; each dry block is then convolved with the reverb and the tails are carried over.
    """

    def __init__(self, notes: Sequence[tuple[Optional[int], int]], ms_per_tick: float, first_tick: int = 0):
        self.onsets: list[tuple[int, int, float, float, int]] = []    # (sample, midi, seconds, accent, seed)
        tick = first_tick
        time = 0.0
        for number, (midi, ticks) in enumerate(notes):
            seconds = ticks * ms_per_tick / 1000
            if midi is not None:
                in_bar = tick % TICKS_PER_BAR
                accent = 1.12 if in_bar == 0 else 1.04 if in_bar % 8 == 0 else 0.95
                self.onsets.append((int(round(time * SAMPLE_RATE)), midi, seconds, accent, number * 7919 + midi))
            tick += ticks
            time += seconds
        self.music_frames = int(round(time * SAMPLE_RATE))
        self.total_frames = self.music_frames + int((RELEASE + REVERB_SECONDS) * SAMPLE_RATE)
        self.cursor = 0                          # first frame of the next block
        self._next = 0                           # next note to render
        self._dry = np.zeros(0, dtype=np.float32)          # rendered sound from the cursor on
        self._wet = np.zeros((2, 0), dtype=np.float32)     # reverb from the cursor on
        self._fft = 1 << int(np.ceil(np.log2(BLOCK + REVERB_SECONDS * SAMPLE_RATE)))

    @staticmethod
    def _add(buffer: np.ndarray, offset: int, sound: np.ndarray) -> np.ndarray:
        """buffer with sound added from offset on (along the last axis), grown when needed."""
        end = offset + sound.shape[-1]
        if end > buffer.shape[-1]:
            grown = np.zeros(buffer.shape[:-1] + (end,), dtype=np.float32)
            grown[..., :buffer.shape[-1]] = buffer
            buffer = grown
        buffer[..., offset:end] += sound
        return buffer

    def __iter__(self) -> Iterator[bytes]:
        while self.cursor < self.total_frames:
            yield self.next_block()

    def next_block(self) -> bytes:
        """The next BLOCK frames (fewer at the very end) as interleaved little-endian int16."""
        frames = min(BLOCK, self.total_frames - self.cursor)
        while self._next < len(self.onsets) and self.onsets[self._next][0] < self.cursor + frames:
            start, midi, seconds, accent, seed = self.onsets[self._next]
            self._dry = self._add(self._dry, start - self.cursor, render_note(midi, seconds, accent, seed))
            self._next += 1
        dry = np.zeros(frames, dtype=np.float32)
        dry[:min(frames, len(self._dry))] = self._dry[:frames]
        self._dry = self._dry[frames:]

        spectrum = np.fft.rfft(dry, self._fft)
        wet = np.fft.irfft(spectrum[None, :] * reverb_spectra(self._fft), self._fft).astype(np.float32)
        self._wet = self._add(self._wet, 0, wet[:, :frames + int(REVERB_SECONDS * SAMPLE_RATE)])
        out = DRY * dry[None, :] + WET * self._wet[:, :frames]
        self._wet = self._wet[:, frames:]
        self.cursor += frames

        pcm = (np.tanh(out) * 32000).astype('<i2')            # tanh: soft limit, never clips
        return pcm.T.tobytes()                                   # interleave left and right


def render(notes: Sequence[tuple[Optional[int], int]], ms_per_tick: float, first_tick: int = 0) -> np.ndarray:
    """The whole sound at once, as an (n, 2) int16 array: for tests and for writing a WAV file."""
    data = b''.join(Stream(notes, ms_per_tick, first_tick))
    return np.frombuffer(data, dtype='<i2').reshape(-1, 2)
