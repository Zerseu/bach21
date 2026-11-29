"""Playing notes, either with the built-in violin synthesizer or through a MIDI output.

Both go through winmm.dll, which every Windows has, so playback needs no extra package:

- The built-in synthesizer (synth.py) renders the sound block by block and streams it to the
  computer's normal sound output with waveOut, the same route as the system sounds. It works wherever
  the speakers work. The note highlight follows the position the sound card reports.
- A MIDI output (a synthesizer of Windows, a MIDI keyboard or interface) gets note-on and note-off
  messages on time. The Microsoft GS Wavetable Synth is one of these; on some computers Windows cannot
  open it at all ("undefined external error"), which is why the built-in synthesizer is the default.

On other systems live playback is not available; the GUI offers to open the MIDI file instead.

`python -m gui.playback` (from the project folder) lists the outputs and plays a short scale on the
built-in synthesizer; `python -m gui.playback "Microsoft GS Wavetable Synth"` tries that MIDI output.
"""
import ctypes
import sys
from typing import Optional

from PySide6.QtCore import QElapsedTimer, QObject, Qt, QTimer, Signal

from gui.synth import SAMPLE_RATE, Stream
from gui.vocab import TICKS_PER_QUARTER, Note, decode

BUILT_IN = 'Built-in synthesizer'    # the name shown for synth.py in the Sound list
DEFAULT_OUTPUT = 'Windows default'   # the name shown for the MIDI mapper

VIOLIN_PROGRAM = 40          # General MIDI instrument 41, counted from 0
VELOCITY = 88
CHANNEL = 0

MIDI_MAPPER = 0xFFFFFFFF     # (UINT)-1: the device id of the MIDI mapper
WAVE_MAPPER = 0xFFFFFFFF     # (UINT)-1: the default sound output
MOD_SWSYNTH = 7              # MIDIOUTCAPS.wTechnology of a software synthesizer
WHDR_DONE = 0x00000001       # WAVEHDR.dwFlags: the sound card is finished with the buffer
TIME_SAMPLES, TIME_BYTES = 0x0002, 0x0004
WAVE_BUFFERS = 8             # blocks queued ahead: 8 x 128 ms


class MIDIOUTCAPSW(ctypes.Structure):
    """What winmm says about a MIDI output (only the name and the kind are used)."""
    _fields_ = [('wMid', ctypes.c_uint16), ('wPid', ctypes.c_uint16), ('vDriverVersion', ctypes.c_uint32),
                ('szPname', ctypes.c_wchar * 32), ('wTechnology', ctypes.c_uint16),
                ('wVoices', ctypes.c_uint16), ('wNotes', ctypes.c_uint16), ('wChannelMask', ctypes.c_uint16),
                ('dwSupport', ctypes.c_uint32)]


class WAVEFORMATEX(ctypes.Structure):
    """The sound format: 16-bit stereo PCM at SAMPLE_RATE. Byte-packed, as in mmeapi.h."""
    _pack_ = 1
    _fields_ = [('wFormatTag', ctypes.c_uint16), ('nChannels', ctypes.c_uint16),
                ('nSamplesPerSec', ctypes.c_uint32), ('nAvgBytesPerSec', ctypes.c_uint32),
                ('nBlockAlign', ctypes.c_uint16), ('wBitsPerSample', ctypes.c_uint16), ('cbSize', ctypes.c_uint16)]


class WAVEHDR(ctypes.Structure):
    """One buffer of sound handed to the sound card."""
    _fields_ = [('lpData', ctypes.c_void_p), ('dwBufferLength', ctypes.c_uint32),
                ('dwBytesRecorded', ctypes.c_uint32), ('dwUser', ctypes.c_size_t), ('dwFlags', ctypes.c_uint32),
                ('dwLoops', ctypes.c_uint32), ('lpNext', ctypes.c_void_p), ('reserved', ctypes.c_size_t)]


class MMTIME(ctypes.Structure):
    """A playback position; the union `u` is 8 bytes, of which only the first 4 are used here."""
    _fields_ = [('wType', ctypes.c_uint32), ('u', ctypes.c_uint32), ('_rest', ctypes.c_uint32)]


def load_winmm():
    """winmm.dll with the argument types of the functions used, or None where there is none."""
    if sys.platform != 'win32':
        return None
    try:
        winmm = ctypes.WinDLL('winmm')
    except OSError:
        return None
    handle, uint, size_t = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t
    signatures = {
        'midiOutGetNumDevs': [],
        'midiOutGetDevCapsW': [size_t, ctypes.POINTER(MIDIOUTCAPSW), uint],
        'midiOutOpen': [ctypes.POINTER(handle), uint, size_t, size_t, uint],
        'midiOutShortMsg': [handle, uint],
        'midiOutReset': [handle],
        'midiOutClose': [handle],
        'midiOutGetErrorTextW': [uint, ctypes.c_wchar_p, uint],
        'waveOutOpen': [ctypes.POINTER(handle), uint, ctypes.POINTER(WAVEFORMATEX), size_t, size_t, uint],
        'waveOutPrepareHeader': [handle, ctypes.POINTER(WAVEHDR), uint],
        'waveOutWrite': [handle, ctypes.POINTER(WAVEHDR), uint],
        'waveOutUnprepareHeader': [handle, ctypes.POINTER(WAVEHDR), uint],
        'waveOutGetPosition': [handle, ctypes.POINTER(MMTIME), uint],
        'waveOutReset': [handle],
        'waveOutClose': [handle],
        'waveOutGetErrorTextW': [uint, ctypes.c_wchar_p, uint],
    }
    for name, argtypes in signatures.items():
        function = getattr(winmm, name)
        function.argtypes, function.restype = argtypes, uint
    return winmm


def error_text(winmm, function: str, result: int) -> str:
    """Windows' own wording of a winmm error, such as 'Undefined external error (error 1)'."""
    buffer = ctypes.create_unicode_buffer(256)
    if getattr(winmm, function)(result, buffer, len(buffer)) == 0 and buffer.value:
        return f'{buffer.value.rstrip(". ")} (error {result})'
    return f'error {result}'


class WaveOut(QObject):
    """Streams sound from a synth.Stream to the default sound output, a few blocks ahead.

    A 10 ms timer hands the sound card a new block whenever it has finished one, so a piece of any
    length starts at once. `finished` comes when the last block has been played; `failed` when Windows
    refuses the sound output, with `error` saying why.
    """
    finished = Signal()
    failed = Signal(str)

    def __init__(self, winmm=None, parent: Optional[QObject] = None):
        super().__init__(parent)
        self._winmm = winmm if winmm is not None else load_winmm()
        self.supported = self._winmm is not None
        self.error = ''
        self._handle: Optional[ctypes.c_void_p] = None
        self._stream = None
        self._queue: list[tuple[WAVEHDR, ctypes.Array]] = []     # buffers at the sound card, in order
        self._clock = QElapsedTimer()                             # fallback for the position
        self._timer = QTimer(self)
        self._timer.setInterval(10)
        self._timer.timeout.connect(self._pump)

    @property
    def active(self) -> bool:
        return self._handle is not None

    def start(self, stream: Stream) -> bool:
        """Starts playing the stream (stopping what was playing); False with `error` set if Windows refuses."""
        self.stop()
        if not self.supported:
            self.error = 'Live playback needs Windows.'
            return False
        fmt = WAVEFORMATEX(1, 2, SAMPLE_RATE, SAMPLE_RATE * 4, 4, 16, 0)     # PCM, stereo, 16 bits
        handle = ctypes.c_void_p()
        result = self._winmm.waveOutOpen(ctypes.byref(handle), WAVE_MAPPER, ctypes.byref(fmt), 0, 0, 0)
        if result != 0:
            self.error = f'The sound output could not be opened: {self._error_text(result)}.'
            return False
        self.error = ''
        self._handle, self._stream = handle, iter(stream)
        for _ in range(WAVE_BUFFERS):
            if not self._write_next():
                break
        if self.error:
            self.stop()
            return False
        self._clock.start()
        self._timer.start()
        return True

    def _write_next(self) -> bool:
        """Hands the sound card the next block; False at the end of the stream or on an error."""
        data = next(self._stream, None)
        if not data:
            return False
        buffer = ctypes.create_string_buffer(data, len(data))
        header = WAVEHDR()
        header.lpData, header.dwBufferLength = ctypes.addressof(buffer), len(data)
        size = ctypes.sizeof(WAVEHDR)
        result = self._winmm.waveOutPrepareHeader(self._handle, ctypes.byref(header), size)
        if result == 0:
            result = self._winmm.waveOutWrite(self._handle, ctypes.byref(header), size)
            if result != 0:
                self._winmm.waveOutUnprepareHeader(self._handle, ctypes.byref(header), size)
        if result != 0:
            self.error = f'The sound output refused the sound: {self._error_text(result)}.'
            return False
        self._queue.append((header, buffer))       # both must stay alive until the card is done
        return True

    def _error_text(self, result: int) -> str:
        return error_text(self._winmm, 'waveOutGetErrorTextW', result)

    def _pump(self):
        size = ctypes.sizeof(WAVEHDR)
        while self._queue and self._queue[0][0].dwFlags & WHDR_DONE:
            header, _ = self._queue.pop(0)
            self._winmm.waveOutUnprepareHeader(self._handle, ctypes.byref(header), size)
            if not self._write_next() and self.error:
                self.stop()
                self.failed.emit(self.error)
                return
        if not self._queue:
            self.stop()
            self.finished.emit()

    def position_ms(self) -> float:
        """How much of the stream has been heard, in milliseconds."""
        if self._handle is None:
            return 0.0
        mmtime = MMTIME(TIME_SAMPLES)
        if self._winmm.waveOutGetPosition(self._handle, ctypes.byref(mmtime), ctypes.sizeof(MMTIME)) == 0:
            if mmtime.wType == TIME_SAMPLES:
                return mmtime.u * 1000.0 / SAMPLE_RATE
            if mmtime.wType == TIME_BYTES:
                return mmtime.u / 4 * 1000.0 / SAMPLE_RATE
        return float(self._clock.elapsed())

    def stop(self):
        """Stops at once and gives every buffer back (waveOutReset marks them all done)."""
        self._timer.stop()
        if self._handle is not None:
            self._winmm.waveOutReset(self._handle)
            size = ctypes.sizeof(WAVEHDR)
            for header, _ in self._queue:
                self._winmm.waveOutUnprepareHeader(self._handle, ctypes.byref(header), size)
            self._winmm.waveOutClose(self._handle)
        self._handle, self._stream, self._queue = None, None, []


class MidiOut:
    """One open MIDI output of Windows.

    `supported` says whether this system has winmm at all; `available` whether an output is open, so
    that notes can be sent. `name` is the open output's name and `error` says why the last open or send
    failed ('' when nothing failed). Without an open output every send is a no-op.

    Outputs are chosen by name, never by number: Windows renumbers them when devices come and go.
    """

    def __init__(self, winmm=None):
        self._winmm = winmm if winmm is not None else load_winmm()
        self.supported = self._winmm is not None
        self.available = False
        self.name: Optional[str] = None
        self.error = ''
        self._handle = None

    def outputs(self) -> list[tuple[str, int, int]]:
        """The MIDI outputs Windows lists now, as (name, device id, technology), the default one first.

        midiOutGetNumDevs comes first on purpose: with Windows MIDI Services (Windows 11, 2026) it also
        brings winmm's device list up to date, and until it has been called in a process, opening or
        asking about a device can fail with "bad device id".
        """
        if not self.supported:
            return []
        result = [(DEFAULT_OUTPUT, MIDI_MAPPER, 0)]
        for device in range(self._winmm.midiOutGetNumDevs()):
            caps = MIDIOUTCAPSW()
            if self._winmm.midiOutGetDevCapsW(device, ctypes.byref(caps), ctypes.sizeof(caps)) == 0:
                result.append((caps.szPname, device, caps.wTechnology))
        return result

    def open(self, name: str) -> bool:
        """Opens the output called name (DEFAULT_OUTPUT: the MIDI mapper). Returns `available`; on
        failure `error` says why."""
        self.close()
        self.error = ''
        if not self.supported:
            self.error = 'Live playback needs Windows.'
            return False
        devices = [device for output, device, _ in self.outputs() if output == name]
        if not devices:
            self.error = f'{name} is not connected.'
            return False
        handle = ctypes.c_void_p()
        result = self._winmm.midiOutOpen(ctypes.byref(handle), devices[0], 0, 0, 0)
        if result != 0:
            self.error = f'{name} could not be opened: {error_text(self._winmm, "midiOutGetErrorTextW", result)}.'
            return False
        self._handle, self.name, self.available = handle, name, True
        self.reset_instrument()
        return True

    def reset_instrument(self):
        """Violin sound, at a clear volume (some programs leave the synthesizer quieter)."""
        self._send(0xC0 | CHANNEL, VIOLIN_PROGRAM, 0)
        self._send(0xB0 | CHANNEL, 7, 110)       # channel volume

    def _send(self, status: int, data1: int, data2: int) -> bool:
        """Sends one short message; False (and `error` set) when Windows refuses it."""
        if not self.available:
            return False
        result = self._winmm.midiOutShortMsg(self._handle, status | (data1 << 8) | (data2 << 16))
        if result != 0:
            self.error = f'{self.name} refused a note: {error_text(self._winmm, "midiOutGetErrorTextW", result)}.'
            return False
        return True

    def note_on(self, midi: int, velocity: int = VELOCITY) -> bool:
        return self._send(0x90 | CHANNEL, midi, velocity)

    def note_off(self, midi: int) -> bool:
        return self._send(0x80 | CHANNEL, midi, 0)

    def all_notes_off(self):
        self._send(0xB0 | CHANNEL, 123, 0)

    def close(self):
        if self.available:
            self._winmm.midiOutReset(self._handle)
            self._winmm.midiOutClose(self._handle)
        self.available, self.name, self._handle = False, None, None


class Player(QObject):
    """Plays a list of notes in time, and reports which note is sounding.

    With the built-in synthesizer (`builtin` True) the sound is streamed by WaveOut and the position
    comes from the sound card. With a MIDI output a running clock decides when each note-on and
    note-off is sent. Either way a 5 ms timer emits `position` as each note starts, so the GUI can
    follow the score without drifting even when it is busy for a moment.
    """
    position = Signal(int)       # index of the note that just started
    finished = Signal()
    failed = Signal(str)         # the output refused to play; playback has stopped

    def __init__(self, midi: MidiOut, audio: WaveOut, parent: Optional[QObject] = None):
        super().__init__(parent)
        self.midi = midi
        self.audio = audio
        self.builtin = True
        self.audio.finished.connect(self._on_audio_finished)
        self.audio.failed.connect(self._on_audio_failed)
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(5)
        self._timer.timeout.connect(self._tick)
        self._clock = QElapsedTimer()
        self._events: list[tuple[float, int, Optional[int], int]] = []   # (ms, order, midi, index)
        self._next = 0
        self._sounding: set[int] = set()

    @property
    def available(self) -> bool:
        """Whether Play can work: the built-in synthesizer on Windows, or an open MIDI output."""
        return self.audio.supported if self.builtin else self.midi.available

    @property
    def playing(self) -> bool:
        return self._timer.isActive()

    def play(self, notes: list[Note], start: int = 0, quarter_notes_per_minute: float = 96):
        """Starts playing notes[start:]. With MIDI each note sounds for 95% of its length, so repeated
        notes are heard as separate notes; the built-in synthesizer does the same in its own way."""
        self.stop()
        if not self.available or start >= len(notes):
            return
        ms_per_tick = 60000.0 / quarter_notes_per_minute / TICKS_PER_QUARTER
        events = []
        time = 0.0
        for index in range(start, len(notes)):
            note = notes[index]
            length = note.ticks * ms_per_tick
            # Order: note-offs (0) before the note-ons (1) of the same instant.
            events.append((time, 1, note.midi, index))
            if note.midi is not None:
                events.append((time + length * 0.95, 0, note.midi, index))
            time += length
        events.append((time, 2, None, -1))   # the end of the notes
        events.sort(key=lambda e: (e[0], e[1]))
        self._events, self._next = events, 0
        if self.builtin:
            first_tick = sum(note.ticks for note in notes[:start])    # for the accents on the beats
            stream = Stream([(note.midi, note.ticks) for note in notes[start:]], ms_per_tick, first_tick)
            if not self.audio.start(stream):
                self.failed.emit(self.audio.error)
                return
        else:
            self.midi.reset_instrument()
            self._clock.start()
        self._timer.start()
        self._tick()

    def stop(self):
        was_playing = self._timer.isActive()
        self._timer.stop()
        if self.builtin:
            self.audio.stop()
        else:
            for midi in self._sounding:
                self.midi.note_off(midi)
            self.midi.all_notes_off()
        self._sounding.clear()
        if was_playing:
            self.finished.emit()

    def preview(self, midi: Optional[int], milliseconds: int = 350):
        """Plays one note briefly, for example when a key is clicked."""
        if midi is None or not self.available or self.playing:
            return
        if self.builtin:
            if not self.audio.start(Stream([(midi, 1)], milliseconds)):
                self.failed.emit(self.audio.error)
        elif self.midi.note_on(midi, 80):
            QTimer.singleShot(milliseconds, lambda: self.midi.note_off(midi))

    def _tick(self):
        now = self.audio.position_ms() if self.builtin else self._clock.elapsed()
        while self._next < len(self._events) and self._events[self._next][0] <= now:
            _, kind, midi, index = self._events[self._next]
            self._next += 1
            if kind == 2:
                if not self.builtin:     # the built-in synthesizer ends with its reverb (_on_audio_finished)
                    self.stop()
                return
            if self.builtin:
                if kind == 1:
                    self.position.emit(index)
            elif kind == 0 and midi is not None:
                self.midi.note_off(midi)
                self._sounding.discard(midi)
            elif kind == 1:
                if midi is not None:
                    if not self.midi.note_on(midi):
                        self.stop()
                        self.failed.emit(self.midi.error)
                        return
                    self._sounding.add(midi)
                self.position.emit(index)

    def _on_audio_finished(self):
        if self._timer.isActive():
            self.stop()

    def _on_audio_failed(self, error: str):
        if self._timer.isActive():
            self.stop()
        self.failed.emit(error)


def _demo(name: Optional[str]) -> int:
    """Lists the outputs and plays a D minor scale, without the GUI."""
    from PySide6.QtCore import QCoreApplication
    app = QCoreApplication(sys.argv)
    midi, audio = MidiOut(), WaveOut()
    if not audio.supported:
        print('Live playback needs Windows (winmm).')
        return 1
    print('Outputs:')
    print(f'  {"":>7}  {BUILT_IN}  (the default; plays through the speakers)')
    for output, device, technology in midi.outputs():
        print(f'  {"default" if device == MIDI_MAPPER else device:>7}  {output}  (MIDI, technology {technology})')
    player = Player(midi, audio)
    if name and name != BUILT_IN:
        if not midi.open(name):
            print(midi.error)
            return 1
        player.builtin = False
    player.failed.connect(lambda error: (print(error), app.exit(1)))
    player.finished.connect(app.quit)
    scale = [decode(f'{pitch}_1') for pitch in ('D5', 'E5', 'F5', 'G5', 'A5', 'B-5', 'C6', 'D6')]   # quarter notes
    print(f'Playing a scale on {name or BUILT_IN}.')
    player.play(scale, 0, 96)
    if not player.playing:
        return 1
    return app.exec()


if __name__ == '__main__':
    sys.exit(_demo(sys.argv[1] if len(sys.argv) > 1 else None))
