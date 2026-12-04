"""Tests of the GUI's logic that need neither a screen nor a trained model (nor PyTorch or music21).

    python -m unittest discover -s gui/tests -t .        (from the project folder)

Where a test needs Qt it runs on Qt's "offscreen" platform, so no window ever appears.
"""
import os
import random
import sys
import time
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')   # before Qt starts: draw into memory, not on a screen

import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from gui.engraving import (BAR, SINGLE_VALUES, TREBLE, build_events, extend_layout, layout, layout_page,  # noqa: E402
                           split_value)
from gui import synth  # noqa: E402
from gui.playback import (DEFAULT_OUTPUT, MIDI_MAPPER, MOD_SWSYNTH, TIME_SAMPLES, WHDR_DONE,  # noqa: E402
                          MidiOut, Player, WaveOut)
from gui.seed_editor import SeedState  # noqa: E402
from gui.vocab import Vocabulary, decode, parse_pitch  # noqa: E402

WORDS = ['C5_0.25', 'D5_0.25', 'E5_0.25', 'F5_0.25', 'G5_0.25', 'A5_0.25', 'B5_0.25', 'C#5_0.25', 'E-5_0.25',
         'C5_0.5', 'D5_0.5', 'E5_1', 'G4_1.25', 'RST_0.25', 'RST_0.5', 'RST_4', 'A6_4', 'C3_0.25', 'F#4_0.75']


class VocabularyTest(unittest.TestCase):
    def test_pitch_parsing(self):
        self.assertEqual(parse_pitch('C4').midi, 60)
        self.assertEqual(parse_pitch('E-5').midi, 75)
        self.assertEqual(parse_pitch('C#5').alter, 1)
        self.assertEqual(parse_pitch('B-3').midi, 58)
        self.assertEqual(parse_pitch('C4').step, 28)
        with self.assertRaises(ValueError):
            parse_pitch('H2')

    def test_lookup(self):
        vocabulary = Vocabulary(WORDS)
        self.assertEqual(vocabulary.token(72, 2), 'C5_0.25')
        self.assertIsNone(vocabulary.token(72, 8))
        self.assertTrue(vocabulary.allows(None, 32))
        self.assertEqual(vocabulary.ticks_for(76), [2, 8])
        self.assertEqual(vocabulary.nearest_midi(72, 2, +1), 73)
        self.assertEqual(vocabulary.nearest_midi(72, 2, -1), 48)
        self.assertIn('never seen', vocabulary.suggestion(72, 8))


class EngravingTest(unittest.TestCase):
    def test_split_value_covers_every_length(self):
        for ticks in range(1, 97):
            parts = split_value(ticks)
            self.assertEqual(sum(p[0] for p in parts), ticks)
            self.assertTrue(all(p in SINGLE_VALUES for p in parts))

    def test_events_respect_barlines_and_ties(self):
        notes = [decode(t) for t in ['G4_1.25', 'C5_0.25', 'RST_4', 'A6_4', 'E5_1']]
        events, groups = build_events(notes, TREBLE)
        for event in events:
            self.assertLessEqual(event.offset % BAR + event.ticks, BAR, 'no event crosses a barline')
        for index, note in enumerate(notes):
            mine = [e for e in events if e.token == index]
            self.assertEqual(sum(e.ticks for e in mine), note.ticks)
            if not note.is_rest:
                self.assertTrue(all(e.tied_to_next for e in mine[:-1]))
                self.assertFalse(mine[-1].tied_to_next)

    def test_accidentals_hold_for_the_bar(self):
        notes = [decode(t) for t in ['C#5_0.25', 'C#5_0.25', 'C5_0.25', 'C#5_0.25']]
        events, _ = build_events(notes, TREBLE)
        self.assertEqual([e.accidental for e in events], [1, None, 0, 1])

    def test_beams_stay_within_a_beat(self):
        notes = [decode(t) for t in ['C5_0.25'] * 8 + ['F#4_0.75', 'C5_0.25']]
        events, groups = build_events(notes, TREBLE)
        self.assertEqual(len(groups), 3)
        for group in groups:
            beats = {events[i].offset // 8 for i in group}
            self.assertEqual(len(beats), 1)

    def test_layout_places_every_note_once_per_system(self):
        notes = [decode(t) for t in WORDS * 6]
        page = layout(notes, width=120.0)
        layout_page(page)
        placed = set()
        for system in page.systems:
            placed |= set(system.boxes)
            self.assertLessEqual(max(line.x2 for line in system.lines), 120.0 + 1e-6)
        self.assertEqual(placed, set(range(len(notes))))
        self.assertGreater(page.height, 0)
        tops = [s.y for s in page.systems]
        self.assertEqual(tops, sorted(tops))

    def test_empty_layout(self):
        page = layout([], width=None, trailing_space=10)
        self.assertEqual(len(page.systems), 1)

    def test_a_growing_piece_is_engraved_as_if_at_once(self):
        """extend_layout (the live display) must give exactly what a layout of the whole piece gives."""
        rng = random.Random(3)
        short = [word for word in WORDS if not word.endswith('_4')]
        for words in (short, short + ['A6_4', 'RST_4', 'E5_1', 'G4_1.25']):   # then with long notes, tied over barlines
            notes = [decode(rng.choice(words)) for _ in range(400)]
            width = 70.0
            count = 5
            page = layout(notes[:count], width, TREBLE, final_barline=False)
            continued = 0
            while count < len(notes):
                count = min(len(notes), count + rng.randrange(1, 30))
                before = list(page.systems)
                kept = extend_layout(page, notes[:count], width)
                whole = layout(notes[:count], width, TREBLE, final_barline=False)
                layout_page(page)
                layout_page(whole)
                self.assertEqual(page.systems, whole.systems)
                self.assertTrue(all(old is new for old, new in zip(before[:kept], page.systems)))   # really kept
                self.assertEqual([(e.token, e.offset, e.x) for e in page.events],
                                 [(e.token, e.offset, e.x) for e in whole.events])
                self.assertEqual(page.height, whole.height)
                continued += sum(system.continues for system in whole.systems)
        self.assertGreater(continued, 0)     # the long notes did put ties across system breaks


class SeedStateTest(unittest.TestCase):
    def setUp(self):
        self.state = SeedState()
        self.state.set_vocabulary(Vocabulary(WORDS), 8)

    def test_insert_and_refuse(self):
        state = self.state
        self.assertIsNone(state.insert(72))
        self.assertEqual(state.tokens, ['C5_0.25'])
        self.assertIsNotNone(state.insert(72, 8))       # C5 as a quarter is unknown
        self.assertEqual(len(state.tokens), 1)

    def test_letters_choose_the_nearest_octave(self):
        state = self.state
        state.insert_letter('C')
        state.insert_letter('E')
        self.assertEqual(state.tokens, ['C5_0.25', 'E5_0.25'])

    def test_selection_edits_and_undo(self):
        state = self.state
        for letter in 'CDE':
            state.insert_letter(letter)
        state.select(1)
        self.assertIsNone(state.set_ticks(4))           # D5 as an eighth exists
        self.assertEqual(state.tokens[1], 'D5_0.5')
        self.assertIsNotNone(state.transpose(1))        # no eighth above D5 in this vocabulary
        self.assertEqual(state.tokens[1], 'D5_0.5')     # a refused change changes nothing
        self.assertIsNone(state.transpose(-1))          # C5 is known as an eighth
        self.assertEqual(state.tokens[1], 'C5_0.5')
        state.undo()
        state.undo()
        self.assertEqual(state.tokens, ['C5_0.25', 'D5_0.25', 'E5_0.25'])
        state.redo()
        self.assertEqual(state.tokens[1], 'D5_0.5')

    def test_delete_keeps_a_selection(self):
        state = self.state
        for letter in 'CDE':
            state.insert_letter(letter)
        state.select(1)
        state.delete(backwards=False)
        self.assertEqual(state.tokens, ['C5_0.25', 'E5_0.25'])
        self.assertEqual(state.selected, 1)

    def test_maximum_length(self):
        state = self.state
        for _ in range(8):
            self.assertIsNone(state.insert(72))
        self.assertIn('looks back', state.insert(72))

    def test_unknown_tokens_are_removed_on_model_change(self):
        state = self.state
        state.set_tokens(['C5_0.25', 'D5_0.25'])
        message = state.set_vocabulary(Vocabulary(['C5_0.25', 'RST_0.25']), 8)
        self.assertEqual(state.tokens, ['C5_0.25'])
        self.assertIn('removed', message)

    def test_undo_never_brings_back_a_note_the_model_does_not_know(self):
        state = self.state
        state.set_tokens(['C5_0.25', 'D5_0.25', 'E5_0.25'])
        state.set_vocabulary(Vocabulary(['C5_0.25', 'E5_0.25']), 8)       # another model: no D5
        state.undo()                                                       # back to the phrase with the D5 in it
        self.assertEqual(state.tokens, ['C5_0.25', 'E5_0.25'])
        self.assertTrue(all(token in state.vocabulary for token in state.tokens))

    def test_octave_steps_must_land_on_a_known_note(self):
        state = self.state
        state.insert(72)                                                   # C5, a 16th
        self.assertIn('octave higher', state.transpose(12))               # no C6 in this vocabulary
        self.assertIsNone(state.transpose(-24))                           # C3 as a 16th is known
        self.assertEqual(state.tokens, ['C3_0.25'])


class FakeWinmm:
    """Stands in for winmm.dll. Like Windows 11 with Windows MIDI Services before its 2026 fix, it
    answers "bad device id" (2) to every MIDI open until midiOutGetNumDevs has been called once.
    Devices listed in `failing` (MIDI device ids, MIDI_MAPPER, or 'wave' for the sound output) answer
    1, "undefined external error", as the GS Wavetable Synth does on some computers. The sound card
    plays every buffer the moment it gets it."""

    def __init__(self, devices, failing=()):
        self.devices = devices                 # [(name, technology)], by device id
        self.failing = set(failing)
        self.enumerated = False
        self.opened = []
        self.sent = []
        self.send_result = 0
        self.played_bytes = 0

    def midiOutGetNumDevs(self):
        self.enumerated = True
        return len(self.devices)

    def midiOutGetDevCapsW(self, device, caps, size):
        if not self.enumerated:
            return 2
        caps._obj.szPname, caps._obj.wTechnology = self.devices[device]
        return 0

    def midiOutOpen(self, handle, device, callback, instance, flags):
        if not self.enumerated:
            return 2
        if device in self.failing:
            return 1
        handle._obj.value = 100 + len(self.opened)
        self.opened.append(device)
        return 0

    def midiOutShortMsg(self, handle, message):
        self.sent.append(message)
        return self.send_result

    def midiOutReset(self, handle):
        return 0

    def midiOutClose(self, handle):
        return 0

    def midiOutGetErrorTextW(self, result, buffer, length):
        buffer.value = {1: 'Undefined external error.', 2: 'The specified device identifier is out of range.'}.get(
            result, 'Something else went wrong.')
        return 0

    waveOutGetErrorTextW = midiOutGetErrorTextW

    def waveOutOpen(self, handle, device, fmt, callback, instance, flags):
        if 'wave' in self.failing:
            return 1
        assert (fmt._obj.nChannels, fmt._obj.wBitsPerSample, fmt._obj.nBlockAlign) == (2, 16, 4)
        handle._obj.value = 900
        return 0

    def waveOutPrepareHeader(self, handle, header, size):
        return 0

    def waveOutWrite(self, handle, header, size):
        self.played_bytes += header._obj.dwBufferLength
        header._obj.dwFlags |= WHDR_DONE
        return 0

    def waveOutUnprepareHeader(self, handle, header, size):
        return 0

    def waveOutGetPosition(self, handle, mmtime, size):
        mmtime._obj.wType, mmtime._obj.u = TIME_SAMPLES, self.played_bytes // 4
        return 0

    def waveOutReset(self, handle):
        return 0

    def waveOutClose(self, handle):
        return 0


class MidiOutTest(unittest.TestCase):
    DEVICES = [('Default App Loopback (A)', 1), ('Microsoft GS Wavetable Synth', MOD_SWSYNTH),
               ('General MIDI Synth', MOD_SWSYNTH)]

    def test_lists_devices_before_opening(self):
        winmm = FakeWinmm(self.DEVICES)
        out = MidiOut(winmm)
        self.assertTrue(out.open(DEFAULT_OUTPUT))
        self.assertEqual((out.name, winmm.opened, out.error), (DEFAULT_OUTPUT, [MIDI_MAPPER], ''))
        self.assertEqual(winmm.sent[0], 0xC0 | (40 << 8))          # violin
        self.assertEqual([name for name, _, _ in out.outputs()][:2], [DEFAULT_OUTPUT, 'Default App Loopback (A)'])

    def test_open_by_name(self):
        winmm = FakeWinmm(self.DEVICES)
        out = MidiOut(winmm)
        self.assertTrue(out.open('General MIDI Synth'))
        self.assertEqual((out.name, winmm.opened), ('General MIDI Synth', [2]))
        self.assertFalse(out.open('USB keyboard'))
        self.assertEqual(out.error, 'USB keyboard is not connected.')

    def test_windows_cannot_open_it(self):
        out = MidiOut(FakeWinmm(self.DEVICES, failing=[MIDI_MAPPER]))
        self.assertFalse(out.open(DEFAULT_OUTPUT))
        self.assertFalse(out.note_on(60))
        self.assertEqual(out.error, 'Windows default could not be opened: Undefined external error (error 1).')

    def test_refused_note(self):
        winmm = FakeWinmm(self.DEVICES)
        out = MidiOut(winmm)
        out.open(DEFAULT_OUTPUT)
        winmm.send_result = 7
        self.assertFalse(out.note_on(60))
        self.assertIn('refused a note', out.error)

    def test_other_systems(self):
        if sys.platform != 'win32':
            out = MidiOut()
            self.assertFalse(out.supported or out.open(DEFAULT_OUTPUT))
            self.assertEqual(out.outputs(), [])
            self.assertFalse(WaveOut().supported)


class SynthTest(unittest.TestCase):
    MS_PER_TICK = 60000 / 96 / 8          # quarter = 96

    def test_pitch_and_level(self):
        sound = synth.render([(69, 16)], self.MS_PER_TICK)[:, 0] / 32768
        part = sound[3000:12000] * np.hanning(9000)
        spectrum = np.abs(np.fft.rfft(part, 1 << 17))
        strongest = np.fft.rfftfreq(1 << 17, 1 / synth.SAMPLE_RATE)[spectrum.argmax()]
        self.assertAlmostEqual(strongest, 440, delta=3)
        self.assertLess(np.abs(sound).max(), 0.99)
        self.assertGreater(np.abs(sound).max(), 0.2)

    def test_timing(self):
        # A quarter rest, then a quarter note: silence first, then sound, then the reverb tail.
        stream = synth.Stream([(None, 8), (64, 8)], self.MS_PER_TICK)
        sound = synth.render([(None, 8), (64, 8)], self.MS_PER_TICK)
        quarter = int(0.625 * synth.SAMPLE_RATE)
        self.assertEqual(len(sound), stream.total_frames)
        self.assertEqual(np.abs(sound[:quarter - 10]).max(), 0)
        self.assertGreater(np.abs(sound[quarter:2 * quarter]).max(), 3000)
        self.assertEqual(stream.music_frames, 2 * quarter)


def application() -> QApplication:
    """The one Qt application of the test run."""
    return QApplication.instance() or QApplication([])


class PlayerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = application()

    def run_until(self, done, seconds=10.0):
        clock = time.time()
        while not done() and time.time() - clock < seconds:
            self.app.processEvents()
            time.sleep(0.002)

    def test_builtin_synthesizer(self):
        winmm = FakeWinmm(MidiOutTest.DEVICES)
        player = Player(MidiOut(winmm), WaveOut(winmm))
        positions, finished = [], []
        player.position.connect(positions.append)
        player.finished.connect(lambda: finished.append(True))
        notes = [decode(token) for token in ('D5_0.5', 'RST_0.5', 'F5_0.25', 'A5_0.25')]
        player.play(notes, 1, 120)
        self.assertTrue(player.playing)
        self.run_until(lambda: finished)
        self.assertEqual((positions, finished), ([1, 2, 3], [True]))
        expected = synth.Stream([(None, 4), (77, 2), (81, 2)], 60000 / 120 / 8).total_frames * 4
        self.assertEqual(winmm.played_bytes, expected)
        self.assertEqual(winmm.sent, [])                            # nothing went to MIDI

    def test_no_sound_output(self):
        winmm = FakeWinmm(MidiOutTest.DEVICES, failing=['wave'])
        player = Player(MidiOut(winmm), WaveOut(winmm))
        errors = []
        player.failed.connect(errors.append)
        player.play([decode('D5_1')])
        self.assertFalse(player.playing)
        self.assertEqual(errors, ['The sound output could not be opened: Undefined external error (error 1).'])


class SplashTest(unittest.TestCase):
    def test_every_step_inks_one_note_of_the_motif(self):
        application()
        from gui import theme
        from gui.render import MusicFont
        from gui.splash import HEIGHT, MOTIF, WIDTH, Splash
        theme.load_fonts()
        splash = Splash(MusicFont())
        self.assertEqual([decode(token).pitch.label for token in MOTIF], ['B♭4', 'A4', 'C5', 'B4'])   # B, A, C, H
        self.assertEqual(sum(decode(token).ticks for token in MOTIF), BAR)                             # one bar
        self.assertEqual((splash.width(), splash.height()), (WIDTH, HEIGHT))
        for step in range(1, 7):                    # more steps than notes must do no harm
            splash.advance(f'step {step}')
            self.assertEqual(splash.inked, min(step, len(MOTIF)))
        self.assertEqual(splash.status, 'step 6')
        page = splash.grab().toImage()              # drawing the page works, and puts ink on the paper
        self.assertGreater(len({page.pixel(x, HEIGHT // 2 + 20) for x in range(0, WIDTH, 2)}), 4)


if __name__ == '__main__':
    unittest.main()
