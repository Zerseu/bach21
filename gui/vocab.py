"""What a trained model can read and write: its vocabulary of note tokens, as pitches and durations.

A note token joins a pitch and a duration, for example 'C#5_0.5' (C sharp 5, an eighth note) or 'RST_1'
(a quarter rest). The model only knows the combinations it met in training, so not every pitch exists
with every duration. The seed editor uses this module to offer only tokens the model accepts.

Durations are handled as whole numbers of 32nd notes ("ticks"): 'C5_0.5' lasts 4 ticks. All token
durations lie on that grid (data.DURATION_GRID), so tick arithmetic is exact.

Nothing here imports music21 or PyTorch, so it is fast to import and easy to test.
"""
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Optional

TICKS_PER_QUARTER = 8          # one tick is a 32nd note
REST = 'RST'                   # pitch part of a rest token (data.REST_TOKEN)
LETTERS = 'CDEFGAB'
LETTER_SEMITONES = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
ALTERS = {'': 0, '#': 1, '##': 2, '-': -1, '--': -2}   # music21's spelling: '-' is a flat
_PITCH_PATTERN = re.compile(r'^([A-G])(##|#|--|-)?(\d+)$')


@dataclass(frozen=True)
class Pitch:
    """A spelled pitch as music21 writes it in the tokens, for example 'E-5' (E flat 5)."""
    name: str     # 'E-5'
    letter: str   # 'E'
    alter: int    # -1 flat, 0 natural, +1 sharp (+-2 for double accidentals)
    octave: int   # 5; octave 4 starts at middle C
    midi: int     # 75

    @property
    def step(self) -> int:
        """Diatonic step number: octave * 7 + letter index, so C4 = 28 and every staff line or space is
        one step. Used to place the note on the staff."""
        return self.octave * 7 + LETTERS.index(self.letter)

    @property
    def label(self) -> str:
        """Readable name with real accidental signs, for example 'E♭5'."""
        sign = {-2: '♭♭', -1: '♭', 0: '', 1: '♯', 2: '♯♯'}[self.alter]
        return f'{self.letter}{sign}{self.octave}'


def parse_pitch(name: str) -> Pitch:
    """Parses a music21 pitch name such as 'C#5', 'B-3' or 'G4'. Raises ValueError for anything else."""
    match = _PITCH_PATTERN.match(name)
    if not match:
        raise ValueError(f'Not a pitch name: {name!r}')
    letter, accidental, octave = match.group(1), match.group(2) or '', int(match.group(3))
    alter = ALTERS[accidental]
    return Pitch(name, letter, alter, octave, 12 * (octave + 1) + LETTER_SEMITONES[letter] + alter)


def natural_pitch(step: int) -> tuple[str, int]:
    """Letter name and MIDI number of the natural note on a diatonic step: 28 -> ('C4', 60)."""
    octave, index = divmod(step, 7)
    letter = LETTERS[index]
    return f'{letter}{octave}', 12 * (octave + 1) + LETTER_SEMITONES[letter]


def ticks_of(quarter_length: float) -> int:
    """Duration in quarter notes -> whole 32nd notes (0.5 -> 4)."""
    return int(round(quarter_length * TICKS_PER_QUARTER))


NOTE_NAMES = {1: '32nd', 2: '16th', 3: 'dotted 16th', 4: 'eighth', 6: 'dotted eighth', 7: 'double-dotted eighth',
              8: 'quarter', 12: 'dotted quarter', 14: 'double-dotted quarter', 16: 'half', 24: 'dotted half',
              28: 'double-dotted half', 32: 'whole', 48: 'dotted whole'}


def duration_label(ticks: int) -> str:
    """A duration as a fraction of a whole note, the way musicians count: 4 ticks -> '1/8', 32 -> '1'."""
    value = Fraction(ticks, 32)
    return str(value.numerator) if value.denominator == 1 else f'{value.numerator}/{value.denominator}'


def duration_name(ticks: int) -> str:
    """A duration in words: 'dotted quarter', or a fraction of a whole note ('5/16') when it has no
    single-note name."""
    if ticks in NOTE_NAMES:
        return NOTE_NAMES[ticks]
    if ticks % 32 == 0:
        return f'{ticks // 32} whole notes'
    return duration_label(ticks)


@dataclass(frozen=True)
class Note:
    """One token, decoded: a pitch (None for a rest) and a duration in ticks."""
    token: str
    pitch: Optional[Pitch]
    ticks: int

    @property
    def is_rest(self) -> bool:
        return self.pitch is None

    @property
    def midi(self) -> Optional[int]:
        return None if self.pitch is None else self.pitch.midi


def decode(token: str) -> Note:
    """'C#5_0.5' -> Note(pitch C#5, 4 ticks); 'RST_1' -> a rest of 8 ticks."""
    name, _, quarter_length = token.rpartition('_')
    pitch = None if name == REST else parse_pitch(name)
    return Note(token, pitch, ticks_of(float(quarter_length)))


class Vocabulary:
    """The tokens of one model, indexed by pitch and duration.

    Pitches are addressed by MIDI number. The vocabulary spells every MIDI number one way (music21's
    default: C#, E-, F#, G#, B-), so a MIDI number and a duration identify at most one token.
    """

    def __init__(self, words: Iterable[str]):
        self.words: list[str] = list(words)
        self._known: frozenset[str] = frozenset(self.words)
        self._tokens: dict[tuple[Optional[int], int], str] = {}   # (MIDI or None for a rest, ticks) -> token
        self.spelling: dict[int, Pitch] = {}                     # MIDI -> the vocabulary's pitch
        for word in self.words:
            note = decode(word)
            self._tokens[(note.midi, note.ticks)] = word
            if note.pitch is not None:
                self.spelling.setdefault(note.pitch.midi, note.pitch)
        self.midis: list[int] = sorted(self.spelling)
        self.note_ticks: list[int] = sorted({ticks for midi, ticks in self._tokens if midi is not None})
        self.rest_ticks: list[int] = sorted({ticks for midi, ticks in self._tokens if midi is None})

    def __len__(self) -> int:
        return len(self.words)

    def __contains__(self, token: str) -> bool:
        return token in self._known

    def token(self, midi: Optional[int], ticks: int) -> Optional[str]:
        """The token for a pitch (None = rest) and a duration, or None if the model does not know it."""
        return self._tokens.get((midi, ticks))

    def allows(self, midi: Optional[int], ticks: int) -> bool:
        """Whether the model knows this pitch (None = rest) with this duration."""
        return (midi, ticks) in self._tokens

    def ticks_for(self, midi: Optional[int]) -> list[int]:
        """Every duration the model knows for a pitch (None = rest), shortest first."""
        if midi is None:
            return self.rest_ticks
        return [ticks for ticks in self.note_ticks if (midi, ticks) in self._tokens]

    def midis_for(self, ticks: int) -> list[int]:
        """Every pitch (MIDI) the model knows with this duration, lowest first."""
        return [midi for midi in self.midis if (midi, ticks) in self._tokens]

    def nearest_midi(self, midi: int, ticks: int, direction: int = 0) -> Optional[int]:
        """The closest pitch to `midi` that exists with this duration.

        direction > 0 only looks upwards from midi + 1, direction < 0 downwards from midi - 1, 0 looks
        both ways starting at midi itself (ties go upwards). None if there is no such pitch.
        """
        candidates = self.midis_for(ticks)
        if direction > 0:
            return next((m for m in candidates if m > midi), None)
        if direction < 0:
            return next((m for m in reversed(candidates) if m < midi), None)
        if not candidates:
            return None
        return min(candidates, key=lambda m: (abs(m - midi), -m))

    def suggestion(self, midi: Optional[int], ticks: int) -> str:
        """A short sentence on why a pitch and duration cannot be used, and what can be used instead."""
        if midi is not None and midi not in self.spelling:
            low, high = self.spelling[self.midis[0]].label, self.spelling[self.midis[-1]].label
            return f'That note is outside the range of this model, {low} to {high}.'
        what = 'a rest' if midi is None else self.spelling[midi].label
        others = self.ticks_for(midi)
        if not others:
            return f'This model has never seen {what}.'
        listed = ', '.join(duration_name(t) for t in others[:7]) + (', \u2026' if len(others) > 7 else '')
        kind = 'rest' if midi is None else 'note'
        return (f'This model has never seen {what} as a {duration_name(ticks)} {kind}. '
                f'It knows it as: {listed}.')
