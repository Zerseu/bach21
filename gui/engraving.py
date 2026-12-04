"""Engraving: turns a list of notes and rests into positioned music symbols, ready to draw.

The result is a display list of simple primitives (font glyphs, lines, beams, ties) that render.py draws
with the Bravura music font. Nothing here draws or imports Qt, so the layout can be tested on its own.

Units and coordinates. Everything is measured in staff spaces (sp), the distance between two staff lines.
Within one line of music ("system") x grows to the right from the left end of the staff, and y grows
downwards from the top staff line, so the five lines lie at y = 0, 1, 2, 3, 4. Glyph positions are the
glyph's origin (its baseline point), as defined by SMuFL, the standard Bravura follows: a notehead drawn
at y sits on the line or space at y.

The rules are a simplified version of common engraving practice:
- bars of 4/4; a note that crosses a barline is split into tied notes, and every length is written as a
  standard value (whole, half, quarter, eighth, 16th, 32nd, with up to two dots) or as tied values;
- eighths and shorter notes that lie within one beat are beamed together, other short notes get flags;
- accidentals hold until the end of the bar, so a natural sign cancels an earlier sharp or flat;
- stems point away from the middle line; a beam follows the melody but rises or falls at most one space.
"""
import math
from dataclasses import dataclass, field
from typing import Optional

from gui.vocab import Note

# ----- Bravura glyphs (SMuFL code points) and their metrics, from Bravura's metadata (y points up there,
# here bounding boxes are converted to y pointing down: (left, top, right, bottom) relative to the origin).

GLYPHS = {   # name: SMuFL code point (private use area; Bravura draws them)
    'gClef': 0xE050, 'fClef': 0xE062, 'timeSig4': 0xE084, 'noteheadWhole': 0xE0A2, 'noteheadHalf': 0xE0A3,
    'noteheadBlack': 0xE0A4, 'flag8thUp': 0xE240, 'flag8thDown': 0xE241, 'flag16thUp': 0xE242,
    'flag16thDown': 0xE243, 'flag32ndUp': 0xE244, 'flag32ndDown': 0xE245, 'accidentalFlat': 0xE260,
    'accidentalNatural': 0xE261, 'accidentalSharp': 0xE262, 'accidentalDoubleSharp': 0xE263,
    'accidentalDoubleFlat': 0xE264, 'restWhole': 0xE4E3, 'restHalf': 0xE4E4, 'restQuarter': 0xE4E5,
    'rest8th': 0xE4E6, 'rest16th': 0xE4E7, 'rest32nd': 0xE4E8, 'augmentationDot': 0xE1E7,
    'metNoteQuarterUp': 0xECA5,
}
GLYPHS = {name: chr(code) for name, code in GLYPHS.items()}
BOXES = {   # name: (left, top, right, bottom) in sp, y down
    'gClef': (0.0, -4.392, 2.684, 2.632), 'fClef': (-0.02, -1.048, 2.736, 2.54),
    'timeSig4': (0.08, -1.004, 1.8, 1.0),
    'noteheadWhole': (0.0, -0.5, 1.688, 0.5), 'noteheadHalf': (0.0, -0.5, 1.18, 0.5),
    'noteheadBlack': (0.0, -0.5, 1.18, 0.5),
    'flag8thUp': (0.0, -0.036, 1.056, 3.24), 'flag8thDown': (0.0, -3.232, 1.224, 0.056),
    'flag16thUp': (0.0, -0.008, 1.116, 3.252), 'flag16thDown': (0.0, -3.248, 1.164, 0.036),
    'flag32ndUp': (0.0, -0.596, 1.044, 3.248), 'flag32ndDown': (0.0, -3.248, 1.092, 0.688),
    'accidentalFlat': (0.0, -1.756, 0.904, 0.7), 'accidentalNatural': (0.0, -1.364, 0.672, 1.34),
    'accidentalSharp': (0.0, -1.4, 0.996, 1.392), 'accidentalDoubleSharp': (0.0, -0.5, 0.988, 0.5),
    'accidentalDoubleFlat': (0.0, -1.748, 1.644, 0.7),
    'restWhole': (0.0, -0.036, 1.128, 0.54), 'restHalf': (0.0, -0.568, 1.128, 0.008),
    'restQuarter': (0.004, -1.492, 1.08, 1.5), 'rest8th': (0.0, -0.696, 0.988, 1.004),
    'rest16th': (0.0, -0.716, 1.28, 2.0), 'rest32nd': (0.0, -1.704, 1.452, 2.0),
    'augmentationDot': (0.0, -0.2, 0.4, 0.2), 'metNoteQuarterUp': (0.0, -2.752, 1.328, 0.564),
}
# Where a stem meets a flag (SMuFL anchors stemUpNW / stemDownSW, y down).
FLAG_ANCHOR = {'flag8thUp': (0.0, 0.04), 'flag16thUp': (0.0, 0.088), 'flag32ndUp': (0.0, -0.376),
               'flag8thDown': (0.0, -0.132), 'flag16thDown': (0.0, -0.128), 'flag32ndDown': (0.0, 0.448)}
STEM_ATTACH_Y = 0.168        # stems start this far above (stem up) or below (stem down) the notehead centre

# Bravura's engraving defaults, in sp.
STAFF_LINE = 0.13
STEM = 0.12
LEDGER = 0.16
LEDGER_EXTENSION = 0.4
BEAM = 0.5
BEAM_GAP = 0.25              # between two beams
THIN_BARLINE = 0.16
THICK_BARLINE = 0.5

# ----- time and note values

BAR = 32                     # ticks (32nd notes) in a 4/4 bar
BEAT = 8                     # ticks in a quarter-note beat
BASE_NAMES = ('whole', 'half', 'quarter', 'eighth', '16th', '32nd')   # index = "base"; lasts 32 >> base ticks
# Every length that fits one symbol, longest first: (ticks, base, dots). Dots add half and a quarter.
SINGLE_VALUES = sorted(
    [(32 >> base, base, 0) for base in range(6)]
    + [((32 >> base) * 3 // 2, base, 1) for base in range(1, 5)]
    + [((32 >> base) * 7 // 4, base, 2) for base in range(1, 4)],
    reverse=True)

# ----- horizontal spacing, in sp

CLEF_X = 0.6                 # left edge of the clef
HEADER_GAP = 1.2             # between the clef (or time signature) and the first note
BAR_GAP = 1.1                # between a barline and the next note
ACCIDENTAL_GAP = 0.22        # between an accidental and its notehead
DOT_GAP = 0.3                # between a notehead and its first dot, and between dots
MIN_GAP = 0.6                # at least this much free space after a note's symbols


def split_value(ticks: int) -> list[tuple[int, int, int]]:
    """Writes a length of up to one bar as standard values, longest first: 10 ticks -> [(8, quarter, 0),
    (2, 16th, 0)], i.e. a quarter tied to a 16th. Every whole number of ticks works, since a 32nd is 1."""
    parts = []
    while ticks > 0:
        value = next(v for v in SINGLE_VALUES if v[0] <= ticks)
        parts.append(value)
        ticks -= value[0]
    return parts


def duration_space(ticks: int) -> float:
    """Room a note of this length gets, notehead included. It grows with the logarithm of the length,
    as in engraved music, so a half note takes less than twice the room of a quarter."""
    return 1.6 + 1.25 * math.log2(ticks)


# ----- the symbols of the music, before they get x positions


@dataclass
class Event:
    """One written symbol: a note or rest of a single standard value. A token whose length needs several
    values (or crosses a barline) becomes several events joined by ties."""
    token: int                    # index of the note in the input list
    rest: bool
    step: int                     # diatonic step of the note (see vocab.Pitch.step); 0 for rests
    alter: int                    # -1, 0, +1 (+-2): the note's sharp or flat
    offset: int                   # start, in ticks from the beginning
    ticks: int
    base: int                     # index into BASE_NAMES
    dots: int
    tied_to_next: bool = False    # a tie leads to the next event (same note, continued)
    continued: bool = False       # this event is the tied continuation of a previous one
    accidental: Optional[int] = None   # alteration to print in front of the notehead, if any
    stem_up: bool = True
    beam_group: Optional[int] = None   # index of its beam group, None for flags or no stem
    x: float = 0.0                # left edge of the notehead or rest, set by the horizontal layout
    system: Optional['System'] = None  # the system it was placed on

    @property
    def bar(self) -> int:
        return self.offset // BAR

    @property
    def flags(self) -> int:
        """Number of flags or beams: 1 for an eighth, 2 for a 16th, 3 for a 32nd."""
        return max(0, self.base - 2)

    @property
    def has_stem(self) -> bool:
        return not self.rest and self.base >= 1


@dataclass
class Clef:
    """A clef: its glyph, the line its glyph origin sits on, and the step of the top staff line."""
    glyph: str
    glyph_y: float
    top_step: int

    @property
    def middle_step(self) -> int:
        return self.top_step - 4

    def y(self, step: int) -> float:
        """Vertical position of a diatonic step."""
        return (self.top_step - step) * 0.5


TREBLE = Clef('gClef', 3.0, 38)   # top line F5, glyph centred on the G4 line
BASS = Clef('fClef', 1.0, 26)     # top line A3, glyph on the F3 line


def choose_clef(midis: list[int]) -> Clef:
    """Treble clef unless most of the pitches lie below middle C."""
    if not midis:
        return TREBLE
    below = sum(midi < 60 for midi in midis)
    return BASS if below > len(midis) / 2 else TREBLE


def build_events(notes: list[Note], clef: Clef, first_token: int = 0, first_offset: int = 0,
                 carried: bool = False) -> tuple[list[Event], list[list[int]]]:
    """Splits the notes into written events, then sets ties, accidentals, beams and stem directions.

    Returns the events and the beam groups (each a list of event indexes). The last three arguments
    are for the end of a longer piece (see extend_layout): first_token is the number its first note
    has in that piece and first_offset the time it starts at, in ticks, which must be a barline.
    carried says that this first note is only the rest of a note that began before the barline, so
    it is written as a tied continuation.
    """
    events: list[Event] = []
    offset = first_offset
    for index, note in enumerate(notes, start=first_token):
        remaining = note.ticks
        first = not (carried and index == first_token)
        while remaining > 0:
            segment = min(remaining, (offset // BAR + 1) * BAR - offset)   # up to the next barline
            for ticks, base, dots in split_value(segment):
                pitch = note.pitch
                events.append(Event(index, pitch is None, pitch.step if pitch else 0, pitch.alter if pitch else 0,
                                    offset, ticks, base, dots, continued=not first))
                first = False
                offset += ticks
            remaining -= segment
        if not note.is_rest:
            # Every event of a note but its last is tied to the next one.
            for event in events[len(events) - _count_events(events, index):-1]:
                event.tied_to_next = True

    # Accidentals hold for the rest of the bar, per staff position. A tied continuation needs none.
    state: dict[int, int] = {}
    bar = -1
    for event in events:
        if event.bar != bar:
            bar, state = event.bar, {}
        if event.rest or event.continued:
            continue
        if state.get(event.step, 0) != event.alter:
            event.accidental = event.alter
            state[event.step] = event.alter

    # Beams: neighbouring eighths (or shorter) that lie within one beat. A lone one keeps its flag.
    groups: list[list[int]] = []
    current: list[int] = []
    for i, event in enumerate(events):
        beamable = (event.has_stem and event.flags > 0
                    and event.offset // BEAT == (event.offset + event.ticks - 1) // BEAT)
        if beamable and current and events[current[-1]].offset // BEAT == event.offset // BEAT \
                and events[current[-1]].offset + events[current[-1]].ticks == event.offset:
            current.append(i)
            continue
        if len(current) > 1:
            groups.append(current)
        current = [i] if beamable else []
    if len(current) > 1:
        groups.append(current)
    for number, group in enumerate(groups):
        for i in group:
            events[i].beam_group = number

    # Stems point away from the middle line; a beamed group follows its note farthest from it.
    middle = clef.middle_step
    for event in events:
        if event.has_stem and event.beam_group is None:
            event.stem_up = event.step < middle
    for group in groups:
        steps = [events[i].step for i in group]
        up = (max(steps) - middle) < (middle - min(steps))   # equal distance: down, as for the middle line
        for i in group:
            events[i].stem_up = up
    return events, groups


def _count_events(events: list[Event], token: int) -> int:
    """How many events at the end of the list belong to the given token."""
    count = 0
    for event in reversed(events):
        if event.token != token:
            break
        count += 1
    return count


# ----- the display list


@dataclass
class Glyph:
    name: str                     # key of GLYPHS
    x: float
    y: float
    token: Optional[int]          # the note it belongs to, None for clefs and the like

    @property
    def box(self) -> tuple[float, float, float, float]:
        left, top, right, bottom = BOXES[self.name]
        return self.x + left, self.y + top, self.x + right, self.y + bottom


@dataclass
class Line:
    x1: float
    y1: float
    x2: float
    y2: float
    width: float
    token: Optional[int]


@dataclass
class Beam:
    """A beam segment from x1 to x2: its top edge goes from y1 to y2 and it is BEAM thick."""
    x1: float
    y1: float
    x2: float
    y2: float
    token: Optional[int]


@dataclass
class Tie:
    """A tie from x1 to x2 at height y, curving downwards (below=True) or upwards."""
    x1: float
    x2: float
    y: float
    below: bool
    token: Optional[int]


@dataclass
class NoteBox:
    """Where one note (token) ended up on a system: for hit testing, highlighting and the caret."""
    left: float                   # left edge, accidental included
    right: float                  # where the next note's room starts
    top: float
    bottom: float
    head_x: float                 # left edge of its first notehead or rest
    head_y: float


@dataclass
class System:
    """One line of music."""
    width: float
    first_token: int = 0
    end_token: int = 0            # one past the last token that starts on this system
    glyphs: list[Glyph] = field(default_factory=list)
    lines: list[Line] = field(default_factory=list)
    beams: list[Beam] = field(default_factory=list)
    ties: list[Tie] = field(default_factory=list)
    boxes: dict[int, NoteBox] = field(default_factory=dict)
    top: float = -2.0             # highest point drawn (y), to stack systems
    bottom: float = 6.0           # lowest point drawn
    y: float = 0.0                # position of the top staff line on the page (set by layout_page)
    content_end: float = 0.0      # x after the last note
    continues: bool = False       # begins with the tied rest of a note that started on the system before

    def add_glyph(self, name: str, x: float, y: float, token: Optional[int]):
        glyph = Glyph(name, x, y, token)
        self.glyphs.append(glyph)
        self._extend(glyph.box[1], glyph.box[3])
        return glyph

    def add_line(self, x1: float, y1: float, x2: float, y2: float, width: float, token: Optional[int]):
        self.lines.append(Line(x1, y1, x2, y2, width, token))
        self._extend(min(y1, y2), max(y1, y2))

    def _extend(self, top: float, bottom: float):
        self.top = min(self.top, top)
        self.bottom = max(self.bottom, bottom)


@dataclass
class Layout:
    """A laid-out piece: its systems, top to bottom, and where every note went."""
    systems: list[System]
    events: list[Event]
    clef: Clef
    height: float = 0.0           # of the whole page, in sp, when stacked by layout_page

    def system_of(self, token: int) -> Optional[int]:
        """Index of the system where a token starts."""
        for number, system in enumerate(self.systems):
            if token in system.boxes:
                return number
        return None


# ----- horizontal layout


def _head_name(event: Event) -> str:
    if event.rest:
        return ('restWhole', 'restHalf', 'restQuarter', 'rest8th', 'rest16th', 'rest32nd')[event.base]
    return ('noteheadWhole', 'noteheadHalf')[event.base] if event.base < 2 else 'noteheadBlack'


def _accidental_name(alter: int) -> str:
    return {-2: 'accidentalDoubleFlat', -1: 'accidentalFlat', 0: 'accidentalNatural',
            1: 'accidentalSharp', 2: 'accidentalDoubleSharp'}[alter]


def _widths(event: Event) -> tuple[float, float]:
    """(room in front of the notehead for an accidental, minimum room from the notehead on)."""
    head = BOXES[_head_name(event)][2]
    front = 0.0
    if event.accidental is not None:
        front = BOXES[_accidental_name(event.accidental)][2] + ACCIDENTAL_GAP
    dots = event.dots * (DOT_GAP + BOXES['augmentationDot'][2])
    flag = 1.1 if event.has_stem and event.stem_up and event.flags and event.beam_group is None else 0.0
    return front, max(head + dots + MIN_GAP, head + flag + 0.25, duration_space(event.ticks))


def _measures(events: list[Event]) -> list[list[int]]:
    """Event indexes per bar."""
    measures: list[list[int]] = []
    for i, event in enumerate(events):
        if not measures or events[measures[-1][0]].bar != event.bar:
            measures.append([])
        measures[-1].append(i)
    return measures


def _header_width(time_signature: bool) -> float:
    return CLEF_X + BOXES['gClef'][2] + (0.9 + BOXES['timeSig4'][2] if time_signature else 0.0) + HEADER_GAP


def layout(notes: list[Note], width: Optional[float] = None, clef: Optional[Clef] = None,
           final_barline: bool = True, trailing_space: float = 0.0, first_token: int = 0,
           first_offset: int = 0, carry: Optional[Event] = None) -> Layout:
    """Lays the notes out on systems of the given width (in sp), justified like a printed page.

    width None puts everything on one system as wide as it needs to be (the seed editor), with
    trailing_space of empty staff after the last note. Pass the clef to keep it fixed while editing.

    The last three arguments are for extend_layout, which engraves only the end of a longer piece:
    first_token and first_offset say where in the piece the notes start (see build_events), and
    carry, if the first note is the rest of a note that began on the system before, is that note's
    last event there. The first system is then not the piece's first and has no time signature.
    """
    clef = clef or choose_clef([n.midi for n in notes if n.midi is not None])
    opening = first_offset == 0         # the notes start the piece: its first system shows the time signature
    events, groups = build_events(notes, clef, first_token, first_offset, carried=carry is not None)
    measures = _measures(events)
    widths = [_widths(event) for event in events]
    measure_widths = [sum(widths[i][0] + widths[i][1] for i in measure) for measure in measures]

    # Line breaking: as many whole bars per system as fit.
    lines: list[list[int]] = []         # measure indexes per system
    if width is None:
        lines = [list(range(len(measures)))]
    else:
        for m, measure_width in enumerate(measure_widths):
            if lines:
                used = sum(measure_widths[k] for k in lines[-1]) + BAR_GAP * len(lines[-1])
                if _header_width(opening and len(lines) == 1) + used + measure_width <= width:
                    lines[-1].append(m)
                    continue
            lines.append([m])   # a bar wider than the system still gets a system of its own
        if not lines:
            lines = [[]]

    systems = []
    for number, line in enumerate(lines):
        first = opening and number == 0
        header = _header_width(first)
        last = number == len(lines) - 1
        # Justify: the room after each notehead (not the accidentals, not the bar gaps) stretches so the
        # last bar ends at the right edge. The last system is only stretched when it is nearly full.
        stretch, justified = 1.0, False
        if width is not None and line:
            fixed = sum(widths[i][0] for m in line for i in measures[m]) + BAR_GAP * (len(line) - 1)
            flexible = sum(widths[i][1] for m in line for i in measures[m])
            room = width - header - fixed - (1.0 if last and final_barline else 0.0)   # 1.0: final barline
            if flexible > 0 and (not last or flexible / room > 0.75):
                stretch, justified = max(1.0, room / flexible), True
        system = System(width if justified else 0.0)
        _draw_system(system, first, line, measures, events, widths, stretch, clef,
                     end_of_piece=last and final_barline, justified=justified, trailing_space=trailing_space)
        systems.append(system)

    _draw_beams_and_ties(systems, events, groups, clef, carry)
    for system in systems:
        tokens = sorted(system.boxes)
        system.first_token = tokens[0] if tokens else (systems[-2].end_token if len(systems) > 1 else first_token)
        system.end_token = tokens[-1] + 1 if tokens else system.first_token
    return Layout(systems, events, clef)


def extend_layout(page: Layout, notes: list[Note], width: float) -> int:
    """Brings `page`, the layout of a piece, up to date after notes were added at the piece's end.

    `page` must have been made for the same width, without a final barline (the piece is not finished),
    from notes that the new list begins with. Bars fill the systems in order, so the added notes can
    only change the last system and add systems after it. Every system before stays as it is and only
    the last one and what follows are engraved, which makes updating a growing piece cost the same
    however long it already is. Afterwards `page` equals layout(notes, width, page.clef,
    final_barline=False).

    Returns how many systems stayed as they were: those from that index on are new.
    """
    keep = len(page.systems) - 1
    if keep <= 0:
        whole = layout(notes, width, page.clef, final_barline=False)
        page.systems, page.events = whole.systems, whole.events
        return 0
    # The events of the last system are the last ones in the list; `cut` becomes the first of them.
    before = page.systems[keep - 1]
    cut = len(page.events)
    while page.events[cut - 1].system is not before:
        cut -= 1
    first = page.events[cut]                 # it starts at a barline, as every system does
    rest = notes[first.token:]
    carry = None
    if first.continued:
        # The system begins with the rest of a note that started on the system before (a note held
        # over the barline): engrave only that rest here, as the continuation of its last event there.
        carry = page.events[cut - 1]
        start = cut - 1
        while start > 0 and page.events[start - 1].token == first.token:
            start -= 1
        played = first.offset - page.events[start].offset
        rest[0] = Note(rest[0].token, rest[0].pitch, rest[0].ticks - played)
    tail = layout(rest, width, page.clef, final_barline=False,
                  first_token=first.token, first_offset=first.offset, carry=carry)
    page.events[cut:] = tail.events
    page.systems[keep:] = tail.systems
    return keep


def _draw_system(system: System, first: bool, line: list[int], measures: list[list[int]],
                 events: list[Event], widths: list[tuple[float, float]], stretch: float, clef: Clef,
                 end_of_piece: bool, justified: bool, trailing_space: float):
    """Places the clef, the notes, the barlines and the staff of one system. Stems, beams and ties come
    later, once every note has its x position.

    A justified system keeps its width and ends with a barline at the right edge; otherwise the staff
    ends after the last note (plus trailing_space, the empty staff the seed editor appends to).
    """
    system.add_glyph(clef.glyph, CLEF_X, clef.glyph_y, None)
    if first:
        x_time = CLEF_X + BOXES['gClef'][2] + 0.9
        system.add_glyph('timeSig4', x_time, 1.0, None)
        system.add_glyph('timeSig4', x_time, 3.0, None)
    x = _header_width(first)
    system.continues = bool(line) and events[measures[line[0]][0]].continued
    barlines: list[float] = []
    for k, m in enumerate(line):
        if k > 0:
            x += BAR_GAP
        for i in measures[m]:
            front, room = widths[i]
            event = events[i]
            event.x, event.system = x + front, system
            _place_event(system, event, event.x, clef)
            _, top, _, bottom = BOXES[_head_name(event)]
            y = _event_y(event, clef)
            right = x + front + room * stretch
            box = system.boxes.get(event.token)
            if box is None:
                system.boxes[event.token] = NoteBox(x, right, y + top, y + bottom, event.x, y)
            else:
                box.right, box.top, box.bottom = right, min(box.top, y + top), max(box.bottom, y + bottom)
            x = right
        last_event = events[measures[m][-1]]
        if last_event.offset + last_event.ticks == (last_event.bar + 1) * BAR:   # the bar is full
            barlines.append(x)
    system.content_end = x

    if justified:
        right_edge = system.width
        if barlines and abs(barlines[-1] - right_edge) < 1e-6:
            barlines[-1] = right_edge - THIN_BARLINE / 2
    else:
        right_edge = x + trailing_space + (1.0 if end_of_piece else 0.0)
        system.width = right_edge
    for bar_x in barlines:
        system.add_line(bar_x, 0, bar_x, 4, THIN_BARLINE, None)
    if end_of_piece:
        # Final double barline: thin, then thick at the very end.
        system.lines = [line for line in system.lines if not (line.token is None and line.x1 == line.x2
                                                             and line.x1 >= right_edge - THIN_BARLINE)]
        system.add_line(right_edge - THICK_BARLINE / 2 - 0.75, 0, right_edge - THICK_BARLINE / 2 - 0.75, 4,
                        THIN_BARLINE, None)
        system.add_line(right_edge - THICK_BARLINE / 2, 0, right_edge - THICK_BARLINE / 2, 4, THICK_BARLINE, None)
    for y in range(5):
        system.add_line(0.0, float(y), right_edge, float(y), STAFF_LINE, None)


def _event_y(event: Event, clef: Clef) -> float:
    if not event.rest:
        return clef.y(event.step)
    return 1.0 if event.base == 0 else 2.0   # whole rests hang from the 4th line, others centre on the 3rd


def _place_event(system: System, event: Event, x: float, clef: Clef):
    """Notehead (or rest), accidental, dots and ledger lines of one event."""
    y = _event_y(event, clef)
    name = _head_name(event)
    system.add_glyph(name, x, y, event.token)
    head_right = x + BOXES[name][2]
    if event.accidental is not None:
        accidental = _accidental_name(event.accidental)
        system.add_glyph(accidental, x - ACCIDENTAL_GAP - BOXES[accidental][2], y, event.token)
    if event.dots:
        on_line = not event.rest and (clef.top_step - event.step) % 2 == 0
        dot_y = 1.5 if event.rest else (y - 0.5 if on_line else y)
        for k in range(event.dots):
            system.add_glyph('augmentationDot', head_right + DOT_GAP + k * (DOT_GAP + 0.4), dot_y, event.token)
    if not event.rest:
        bottom_step = clef.top_step - 8
        steps = list(range(clef.top_step + 2, event.step + 1, 2)) + list(range(bottom_step - 2, event.step - 1, -2))
        for step in steps:
            ledger_y = clef.y(step)
            system.add_line(x - LEDGER_EXTENSION, ledger_y, head_right + LEDGER_EXTENSION, ledger_y, LEDGER,
                            event.token)


# ----- stems, flags, beams and ties (need the x positions)


def _stem_x(event: Event) -> float:
    """x of the stem's centre line."""
    if event.stem_up:
        return event.x + BOXES['noteheadBlack'][2] - STEM / 2
    return event.x + STEM / 2


def _free_stem_end(event: Event, clef: Clef) -> float:
    """Where the stem of an unbeamed note ends: 3.5 spaces long (longer for 32nds), and reaching the
    middle line for notes far outside the staff."""
    y = clef.y(event.step)
    length = 3.5 + (0.75 if event.flags >= 3 else 0.0)
    if event.stem_up:
        return min(y - length, 2.0)
    return max(y + length, 2.0)


def _tie_place(event: Event, clef: Clef) -> tuple[float, bool]:
    """Where the tie that leaves a note goes: its height, and whether it curves below the notehead
    (on the side away from the stem; without a stem, away from the middle of the staff)."""
    below = event.stem_up if event.has_stem else (event.step < clef.middle_step)
    return clef.y(event.step) + (0.55 if below else -0.55), below


def _draw_beams_and_ties(systems: list[System], events: list[Event], groups: list[list[int]], clef: Clef,
                         carry: Optional[Event] = None):
    """Stems, flags, beams and ties. carry is the event on an earlier system that the first event
    continues (see layout); if a tie leaves it, the end of that tie is drawn in front of the first event."""
    beamed = {i for group in groups for i in group}
    # Stems and flags of unbeamed notes.
    for i, event in enumerate(events):
        if not event.has_stem or i in beamed:
            continue
        system: System = event.system
        y = clef.y(event.step)
        end = _free_stem_end(event, clef)
        x = _stem_x(event)
        start = y - STEM_ATTACH_Y if event.stem_up else y + STEM_ATTACH_Y
        system.add_line(x, start, x, end, STEM, event.token)
        if event.flags:
            name = ('flag8th', 'flag16th', 'flag32nd')[event.flags - 1] + ('Up' if event.stem_up else 'Down')
            anchor_x, anchor_y = FLAG_ANCHOR[name]
            system.add_glyph(name, x - STEM / 2 - anchor_x, end - anchor_y, event.token)

    # Beamed groups.
    for group in groups:
        notes = [events[i] for i in group]
        system: System = notes[0].system
        up = notes[0].stem_up
        xs = [_stem_x(e) for e in notes]
        ys = [clef.y(e.step) for e in notes]
        beams = max(e.flags for e in notes)
        min_length = 2.75 + 0.75 * (beams - 1)
        # Ideal ends of the outer stems, then a slope of at most one space, flat for a concave melody.
        first_end = min(ys[0] - 3.5, 2.0) if up else max(ys[0] + 3.5, 2.0)
        last_end = min(ys[-1] - 3.5, 2.0) if up else max(ys[-1] + 3.5, 2.0)
        rise = max(-1.0, min(1.0, last_end - first_end))
        inner = ys[1:-1]
        if inner and ((up and min(inner) < min(ys[0], ys[-1])) or (not up and max(inner) > max(ys[0], ys[-1]))):
            rise = 0.0
        span = xs[-1] - xs[0]
        slope = rise / span if span > 0 else 0.0
        base = first_end

        def beam_y(x: float) -> float:
            return base + slope * (x - xs[0])

        # Shift the whole beam so every stem is at least min_length long.
        if up:
            base += min(0.0, min(y - min_length - beam_y(x) for x, y in zip(xs, ys)))
        else:
            base += max(0.0, max(y + min_length - beam_y(x) for x, y in zip(xs, ys)))

        for e, x, y in zip(notes, xs, ys):
            start = y - STEM_ATTACH_Y if up else y + STEM_ATTACH_Y
            system.add_line(x, start, x, beam_y(x), STEM, e.token)
        # Beam k (0 = the outer one) connects neighbours that both have more than k beams; a note
        # whose neighbours have fewer gets a short beam stub pointing into the group.
        direction = 1.0 if up else -1.0
        for level in range(beams):
            shift = direction * level * (BEAM + BEAM_GAP)
            for k, e in enumerate(notes):
                if e.flags <= level:
                    continue
                left_x, right_x = xs[k] - STEM / 2, xs[k] + STEM / 2
                if k + 1 < len(notes) and notes[k + 1].flags > level:
                    right_x = xs[k + 1] + STEM / 2
                elif (k == 0 or notes[k - 1].flags <= level):
                    stub = min(1.1, 0.5 * (span / max(1, len(notes) - 1)) if span else 1.1)
                    if k == 0:
                        right_x = xs[k] + stub
                    else:
                        left_x = xs[k] - stub
                else:
                    continue   # already covered by the segment from the previous note
                y1, y2 = beam_y(left_x) + shift, beam_y(right_x) + shift
                top1, top2 = (y1, y2) if up else (y1 - BEAM, y2 - BEAM)
                system.beams.append(Beam(left_x, top1, right_x, top2, e.token))
                system._extend(min(top1, top2), max(top1, top2) + BEAM)

    # Ties, from the end of a note's symbols to the next notehead; split when they cross systems.
    if carry is not None and carry.tied_to_next and events:
        tie_y, below = _tie_place(carry, clef)
        events[0].system.ties.append(Tie(events[0].x - 1.3, events[0].x - 0.12, tie_y, below, carry.token))
    for i, event in enumerate(events[:-1]):
        if not event.tied_to_next:
            continue
        nxt = events[i + 1]
        tie_y, below = _tie_place(event, clef)
        head_right = event.x + BOXES[_head_name(event)][2]
        x1 = head_right + (event.dots * (DOT_GAP + 0.4) if event.dots else 0.0) + 0.12
        if nxt.system is event.system:
            event.system.ties.append(Tie(x1, nxt.x - 0.12, tie_y, below, event.token))
        else:
            event.system.ties.append(Tie(x1, event.system.width - 0.4, tie_y, below, event.token))
            nxt.system.ties.append(Tie(nxt.x - 1.3, nxt.x - 0.12, tie_y, below, event.token))
        event.system._extend(tie_y - 1.0, tie_y + 1.0)


# ----- page


def layout_page(page: Layout, system_gap: float = 3.0, margin: float = 2.0):
    """Stacks the systems of a layout one below the other, each as high as its content needs."""
    y = margin
    for system in page.systems:
        top = min(system.top, -2.5) - 0.5
        bottom = max(system.bottom, 6.5) + 0.5
        system.y = y - top
        y += (bottom - top) + system_gap
    page.height = y - system_gap + margin
