// Engraving: turns a list of notes and rests into positioned music symbols, ready to draw. A line-for-line
// port of gui/engraving.py, so that the page engraves exactly as the GUI does (web/tests compares the two
// layouts on random music). The reasoning behind every rule is explained there; here the comments say
// what each part does.
//
// Units and coordinates. Everything is in staff spaces (sp), the distance between two staff lines. Within
// one line of music ("system") x grows to the right from the left end of the staff and y grows downwards
// from the top staff line, so the five lines lie at y = 0 .. 4. Glyph positions are the glyph's origin,
// as the SMuFL standard (which the Bravura music font follows) defines it.

import { Note } from './vocab.js';

// ----- Bravura glyphs and their metrics: (left, top, right, bottom) relative to the origin, y down.

export const BOXES = {
  gClef: [0.0, -4.392, 2.684, 2.632], fClef: [-0.02, -1.048, 2.736, 2.54],
  timeSig4: [0.08, -1.004, 1.8, 1.0],
  noteheadWhole: [0.0, -0.5, 1.688, 0.5], noteheadHalf: [0.0, -0.5, 1.18, 0.5],
  noteheadBlack: [0.0, -0.5, 1.18, 0.5],
  flag8thUp: [0.0, -0.036, 1.056, 3.24], flag8thDown: [0.0, -3.232, 1.224, 0.056],
  flag16thUp: [0.0, -0.008, 1.116, 3.252], flag16thDown: [0.0, -3.248, 1.164, 0.036],
  flag32ndUp: [0.0, -0.596, 1.044, 3.248], flag32ndDown: [0.0, -3.248, 1.092, 0.688],
  accidentalFlat: [0.0, -1.756, 0.904, 0.7], accidentalNatural: [0.0, -1.364, 0.672, 1.34],
  accidentalSharp: [0.0, -1.4, 0.996, 1.392], accidentalDoubleSharp: [0.0, -0.5, 0.988, 0.5],
  accidentalDoubleFlat: [0.0, -1.748, 1.644, 0.7],
  restWhole: [0.0, -0.036, 1.128, 0.54], restHalf: [0.0, -0.568, 1.128, 0.008],
  restQuarter: [0.004, -1.492, 1.08, 1.5], rest8th: [0.0, -0.696, 0.988, 1.004],
  rest16th: [0.0, -0.716, 1.28, 2.0], rest32nd: [0.0, -1.704, 1.452, 2.0],
  augmentationDot: [0.0, -0.2, 0.4, 0.2], metNoteQuarterUp: [0.0, -2.752, 1.328, 0.564],
};
// Where a stem meets a flag (SMuFL anchors stemUpNW / stemDownSW, y down).
const FLAG_ANCHOR = {
  flag8thUp: [0.0, 0.04], flag16thUp: [0.0, 0.088], flag32ndUp: [0.0, -0.376],
  flag8thDown: [0.0, -0.132], flag16thDown: [0.0, -0.128], flag32ndDown: [0.0, 0.448],
};
const STEM_ATTACH_Y = 0.168;

// Bravura's engraving defaults, in sp.
export const STAFF_LINE = 0.13;
export const STEM = 0.12;
export const LEDGER = 0.16;
const LEDGER_EXTENSION = 0.4;
export const BEAM = 0.5;
const BEAM_GAP = 0.25;
export const THIN_BARLINE = 0.16;
export const THICK_BARLINE = 0.5;

// ----- time and note values

export const BAR = 32;                 // ticks (32nd notes) in a 4/4 bar
export const BEAT = 8;                 // ticks in a quarter-note beat
export const BASE_NAMES = ['whole', 'half', 'quarter', 'eighth', '16th', '32nd'];   // index = "base"
// Every length that fits one symbol, longest first: [ticks, base, dots].
const SINGLE_VALUES = [];
for (let base = 0; base < 6; base++) SINGLE_VALUES.push([32 >> base, base, 0]);
for (let base = 1; base < 5; base++) SINGLE_VALUES.push([Math.floor((32 >> base) * 3 / 2), base, 1]);
for (let base = 1; base < 4; base++) SINGLE_VALUES.push([Math.floor((32 >> base) * 7 / 4), base, 2]);
// Python sorts the tuples in reverse: by ticks, then base, then dots, all descending.
SINGLE_VALUES.sort((a, b) => b[0] - a[0] || b[1] - a[1] || b[2] - a[2]);

// ----- horizontal spacing, in sp

const CLEF_X = 0.6;
const HEADER_GAP = 1.2;
const BAR_GAP = 1.1;
const ACCIDENTAL_GAP = 0.22;
export const DOT_GAP = 0.3;
const MIN_GAP = 0.6;

/** Writes a length of up to one bar as standard values, longest first: 10 ticks -> [[8, 2, 0], [2, 4, 0]]. */
export function splitValue(ticks) {
  const parts = [];
  while (ticks > 0) {
    const value = SINGLE_VALUES.find((v) => v[0] <= ticks);
    parts.push(value);
    ticks -= value[0];
  }
  return parts;
}

/** Room a note of this length gets, notehead included: grows with the logarithm of the length. */
function durationSpace(ticks) {
  return 1.6 + 1.25 * Math.log2(ticks);
}

// ----- the symbols of the music, before they get x positions

/** One written symbol: a note or rest of a single standard value. */
export class Event {
  constructor(token, rest, step, alter, offset, ticks, base, dots, continued) {
    this.token = token;            // index of the note in the input list
    this.rest = rest;
    this.step = step;              // diatonic step of the note; 0 for rests
    this.alter = alter;
    this.offset = offset;          // start, in ticks from the beginning
    this.ticks = ticks;
    this.base = base;
    this.dots = dots;
    this.tiedToNext = false;       // a tie leads to the next event
    this.continued = continued;    // the tied continuation of a previous event
    this.accidental = null;        // alteration printed in front of the notehead, if any
    this.stemUp = true;
    this.beamGroup = null;
    this.x = 0.0;                  // left edge of the notehead or rest
    this.system = null;            // the System it was placed on
  }

  get bar() {
    return Math.floor(this.offset / BAR);
  }

  /** Number of flags or beams: 1 for an eighth, 2 for a 16th, 3 for a 32nd. */
  get flags() {
    return Math.max(0, this.base - 2);
  }

  get hasStem() {
    return !this.rest && this.base >= 1;
  }
}

/** A clef: its glyph, the line its glyph origin sits on, and the step of the top staff line. */
export class Clef {
  constructor(glyph, glyphY, topStep) {
    this.glyph = glyph;
    this.glyphY = glyphY;
    this.topStep = topStep;
  }

  get middleStep() {
    return this.topStep - 4;
  }

  /** Vertical position of a diatonic step. */
  y(step) {
    return (this.topStep - step) * 0.5;
  }
}

export const TREBLE = new Clef('gClef', 3.0, 38);   // top line F5, glyph centred on the G4 line
export const BASS = new Clef('fClef', 1.0, 26);     // top line A3, glyph on the F3 line

/** Treble clef unless most of the pitches lie below middle C. */
export function chooseClef(midis) {
  if (!midis.length) return TREBLE;
  const below = midis.filter((midi) => midi < 60).length;
  return below > midis.length / 2 ? BASS : TREBLE;
}

/** Splits the notes into written events, then sets ties, accidentals, beams and stem directions.
 * Returns [events, beam groups (lists of event indexes)]. See engraving.build_events. */
export function buildEvents(notes, clef, firstToken = 0, firstOffset = 0, carried = false) {
  const events = [];
  let offset = firstOffset;
  notes.forEach((note, position) => {
    const index = firstToken + position;
    let remaining = note.ticks;
    let first = !(carried && index === firstToken);
    while (remaining > 0) {
      const segment = Math.min(remaining, (Math.floor(offset / BAR) + 1) * BAR - offset);   // up to the barline
      for (const [ticks, base, dots] of splitValue(segment)) {
        const pitch = note.pitch;
        events.push(new Event(index, pitch === null, pitch ? pitch.step : 0, pitch ? pitch.alter : 0,
          offset, ticks, base, dots, !first));
        first = false;
        offset += ticks;
      }
      remaining -= segment;
    }
    if (!note.isRest) {
      // Every event of a note but its last is tied to the next one.
      const count = countEvents(events, index);
      for (let i = events.length - count; i < events.length - 1; i++) events[i].tiedToNext = true;
    }
  });

  // Accidentals hold for the rest of the bar, per staff position. A tied continuation needs none.
  let state = new Map();
  let bar = -1;
  for (const event of events) {
    if (event.bar !== bar) {
      bar = event.bar;
      state = new Map();
    }
    if (event.rest || event.continued) continue;
    if ((state.get(event.step) ?? 0) !== event.alter) {
      event.accidental = event.alter;
      state.set(event.step, event.alter);
    }
  }

  // Beams: neighbouring eighths (or shorter) that lie within one beat. A lone one keeps its flag.
  const groups = [];
  let current = [];
  events.forEach((event, i) => {
    const beamable = event.hasStem && event.flags > 0
      && Math.floor(event.offset / BEAT) === Math.floor((event.offset + event.ticks - 1) / BEAT);
    if (beamable && current.length) {
      const previous = events[current[current.length - 1]];
      if (Math.floor(previous.offset / BEAT) === Math.floor(event.offset / BEAT)
          && previous.offset + previous.ticks === event.offset) {
        current.push(i);
        return;
      }
    }
    if (current.length > 1) groups.push(current);
    current = beamable ? [i] : [];
  });
  if (current.length > 1) groups.push(current);
  groups.forEach((group, number) => { for (const i of group) events[i].beamGroup = number; });

  // Stems point away from the middle line; a beamed group follows its note farthest from it.
  const middle = clef.middleStep;
  for (const event of events) {
    if (event.hasStem && event.beamGroup === null) event.stemUp = event.step < middle;
  }
  for (const group of groups) {
    const steps = group.map((i) => events[i].step);
    const up = (Math.max(...steps) - middle) < (middle - Math.min(...steps));
    for (const i of group) events[i].stemUp = up;
  }
  return [events, groups];
}

/** How many events at the end of the list belong to the given token. */
function countEvents(events, token) {
  let count = 0;
  for (let i = events.length - 1; i >= 0 && events[i].token === token; i--) count++;
  return count;
}

// ----- the display list

/** One line of music, with its display list: glyphs, lines, beams, ties, and where each note went. */
export class System {
  constructor(width) {
    this.width = width;
    this.firstToken = 0;
    this.endToken = 0;
    this.glyphs = [];             // {name, x, y, token}
    this.lines = [];              // {x1, y1, x2, y2, width, token}
    this.beams = [];              // {x1, y1, x2, y2, token}: top edge from (x1, y1) to (x2, y2), BEAM thick
    this.ties = [];               // {x1, x2, y, below, token}
    this.boxes = new Map();       // token -> {left, right, top, bottom, headX, headY}
    this.top = -2.0;
    this.bottom = 6.0;
    this.y = 0.0;                 // position of the top staff line on the page (set by layoutPage)
    this.contentEnd = 0.0;        // x after the last note
    this.continues = false;       // begins with the tied rest of a note from the system before
  }

  addGlyph(name, x, y, token) {
    const glyph = { name, x, y, token };
    this.glyphs.push(glyph);
    const box = BOXES[name];
    this.extend(y + box[1], y + box[3]);
    return glyph;
  }

  addLine(x1, y1, x2, y2, width, token) {
    this.lines.push({ x1, y1, x2, y2, width, token });
    this.extend(Math.min(y1, y2), Math.max(y1, y2));
  }

  extend(top, bottom) {
    this.top = Math.min(this.top, top);
    this.bottom = Math.max(this.bottom, bottom);
  }
}

/** A laid-out piece: its systems, top to bottom, the events, and the clef. */
export class Layout {
  constructor(systems, events, clef) {
    this.systems = systems;
    this.events = events;
    this.clef = clef;
    this.height = 0.0;
  }

  /** Index of the system where a token starts, or -1. */
  systemOf(token) {
    return this.systems.findIndex((system) => system.boxes.has(token));
  }
}

// ----- horizontal layout

function headName(event) {
  if (event.rest) return ['restWhole', 'restHalf', 'restQuarter', 'rest8th', 'rest16th', 'rest32nd'][event.base];
  return event.base < 2 ? ['noteheadWhole', 'noteheadHalf'][event.base] : 'noteheadBlack';
}

export function accidentalName(alter) {
  return {
    '-2': 'accidentalDoubleFlat', '-1': 'accidentalFlat', 0: 'accidentalNatural',
    1: 'accidentalSharp', 2: 'accidentalDoubleSharp',
  }[alter];
}

/** [room in front of the notehead for an accidental, minimum room from the notehead on]. */
function widths(event) {
  const head = BOXES[headName(event)][2];
  let front = 0.0;
  if (event.accidental !== null) front = BOXES[accidentalName(event.accidental)][2] + ACCIDENTAL_GAP;
  const dots = event.dots * (DOT_GAP + BOXES.augmentationDot[2]);
  const flag = event.hasStem && event.stemUp && event.flags && event.beamGroup === null ? 1.1 : 0.0;
  return [front, Math.max(head + dots + MIN_GAP, head + flag + 0.25, durationSpace(event.ticks))];
}

/** Event indexes per bar. */
function measuresOf(events) {
  const measures = [];
  events.forEach((event, i) => {
    if (!measures.length || events[measures[measures.length - 1][0]].bar !== event.bar) measures.push([]);
    measures[measures.length - 1].push(i);
  });
  return measures;
}

function headerWidth(timeSignature) {
  return CLEF_X + BOXES.gClef[2] + (timeSignature ? 0.9 + BOXES.timeSig4[2] : 0.0) + HEADER_GAP;
}

/**
 * Lays the notes out on systems of the given width (in sp), justified like a printed page. width null
 * puts everything on one system as wide as it needs (the seed editor), with trailingSpace of empty staff
 * after the last note. See engraving.layout, also for the last three arguments (used by extendLayout).
 */
export function layout(notes, width = null, clef = null, finalBarline = true, trailingSpace = 0.0,
  firstToken = 0, firstOffset = 0, carry = null) {
  clef = clef || chooseClef(notes.filter((n) => n.midi !== null).map((n) => n.midi));
  const opening = firstOffset === 0;
  const [events, groups] = buildEvents(notes, clef, firstToken, firstOffset, carry !== null);
  const measures = measuresOf(events);
  const sizes = events.map(widths);
  // Python's sum() adds left to right from 0; reduce does the same, so widths agree to the last bit.
  const measureWidths = measures.map((measure) => measure.reduce((sum, i) => sum + (sizes[i][0] + sizes[i][1]), 0));

  // Line breaking: as many whole bars per system as fit.
  let lines = [];
  if (width === null) {
    lines = [measures.map((_, m) => m)];
  } else {
    measureWidths.forEach((measureWidth, m) => {
      if (lines.length) {
        const line = lines[lines.length - 1];
        const used = line.reduce((sum, k) => sum + measureWidths[k], 0) + BAR_GAP * line.length;
        if (headerWidth(opening && lines.length === 1) + used + measureWidth <= width) {
          line.push(m);
          return;
        }
      }
      lines.push([m]);
    });
    if (!lines.length) lines = [[]];
  }

  const systems = [];
  lines.forEach((line, number) => {
    const first = opening && number === 0;
    const header = headerWidth(first);
    const last = number === lines.length - 1;
    // Justify: the room after each notehead stretches so the last bar ends at the right edge. The last
    // system is only stretched when it is nearly full.
    let stretch = 1.0;
    let justified = false;
    if (width !== null && line.length) {
      let fixed = 0;
      let flexible = 0;
      for (const m of line) for (const i of measures[m]) fixed += sizes[i][0];
      fixed += BAR_GAP * (line.length - 1);
      for (const m of line) for (const i of measures[m]) flexible += sizes[i][1];
      const room = width - header - fixed - (last && finalBarline ? 1.0 : 0.0);
      if (flexible > 0 && (!last || flexible / room > 0.75)) {
        stretch = Math.max(1.0, room / flexible);
        justified = true;
      }
    }
    const system = new System(justified ? width : 0.0);
    drawSystem(system, first, line, measures, events, sizes, stretch, clef, last && finalBarline, justified, trailingSpace);
    systems.push(system);
  });

  drawBeamsAndTies(systems, events, groups, clef, carry);
  systems.forEach((system, k) => {
    const tokens = [...system.boxes.keys()].sort((a, b) => a - b);
    system.firstToken = tokens.length ? tokens[0] : (k > 0 ? systems[k - 1].endToken : firstToken);
    system.endToken = tokens.length ? tokens[tokens.length - 1] + 1 : system.firstToken;
  });
  return new Layout(systems, events, clef);
}

/**
 * Brings `page`, the layout of a piece, up to date after notes were added at its end: only the last
 * system and what follows are engraved again. Returns how many systems stayed as they were. See
 * engraving.extend_layout.
 */
export function extendLayout(page, notes, width) {
  const keep = page.systems.length - 1;
  if (keep <= 0) {
    const whole = layout(notes, width, page.clef, false);
    page.systems = whole.systems;
    page.events = whole.events;
    return 0;
  }
  const before = page.systems[keep - 1];
  let cut = page.events.length;
  while (page.events[cut - 1].system !== before) cut--;
  const first = page.events[cut];
  const rest = notes.slice(first.token);
  let carry = null;
  if (first.continued) {
    carry = page.events[cut - 1];
    let start = cut - 1;
    while (start > 0 && page.events[start - 1].token === first.token) start--;
    const played = first.offset - page.events[start].offset;
    rest[0] = new Note(rest[0].token, rest[0].pitch, rest[0].ticks - played);
  }
  const tail = layout(rest, width, page.clef, false, 0.0, first.token, first.offset, carry);
  page.events.splice(cut, page.events.length - cut, ...tail.events);
  page.systems.splice(keep, page.systems.length - keep, ...tail.systems);
  return keep;
}

/** Places the clef, the notes, the barlines and the staff of one system. */
function drawSystem(system, first, line, measures, events, sizes, stretch, clef, endOfPiece, justified, trailingSpace) {
  system.addGlyph(clef.glyph, CLEF_X, clef.glyphY, null);
  if (first) {
    const xTime = CLEF_X + BOXES.gClef[2] + 0.9;
    system.addGlyph('timeSig4', xTime, 1.0, null);
    system.addGlyph('timeSig4', xTime, 3.0, null);
  }
  let x = headerWidth(first);
  system.continues = line.length > 0 && events[measures[line[0]][0]].continued;
  const barlines = [];
  line.forEach((m, k) => {
    if (k > 0) x += BAR_GAP;
    for (const i of measures[m]) {
      const [front, room] = sizes[i];
      const event = events[i];
      event.x = x + front;
      event.system = system;
      placeEvent(system, event, event.x, clef);
      const [, top, , bottom] = BOXES[headName(event)];
      const y = eventY(event, clef);
      const right = x + front + room * stretch;
      const box = system.boxes.get(event.token);
      if (box === undefined) {
        system.boxes.set(event.token, { left: x, right, top: y + top, bottom: y + bottom, headX: event.x, headY: y });
      } else {
        box.right = right;
        box.top = Math.min(box.top, y + top);
        box.bottom = Math.max(box.bottom, y + bottom);
      }
      x = right;
    }
    const lastEvent = events[measures[m][measures[m].length - 1]];
    if (lastEvent.offset + lastEvent.ticks === (lastEvent.bar + 1) * BAR) barlines.push(x);   // the bar is full
  });
  system.contentEnd = x;

  let rightEdge;
  if (justified) {
    rightEdge = system.width;
    if (barlines.length && Math.abs(barlines[barlines.length - 1] - rightEdge) < 1e-6) {
      barlines[barlines.length - 1] = rightEdge - THIN_BARLINE / 2;
    }
  } else {
    rightEdge = x + trailingSpace + (endOfPiece ? 1.0 : 0.0);
    system.width = rightEdge;
  }
  for (const barX of barlines) system.addLine(barX, 0, barX, 4, THIN_BARLINE, null);
  if (endOfPiece) {
    // Final double barline: thin, then thick at the very end.
    system.lines = system.lines.filter((l) => !(l.token === null && l.x1 === l.x2 && l.x1 >= rightEdge - THIN_BARLINE));
    const thick = rightEdge - THICK_BARLINE / 2;
    system.addLine(thick - 0.75, 0, thick - 0.75, 4, THIN_BARLINE, null);
    system.addLine(thick, 0, thick, 4, THICK_BARLINE, null);
  }
  for (let y = 0; y < 5; y++) system.addLine(0.0, y, rightEdge, y, STAFF_LINE, null);
}

function eventY(event, clef) {
  if (!event.rest) return clef.y(event.step);
  return event.base === 0 ? 1.0 : 2.0;   // whole rests hang from the 4th line, others centre on the 3rd
}

/** Notehead (or rest), accidental, dots and ledger lines of one event. */
function placeEvent(system, event, x, clef) {
  const y = eventY(event, clef);
  const name = headName(event);
  system.addGlyph(name, x, y, event.token);
  const headRight = x + BOXES[name][2];
  if (event.accidental !== null) {
    const accidental = accidentalName(event.accidental);
    system.addGlyph(accidental, x - ACCIDENTAL_GAP - BOXES[accidental][2], y, event.token);
  }
  if (event.dots) {
    const onLine = !event.rest && (clef.topStep - event.step) % 2 === 0;
    const dotY = event.rest ? 1.5 : (onLine ? y - 0.5 : y);
    for (let k = 0; k < event.dots; k++) {
      system.addGlyph('augmentationDot', headRight + DOT_GAP + k * (DOT_GAP + 0.4), dotY, event.token);
    }
  }
  if (!event.rest) {
    const bottomStep = clef.topStep - 8;
    const steps = [];
    for (let step = clef.topStep + 2; step < event.step + 1; step += 2) steps.push(step);
    for (let step = bottomStep - 2; step > event.step - 1; step -= 2) steps.push(step);
    for (const step of steps) {
      const ledgerY = clef.y(step);
      system.addLine(x - LEDGER_EXTENSION, ledgerY, headRight + LEDGER_EXTENSION, ledgerY, LEDGER, event.token);
    }
  }
}

// ----- stems, flags, beams and ties (need the x positions)

/** x of the stem's centre line. */
function stemX(event) {
  return event.stemUp ? event.x + BOXES.noteheadBlack[2] - STEM / 2 : event.x + STEM / 2;
}

/** Where the stem of an unbeamed note ends. */
function freeStemEnd(event, clef) {
  const y = clef.y(event.step);
  const length = 3.5 + (event.flags >= 3 ? 0.75 : 0.0);
  return event.stemUp ? Math.min(y - length, 2.0) : Math.max(y + length, 2.0);
}

/** [height, below]: where the tie that leaves a note goes. */
function tiePlace(event, clef) {
  const below = event.hasStem ? event.stemUp : (event.step < clef.middleStep);
  return [clef.y(event.step) + (below ? 0.55 : -0.55), below];
}

function drawBeamsAndTies(systems, events, groups, clef, carry = null) {
  const beamed = new Set(groups.flat());
  // Stems and flags of unbeamed notes.
  events.forEach((event, i) => {
    if (!event.hasStem || beamed.has(i)) return;
    const system = event.system;
    const y = clef.y(event.step);
    const end = freeStemEnd(event, clef);
    const x = stemX(event);
    const start = event.stemUp ? y - STEM_ATTACH_Y : y + STEM_ATTACH_Y;
    system.addLine(x, start, x, end, STEM, event.token);
    if (event.flags) {
      const name = ['flag8th', 'flag16th', 'flag32nd'][event.flags - 1] + (event.stemUp ? 'Up' : 'Down');
      const [anchorX, anchorY] = FLAG_ANCHOR[name];
      system.addGlyph(name, x - STEM / 2 - anchorX, end - anchorY, event.token);
    }
  });

  // Beamed groups.
  for (const group of groups) {
    const notes = group.map((i) => events[i]);
    const system = notes[0].system;
    const up = notes[0].stemUp;
    const xs = notes.map(stemX);
    const ys = notes.map((e) => clef.y(e.step));
    const beams = Math.max(...notes.map((e) => e.flags));
    const minLength = 2.75 + 0.75 * (beams - 1);
    const firstEnd = up ? Math.min(ys[0] - 3.5, 2.0) : Math.max(ys[0] + 3.5, 2.0);
    const lastY = ys[ys.length - 1];
    const lastEnd = up ? Math.min(lastY - 3.5, 2.0) : Math.max(lastY + 3.5, 2.0);
    let rise = Math.max(-1.0, Math.min(1.0, lastEnd - firstEnd));
    const inner = ys.slice(1, -1);
    if (inner.length && ((up && Math.min(...inner) < Math.min(ys[0], lastY))
        || (!up && Math.max(...inner) > Math.max(ys[0], lastY)))) {
      rise = 0.0;
    }
    const span = xs[xs.length - 1] - xs[0];
    const slope = span > 0 ? rise / span : 0.0;
    let base = firstEnd;
    const beamY = (x) => base + slope * (x - xs[0]);

    // Shift the whole beam so every stem is at least minLength long.
    if (up) base += Math.min(0.0, Math.min(...xs.map((x, k) => ys[k] - minLength - beamY(x))));
    else base += Math.max(0.0, Math.max(...xs.map((x, k) => ys[k] + minLength - beamY(x))));

    notes.forEach((e, k) => {
      const start = up ? ys[k] - STEM_ATTACH_Y : ys[k] + STEM_ATTACH_Y;
      system.addLine(xs[k], start, xs[k], beamY(xs[k]), STEM, e.token);
    });
    // Beam k connects neighbours that both have more than k beams; a lone one gets a short stub.
    const direction = up ? 1.0 : -1.0;
    for (let level = 0; level < beams; level++) {
      const shift = direction * level * (BEAM + BEAM_GAP);
      notes.forEach((e, k) => {
        if (e.flags <= level) return;
        let leftX = xs[k] - STEM / 2;
        let rightX = xs[k] + STEM / 2;
        if (k + 1 < notes.length && notes[k + 1].flags > level) {
          rightX = xs[k + 1] + STEM / 2;
        } else if (k === 0 || notes[k - 1].flags <= level) {
          const stub = Math.min(1.1, span ? 0.5 * (span / Math.max(1, notes.length - 1)) : 1.1);
          if (k === 0) rightX = xs[k] + stub;
          else leftX = xs[k] - stub;
        } else {
          return;                    // already covered by the segment from the previous note
        }
        const y1 = beamY(leftX) + shift;
        const y2 = beamY(rightX) + shift;
        const [top1, top2] = up ? [y1, y2] : [y1 - BEAM, y2 - BEAM];
        system.beams.push({ x1: leftX, y1: top1, x2: rightX, y2: top2, token: e.token });
        system.extend(Math.min(top1, top2), Math.max(top1, top2) + BEAM);
      });
    }
  }

  // Ties, from the end of a note's symbols to the next notehead; split when they cross systems.
  if (carry !== null && carry.tiedToNext && events.length) {
    const [tieY, below] = tiePlace(carry, clef);
    events[0].system.ties.push({ x1: events[0].x - 1.3, x2: events[0].x - 0.12, y: tieY, below, token: carry.token });
  }
  for (let i = 0; i < events.length - 1; i++) {
    const event = events[i];
    if (!event.tiedToNext) continue;
    const next = events[i + 1];
    const [tieY, below] = tiePlace(event, clef);
    const headRight = event.x + BOXES[headName(event)][2];
    const x1 = headRight + (event.dots ? event.dots * (DOT_GAP + 0.4) : 0.0) + 0.12;
    if (next.system === event.system) {
      event.system.ties.push({ x1, x2: next.x - 0.12, y: tieY, below, token: event.token });
    } else {
      event.system.ties.push({ x1, x2: event.system.width - 0.4, y: tieY, below, token: event.token });
      next.system.ties.push({ x1: next.x - 1.3, x2: next.x - 0.12, y: tieY, below, token: event.token });
    }
    event.system.extend(tieY - 1.0, tieY + 1.0);
  }
}

// ----- page

/** Stacks the systems one below the other, each as high as its content needs. */
export function layoutPage(page, systemGap = 3.0, margin = 2.0) {
  let y = margin;
  for (const system of page.systems) {
    const top = Math.min(system.top, -2.5) - 0.5;
    const bottom = Math.max(system.bottom, 6.5) + 0.5;
    system.y = y - top;
    y += (bottom - top) + systemGap;
  }
  page.height = y - systemGap + margin;
}

/** The vertical extent [top, bottom] that layoutPage gives a system (staff spaces, y down). */
export function systemExtent(system) {
  return [Math.min(system.top, -2.5) - 0.5, Math.max(system.bottom, 6.5) + 0.5];
}
