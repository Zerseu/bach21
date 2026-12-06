// What a trained model can read and write: its vocabulary of note tokens, as pitches and durations.
// A port of gui/vocab.py; see there for the reasoning.
//
// A note token joins a pitch and a duration, for example 'C#5_0.5' (C sharp 5, an eighth note) or
// 'RST_1' (a quarter rest). The model only knows the combinations it met in training, so not every pitch
// exists with every duration. Durations are handled as whole numbers of 32nd notes ("ticks"):
// 'C5_0.5' lasts 4 ticks.

export const TICKS_PER_QUARTER = 8;          // one tick is a 32nd note
export const REST = 'RST';                   // pitch part of a rest token
export const LETTERS = 'CDEFGAB';
const LETTER_SEMITONES = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
const ALTERS = { '': 0, '#': 1, '##': 2, '-': -1, '--': -2 };   // music21's spelling: '-' is a flat
const PITCH_PATTERN = /^([A-G])(##|#|--|-)?(\d+)$/;
const SIGNS = { '-2': '♭♭', '-1': '♭', 0: '', 1: '♯', 2: '♯♯' };

/** A spelled pitch as music21 writes it in the tokens, for example 'E-5' (E flat 5). */
export class Pitch {
  constructor(name, letter, alter, octave) {
    this.name = name;              // 'E-5'
    this.letter = letter;          // 'E'
    this.alter = alter;            // -1 flat, 0 natural, +1 sharp (+-2 for double accidentals)
    this.octave = octave;          // 5; octave 4 starts at middle C
    this.midi = 12 * (octave + 1) + LETTER_SEMITONES[letter] + alter;
    // Diatonic step number: octave * 7 + letter index, so C4 = 28 and every staff line or space is one step.
    this.step = octave * 7 + LETTERS.indexOf(letter);
  }

  /** Readable name with real accidental signs, for example 'E♭5'. */
  get label() {
    return `${this.letter}${SIGNS[this.alter]}${this.octave}`;
  }
}

/** Parses a music21 pitch name such as 'C#5', 'B-3' or 'G4'. Throws for anything else. */
export function parsePitch(name) {
  const match = PITCH_PATTERN.exec(name);
  if (!match) throw new Error(`Not a pitch name: ${name}`);
  return new Pitch(name, match[1], ALTERS[match[2] || ''], Number(match[3]));
}

/** Letter name and MIDI number of the natural note on a diatonic step: 28 -> ['C4', 60]. */
export function naturalPitch(step) {
  const octave = Math.floor(step / 7);
  const letter = LETTERS[step - octave * 7];
  return [`${letter}${octave}`, 12 * (octave + 1) + LETTER_SEMITONES[letter]];
}

/** Duration in quarter notes -> whole 32nd notes (0.5 -> 4). Python's round() rounds halves to even;
 * token durations lie on the 32nd grid, so no half ever occurs and Math.round gives the same. */
export function ticksOf(quarterLength) {
  return Math.round(quarterLength * TICKS_PER_QUARTER);
}

const NOTE_NAMES = {
  1: '32nd', 2: '16th', 3: 'dotted 16th', 4: 'eighth', 6: 'dotted eighth', 7: 'double-dotted eighth',
  8: 'quarter', 12: 'dotted quarter', 14: 'double-dotted quarter', 16: 'half', 24: 'dotted half',
  28: 'double-dotted half', 32: 'whole', 48: 'dotted whole',
};

function gcd(a, b) {
  while (b) [a, b] = [b, a % b];
  return a;
}

/** A duration as a fraction of a whole note, the way musicians count: 4 ticks -> '1/8', 32 -> '1'. */
export function durationLabel(ticks) {
  const divisor = gcd(ticks, 32);
  const numerator = ticks / divisor;
  const denominator = 32 / divisor;
  return denominator === 1 ? String(numerator) : `${numerator}/${denominator}`;
}

/** A duration in words: 'dotted quarter', or a fraction of a whole note ('5/16') without a name. */
export function durationName(ticks) {
  if (NOTE_NAMES[ticks]) return NOTE_NAMES[ticks];
  if (ticks % 32 === 0) return `${ticks / 32} whole notes`;
  return durationLabel(ticks);
}

/** One token, decoded: a pitch (null for a rest) and a duration in ticks. */
export class Note {
  constructor(token, pitch, ticks) {
    this.token = token;
    this.pitch = pitch;
    this.ticks = ticks;
  }

  get isRest() {
    return this.pitch === null;
  }

  get midi() {
    return this.pitch === null ? null : this.pitch.midi;
  }
}

/** 'C#5_0.5' -> a Note with pitch C#5 lasting 4 ticks; 'RST_1' -> a rest of 8 ticks. */
export function decode(token) {
  const split = token.lastIndexOf('_');
  const name = token.slice(0, split);
  const pitch = name === REST ? null : parsePitch(name);
  return new Note(token, pitch, ticksOf(Number(token.slice(split + 1))));
}

/** Key of a (pitch, duration) pair: MIDI number or 'r' for a rest, then the ticks. */
function pairKey(midi, ticks) {
  return `${midi === null ? 'r' : midi}:${ticks}`;
}

/**
 * The tokens of one model, indexed by pitch and duration. Pitches are addressed by MIDI number; the
 * vocabulary spells every MIDI number one way (music21's default: C#, E-, F#, G#, B-), so a MIDI number
 * and a duration identify at most one token.
 */
export class Vocabulary {
  constructor(words) {
    this.words = [...words];
    this.known = new Set(this.words);
    this.tokens = new Map();                  // pairKey -> token
    this.spelling = new Map();                // MIDI -> the vocabulary's Pitch
    const noteTicks = new Set();
    const restTicks = new Set();
    for (const word of this.words) {
      const note = decode(word);
      this.tokens.set(pairKey(note.midi, note.ticks), word);
      if (note.pitch !== null) {
        if (!this.spelling.has(note.pitch.midi)) this.spelling.set(note.pitch.midi, note.pitch);
        noteTicks.add(note.ticks);
      } else {
        restTicks.add(note.ticks);
      }
    }
    const numeric = (a, b) => a - b;
    this.midis = [...this.spelling.keys()].sort(numeric);
    this.noteTicks = [...noteTicks].sort(numeric);
    this.restTicks = [...restTicks].sort(numeric);
  }

  get size() {
    return this.words.length;
  }

  has(token) {
    return this.known.has(token);
  }

  /** The token for a pitch (null = rest) and a duration, or null if the model does not know it. */
  token(midi, ticks) {
    return this.tokens.get(pairKey(midi, ticks)) ?? null;
  }

  /** Whether the model knows this pitch (null = rest) with this duration. */
  allows(midi, ticks) {
    return this.tokens.has(pairKey(midi, ticks));
  }

  /** Every duration the model knows for a pitch (null = rest), shortest first. */
  ticksFor(midi) {
    if (midi === null) return this.restTicks;
    return this.noteTicks.filter((ticks) => this.tokens.has(pairKey(midi, ticks)));
  }

  /** Every pitch (MIDI) the model knows with this duration, lowest first. */
  midisFor(ticks) {
    return this.midis.filter((midi) => this.tokens.has(pairKey(midi, ticks)));
  }

  /**
   * The closest pitch to `midi` that exists with this duration. direction > 0 only looks upwards from
   * midi + 1, direction < 0 downwards from midi - 1, 0 looks both ways starting at midi itself (ties go
   * upwards). null if there is no such pitch.
   */
  nearestMidi(midi, ticks, direction = 0) {
    const candidates = this.midisFor(ticks);
    if (direction > 0) return candidates.find((m) => m > midi) ?? null;
    if (direction < 0) return [...candidates].reverse().find((m) => m < midi) ?? null;
    if (!candidates.length) return null;
    let best = candidates[0];
    for (const m of candidates) {
      const distance = Math.abs(m - midi);
      const bestDistance = Math.abs(best - midi);
      if (distance < bestDistance || (distance === bestDistance && m > best)) best = m;
    }
    return best;
  }

  /** A short sentence on why a pitch and duration cannot be used, and what can be used instead. */
  suggestion(midi, ticks) {
    if (midi !== null && !this.spelling.has(midi)) {
      const low = this.spelling.get(this.midis[0]).label;
      const high = this.spelling.get(this.midis[this.midis.length - 1]).label;
      return `That note is outside the range of this model, ${low} to ${high}.`;
    }
    const what = midi === null ? 'a rest' : this.spelling.get(midi).label;
    const others = this.ticksFor(midi);
    if (!others.length) return `This model has never seen ${what}.`;
    const listed = others.slice(0, 7).map(durationName).join(', ') + (others.length > 7 ? ', …' : '');
    const kind = midi === null ? 'rest' : 'note';
    return `This model has never seen ${what} as a ${durationName(ticks)} ${kind}. It knows it as: ${listed}.`;
  }
}
