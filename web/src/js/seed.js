// The seed phrase editor: a staff to write on, a palette of note values and a piano keyboard. A port of
// gui/seed_editor.py: the same rules (only notes the model knows can be written, and the editor says why
// when it refuses one), the same mouse and keyboard handling, plus an edit bar for touch screens, which
// have no arrow or Delete keys.
//
// How editing works. When no note is selected you are writing: a click on the staff adds a note where you
// click, and the piano keys, the letters A to G and the rest button add one at the caret (the blinking
// line). Click a note, or move to it with the arrow keys, to select it: then the keys, the up and down
// arrows and the note values change that note, and Delete removes it. Esc goes back to writing.

import { LETTERS, decode, durationName, naturalPitch } from './vocab.js';
import { BOXES, TREBLE, chooseClef, layout } from './engraving.js';
import { durationPicture, highlightRect, num, systemMarkup } from './render.js';

export const BASE_VALUES = [[32, 'Whole note', '7'], [16, 'Half note', '6'], [8, 'Quarter note', '5'],
  [4, 'Eighth note', '4'], [2, '16th note', '3'], [1, '32nd note', '2']];
const DEFAULT_TICKS = 2;     // a 16th, the most common value in Bach's violin music
// On a touch screen there is no Shift, Ctrl or keyboard to speak of, so the hints speak of tapping and of
// the buttons under the staff instead.
const TOUCH = typeof matchMedia === 'function' && matchMedia('(pointer: coarse)').matches;
export const WRITING_HINT = TOUCH
  ? 'Tap the staff or a key to add a note at the caret. Tap a note to change it.'
  : 'Click the staff or a key to add a note at the caret. Shift-click adds a sharp, '
    + 'Ctrl-click (or Alt-click) a flat. Click a note to change it.';
export const SELECTED_HINT = TOUCH
  ? 'Tap a key or a note value to change the selected note, or use the buttons above; Done returns to writing.'
  : 'Change the selected note with the keys, ↑/↓ (Ctrl: an octave) or a note value; '
    + 'Delete removes it, Esc returns to writing.';
const SVG = 'http://www.w3.org/2000/svg';
const UNDO_LIMIT = 200;

/**
 * The seed phrase being edited: its tokens, the caret, the selected note, and undo history. Every change
 * goes through this class, which checks it against the vocabulary; changes return an error message when
 * refused, or null. seed_editor.SeedState.
 */
export class SeedState {
  constructor() {
    this.vocabulary = null;
    this.tokens = [];
    this.caret = 0;                  // insertion point, 0 .. tokens.length
    this.selected = null;            // selected note, null while writing
    this.ticks = DEFAULT_TICKS;      // length of the next note written
    this.maxLength = 128;            // the model's context; longer seeds would be cut
    this.undoStack = [];
    this.redoStack = [];
  }

  notes() {
    return this.tokens.map(decode);
  }

  /** The note that pitch changes apply to: the selected one, else the one before the caret. */
  target() {
    if (this.selected !== null) return this.selected;
    return this.caret > 0 ? this.caret - 1 : null;
  }

  /** A pitch near where the user is writing, to choose octaves for letter input. */
  referenceMidi() {
    const target = this.target();
    for (let index = target ?? -1; index >= 0; index--) {
      const midi = decode(this.tokens[index]).midi;
      if (midi !== null) return midi;
    }
    return 71;   // B4, the middle of the treble staff
  }

  get canUndo() {
    return this.undoStack.length > 0;
  }

  get canRedo() {
    return this.redoStack.length > 0;
  }

  snapshot() {
    this.undoStack.push([[...this.tokens], this.caret, this.selected]);
    if (this.undoStack.length > UNDO_LIMIT) this.undoStack.splice(0, this.undoStack.length - UNDO_LIMIT);
    this.redoStack = [];
  }

  /** Switches to another model; notes it does not know are removed, and a message says so. */
  setVocabulary(vocabulary, maxLength) {
    this.vocabulary = vocabulary;
    this.maxLength = maxLength;
    if (!vocabulary.allows(null, this.ticks) && !vocabulary.midisFor(this.ticks).length) this.ticks = DEFAULT_TICKS;
    const unknown = this.tokens.filter((token) => !vocabulary.has(token));
    if (unknown.length) {
      this.snapshot();
      this.tokens = this.tokens.filter((token) => vocabulary.has(token)).slice(0, maxLength);
      this.caret = this.tokens.length;
      this.selected = null;
      return unknown.length === 1 ? 'One note of the seed phrase is unknown to this model and was removed.'
        : `${unknown.length} notes of the seed phrase are unknown to this model and were removed.`;
    }
    this.tokens = this.tokens.slice(0, maxLength);
    this.caret = Math.min(this.caret, this.tokens.length);
    this.selected = null;
    return null;
  }

  /** Replaces the whole phrase (Inspire me, Open, Clear). Unknown and surplus tokens are dropped. */
  setTokens(tokens) {
    const known = tokens.filter((token) => this.vocabulary === null || this.vocabulary.has(token));
    this.snapshot();
    this.tokens = known.slice(0, this.maxLength);
    this.caret = this.tokens.length;
    this.selected = null;
    const dropped = tokens.length - this.tokens.length;
    return dropped ? `${dropped} notes were left out: unknown to the model or beyond ${this.maxLength}.` : null;
  }

  /** Writes a note (midi null: a rest) at the caret, or after the selected note. */
  insert(midi, ticks = null) {
    ticks = ticks ?? this.ticks;
    if (this.vocabulary === null) return 'No model is loaded yet.';
    if (this.tokens.length >= this.maxLength) {
      return `The model looks back ${this.maxLength} notes, so the seed phrase stops there.`;
    }
    const token = this.vocabulary.token(midi, ticks);
    if (token === null) return this.vocabulary.suggestion(midi, ticks);
    this.snapshot();
    const index = this.selected !== null ? this.selected + 1 : this.caret;
    this.tokens.splice(index, 0, token);
    this.caret = index + 1;
    this.selected = null;
    return null;
  }

  /** Writes the natural note of a letter in the octave closest to the previous note. */
  insertLetter(letter, ticks = null) {
    const reference = this.referenceMidi();
    let best = null;
    for (let octave = 1; octave < 9; octave++) {
      const midi = naturalPitch(octave * 7 + LETTERS.indexOf(letter))[1];
      if (best === null || Math.abs(midi - reference) < Math.abs(best - reference)) best = midi;
    }
    return this.insert(best, ticks);
  }

  /** Removes the selected note, or the note before (Backspace) or after (Delete) the caret. */
  delete(backwards = true) {
    let index;
    if (this.selected !== null) index = this.selected;
    else index = backwards ? this.caret - 1 : this.caret;
    if (index < 0 || index >= this.tokens.length) return null;
    this.snapshot();
    this.tokens.splice(index, 1);
    if (this.selected !== null) {
      // Keep a note selected, so Delete or Backspace can be pressed again.
      const following = backwards ? index - 1 : index;
      if (following >= 0 && following < this.tokens.length) {
        this.select(following);
      } else {
        this.selected = null;
        this.caret = Math.min(index, this.tokens.length);
      }
    } else {
      this.caret = index;
    }
    return null;
  }

  /** Moves the target note up or down. One semitone skips pitches the model does not know with this
   * length; an octave must land exactly. */
  transpose(semitones) {
    const index = this.target();
    if (index === null || this.vocabulary === null) return null;
    const note = decode(this.tokens[index]);
    if (note.isRest) return 'A rest has no pitch to change.';
    const midi = Math.abs(semitones) === 1 ? this.vocabulary.nearestMidi(note.midi, note.ticks, semitones) : note.midi + semitones;
    const token = midi !== null ? this.vocabulary.token(midi, note.ticks) : null;
    if (token === null) {
      const where = semitones > 0 ? 'higher' : 'lower';
      if (Math.abs(semitones) === 1) return `This model knows no ${where} note of this length.`;
      return `This model does not know the note an octave ${where} with this length.`;
    }
    this.snapshot();
    this.tokens[index] = token;
    return null;
  }

  /** Gives note `index` another pitch (null: makes it a rest), keeping its length. */
  setPitch(index, midi, takeSnapshot = true) {
    const note = decode(this.tokens[index]);
    const token = this.vocabulary.token(midi, note.ticks);
    if (token === null) return this.vocabulary.suggestion(midi, note.ticks);
    if (token !== this.tokens[index]) {
      if (takeSnapshot) this.snapshot();
      this.tokens[index] = token;
    }
    return null;
  }

  /** Sets the length of the next note, and of the selected note if there is one. */
  setTicks(ticks) {
    this.ticks = ticks;
    if (this.selected === null || this.vocabulary === null) return null;
    const note = decode(this.tokens[this.selected]);
    const token = this.vocabulary.token(note.midi, ticks);
    if (token === null) return this.vocabulary.suggestion(note.midi, ticks);
    if (token !== this.tokens[this.selected]) {
      this.snapshot();
      this.tokens[this.selected] = token;
    }
    return null;
  }

  select(index) {
    if (index !== null && !(index >= 0 && index < this.tokens.length)) index = null;
    this.selected = index;
    if (index !== null) {
      this.caret = index + 1;
      this.ticks = decode(this.tokens[index]).ticks;
    }
  }

  /** Arrow keys: from writing, Left selects the note before the caret; with a selection, steps through
   * the notes, and stepping past the last note returns to writing at the end. */
  move(delta, extendToEnd = false) {
    if (extendToEnd) {
      this.selected = null;
      this.caret = delta < 0 ? 0 : this.tokens.length;
      return;
    }
    if (this.selected === null) {
      if (delta < 0 && this.caret > 0) this.select(this.caret - 1);
      else if (delta > 0 && this.caret < this.tokens.length) this.select(this.caret);
      return;
    }
    const index = this.selected + delta;
    if (index >= this.tokens.length) {
      this.selected = null;
      this.caret = this.tokens.length;
    } else if (index >= 0) {
      this.select(index);
    }
  }

  undo() {
    if (this.undoStack.length) {
      this.redoStack.push([[...this.tokens], this.caret, this.selected]);
      this.restore(this.undoStack.pop());
    }
  }

  redo() {
    if (this.redoStack.length) {
      this.undoStack.push([[...this.tokens], this.caret, this.selected]);
      this.restore(this.redoStack.pop());
    }
  }

  /** Goes back to a remembered phrase, leaving out notes the current model does not know. */
  restore([tokens, caret, selected]) {
    if (this.vocabulary !== null) {
      const known = tokens.filter((token) => this.vocabulary.has(token)).slice(0, this.maxLength);
      if (known.length !== tokens.length) [tokens, caret, selected] = [known, known.length, null];
    }
    this.tokens = tokens;
    this.caret = caret;
    this.selected = selected;
  }
}

/** The '.' key: plain -> dotted -> double-dotted -> plain, skipping lengths the model never uses. */
export function nextDotted(ticks, vocabulary) {
  const found = BASE_VALUES.find(([value]) => ticks === value || ticks === value * 3 / 2 || ticks === value * 7 / 4);
  const base = found ? found[0] : ticks;
  let cycle = base >= 4 ? [base, base * 3 / 2, base * 7 / 4] : (base >= 2 ? [base, base * 3 / 2] : [base]);
  const known = vocabulary ? new Set([...vocabulary.noteTicks, ...vocabulary.restTicks]) : new Set(cycle);
  cycle = cycle.filter((value) => known.has(value));
  if (!cycle.length) cycle = [base];
  const position = cycle.indexOf(ticks);
  return cycle[(position + 1) % cycle.length];
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

/**
 * The whole editor: tools, note values, the staff, the keyboard and a hint line, wired into the elements
 * of index.html. callbacks: changed(), preview(midi), playRequested(), inspire(), open().
 */
export class SeedEditor {
  constructor(root, callbacks) {
    this.root = root;
    this.callbacks = callbacks;
    this.state = new SeedState();
    this.clef = TREBLE;
    this.sp = 10;                    // pixels per staff space
    this.layout = null;
    this.hoverToken = null;
    this.ghost = null;               // [insertion index, MIDI]
    this.lastStep = TREBLE.middleStep;
    this.playing = null;             // note sounding during playback
    this.dragging = null;
    this.dragSaved = false;
    this.pointer = null;             // the last pointer position over the staff, with its modifiers
    this.touch = null;               // a finger that went down on the staff and may become a tap: {id, x, y}
    this.enabled = false;

    this.staffScroll = root.querySelector('[data-part="staff-scroll"]');
    this.staff = root.querySelector('[data-part="staff"]');
    this.svg = document.createElementNS(SVG, 'svg');
    this.svg.setAttribute('class', 'staff-svg');
    this.svg.setAttribute('aria-hidden', 'true');
    this.staff.append(this.svg);
    this.hint = root.querySelector('[data-part="hint"]');
    this.count = root.querySelector('[data-part="count"]');
    this.palette = new DurationPalette(root.querySelector('[data-part="values"]'), {
      picked: (ticks) => this.onTicks(ticks),
      rest: () => this.onRest(),
    });
    this.keyboard = new PianoKeyboard(root.querySelector('[data-part="keyboard"]'), (midi) => this.onKey(midi));
    this.editBar = root.querySelector('[data-part="edit-bar"]');
    this.buttons = {};
    for (const button of root.querySelectorAll('[data-action]')) this.buttons[button.dataset.action] = button;
    this.hintTimer = null;
    this.bind();
    this.fitZoom();
    this.refresh(true, false);       // no "changed" yet: the page is still setting itself up
  }

  // ----- the API for the page

  setVocabulary(vocabulary, maxLength) {
    const message = this.state.setVocabulary(vocabulary, maxLength);
    this.clef = chooseClef(vocabulary.midis);
    this.palette.setVocabulary(vocabulary);
    this.keyboard.setRange(vocabulary);
    this.refresh();
    if (message) this.showMessage(message, true);
  }

  setTokens(tokens, message = null) {
    const error = this.state.setTokens(tokens);
    this.refresh();
    if (error) this.showMessage(error, true);
    else if (message) this.showMessage(message);
  }

  tokens() {
    return [...this.state.tokens];
  }

  setEnabled(enabled) {
    this.enabled = enabled;
    this.root.classList.toggle('is-disabled', !enabled);
    this.staff.setAttribute('aria-disabled', String(!enabled));
    this.refresh();
  }

  showMessage(text, error = false) {
    this.hint.textContent = text;
    this.hint.classList.toggle('is-error', error);
    clearTimeout(this.hintTimer);
    this.hintTimer = setTimeout(() => {
      this.hintTimer = null;
      this.hint.classList.remove('is-error');
      this.hint.textContent = this.state.selected !== null ? SELECTED_HINT : WRITING_HINT;
    }, 6000);
  }

  /** The size of the music for the paper's width: a little smaller where the paper is narrow (tablets,
   * phones, small windows), so that the first phrase fits with its clef in view. */
  fitZoom() {
    const width = this.staffScroll.clientWidth;
    if (width > 0) this.sp = width < 900 ? 8 : 10;
  }

  setPlaying(index) {
    this.playing = index;
    this.draw();
  }

  // ----- geometry

  get margin() {
    return 18;
  }

  get staffTop() {
    return 6 * this.sp + 8;
  }

  /** Pixel position in the SVG -> [x, y] in staff spaces. */
  toStaff(clientX, clientY) {
    const rect = this.svg.getBoundingClientRect();
    return [(clientX - rect.left - this.margin) / this.sp, (clientY - rect.top - this.staffTop) / this.sp];
  }

  stepAt(y) {
    return this.clef.topStep - Math.round(y * 2);
  }

  /** x (sp) of the gap in front of note `index` (or after the last note). */
  caretX(index) {
    const system = this.layout.systems[0];
    const count = this.state.tokens.length;
    if (index < count && system.boxes.has(index)) return system.boxes.get(index).left - 0.35;
    if (count && system.boxes.has(count - 1)) return system.boxes.get(count - 1).right + 0.2;
    return system.contentEnd + 0.2;
  }

  /** The note whose head (or rest) is under (x, y) in staff spaces, if any. */
  noteAt(x, y) {
    for (const event of this.layout.events) {
      const headY = event.rest ? (event.base === 0 ? 1.0 : 2.0) : this.clef.y(event.step);
      const reach = event.rest ? 1.6 : 0.85;
      if (event.x - 0.35 <= x && x <= event.x + 1.55 && Math.abs(y - headY) <= reach) return event.token;
    }
    return null;
  }

  /** The insertion index for a click at x (sp). */
  gapAt(x) {
    const system = this.layout.systems[0];
    let count = 0;
    for (let i = 0; i < this.state.tokens.length; i++) {
      if (system.boxes.has(i) && system.boxes.get(i).headX + 0.6 < x) count++;
    }
    return count;
  }

  // ----- drawing

  relayout() {
    const notes = this.state.notes();
    this.layout = layout(notes, null, this.clef, false, 10.0);
    // Let the staff run to the right edge of the visible paper.
    const visible = (this.staffScroll.clientWidth - 2 * this.margin) / this.sp;
    const missing = visible - this.layout.systems[0].width;
    if (missing > 0) this.layout = layout(notes, null, this.clef, false, 10.0 + missing);
  }

  draw() {
    if (!this.layout) return;
    const system = this.layout.systems[0];
    const state = this.state;
    const width = system.width * this.sp + 2 * this.margin;
    const height = this.staffTop + 10 * this.sp;
    this.svg.setAttribute('width', num(width));
    this.svg.setAttribute('height', num(height));
    this.svg.setAttribute('viewBox', `0 0 ${num(width)} ${num(height)}`);
    const classOf = (token) => (token === null ? 'staff' : (token === state.selected ? 'chosen' : 'seed'));
    let markup = `<g transform="translate(${this.margin} ${num(this.staffTop)}) scale(${num(this.sp)})">`;
    const backgrounds = [];
    if (state.selected !== null) backgrounds.push([state.selected, 'mark-selected']);
    if (this.playing !== null) backgrounds.push([this.playing, 'mark-playing']);
    for (const [token, className] of backgrounds) {
      const box = system.boxes.get(token);
      if (!box) continue;
      const r = highlightRect(box);
      markup += `<rect class="${className}" x="${num(r.x)}" y="${num(r.y)}" width="${num(r.width)}" height="${num(r.height)}" rx="0.6"/>`;
    }
    markup += systemMarkup(system, classOf);
    if (this.hoverToken !== null && this.hoverToken !== state.selected && system.boxes.has(this.hoverToken)) {
      const r = highlightRect(system.boxes.get(this.hoverToken));
      markup += `<rect class="mark-hover" x="${num(r.x)}" y="${num(r.y)}" width="${num(r.width)}" height="${num(r.height)}" rx="0.6"/>`;
    }
    if (this.ghost !== null && this.dragging === null) markup += this.ghostMarkup();
    if (state.selected === null) {
      const x = num(this.caretX(state.caret));
      markup += `<line class="caret" x1="${x}" y1="-1.2" x2="${x}" y2="5.2"/>`;
    }
    markup += '</g>';
    if (!state.tokens.length && state.vocabulary !== null) {
      markup += `<text class="empty-text" x="${num(this.margin + (system.contentEnd + 3) * this.sp)}" `
        + `y="${num(this.staffTop - 1.6 * this.sp)}">Write a few notes here: the model continues from them.</text>`;
    }
    this.svg.innerHTML = markup;
  }

  /** The note a click would add: gilt if the model knows it, red if not, with its name. */
  ghostMarkup() {
    const [index, midi] = this.ghost;
    const vocabulary = this.state.vocabulary;
    const allowed = vocabulary !== null && vocabulary.allows(midi, this.state.ticks);
    const pitch = vocabulary ? vocabulary.spelling.get(midi) : undefined;
    const className = allowed ? 'ghost' : 'ghost is-unknown';
    const x = this.caretX(index) - 0.1;
    const step = pitch ? pitch.step : this.lastStep;
    const alter = pitch ? pitch.alter : 0;
    const y = this.clef.y(step);
    const ticks = this.state.ticks;
    const head = ticks < 16 ? 'noteheadBlack' : (ticks < 32 ? 'noteheadHalf' : 'noteheadWhole');
    let markup = `<g class="${className}"><use href="#g-${head}" x="${num(x)}" y="${num(y)}"/>`;
    if (alter) {
      const accidental = alter > 0 ? 'accidentalSharp' : 'accidentalFlat';
      markup += `<use href="#g-${accidental}" x="${num(x - 0.2 - BOXES[accidental][2])}" y="${num(y)}"/>`;
    }
    const top = this.clef.topStep;
    const ledgers = [];
    for (let s = top + 2; s < step + 1; s += 2) ledgers.push(s);
    for (let s = top - 10; s > step - 1; s -= 2) ledgers.push(s);
    for (const s of ledgers) {
      const ly = num(this.clef.y(s));
      markup += `<line x1="${num(x - 0.4)}" y1="${ly}" x2="${num(x + 1.58)}" y2="${ly}" stroke-width="0.16"/>`;
    }
    const label = pitch ? pitch.label : naturalPitch(step)[0];
    const text = `${label}, ${durationName(ticks)}${allowed ? '' : ': not known to the model'}`;
    markup += `<text x="${num(x + 1.6)}" y="${num(y - 1.1)}" font-size="1.4">${escapeText(text)}</text></g>`;
    return markup;
  }

  /** Brings everything up to date with the state: staff, palette, keyboard, buttons and counts, and
   * (notify) tells the page that the phrase may have changed. */
  refresh(relayout = true, notify = true) {
    const state = this.state;
    if (relayout) this.relayout();
    this.draw();
    // Only after drawing: the staff is as wide as its notes from then on, and the browser can scroll there.
    if (relayout) this.ensureCaretVisible();
    const vocabulary = state.vocabulary;
    const selectedNote = state.selected !== null ? decode(state.tokens[state.selected]) : null;
    if (vocabulary !== null) {
      if (selectedNote) {
        this.palette.sync(selectedNote.ticks, selectedNote.midi, true);
        this.keyboard.setState(new Set(vocabulary.midisFor(selectedNote.ticks)), selectedNote.midi);
      } else {
        this.palette.sync(state.ticks);
        this.keyboard.setState(new Set(vocabulary.midisFor(state.ticks)), null);
      }
    }
    const count = state.tokens.length;
    this.count.textContent = count ? `${count} of ${state.maxLength} notes` : '';
    const usable = this.enabled && vocabulary !== null;
    const enable = (name, on) => { if (this.buttons[name]) this.buttons[name].disabled = !on; };
    enable('inspire', usable);
    enable('open', usable);
    enable('clear', usable && count > 0);
    enable('undo', usable && state.canUndo);
    enable('redo', usable && state.canRedo);
    enable('play-seed', usable && count > 0);
    this.palette.setEnabled(usable);
    this.keyboard.setEnabled(usable);
    if (this.editBar) {
      this.editBar.hidden = selectedNote === null;
      const restButton = this.editBar.querySelector('[data-edit="rest"]');
      if (restButton && selectedNote) restButton.disabled = selectedNote.isRest || !vocabulary.allows(null, selectedNote.ticks);
    }
    if (this.hintTimer === null) this.hint.textContent = state.selected !== null ? SELECTED_HINT : WRITING_HINT;
    if (notify) this.callbacks.changed();
  }

  ensureCaretVisible() {
    const state = this.state;
    const index = state.selected === null ? state.caret : state.selected;
    const x = this.margin + this.caretX(index) * this.sp;
    const left = this.staffScroll.scrollLeft;
    const visible = this.staffScroll.clientWidth;
    if (x < left + 20) this.staffScroll.scrollLeft = Math.max(0, x - 60);
    else if (x > left + visible - 60) this.staffScroll.scrollLeft = x - visible + 6 * this.sp;
  }

  // ----- input

  bind() {
    const staff = this.staff;
    staff.addEventListener('pointermove', (event) => this.onPointerMove(event));
    staff.addEventListener('pointerleave', () => {
      this.pointer = null;
      this.updateHover(null);
    });
    staff.addEventListener('pointerdown', (event) => this.onPointerDown(event));
    staff.addEventListener('pointerup', (event) => {
      // A finger that came up about where it went down was a tap: only now does it write or select.
      const touch = this.touch;
      this.touch = null;
      if (touch && touch.id === event.pointerId && Math.hypot(event.clientX - touch.x, event.clientY - touch.y) < 12) {
        this.press(event, false);
      }
      this.endDrag();
    });
    staff.addEventListener('pointercancel', () => {
      this.touch = null;                     // the browser took the gesture over, to scroll
      this.endDrag();
    });
    staff.addEventListener('contextmenu', (event) => this.onContextMenu(event));
    staff.addEventListener('keydown', (event) => this.onKeyDown(event));
    staff.addEventListener('keyup', (event) => {
      if ((event.key === 'Shift' || event.key === 'Control' || event.key === 'Alt') && this.pointer) {
        this.updateHover({ ...this.pointer, shiftKey: event.shiftKey, flat: event.ctrlKey || event.altKey || event.metaKey });
      }
    });
    staff.addEventListener('focus', () => staff.classList.add('has-focus'));
    staff.addEventListener('blur', () => staff.classList.remove('has-focus'));
    const action = (name, handler) => this.buttons[name]?.addEventListener('click', handler);
    action('inspire', () => this.callbacks.inspire());
    action('open', () => this.callbacks.open());
    action('clear', () => this.setTokens([]));
    action('undo', () => { this.state.undo(); this.refresh(); });
    action('redo', () => { this.state.redo(); this.refresh(); });
    action('play-seed', () => this.callbacks.playRequested());
    if (this.editBar) {
      this.editBar.addEventListener('click', (event) => {
        const button = event.target.closest('[data-edit]');
        if (!button) return;
        const state = this.state;
        const edits = {
          up: () => state.transpose(1), down: () => state.transpose(-1),
          'octave-up': () => state.transpose(12), 'octave-down': () => state.transpose(-12),
          rest: () => state.setPitch(state.selected, null), delete: () => state.delete(),
          done: () => { state.selected = null; return null; },
        };
        const error = edits[button.dataset.edit]?.();
        this.report(error);
        if (['up', 'down', 'octave-up', 'octave-down'].includes(button.dataset.edit)) this.previewTarget();
        this.changedByUser();
      });
    }
    // A wider or narrower paper changes how far the staff runs and how large the music is, not the phrase.
    new ResizeObserver(() => {
      this.fitZoom();
      this.refresh(true, false);
    }).observe(this.staffScroll);
  }

  updateHover(pointer) {
    if (pointer === null || this.state.vocabulary === null || !this.enabled) {
      this.hoverToken = null;
      this.ghost = null;
      this.draw();
      return;
    }
    const [x, y] = this.toStaff(pointer.clientX, pointer.clientY);
    this.hoverToken = this.noteAt(x, y);
    if (this.hoverToken !== null || !(y >= -6.5 && y <= 10.5)) {
      this.ghost = null;
    } else {
      const step = this.stepAt(y);
      this.lastStep = step;
      let [, midi] = naturalPitch(step);
      if (pointer.shiftKey) midi += 1;
      else if (pointer.flat) midi -= 1;
      this.ghost = [this.gapAt(x), midi];
    }
    this.draw();
  }

  pointerOf(event) {
    return { clientX: event.clientX, clientY: event.clientY, shiftKey: event.shiftKey,
      flat: event.ctrlKey || event.altKey || event.metaKey };
  }

  onPointerMove(event) {
    this.pointer = this.pointerOf(event);
    if (this.dragging !== null && event.buttons & 1) {
      const note = decode(this.state.tokens[this.dragging]);
      if (!note.isRest) {
        const [, y] = this.toStaff(event.clientX, event.clientY);
        const [, midi] = naturalPitch(this.stepAt(y));
        if (this.state.vocabulary.allows(midi, note.ticks) && midi !== note.midi) {
          this.state.setPitch(this.dragging, midi, !this.dragSaved);
          this.dragSaved = true;
          this.callbacks.preview(midi);
          this.changedByUser();
        }
      }
      return;
    }
    if (event.pointerType === 'mouse') this.updateHover(this.pointer);
  }

  onPointerDown(event) {
    if (!this.enabled || this.state.vocabulary === null) return;
    if (event.button !== 0) return;          // the right button opens the menu (contextmenu)
    if (event.pointerType === 'touch') {
      // A finger on the staff may be about to scroll the staff or the page. Writing a note the moment it
      // touches down would leave stray notes behind every scroll, so a finger only writes when it turns
      // out to be a tap (see "pointerup" in bind). Fingers do not drag notes: the edit bar moves them.
      this.touch = { id: event.pointerId, x: event.clientX, y: event.clientY };
      return;
    }
    this.press(event, true);
  }

  /** A click or a tap on the staff: selects the note under it (drag: and starts dragging it up or down),
   * or writes a new note where it points. */
  press(event, drag) {
    this.staff.focus({ preventScroll: true });
    const [x, y] = this.toStaff(event.clientX, event.clientY);
    const token = this.noteAt(x, y);
    if (token !== null) {
      this.state.select(token);
      if (drag) {
        this.dragging = token;
        this.dragSaved = false;             // one undo step for a whole drag, taken at its first move
        this.staff.setPointerCapture(event.pointerId);
        event.preventDefault();             // no text selection while dragging a note
      }
      this.callbacks.preview(decode(this.state.tokens[token]).midi);
      this.changedByUser();
      return;
    }
    this.updateHover(this.pointerOf(event));
    if (this.ghost === null) return;
    const [index, midi] = this.ghost;
    this.state.selected = null;
    this.state.caret = index;
    const error = this.state.insert(midi);
    this.report(error);
    if (error === null) this.callbacks.preview(midi);
    this.changedByUser();
    if (event.pointerType === 'mouse') this.updateHover(this.pointerOf(event));
    else {
      this.ghost = null;
      this.draw();
    }
  }

  endDrag() {
    if (this.dragging !== null) {
      this.dragging = null;
      this.changedByUser();
    }
  }

  onContextMenu(event) {
    if (!this.enabled || this.state.vocabulary === null) return;
    const [x, y] = this.toStaff(event.clientX, event.clientY);
    const token = this.noteAt(x, y);
    if (token === null) return;
    event.preventDefault();
    this.state.select(token);
    this.changedByUser();
    const note = decode(this.state.tokens[token]);
    showMenu(event.clientX, event.clientY, [
      [note.isRest ? 'Delete rest' : 'Delete note', true, () => this.report(this.state.delete())],
      ['Turn into a rest', !note.isRest && this.state.vocabulary.allows(null, note.ticks),
        () => this.report(this.state.setPitch(token, null))],
    ], () => this.changedByUser());
  }

  onKeyDown(event) {
    if (!this.enabled || this.state.vocabulary === null) return;
    const state = this.state;
    const control = event.ctrlKey || event.metaKey;
    const key = event.key;
    const upper = key.length === 1 ? key.toUpperCase() : '';
    if (control && (key === 'z' || key === 'Z') && !event.shiftKey) {
      state.undo();
    } else if (control && (key === 'y' || key === 'Y' || ((key === 'z' || key === 'Z') && event.shiftKey))) {
      state.redo();
    } else if (key === 'Shift' || key === 'Control' || key === 'Alt' || key === 'Meta') {
      if (this.pointer) this.updateHover({ ...this.pointer, shiftKey: event.shiftKey, flat: event.ctrlKey || event.altKey || event.metaKey });
      return;
    } else if (control || event.altKey) {
      if (key === 'ArrowUp' || key === 'ArrowDown') {
        this.report(state.transpose(key === 'ArrowUp' ? 12 : -12));
        this.previewTarget();
      } else {
        return;                              // leave other shortcuts to the browser
      }
    } else if (upper && LETTERS.includes(upper)) {
      this.report(state.insertLetter(upper));
      const target = state.target();
      if (target !== null) this.callbacks.preview(decode(state.tokens[target]).midi);
    } else if (key === '0' || upper === 'R') {
      this.report(state.selected !== null ? state.setPitch(state.selected, null) : state.insert(null));
    } else if (['2', '3', '4', '5', '6', '7'].includes(key)) {
      const value = BASE_VALUES.find((entry) => entry[2] === key);
      this.report(state.setTicks(value[0]));
    } else if (key === '.') {
      this.report(state.setTicks(nextDotted(state.ticks, state.vocabulary)));
    } else if (key === 'ArrowUp' || key === 'ArrowDown') {
      this.report(state.transpose(key === 'ArrowUp' ? 1 : -1));
      this.previewTarget();
    } else if (key === 'ArrowLeft') {
      state.move(-1);
    } else if (key === 'ArrowRight') {
      state.move(1);
    } else if (key === 'Home') {
      state.move(-1, true);
    } else if (key === 'End') {
      state.move(1, true);
    } else if (key === 'Backspace') {
      this.report(state.delete(true));
    } else if (key === 'Delete') {
      this.report(state.delete(false));
    } else if (key === 'Escape') {
      state.selected = null;
    } else if (key === ' ') {
      event.preventDefault();
      this.callbacks.playRequested();
      return;
    } else {
      return;
    }
    event.preventDefault();
    this.changedByUser();
  }

  previewTarget() {
    const target = this.state.target();
    if (target !== null) this.callbacks.preview(decode(this.state.tokens[target]).midi);
  }

  report(error) {
    if (error) this.showMessage(error, true);
  }

  changedByUser() {
    this.refresh();
  }

  // ----- palette and keyboard

  onTicks(ticks) {
    this.report(this.state.setTicks(ticks));
    this.staff.focus({ preventScroll: true });
    this.refresh();
  }

  onRest() {
    const state = this.state;
    this.report(state.selected !== null ? state.setPitch(state.selected, null) : state.insert(null));
    this.staff.focus({ preventScroll: true });
    this.refresh();
  }

  onKey(midi) {
    const state = this.state;
    const error = state.selected !== null ? state.setPitch(state.selected, midi) : state.insert(midi);
    if (error) this.showMessage(error, true);
    else this.callbacks.preview(midi);
    this.refresh();
  }
}

function escapeText(text) {
  return text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

/** A small menu at a point: items are [label, enabled, action]; done() runs after any choice. */
export function showMenu(x, y, items, done) {
  document.querySelector('.menu')?.remove();
  const menu = element('div', 'menu');
  menu.setAttribute('role', 'menu');
  for (const [label, enabled, action] of items) {
    const item = element('button', 'menu-item', label);
    item.type = 'button';
    item.setAttribute('role', 'menuitem');
    item.disabled = !enabled;
    item.addEventListener('click', () => {
      close();
      action();
      done?.();
    });
    menu.append(item);
  }
  document.body.append(menu);
  const width = menu.offsetWidth, height = menu.offsetHeight;
  menu.style.left = `${Math.min(x, window.innerWidth - width - 8) + window.scrollX}px`;
  menu.style.top = `${Math.min(y, window.innerHeight - height - 8) + window.scrollY}px`;
  menu.querySelector('button:not(:disabled)')?.focus();
  function close() {
    menu.remove();
    document.removeEventListener('pointerdown', outside, true);
    document.removeEventListener('keydown', escape, true);
  }
  function outside(event) {
    if (!menu.contains(event.target)) close();
  }
  function escape(event) {
    if (event.key === 'Escape') {
      event.preventDefault();
      close();
    }
  }
  setTimeout(() => {
    document.addEventListener('pointerdown', outside, true);
    document.addEventListener('keydown', escape, true);
  });
  return menu;
}

/** Note values: the six plain values, dots, other lengths the model knows, and a rest. */
class DurationPalette {
  constructor(root, callbacks) {
    this.root = root;
    this.callbacks = callbacks;
    this.vocabulary = null;
    this.ticks = DEFAULT_TICKS;
    this.baseButtons = new Map();
    for (const [ticks, name, key] of BASE_VALUES) {
      const button = this.button(durationPicture(ticks, false, 30, 38), `${name} (${key})`);
      button.addEventListener('click', () => this.callbacks.picked(ticks));
      this.baseButtons.set(ticks, button);
      root.append(button);
    }
    root.append(element('span', 'gap'));
    this.dotButtons = [1, 2].map((dots) => {
      const pictures = dots === 1 ? '<span class="dot"></span>' : '<span class="dot"></span><span class="dot"></span>';
      const button = this.button(`<span class="dots">${pictures}</span>`, dots === 1 ? 'Dotted (.)' : 'Double-dotted (. twice)');
      button.addEventListener('click', () => this.pickDots(dots));
      root.append(button);
      return button;
    });
    root.append(element('span', 'gap'));
    this.other = element('button', 'value-button other');
    this.other.type = 'button';
    this.other.textContent = 'Other lengths';
    this.other.title = 'Lengths that are written as tied notes';
    this.other.setAttribute('aria-haspopup', 'menu');
    this.other.addEventListener('click', () => this.openOther());
    root.append(this.other);
    root.append(element('span', 'gap'));
    this.rest = this.button(durationPicture(8, true, 30, 38), 'Add a rest of this length (0 or R)', false);
    this.rest.addEventListener('click', () => this.callbacks.rest());
    root.append(this.rest);
  }

  button(markup, tip, toggle = true) {
    const button = element('button', 'value-button');
    button.type = 'button';
    button.innerHTML = markup;
    button.title = tip;
    button.setAttribute('aria-label', tip);
    if (toggle) button.setAttribute('aria-pressed', 'false');
    return button;
  }

  setVocabulary(vocabulary) {
    this.vocabulary = vocabulary;
    this.sync(this.ticks);
  }

  setEnabled(enabled) {
    this.root.classList.toggle('is-disabled', !enabled);
    if (!enabled) for (const button of this.root.querySelectorAll('button')) button.disabled = true;
  }

  /** Lengths outside the plain, dotted and double-dotted values that the model knows. */
  otherLengths() {
    const vocabulary = this.vocabulary;
    const standard = new Set();
    for (const [t] of BASE_VALUES) [t, t * 3 / 2, t * 7 / 4].forEach((v) => standard.add(v));
    const all = [...new Set([...vocabulary.noteTicks, ...vocabulary.restTicks])].filter((t) => !standard.has(t)).sort((a, b) => a - b);
    return {
      notes: all.filter((t) => vocabulary.noteTicks.includes(t)),
      rests: all.filter((t) => !vocabulary.noteTicks.includes(t)),
    };
  }

  openOther() {
    if (!this.vocabulary) return;
    document.querySelector('.menu')?.remove();
    const { notes, rests } = this.otherLengths();
    const menu = element('div', 'menu lengths');
    menu.setAttribute('role', 'menu');
    for (const [group, title, rest] of [[notes, 'Notes and rests', false], [rests, 'Rests only', true]]) {
      if (!group.length) continue;
      menu.append(element('p', 'menu-title', title));
      const grid = element('div', 'length-grid');
      for (const ticks of group) {
        const button = element('button', 'value-button wide');
        button.type = 'button';
        button.innerHTML = durationPicture(ticks, rest, 64, 34);
        button.title = durationName(ticks);
        button.setAttribute('aria-label', durationName(ticks));
        button.addEventListener('click', () => {
          menu.remove();
          this.callbacks.picked(ticks);
        });
        grid.append(button);
      }
      menu.append(grid);
    }
    document.body.append(menu);
    const rect = this.other.getBoundingClientRect();
    menu.style.left = `${Math.max(8, Math.min(rect.left, window.innerWidth - menu.offsetWidth - 8)) + window.scrollX}px`;
    menu.style.top = `${rect.bottom + 4 + window.scrollY}px`;
    const close = (event) => {
      if (event.type === 'keydown' && event.key !== 'Escape') return;
      if (event.type === 'pointerdown' && (menu.contains(event.target) || this.other.contains(event.target))) return;
      menu.remove();
      document.removeEventListener('pointerdown', close, true);
      document.removeEventListener('keydown', close, true);
    };
    setTimeout(() => {
      document.addEventListener('pointerdown', close, true);
      document.addEventListener('keydown', close, true);
    });
    menu.querySelector('button')?.focus();
  }

  /** Shows the current length; with a selected note, greys out lengths its pitch does not have. */
  sync(ticks, midi = null, selected = false) {
    this.ticks = ticks;
    const vocabulary = this.vocabulary;
    if (!vocabulary) return;
    const known = selected ? new Set(vocabulary.ticksFor(midi)) : new Set([...vocabulary.noteTicks, ...vocabulary.restTicks]);
    for (const [value, button] of this.baseButtons) {
      const variants = [value, value * 3 / 2, value * 7 / 4];
      button.setAttribute('aria-pressed', String(variants.includes(ticks)));
      button.disabled = !variants.some((v) => known.has(v));
    }
    const base = [...this.baseButtons.keys()].find((v) => [v, v * 3 / 2, v * 7 / 4].includes(ticks)) ?? null;
    this.dotButtons.forEach((button, k) => {
      const dots = k + 1;
      const value = base === null ? null : (dots === 1 ? base * 3 / 2 : base * 7 / 4);
      button.setAttribute('aria-pressed', String(base !== null && ticks === value && ticks !== base));
      button.disabled = !(base !== null && known.has(value) && (dots === 1 ? base >= 2 : base >= 4));
    });
    const { notes, rests } = this.otherLengths();
    this.other.disabled = !(notes.length || rests.length);
    this.other.textContent = base === null ? `Other: ${durationName(ticks)}` : 'Other lengths';
    this.other.classList.toggle('is-on', base === null);
    this.rest.disabled = !vocabulary.allows(null, ticks);
    this.rest.innerHTML = durationPicture(ticks <= 32 ? ticks : 8, true, 30, 38);
  }

  pickDots(dots) {
    const base = [...this.baseButtons.keys()].find((v) => [v, v * 3 / 2, v * 7 / 4].includes(this.ticks));
    if (base === undefined) return;
    const value = dots === 1 ? base * 3 / 2 : base * 7 / 4;
    this.callbacks.picked(this.ticks === value ? base : value);
  }
}

/** A piano keyboard over the model's range: keys the model does not know with the current length are
 * greyed out, and the selected note's key is marked. */
class PianoKeyboard {
  constructor(root, clicked) {
    this.root = root;
    this.clicked = clicked;
    this.low = 48;
    this.high = 93;
    this.allowed = new Set();
    this.marked = null;
    this.centred = false;           // whether a too-wide keyboard has been scrolled to its middle yet
    this.vocabulary = null;
    this.enabled = false;
    this.svg = document.createElementNS(SVG, 'svg');
    this.svg.setAttribute('class', 'keys');
    this.svg.setAttribute('role', 'group');
    this.svg.setAttribute('aria-label', 'Piano keyboard');
    root.append(this.svg);
    this.svg.addEventListener('click', (event) => {
      // Every key answers: one the model does not know with this length gets an explanation, as in the GUI.
      const key = event.target.closest('[data-midi]');
      if (key && this.enabled) this.clicked(Number(key.dataset.midi));
    });
    new ResizeObserver(() => this.draw()).observe(root);
  }

  setRange(vocabulary) {
    this.vocabulary = vocabulary;
    const low = vocabulary.midis[0];
    const high = vocabulary.midis[vocabulary.midis.length - 1];
    const black = (m) => [1, 3, 6, 8, 10].includes(((m % 12) + 12) % 12);
    this.low = black(low) ? low - 1 : low;          // start and end on white keys
    this.high = black(high) ? high + 1 : high;
    this.draw();
  }

  setState(allowed, marked) {
    this.allowed = allowed;
    this.marked = marked;
    this.draw();
  }

  setEnabled(enabled) {
    this.enabled = enabled;
    this.root.classList.toggle('is-disabled', !enabled);
  }

  draw() {
    const black = (m) => [1, 3, 6, 8, 10].includes(m % 12);
    const whites = [];
    for (let m = this.low; m <= this.high; m++) if (!black(m)) whites.push(m);
    // Keys share the width available, up to 30 px each, but never shrink below 20 px, a size a fingertip
    // can still hit: on a phone the keyboard then scrolls sideways (see .keyboard in style.css).
    const style = getComputedStyle(this.root);
    const available = (this.root.clientWidth || 600) - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
    const width = Math.max(20, Math.min(30, (available - 2) / Math.max(whites.length, 1)));
    const height = 62;
    const total = width * whites.length;
    this.svg.setAttribute('width', num(total + 2));
    this.svg.setAttribute('height', String(height + 2));
    this.svg.setAttribute('viewBox', `-1 -1 ${num(total + 2)} ${height + 2}`);
    const positions = new Map();
    let markup = '';
    const keyClass = (midi, isBlack) => {
      const parts = ['key', isBlack ? 'black' : 'white'];
      if (!this.allowed.has(midi)) parts.push('is-unknown');
      if (midi === this.marked) parts.push('is-marked');
      return parts.join(' ');
    };
    const label = (midi) => {
      const pitch = this.vocabulary?.spelling.get(midi);
      return pitch ? pitch.label : '';
    };
    whites.forEach((midi, k) => {
      const x = k * width;
      positions.set(midi, x);
      markup += `<g data-midi="${midi}" class="${keyClass(midi, false)}"><title>${label(midi)}</title>`
        + `<rect x="${num(x + 0.5)}" y="0" width="${num(width - 1)}" height="${height}" rx="1.5"/>`;
      if (midi % 12 === 0 && this.vocabulary) {
        markup += `<text x="${num(x + width / 2)}" y="${height - 5}">C${midi / 12 - 1}</text>`;
      }
      markup += '</g>';
    });
    for (let midi = this.low; midi <= this.high; midi++) {
      if (black(midi) && positions.has(midi - 1)) {
        const x = positions.get(midi - 1) + width - width * 0.32;
        markup += `<g data-midi="${midi}" class="${keyClass(midi, true)}"><title>${label(midi)}</title>`
          + `<rect x="${num(x)}" y="0" width="${num(width * 0.64)}" height="${num(height * 0.6)}" rx="1.5"/></g>`;
      }
    }
    this.svg.innerHTML = markup;
    // When the keyboard is wider than its box, start with the middle of the range in view, once.
    if (!this.centred && this.vocabulary && total + 2 > available) {
      this.centred = true;
      this.root.scrollLeft = (total + 2 - available) / 2;
    }
  }
}
