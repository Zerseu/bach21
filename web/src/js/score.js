// The composition, engraved on a long sheet of laid paper with a title in the manner of Bach's own: the
// seed phrase in Prussian blue, the model's notes in iron-gall ink. gui/score_view.py for the browser.
//
// It fills in live while the model writes (only the last line of music is engraved again for new notes,
// see engraving.extendLayout), follows playback with a highlight, and lets you click a note to start
// playback there (double-click plays at once). Every line of music ("system") is its own small SVG, in
// staff-space units, so the page can be as long as the piece without one giant picture.

import { extendLayout, layout, systemExtent } from './engraving.js';
import { glyphPicture, highlightRect, num, systemMarkup } from './render.js';

export const INNER_MARGIN = 56;     // pixels between the paper's edge and the music, as in the GUI
const SYSTEM_GAP = 3.0;             // staff spaces between two lines of music
const PAGE_MARGIN = 2.0;            // staff spaces above the first and below the last line
const LIVE_INTERVAL = 120;          // milliseconds between two updates of the paper while the model writes

// Tempo words for the quarter notes per minute below each limit, after the usual metronome ranges.
const TEMPO_WORDS = [[60, 'Largo'], [66, 'Larghetto'], [76, 'Adagio'], [108, 'Andante'], [120, 'Moderato'],
  [156, 'Allegro'], [176, 'Vivace'], [200, 'Presto'], [Infinity, 'Prestissimo']];

/** 'Andante' for 96, and so on. */
export function tempoWord(quarterNotesPerMinute) {
  return TEMPO_WORDS.find(([limit]) => quarterNotesPerMinute < limit)[1];
}

export class ScoreView {
  /**
   * root: the paper element of index.html (its [data-part] children are used). callbacks:
   * noteClicked(token), noteDoubleClicked(token).
   */
  constructor(root, callbacks) {
    this.root = root;
    this.callbacks = callbacks;
    this.header = root.querySelector('[data-part="header"]');
    this.systemsElement = root.querySelector('[data-part="systems"]');
    this.titlePage = root.querySelector('[data-part="title-page"]');
    this.sp = 7.5;                   // pixels per staff space (the zoom)
    this.notes = [];
    this.seedLength = 0;
    this.page = null;                // the Layout
    this.clef = null;
    this.selected = null;
    this.playing = null;
    this.live = false;
    this.pending = false;            // new notes waiting for the next live update
    this.timer = null;
    this.width = 0;                  // staff spaces the music was engraved for
    this.svgs = [];                  // one per system
    this.follow = false;             // keep the newest line in view while the model writes
    this.systemsElement.addEventListener('click', (event) => this.onClick(event, false));
    this.systemsElement.addEventListener('dblclick', (event) => this.onClick(event, true));
    new ResizeObserver(() => this.onResize()).observe(this.root);
    // Scrolling up while the model writes stops the page from following the newest notes.
    for (const type of ['wheel', 'touchmove']) {
      window.addEventListener(type, (event) => {
        if (this.live && (type === 'touchmove' || event.deltaY < 0)) this.follow = false;
      }, { passive: true });
    }
    window.addEventListener('keydown', (event) => {
      if (this.live && ['ArrowUp', 'PageUp', 'Home'].includes(event.key)) this.follow = false;
    });
    window.addEventListener('scroll', () => {
      // Back down at the newest notes: follow them again.
      if (this.live && !this.follow) {
        const last = this.svgs[this.svgs.length - 1];
        if (last && last.getBoundingClientRect().bottom < window.innerHeight + 40) this.follow = true;
      }
    }, { passive: true });
  }

  get hasScore() {
    return this.notes.length > 0;
  }

  /** Staff spaces available for the music at the current width and zoom. */
  availableWidth() {
    return Math.max(30, (this.systemsElement.clientWidth || this.root.clientWidth - 2 * INNER_MARGIN) / this.sp);
  }

  setZoom(sp) {
    this.sp = Math.max(4.5, Math.min(14, sp));
    this.root.style.setProperty('--sp', `${this.sp}px`);
    if (this.hasScore) this.relayout();
  }

  /** Shows a piece from scratch: its notes (Note objects), how many of them are the seed phrase, the
   * texts of its title page, and the clef to write it in (null chooses one from the notes). */
  setScore(notes, seedLength, { title = '', subtitle = '', credit = '', tempo = 96, clef = null } = {}) {
    this.notes = [...notes];
    this.seedLength = seedLength;
    this.clef = clef;
    this.selected = null;
    this.playing = null;
    this.titlePage.hidden = true;
    this.header.hidden = false;
    this.header.querySelector('[data-part="title"]').textContent = title;
    this.header.querySelector('[data-part="subtitle"]').textContent = subtitle;
    this.header.querySelector('[data-part="credit"]').textContent = credit;
    this.setTempo(tempo);
    this.relayout();
  }

  /** The tempo line above the first staff: the word in bold, then a quarter note and "= 96". */
  setTempo(tempo) {
    this.tempo = tempo;
    const mark = this.header.querySelector('[data-part="tempo"]');
    mark.innerHTML = `<span class="tempo-word">${tempoWord(tempo)}</span>`
      + `<span class="metronome">${glyphPicture('metNoteQuarterUp', 1, 'met-note')}<span>= ${tempo}</span></span>`;
  }

  /** Back to the title page, without a piece. */
  clear() {
    this.notes = [];
    this.page = null;
    this.systemsElement.replaceChildren();
    this.svgs = [];
    this.header.hidden = true;
    this.titlePage.hidden = false;
  }

  /** Engraves the whole piece for the current width and zoom. */
  relayout() {
    this.width = this.availableWidth();
    this.page = layout(this.notes, this.width, this.clef, !this.live);
    this.clef = this.page.clef;
    this.systemsElement.replaceChildren();
    this.svgs = [];
    this.renderFrom(0);
  }

  /** (Re)draws the systems from index `first` on; earlier ones are kept as they are. */
  renderFrom(first) {
    const systems = this.page.systems;
    for (const svg of this.svgs.splice(first)) svg.remove();
    const fragment = document.createDocumentFragment();
    for (let k = first; k < systems.length; k++) {
      const svg = this.systemSvg(systems[k], k);
      this.svgs.push(svg);
      fragment.append(svg);
    }
    this.systemsElement.append(fragment);
    this.markNotes();
  }

  systemSvg(system, index) {
    const [top, bottom] = systemExtent(system);
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('class', 'system');
    svg.setAttribute('viewBox', `0 ${num(top)} ${num(system.width)} ${num(bottom - top)}`);
    svg.setAttribute('width', num(system.width * this.sp));
    svg.setAttribute('height', num((bottom - top) * this.sp));
    svg.style.marginTop = index === 0 ? `${num(PAGE_MARGIN * this.sp)}px` : '0';
    svg.style.marginBottom = `${num(SYSTEM_GAP * this.sp)}px`;
    svg.setAttribute('aria-hidden', 'true');
    svg.dataset.index = String(index);
    const seedLength = this.seedLength;
    svg.innerHTML = '<g class="marks"></g>' + systemMarkup(system, (token) => (token === null ? 'staff' : (token < seedLength ? 'seed' : 'ink')));
    return svg;
  }

  /** The rectangles behind the selected and the playing note. */
  markNotes() {
    for (const svg of this.svgs) svg.querySelector('.marks').replaceChildren();
    const marks = [];
    if (this.selected !== null) marks.push([this.selected, 'mark-selected']);
    if (this.playing !== null) marks.push([this.playing, 'mark-playing']);
    for (const [token, className] of marks) {
      const index = this.page ? this.page.systemOf(token) : -1;
      if (index < 0 || !this.svgs[index]) continue;
      const r = highlightRect(this.page.systems[index].boxes.get(token));
      const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
      rect.setAttribute('class', className);
      rect.setAttribute('x', num(r.x));
      rect.setAttribute('y', num(r.y));
      rect.setAttribute('width', num(r.width));
      rect.setAttribute('height', num(r.height));
      rect.setAttribute('rx', '0.6');
      this.svgs[index].querySelector('.marks').append(rect);
    }
  }

  // ----- composing

  /** Starts showing a piece that the model is about to write (the seed phrase is already set). */
  startLive() {
    this.live = true;
    this.follow = true;
    this.relayout();
  }

  /** New notes from the model: they are put on the paper at the next update, at most every 120 ms. */
  addLive(notes) {
    this.notes.push(...notes);
    this.pending = true;
    if (this.timer === null) this.timer = setTimeout(() => this.flushLive(), LIVE_INTERVAL);
  }

  flushLive() {
    this.timer = null;
    if (!this.pending || !this.page) return;
    this.pending = false;
    const keep = extendLayout(this.page, this.notes, this.width);
    this.renderFrom(keep);
    if (this.follow) {
      const last = this.svgs[this.svgs.length - 1];
      const bottom = last.getBoundingClientRect().bottom;
      if (bottom > window.innerHeight - 24) window.scrollBy({ top: bottom - window.innerHeight + 24, behavior: 'instant' });
    }
  }

  /** The model has finished: the last updates, and the final barline. */
  stopLive() {
    clearTimeout(this.timer);
    this.timer = null;
    this.live = false;
    this.follow = false;
    this.pending = false;
    if (this.hasScore) this.relayout();
  }

  // ----- playback and clicks

  showPlaying(token) {
    this.playing = token;
    this.markNotes();
    if (token === null || !this.page) return;
    const index = this.page.systemOf(token);
    const svg = this.svgs[index];
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    if (rect.top < 64 || rect.bottom > window.innerHeight) svg.scrollIntoView({ block: 'center', behavior: 'smooth' });
  }

  select(token) {
    this.selected = token;
    this.markNotes();
  }

  onClick(event, twice) {
    const svg = event.target.closest('svg.system');
    if (!svg || !this.page || event.button !== 0) return;
    const system = this.page.systems[Number(svg.dataset.index)];
    const rect = svg.getBoundingClientRect();
    const [top] = systemExtent(system);
    const x = (event.clientX - rect.left) / this.sp;
    const y = (event.clientY - rect.top) / this.sp + top;
    for (const [token, box] of system.boxes) {
      if (x >= box.left - 0.35 && x <= box.right && y >= Math.min(box.top, -0.6) - 1.2 && y <= Math.max(box.bottom, 4.6) + 1.2) {
        if (twice) this.callbacks.noteDoubleClicked(token);
        else {
          this.select(token);
          this.callbacks.noteClicked(token);
        }
        return;
      }
    }
  }

  onResize() {
    if (!this.hasScore || !this.page) return;
    const width = this.availableWidth();
    if (Math.abs(width - this.width) < 0.5) return;
    clearTimeout(this.resizeTimer);
    // Engraving a long piece again takes a moment: wait until the window stops changing size.
    this.resizeTimer = setTimeout(() => {
      if (this.live) {
        this.width = width;
        this.page = layout(this.notes, this.width, this.clef, false);
        this.systemsElement.replaceChildren();
        this.svgs = [];
        this.renderFrom(0);
      } else {
        this.relayout();
      }
    }, 150);
  }
}
