// The title page shown on the composition paper until there is a composition: the page's splash screen.
// As in the GUI (gui/splash.py), the motif B-A-C-H (B flat, A, C, B natural: Bach's name in German note
// names) stands pencilled on a staff, and one note is inked for each step of loading that finishes. So the
// motif is the progress bar: page, vocabulary, network downloaded, network ready.

import { TREBLE, layout } from './engraving.js';
import { decode } from './vocab.js';
import { num, systemMarkup } from './render.js';

const MOTIF = ['B-4_1', 'A4_1', 'C5_1', 'B4_1'];     // quarter notes B flat, A, C, B natural: one bar of 4/4
const LETTERS = 'BACH';

export class TitlePage {
  /** root: the title page element of index.html, with [data-part="motif"] and [data-part="status"]. */
  constructor(root) {
    this.root = root;
    this.motif = root.querySelector('[data-part="motif"]');
    this.status = root.querySelector('[data-part="status"]');
    this.system = layout(MOTIF.map(decode), null, TREBLE).systems[0];
    this.inked = 0;
    this.draw();
  }

  /** Inks the next note and shows a new status line. */
  advance(status) {
    this.inked = Math.min(this.inked + 1, MOTIF.length);
    this.say(status);
    this.draw();
  }

  /** Inks every note (loading is complete). */
  complete(status) {
    this.inked = MOTIF.length;
    this.say(status);
    this.draw();
  }

  /** Back to pencil, for loading another model. */
  reset(status) {
    this.inked = 0;
    this.say(status);
    this.draw();
  }

  say(status, error = false) {
    this.status.textContent = status;
    this.status.classList.toggle('is-error', error);
  }

  draw() {
    const system = this.system;
    const top = -4.0;
    const bottom = 8.6;                       // room for the letters under the staff
    const inked = this.inked;
    const classOf = (token) => (token === null ? 'staff' : (token < inked ? 'ink' : 'pencil'));
    let letters = '';
    [...LETTERS].forEach((letter, token) => {
      const x = system.boxes.get(token).headX + 0.59;      // the middle of the notehead
      letters += `<text class="${classOf(token)}" x="${num(x)}" y="8.1" text-anchor="middle">${letter}</text>`;
    });
    this.motif.innerHTML = `<svg class="motif-svg" viewBox="0 ${top} ${num(system.width)} ${bottom - top}" `
      + `role="img" aria-label="The notes B flat, A, C and B: Bach's name in music">`
      + `${systemMarkup(system, classOf)}${letters}</svg>`;
  }
}
