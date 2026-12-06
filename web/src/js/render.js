// Draws engraved systems (see engraving.js) as SVG: gui/render.py for the browser.
//
// The music symbols are outlines of the Bravura music font, taken out of the font by the build
// (glyphs.js, written by web/build_web.py) and defined once per page as <path> elements; every notehead
// or clef on the page is then a <use> of one of them. So the page needs no music font at all, the
// symbols stay sharp at any zoom, and an engraved system is a small piece of SVG with one element per
// symbol. Colour comes from CSS classes: "staff" for staff lines, clefs and barlines, "seed" for the
// notes of the seed phrase, "ink" for the model's notes (see style.css).
//
// Every element that belongs to a note carries data-t, the note's number in the piece, which is how the
// page finds a note's symbols to highlight it during playback.

import { GLYPHS } from './glyphs.js';
import { BEAM, BOXES, DOT_GAP, splitValue } from './engraving.js';

const SVG = 'http://www.w3.org/2000/svg';

/** A number for an SVG attribute: three decimals are a thousandth of a staff space, far below a pixel. */
export function num(value) {
  return String(Math.round(value * 1000) / 1000);
}

/** Puts the glyph outlines into the page once: an invisible SVG whose <path id="g-..."> the systems use. */
export function installGlyphs(documentRef = document) {
  if (documentRef.getElementById('bach21-glyphs')) return;
  const holder = documentRef.createElementNS(SVG, 'svg');
  holder.id = 'bach21-glyphs';
  holder.setAttribute('aria-hidden', 'true');
  holder.setAttribute('width', '0');
  holder.setAttribute('height', '0');
  holder.style.position = 'absolute';
  holder.innerHTML = `<defs>${Object.entries(GLYPHS).map(([name, d]) => `<path id="g-${name}" d="${d}"/>`).join('')}</defs>`;
  documentRef.body.prepend(holder);
}

/** A tie as a filled crescent, thin at the ends (0.1 sp) and thicker in the middle: render.tie_path. */
export function tiePath(x1, x2, y, below) {
  const length = Math.max(x2 - x1, 0.5);
  const height = Math.min(0.45 + 0.06 * length, 1.1);
  const sign = below ? 1.0 : -1.0;
  const inset = Math.min(length * 0.3, 1.2);
  const inner = height - 0.22;
  return `M${num(x1)} ${num(y)}C${num(x1 + inset)} ${num(y + sign * height)} ${num(x2 - inset)} ${num(y + sign * height)} `
    + `${num(x2)} ${num(y)}C${num(x2 - inset)} ${num(y + sign * inner)} ${num(x1 + inset)} ${num(y + sign * inner)} `
    + `${num(x1)} ${num(y)}Z`;
}

/**
 * The SVG elements of one system, as a string (without the surrounding <svg>). classOf(token) names the
 * colour class of a note's symbols (token null: staff, clef, barlines).
 */
export function systemMarkup(system, classOf) {
  const parts = [];
  const tag = (token) => (token === null ? `class="${classOf(null)}"` : `class="${classOf(token)}" data-t="${token}"`);
  for (const line of system.lines) {
    parts.push(`<line x1="${num(line.x1)}" y1="${num(line.y1)}" x2="${num(line.x2)}" y2="${num(line.y2)}" `
      + `stroke-width="${num(line.width)}" ${tag(line.token)}/>`);
  }
  for (const beam of system.beams) {
    parts.push(`<polygon points="${num(beam.x1)},${num(beam.y1)} ${num(beam.x2)},${num(beam.y2)} `
      + `${num(beam.x2)},${num(beam.y2 + BEAM)} ${num(beam.x1)},${num(beam.y1 + BEAM)}" ${tag(beam.token)}/>`);
  }
  for (const tie of system.ties) parts.push(`<path d="${tiePath(tie.x1, tie.x2, tie.y, tie.below)}" ${tag(tie.token)}/>`);
  for (const glyph of system.glyphs) {
    parts.push(`<use href="#g-${glyph.name}" x="${num(glyph.x)}" y="${num(glyph.y)}" ${tag(glyph.token)}/>`);
  }
  return parts.join('');
}

/** The rounded rectangle behind a highlighted note (render.paint_system's backgrounds), in sp. */
export function highlightRect(box) {
  const top = Math.min(box.top, -0.6) - 0.4;
  const bottom = Math.max(box.bottom, 4.6) + 0.4;
  return { x: box.left - 0.35, y: top, width: box.right - box.left - 0.2, height: bottom - top };
}

/**
 * A note (or rest) value as a small SVG picture, for buttons: a single symbol when the length has one,
 * otherwise tied symbols. render.paint_duration, with the picture scaled to fit width x height pixels.
 */
export function durationPicture(ticks, rest, width, height) {
  const parts = splitValue(ticks);
  const items = [];     // [glyph, x, y] in sp, notehead baseline at y = 0
  const stems = [];     // [x, y1, y2]
  const ties = [];      // [x1, x2]
  let x = 0.0;
  parts.forEach(([, base, dots], k) => {
    let name;
    let y = 0.0;
    if (rest) {
      name = ['restWhole', 'restHalf', 'restQuarter', 'rest8th', 'rest16th', 'rest32nd'][base];
      y = base === 0 ? -1.0 : 0.0;
    } else {
      name = base < 2 ? ['noteheadWhole', 'noteheadHalf'][base] : 'noteheadBlack';
    }
    items.push([name, x, y]);
    let right = x + BOXES[name][2];
    if (!rest && base >= 1) {
      const stemX = right - 0.06;
      const end = -3.5 - (base === 5 ? 0.6 : 0.0);
      stems.push([stemX, -0.168, end]);
      if (base >= 3) items.push([['flag8thUp', 'flag16thUp', 'flag32ndUp'][base - 3], stemX - 0.06, end]);
    }
    for (let d = 0; d < dots; d++) items.push(['augmentationDot', right + DOT_GAP + d * 0.7, rest ? -0.5 : -0.0]);
    right += dots * 0.7 + (!rest && base >= 3 ? 1.15 : 0.0);
    if (!rest && k + 1 < parts.length) ties.push([x + BOXES[name][2] + 0.1, right + 0.5]);
    x = right + 0.6;
  });
  const contentWidth = x - 0.6;
  const top = -4.4;
  const bottom = rest ? 1.6 : 1.2;
  const scale = Math.min(width / Math.max(contentWidth, 1.0), height / (bottom - top));
  // Centred in the picture: the view box is the content's box grown to the picture's proportions.
  const viewWidth = width / scale;
  const viewHeight = height / scale;
  const left = contentWidth / 2 - viewWidth / 2;
  const viewTop = (top + bottom) / 2 - viewHeight / 2;
  let markup = '';
  for (const [name, gx, gy] of items) markup += `<use href="#g-${name}" x="${num(gx)}" y="${num(gy)}"/>`;
  for (const [sx, y1, y2] of stems) {
    markup += `<line x1="${num(sx)}" y1="${num(y1)}" x2="${num(sx)}" y2="${num(y2)}" stroke-width="0.13" stroke="currentColor"/>`;
  }
  for (const [x1, x2] of ties) markup += `<path d="${tiePath(x1, x2, 0.55, true)}"/>`;
  return `<svg class="value" viewBox="${num(left)} ${num(viewTop)} ${num(viewWidth)} ${num(viewHeight)}" `
    + `width="${width}" height="${height}" aria-hidden="true" fill="currentColor">${markup}</svg>`;
}

/** The SVG of one glyph by itself (the quarter note of a metronome mark, the clef of the icon). */
export function glyphPicture(name, heightPixels, className = '') {
  const [left, top, right, bottom] = BOXES[name];
  const scale = heightPixels / (bottom - top);
  return `<svg class="${className}" viewBox="${num(left)} ${num(top)} ${num(right - left)} ${num(bottom - top)}" `
    + `width="${num((right - left) * scale)}" height="${heightPixels}" aria-hidden="true" fill="currentColor">`
    + `<use href="#g-${name}"/></svg>`;
}
