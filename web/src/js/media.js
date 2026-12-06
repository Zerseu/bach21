// The film in the lower part of the page (the visualization of the Bach 2.0 network) gets a title card.
//
// The film is large (229 MB for a minute and a half), so the page loads nothing of it until someone asks
// to see it: the <video> element has preload="none" and no poster picture, which a browser shows as a
// black box. Here a card is laid over that box, set like the title page of the composition paper: the
// name, an ornament, a line of text, and a Play button that says how long and how large the film is.
// Pressing it removes the card and starts the film; from then on the browser's own controls are in
// charge. Without JavaScript there is no card and the browser's controls are there from the start, so the
// film can always be played.

const ORNAMENT = '<svg class="ornament" viewBox="-100 -6 200 12" aria-hidden="true"><line x1="-92" y1="0" x2="-9" y2="0"/>'
  + '<line x1="9" y1="0" x2="92" y2="0"/><path d="M-4.2 0 0 -4.2 4.2 0 0 4.2Z"/><circle cx="-96" cy="0" r="1.4"/>'
  + '<circle cx="96" cy="0" r="1.4"/></svg>';

/** Text for inside an element: the three characters that would be read as markup, escaped. */
function escapeText(text) {
  return String(text).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

/**
 * Lays a title card over every film of the page (a <video> inside ".film-frame"). The card's texts come
 * from the video element: data-title (the name, set in Fraktur), data-line (the line under the ornament)
 * and data-note (length and size, shown on the button).
 */
export function installFilmCovers(root = document) {
  for (const video of root.querySelectorAll('.film-frame video')) {
    const frame = video.parentElement;
    if (frame.querySelector('.film-cover')) continue;             // already has its card
    const cover = document.createElement('button');
    cover.type = 'button';
    cover.className = 'film-cover';
    const note = video.dataset.note || '';
    cover.setAttribute('aria-label', `Play the film${note ? ` (${note})` : ''}`);
    cover.innerHTML = `<span class="film-title" aria-hidden="true">${escapeText(video.dataset.title || '')}</span>${ORNAMENT}`
      + `<span class="film-line" aria-hidden="true">${escapeText(video.dataset.line || '')}</span>`
      + '<span class="film-play" aria-hidden="true"><span class="film-triangle"></span>Play the film'
      + `${note ? `<small>${escapeText(note)}</small>` : ''}</span>`;
    const uncover = () => cover.remove();
    cover.addEventListener('click', () => {
      uncover();
      // play() returns a promise that fails when the file cannot be played; the browser's controls,
      // visible now, show that themselves, so there is nothing more to do here.
      const started = video.play();
      if (started && typeof started.catch === 'function') started.catch(() => {});
      video.focus({ preventScroll: true });
    });
    // Started some other way (a media key, the browser's own menu): the card must not stay on top.
    video.addEventListener('play', uncover, { once: true });
    frame.append(cover);
  }
}
