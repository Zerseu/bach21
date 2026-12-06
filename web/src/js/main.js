// The page: choose a model, write a seed phrase, compose, look at and listen to the result, and save it.
// gui/main_window.py for the browser. index.html holds the elements; this module brings them to life.
//
// What the build put into the page (index.html, <script id="site-data">): the list of models, each with
// its files relative to this module's folder. The models' weights are only downloaded when a model is
// chosen, by the worker (worker.js) that composes with it.

import { installGlyphs } from './render.js';
import { installFilmCovers } from './media.js';
import { Vocabulary, decode } from './vocab.js';
import { SeedEditor } from './seed.js';
import { ScoreView, tempoWord } from './score.js';
import { Player } from './synth.js';
import { TitlePage } from './titlepage.js';
import { download, fileStem, jsonRecord, midiFile, musicXml, readSeedText } from './files.js';

const SETTINGS_VERSION = 1;            // of what localStorage holds; see restoreSettings
const STORE_PREFIX = 'bach21.';
const DEFAULTS = { length: 1000, variation: 1, tempo: 96, melody: 80, rhythm: 100, includeSeed: true };

const site = JSON.parse(document.getElementById('site-data').textContent);
const assets = new URL('../', import.meta.url);          // the folder with js/, models/ and kernel.wasm
const $ = (id) => document.getElementById(id);

// ----- remembered settings (localStorage can be unavailable or full: then nothing is remembered)

const store = {
  get(key, fallback = null) {
    try {
      const value = localStorage.getItem(STORE_PREFIX + key);
      return value === null ? fallback : JSON.parse(value);
    } catch (error) {
      return fallback;
    }
  },
  set(key, value) {
    try {
      localStorage.setItem(STORE_PREFIX + key, JSON.stringify(value));
    } catch (error) { /* private browsing or storage full: not remembered */ }
  },
};

// ----- state

let model = null;                 // the chosen entry of site.models
let vocabulary = null;
let phrases = [];                 // phrases of real music for "Inspire me"
let worker = null;
let ready = false;                // the worker has the network ready
let composing = false;
let composition = null;           // {model, seed, generated, settings, stopped}
let written = 0;
let playingWhat = null;           // 'seed' or 'score' while playing
let startToken = null;            // the clicked note of the composition, where Play starts
let loadNumber = 0;               // which model load the worker's messages belong to

installGlyphs();
const titlePage = new TitlePage(document.querySelector('[data-part="title-page"]'));
const seed = new SeedEditor($('seed'), {
  changed: onSeedChanged,
  preview: (midi) => player.preview(midi),
  playRequested: () => togglePlay('seed'),
  inspire,
  open: () => $('seed-file').click(),
});
const score = new ScoreView($('score'), {
  noteClicked: (token) => {
    startToken = token;
    player.preview(decode(scoreTokens()[token]).midi);
  },
  noteDoubleClicked: (token) => {
    startToken = token;
    play('score', token);
  },
});
const player = new Player({
  position: (index) => {
    if (playingWhat === 'seed') seed.setPlaying(index);
    else score.showPlaying(index);
  },
  finished: () => {
    seed.setPlaying(null);
    score.showPlaying(null);
    playingWhat = null;
    updatePlayButtons();
  },
  failed: (message) => say(message, true),
});

// ----- small helpers

function say(text, error = false) {
  const line = $('status');
  line.textContent = text;
  line.classList.toggle('is-error', error);
}

/** The whole number in a number field, kept within its min and max; an empty or unreadable field gives
 * the fallback (Number('') would be 0, which the range would then turn into the minimum). */
function numberValue(input, fallback) {
  const value = Number(input.value);
  if (input.value.trim() === '' || !Number.isFinite(value)) return fallback;
  return Math.round(Math.min(Number(input.max), Math.max(Number(input.min), value)));
}

/** Brings an element to the top of the window: gliding, or at once for people who asked for less motion. */
function scrollTo(element) {
  const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  element.scrollIntoView({ behavior: calm ? 'auto' : 'smooth', block: 'start' });
}

function settings() {
  return {
    length: numberValue($('length'), DEFAULTS.length),
    variation: numberValue($('variation'), DEFAULTS.variation),
    tempo: numberValue($('tempo'), DEFAULTS.tempo),
    temperature: Number($('melody').value) / 100,
    rhythmTemperature: Number($('rhythm').value) / 100,
    includeSeed: $('include-seed').checked,
  };
}

function scoreTokens() {
  return composition ? [...composition.seed, ...composition.generated] : [];
}

function formatNumber(value) {
  return value.toLocaleString('en-US');
}

function megabytes(bytes) {
  return (bytes / 1e6).toFixed(1);
}

// ----- models

function fillModels() {
  const select = $('model');
  select.replaceChildren(...site.models.map((entry) => {
    const option = document.createElement('option');
    option.value = entry.key;
    option.textContent = entry.label;
    return option;
  }));
  select.addEventListener('change', () => loadModel(select.value));
}

async function loadModel(key) {
  const entry = site.models.find((m) => m.key === key) || site.models[0];
  if (!entry) {
    titlePage.say('There is no trained model on this page.', true);
    return;
  }
  const number = ++loadNumber;
  model = entry;
  $('model').value = entry.key;
  store.set('model', entry.key);
  ready = false;
  worker?.terminate();
  worker = null;
  // The worker that was composing is gone and will never say "done": the piece ends here, as if stopped.
  // (The model cannot be changed while composing, see updateComposeState; this is for safety.)
  if (composing) onComposed(true);
  updateComposeState();
  seed.setEnabled(false);
  $('facts').textContent = 'Loading the model…';
  if (!score.hasScore) titlePage.reset('Reading the notes the model knows…');
  titlePage.advance('Reading the notes the model knows…');            // B: the page is up
  try {
    const response = await fetch(new URL(entry.data, assets));
    if (!response.ok) throw new Error(`the server answered ${response.status}`);
    const data = await response.json();
    if (number !== loadNumber) return;                                // another model was chosen meanwhile
    vocabulary = new Vocabulary(data.words);
    phrases = data.phrases;
    seed.setVocabulary(vocabulary, entry.context);
    seed.setEnabled(true);
    if (!seed.tokens().length) {
      const remembered = (store.get('seed', []) || []).filter((token) => vocabulary.has(token));
      seed.setTokens(remembered.length ? remembered : data.first);
    }
    showFacts(entry);
    titlePage.advance(`Downloading the network, ${megabytes(entry.bytes)} MB…`);   // A
    startWorker(entry, data.words, number);
  } catch (error) {
    if (number !== loadNumber) return;
    titlePage.say(`The model could not be loaded (${error.message}). Reload the page to try again.`, true);
    $('facts').textContent = 'This model could not be loaded.';
  }
}

/** The network could not be made ready: said on the title page, in the bar and (the title page may be
 * hidden behind an earlier composition) in the status line. */
function loadFailed(text) {
  titlePage.say(`The network could not be prepared: ${text}`, true);
  $('facts').textContent = 'This model could not be loaded.';
  say(`The network could not be prepared: ${text} Reload the page to try again.`, true);
}

function showFacts(entry, webAssembly = true) {
  const low = vocabulary.spelling.get(vocabulary.midis[0]).label;
  const high = vocabulary.spelling.get(vocabulary.midis[vocabulary.midis.length - 1]).label;
  const loss = entry.heldOutLoss !== null ? `held-out loss <b>${entry.heldOutLoss.toFixed(3)}</b>` : 'no training log';
  // Each fact is its own piece, so that a narrow screen wraps between facts and never inside one.
  const facts = [`Knows <b>${vocabulary.size}</b> notes from ${low} to ${high}`, loss,
    `<b>${formatNumber(entry.weights)}</b> weights`, `looks back <b>${entry.context}</b> notes`];
  if (!webAssembly) facts.push('<span class="warn">composing without WebAssembly: slower</span>');
  $('facts').innerHTML = facts.map((fact) => `<span class="fact">${fact}</span>`).join(' ');
}

function startWorker(entry, words, number) {
  worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
  worker.onmessage = (event) => {
    if (number !== loadNumber) return;
    const message = event.data;
    if (message.type === 'progress') {
      const total = message.total || entry.bytes;
      titlePage.say(`Downloading the network: ${megabytes(message.loaded)} of ${megabytes(total)} MB…`);
      if (message.loaded >= total) titlePage.advance('Preparing the network…');            // C
    } else if (message.type === 'ready') {
      ready = true;
      showFacts(entry, message.webAssembly);
      titlePage.complete('Ready. Write a seed phrase above, or simply press Compose.');     // H
      say(`${entry.label} is ready.`);
      updateComposeState();
    } else if (message.type === 'tokens') {
      onTokens(message.ids);
    } else if (message.type === 'done') {
      onComposed(message.stopped);
    } else if (message.type === 'failed') {
      if (composing) onComposeFailed(message.message);
      else loadFailed(message.message);
    }
  };
  worker.onerror = (event) => {
    if (number !== loadNumber) return;
    const text = event.message || 'the browser could not start the composer';
    if (composing) onComposeFailed(text);
    else loadFailed(`${text}.`);
  };
  worker.postMessage({
    type: 'load', words,
    model: new URL(entry.file, assets).href,
    kernel: new URL('kernel.wasm', assets).href,
  });
}

// ----- composing

function updateComposeState() {
  const button = $('compose');
  const hasSeed = seed.tokens().length > 0;
  button.disabled = !composing && !(ready && hasSeed);
  button.textContent = composing ? 'Stop' : 'Compose';
  button.classList.toggle('is-stop', composing);
  // A piece is written by one model from start to end, so the model stays as it is meanwhile (as in the GUI).
  $('model').disabled = composing || site.models.length < 2;
  if (!composing) {
    button.title = !ready ? 'Waiting for the model to load' : (hasSeed ? 'Let the model continue your seed phrase (Ctrl+Enter)'
      : 'Write at least one note in the seed phrase first');
  } else {
    button.title = 'Stop composing; the notes written so far are kept';
  }
}

function onSeedChanged() {
  store.set('seed', seed.tokens());
  updateComposeState();
}

function startComposing() {
  if (!ready || composing || !seed.tokens().length) return;
  player.stop();
  const chosen = settings();
  const tokens = seed.tokens();
  composing = true;
  written = 0;
  startToken = null;
  composition = { model, seed: tokens, generated: [], settings: chosen, stopped: false };
  score.setScore(tokens.map(decode), tokens.length, {
    title: `Fantasia No. ${chosen.variation}`, subtitle: model.subtitle, credit: model.credit,
    tempo: chosen.tempo, clef: seed.clef,
  });
  score.startLive();
  $('progress').max = chosen.length;
  $('progress').value = 0;
  $('progress-text').textContent = `Writing note 0 of ${chosen.length}`;
  $('summary').textContent = '';
  updateFiles();
  updateComposeState();
  updatePlayButtons();
  say('Composing…');
  scrollTo($('composition'));
  const ids = new Map(vocabulary.words.map((word, index) => [word, index]));
  worker.postMessage({
    type: 'compose', length: chosen.length, seed: tokens.map((token) => ids.get(token)),
    settings: { variation: chosen.variation, temperature: chosen.temperature, rhythmTemperature: chosen.rhythmTemperature },
  });
}

function stopComposing() {
  if (composing && worker) {
    worker.postMessage({ type: 'stop' });
    $('progress-text').textContent = 'Stopping…';
  }
}

function onTokens(ids) {
  if (!composing) return;
  const tokens = ids.map((id) => vocabulary.words[id]);
  composition.generated.push(...tokens);
  written += tokens.length;
  score.addLive(tokens.map(decode));
  $('progress').value = written;
  $('progress-text').textContent = `Writing note ${formatNumber(written)} of ${formatNumber(composition.settings.length)}`;
}

function onComposed(stopped) {
  composing = false;
  composition.stopped = stopped;
  score.stopLive();
  const bars = scoreTokens().reduce((sum, token) => sum + decode(token).ticks, 0) / 32;
  $('summary').textContent = `${composition.seed.length} notes of yours and ${formatNumber(composition.generated.length)} new`
    + `${stopped ? ' (stopped early)' : ''}, about ${Math.round(bars)} bars`;
  $('progress').value = stopped ? written : composition.settings.length;
  $('progress-text').textContent = `Done: ${formatNumber(composition.generated.length)} new notes.`;
  say('Done. Play it, or save it under Files.');
  updateFiles();
  updateComposeState();
  updatePlayButtons();
}

function onComposeFailed(text) {
  composing = false;
  score.stopLive();
  $('progress-text').textContent = 'Composing failed.';
  say(`Composing failed: ${text}`, true);
  updateFiles();                        // what was written before the failure can still be saved
  updateComposeState();
  updatePlayButtons();
}

// ----- files

function titleTexts() {
  return {
    title: `Fantasia No. ${composition.settings.variation}`, subtitle: composition.model.subtitle,
    credit: composition.model.credit, tempoText: tempoWord(composition.settings.tempo),
  };
}

function updateFiles() {
  const done = composition !== null && !composing && composition.generated.length > 0;
  for (const id of ['download-midi', 'download-xml', 'download-json']) $(id).disabled = !done;
  // The name is stamped once, when the piece is finished, so that the name shown here and the names
  // of the three files saved later all agree (and the three files of one piece belong together).
  if (done && !composition.stem) composition.stem = fileStem(composition.model, composition.settings.variation);
  $('file-note').textContent = done ? composition.stem
    : (composing ? 'Ready to save when the music is written.' : 'Nothing composed yet.');
}

function saveFile(kind) {
  if (!composition || !composition.stem) return;
  const stem = composition.stem;
  const tokens = composition.settings.includeSeed ? scoreTokens() : composition.generated;
  if (kind === 'midi') download(midiFile(tokens, composition.settings.tempo, titleTexts().title), `${stem}.mid`, 'audio/midi');
  if (kind === 'xml') {
    download(musicXml(tokens, composition.settings.tempo, titleTexts()), `${stem}.musicxml`, 'application/vnd.recordare.musicxml+xml');
  }
  if (kind === 'json') download(jsonRecord(composition), `${stem}.json`, 'application/json');
  say(`Saved ${stem}.${{ midi: 'mid', xml: 'musicxml', json: 'json' }[kind]} to your downloads.`);
}

// ----- the seed phrase

function inspire() {
  if (!phrases.length) return;
  const phrase = phrases[Math.floor(Math.random() * phrases.length)];
  seed.setTokens(phrase, 'A phrase of real music from the training data. Edit it, or press Compose.');
}

async function openSeedFile(file) {
  try {
    const tokens = readSeedText(file.name, await file.text());
    if (!tokens.length) throw new Error('The file has no notes in it.');
    const known = tokens.filter((token) => vocabulary.has(token));
    if (!known.length) throw new Error('None of its notes are known to this model, so the seed phrase stays as it was.');
    seed.setTokens(tokens, `The seed phrase of ${file.name}.`);
  } catch (error) {
    seed.showMessage(`${file.name}: ${error.message}`, true);
  }
}

function reuseEnding() {
  if (!composition) return;
  const tokens = scoreTokens();
  // About the last two bars, and never more than the model looks back.
  const ending = [];
  let ticks = 0;
  for (let k = tokens.length - 1; k >= 0; k--) {
    if (ticks >= 64 || ending.length >= model.context) break;
    ending.unshift(tokens[k]);
    ticks += decode(tokens[k]).ticks;
  }
  seed.setTokens(ending, 'The ending of the composition is now the seed phrase. Press Compose to write what comes next.');
  scrollTo($('seed'));
}

// ----- playback

function updatePlayButtons() {
  $('play').disabled = !(composition && !composing && scoreTokens().length);
  $('reuse').disabled = !(composition && !composing && composition.generated.length);
  $('play').textContent = playingWhat === 'score' ? '■ Stop' : '▶ Play';
  const seedButton = document.querySelector('[data-action="play-seed"]');
  seedButton.textContent = playingWhat === 'seed' ? '■ Stop' : '▶ Play';
}

function play(what, start = 0) {
  const tokens = what === 'seed' ? seed.tokens() : scoreTokens();
  if (!tokens.length || (what === 'score' && composing)) return;
  // Stop whatever plays first: the player then reports "finished", which clears playingWhat. Only after
  // that is the new playback named; the other way round the buttons would read "Play" while music plays.
  player.stop();
  pauseRecordings();
  playingWhat = what;
  updatePlayButtons();
  player.play(tokens.map(decode), start, settings().tempo);
}

/** Pauses the film and the recording further down the page: one music at a time. */
function pauseRecordings(except = null) {
  for (const media of document.querySelectorAll('audio, video')) if (media !== except && !media.paused) media.pause();
}

function togglePlay(what) {
  if (playingWhat === what) {
    player.stop();
    return;
  }
  play(what, what === 'score' && startToken !== null ? startToken : 0);
}

// ----- settings

function restoreSettings() {
  if (store.get('settings_version', 0) !== SETTINGS_VERSION) store.set('settings_version', SETTINGS_VERSION);
  const saved = { ...DEFAULTS, ...(store.get('settings', {}) || {}) };
  $('length').value = saved.length;
  $('variation').value = saved.variation;
  $('tempo').value = saved.tempo;
  $('melody').value = saved.melody;
  $('rhythm').value = saved.rhythm;
  $('include-seed').checked = saved.includeSeed;
  $('volume').value = store.get('volume', 80);
  player.setVolume(Number($('volume').value) / 100);
  const zoom = store.get('zoom', null);
  score.setZoom(zoom || (window.innerWidth < 700 ? 5.5 : 7.5));
  showSliderValues();
}

function saveSettings() {
  store.set('settings', {
    length: numberValue($('length'), DEFAULTS.length), variation: numberValue($('variation'), DEFAULTS.variation),
    tempo: numberValue($('tempo'), DEFAULTS.tempo), melody: Number($('melody').value), rhythm: Number($('rhythm').value),
    includeSeed: $('include-seed').checked,
  });
}

function showSliderValues() {
  $('melody-value').textContent = (Number($('melody').value) / 100).toFixed(2);
  $('rhythm-value').textContent = (Number($('rhythm').value) / 100).toFixed(2);
}

// ----- wiring

function bind() {
  $('compose').addEventListener('click', () => (composing ? stopComposing() : startComposing()));
  $('random').addEventListener('click', () => {
    $('variation').value = 1 + Math.floor(Math.random() * 999999);
    saveSettings();
  });
  for (const id of ['length', 'variation', 'tempo', 'include-seed']) $(id).addEventListener('change', () => {
    const input = $(id);
    if (input.type === 'number') input.value = numberValue(input, DEFAULTS[id]);   // back into range
    saveSettings();
    if (id === 'tempo' && composition && !composing) score.setTempo(settings().tempo);
  });
  for (const id of ['melody', 'rhythm']) $(id).addEventListener('input', () => {
    showSliderValues();
    saveSettings();
  });
  $('volume').addEventListener('input', () => {
    player.setVolume(Number($('volume').value) / 100);
    store.set('volume', Number($('volume').value));
  });
  $('download-midi').addEventListener('click', () => saveFile('midi'));
  $('download-xml').addEventListener('click', () => saveFile('xml'));
  $('download-json').addEventListener('click', () => saveFile('json'));
  $('play').addEventListener('click', () => togglePlay('score'));
  $('reuse').addEventListener('click', reuseEnding);
  $('zoom-in').addEventListener('click', () => {
    score.setZoom(score.sp * 1.15);
    store.set('zoom', score.sp);
  });
  $('zoom-out').addEventListener('click', () => {
    score.setZoom(score.sp / 1.15);
    store.set('zoom', score.sp);
  });
  $('seed-file').addEventListener('change', (event) => {
    const [file] = event.target.files;
    event.target.value = '';
    if (file) openSeedFile(file);
  });
  // When the film or the recording of the earlier networks starts, the violin and the other one stop.
  // ("play" does not bubble, so it is caught on its way down.)
  document.addEventListener('play', (event) => {
    if (!(event.target instanceof HTMLMediaElement)) return;
    player.stop();
    pauseRecordings(event.target);
  }, true);
  // The sidebar sticks below the bar, which is taller when its contents wrap: tell the style sheet how tall.
  // On narrow screens the bar scrolls away with the page and the style sheet's own value (0) holds.
  const bar = document.querySelector('.bar');
  const measureBar = () => {
    const sticks = getComputedStyle(bar).position === 'sticky';
    if (sticks) document.documentElement.style.setProperty('--bar-height', `${bar.offsetHeight}px`);
    else document.documentElement.style.removeProperty('--bar-height');
  };
  new ResizeObserver(measureBar).observe(bar);
  measureBar();
  document.addEventListener('keydown', (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
      event.preventDefault();
      if (composing) stopComposing();
      else startComposing();
    }
  });
}

fillModels();
restoreSettings();
bind();
installFilmCovers();
updateComposeState();
updatePlayButtons();
updateFiles();
const wanted = new URLSearchParams(location.search).get('model') || store.get('model', null);
const first = site.models.find((m) => m.key === wanted) ? wanted : (site.models[0] && site.models[0].key);
(document.fonts ? document.fonts.ready : Promise.resolve()).then(() => loadModel(first));
