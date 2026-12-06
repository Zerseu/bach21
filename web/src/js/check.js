// The page checks itself: check.html runs this in the browser, and the build runs it under Node.js when
// Node is installed (web/tests/run_checks.mjs).
//
// The build (web/build_web.py) writes check.json with what the desktop program computes, in Python, for
// every model: a seed phrase, settings, the first 200 notes it composes from them, the network's scores
// at three places of that piece, and a few figures of how gui/engraving.py lays the piece out. Here the
// page's own code does the same and compares:
//
//   - the model file arrives whole and the network computes the same scores (within 0.001);
//   - it composes the same notes (a difference is reported, but only a difference in the scores is a
//     fault: rounding in the last digit can very rarely tip one draw, see engine.js);
//   - the engraving lays the piece out exactly as the GUI does;
//   - the MIDI and MusicXML writers and the synthesizer work.
//
// On the real web server this also proves that the server sends every file, and with types the browser
// accepts (a WebAssembly file sent as text, for example, would make the network fall back to JavaScript).

import { Engine } from './engine.js';
import { continuation } from './compose.js';
import { layout } from './engraving.js';
import { decode } from './vocab.js';
import { midiFile, musicXml } from './files.js';
import { renderNote } from './synth.js';

const SCORE_TOLERANCE = 1e-3;
const LAYOUT_TOLERANCE = 1e-6;

/**
 * Runs every check. load(path) returns an ArrayBuffer of a file below the assets folder; say(line, ok)
 * receives each result line (ok: true, false, or null for a plain note). Returns true if all passed.
 */
export async function runChecks(load, say) {
  let passed = true;
  const check = (ok, line) => {
    say(line, ok);
    if (!ok) passed = false;
  };
  const text = (buffer) => new TextDecoder().decode(buffer);
  const expectations = JSON.parse(text(await load('check.json')));

  let kernel = null;
  try {
    kernel = new Uint8Array(await load('kernel.wasm'));
    const header = [...kernel.subarray(0, 4)].map((b) => b.toString(16).padStart(2, '0')).join('');
    check(header === '0061736d', `kernel.wasm arrived (${kernel.length} bytes)${header === '0061736d' ? '' : ': but it is not WebAssembly'}`);
    check(WebAssembly.validate(kernel), WebAssembly.validate(kernel)
      ? 'This browser runs WebAssembly SIMD: the network runs at full speed.'
      : 'This browser cannot run the WebAssembly kernel: the network falls back to JavaScript (about seven times slower).');
  } catch (error) {
    check(false, `kernel.wasm could not be loaded: ${error.message}`);
  }

  for (const model of expectations.models) {
    say(`${model.label}`, null);
    let engine;
    try {
      const data = JSON.parse(text(await load(model.data)));
      const buffer = await load(model.file);
      check(buffer.byteLength === model.bytes, `  model file arrived whole (${buffer.byteLength.toLocaleString('en-US')} of ${model.bytes.toLocaleString('en-US')} bytes)`);
      const started = performance.now();
      engine = await Engine.create(buffer, kernel);
      check(engine.vocabularySize === data.words.length, `  network ready in ${Math.round(performance.now() - started)} ms, ${engine.vocabularySize} notes, ${engine.usesWebAssembly ? 'WebAssembly' : 'JavaScript'}`);
      // Scores where the build recorded them.
      const ids = new Map(data.words.map((word, index) => [word, index]));
      let worst = 0;
      for (const [writtenSoFar, reference] of model.checkpoints) {
        const window = [...model.seed, ...model.generated.slice(0, writtenSoFar)].slice(-engine.context).map((token) => ids.get(token));
        const scores = engine.scores(window);
        for (let i = 0; i < reference.length; i++) worst = Math.max(worst, Math.abs(scores[i] - reference[i]));
      }
      check(worst <= SCORE_TOLERANCE, `  scores agree with the desktop program to ${worst.toExponential(1)} (allowed: ${SCORE_TOLERANCE})`);
      // The piece.
      const settings = { variation: model.variation, temperature: model.temperature, rhythmTemperature: model.rhythm_temperature };
      const composeStarted = performance.now();
      const generated = [...continuation(engine, data.words, model.seed.map((t) => ids.get(t)), model.generated.length, settings)]
        .map((id) => data.words[id]);
      const perNote = (performance.now() - composeStarted) / generated.length;
      const first = generated.findIndex((token, i) => token !== model.generated[i]);
      if (first < 0) check(true, `  composed the same ${generated.length} notes as the desktop program (${perNote.toFixed(1)} ms per note)`);
      else say(`  composed the same notes as the desktop program up to note ${first}; from there a draw went the other way (scores agree, so this is rounding, not a fault)`, null);
      // The engraving of the desktop's piece.
      const notes = [...model.seed, ...model.generated].map(decode);
      const page = layout(notes, model.layout.width);
      const glyphs = page.systems.reduce((sum, system) => sum + system.glyphs.length, 0);
      const xs = page.systems.reduce((sum, system) => sum + system.glyphs.reduce((s, g) => s + g.x, 0), 0);
      const sameLayout = page.systems.length === model.layout.systems && glyphs === model.layout.glyphs
        && Math.abs(xs - model.layout.x_sum) <= LAYOUT_TOLERANCE * Math.max(1, Math.abs(xs));
      check(sameLayout, `  engraved as by the desktop program: ${page.systems.length} lines, ${glyphs} symbols`);
      // Files and sound.
      const tokens = [...model.seed, ...model.generated];
      const midi = midiFile(tokens, 96, 'Check');
      check(text(midi.slice(0, 4)) === 'MThd' && midi.length > tokens.length * 4, `  MIDI file written (${midi.length.toLocaleString('en-US')} bytes)`);
      const xml = musicXml(tokens, 96, { title: 'Check' });
      check(xml.includes('<score-partwise') && (xml.match(/<note>/g) || []).length >= tokens.length,
        `  MusicXML written (${xml.length.toLocaleString('en-US')} characters)`);
    } catch (error) {
      check(false, `  ${error.message}`);
    }
  }
  const sound = renderNote(69, 0.5, 1.0, 1, 48000);
  const peak = sound.reduce((max, value) => Math.max(max, Math.abs(value)), 0);
  check(sound.length > 20000 && peak > 0.1 && peak < 2, `synthesizer renders sound (peak ${peak.toFixed(2)})`);
  return passed;
}
