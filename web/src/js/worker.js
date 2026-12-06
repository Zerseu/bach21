// The composer's own thread: loads a model and writes music with it, so that the page stays responsive
// while it does. The GUI's ComposeThread and LoadThread in one, for a browser's Web Worker.
//
// Messages from the page:
//   {type: 'load', model: <URL of the model file>, kernel: <URL of kernel.wasm>, words: [...]}
//   {type: 'compose', seed: [token ids], length, settings: {variation, temperature, rhythmTemperature}}
//   {type: 'stop'}                      ends composing after the current note
// Messages to the page:
//   {type: 'progress', loaded, total}   bytes of the model file downloaded so far
//   {type: 'ready', weights, context, webAssembly}
//   {type: 'tokens', ids: [...]}        new notes, a few at a time
//   {type: 'done', stopped}             the piece is finished (or was stopped)
//   {type: 'failed', message}

import { Engine } from './engine.js';
import { continuation } from './compose.js';

const POST_INTERVAL = 40;        // milliseconds between two batches of new notes
const YIELD_INTERVAL = 30;       // milliseconds of composing between two looks at the mailbox (for 'stop')

let engine = null;
let words = null;
let stopRequested = false;

// A pause that lets waiting messages ('stop') in without the 4 ms minimum delay of setTimeout.
const channel = new MessageChannel();
let resume = null;
channel.port1.onmessage = () => resume?.();
const pause = () => new Promise((resolve) => {
  resume = resolve;
  channel.port2.postMessage(0);
});

/** Downloads a file, reporting progress for the model file. */
async function fetchBytes(url, report) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`The server answered ${response.status} for ${url.split('/').pop()}.`);
  if (!report || !response.body) return response.arrayBuffer();
  const total = Number(response.headers.get('Content-Length')) || 0;
  const reader = response.body.getReader();
  const chunks = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    report(loaded, total);
  }
  const bytes = new Uint8Array(loaded);
  let offset = 0;
  for (const piece of chunks) {
    bytes.set(piece, offset);
    offset += piece.length;
  }
  return bytes.buffer;
}

async function load(message) {
  words = message.words;
  const [model, kernel] = await Promise.all([
    fetchBytes(message.model, (loaded, total) => postMessage({ type: 'progress', loaded, total })),
    fetchBytes(message.kernel).catch(() => null),      // without it the engine multiplies in JavaScript
  ]);
  engine = await Engine.create(model, kernel ? new Uint8Array(kernel) : null);
  if (engine.vocabularySize !== words.length) throw new Error('The model file and its vocabulary do not belong together.');
  postMessage({ type: 'ready', weights: engine.weights, context: engine.context, webAssembly: engine.usesWebAssembly });
}

async function compose(message) {
  stopRequested = false;
  let batch = [];
  let lastPost = performance.now();
  let lastPause = lastPost;
  let stopped = false;
  for (const id of continuation(engine, words, message.seed, message.length, message.settings)) {
    batch.push(id);
    const now = performance.now();
    if (now - lastPost >= POST_INTERVAL) {
      postMessage({ type: 'tokens', ids: batch });
      batch = [];
      lastPost = now;
    }
    if (now - lastPause >= YIELD_INTERVAL) {
      await pause();
      lastPause = performance.now();
      if (stopRequested) {
        stopped = true;
        break;
      }
    }
  }
  if (batch.length) postMessage({ type: 'tokens', ids: batch });
  postMessage({ type: 'done', stopped });
}

self.onmessage = async (event) => {
  const message = event.data;
  try {
    if (message.type === 'load') await load(message);
    else if (message.type === 'compose') await compose(message);
    else if (message.type === 'stop') stopRequested = true;
  } catch (error) {
    postMessage({ type: 'failed', message: error && error.message ? error.message : String(error) });
  }
};
