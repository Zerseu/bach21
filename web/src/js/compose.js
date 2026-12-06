// Composing: continue a seed phrase one token at a time. gui/models.compose with the engine's
// continuation (gui/engine.Engine.continuation), in JavaScript. The worker (worker.js) runs this off the
// page's main thread; the tests run it under Node.

import { MT19937 } from './random.js';
import { pitchRows, sample, sampleStaged } from './sampling.js';

/**
 * Yields token ids that continue promptIds, `length` of them, one at a time.
 *
 * settings: {variation, temperature, rhythmTemperature}. The random generator is seeded with the
 * variation number first, as gui/engine.seed does, so the same seed phrase, settings and variation
 * always give the same piece, here and in the GUI. With rhythmTemperature above 0 each token is drawn in
 * three stages (rest or note, pitch, duration), otherwise whole tokens are drawn with one temperature.
 * The model sees at most the last `engine.context` tokens: a sliding window, as in training.
 */
export function* continuation(engine, words, promptIds, length, settings) {
  if (!promptIds.length) throw new Error('The seed phrase is empty.');
  const rng = new MT19937(settings.variation);
  const rows = pitchRows(words);
  const ids = [...promptIds];
  for (let n = 0; n < length; n++) {
    const scores = engine.scores(ids.slice(-engine.context));
    const [, token] = settings.rhythmTemperature > 0
      ? sampleStaged(rng, scores, rows, settings.temperature, settings.rhythmTemperature, 1.0)
      : sample(rng, scores, settings.temperature, 1.0);
    ids.push(token);
    yield token;
  }
}
