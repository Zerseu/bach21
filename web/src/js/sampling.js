// Drawing the next token from the scores (logits) the network gives to every token: sampling.py, line
// for line, so that the web page chooses the same notes as the GUI from the same scores and the same
// random numbers (see random.js).
//
// Everything is computed in doubles, as NumPy does after sampling.py converts the network's float32
// scores with np.asarray(..., dtype=np.float64). Sums use NumPy's own order of additions (pairwise
// summation, see npSum), so that even the last bits agree.

import { REST } from './vocab.js';

/**
 * np.sum of a 1-D array of doubles, with NumPy's order of additions (NumPy 2, as the project uses):
 * the pairwise sum of the whole array. Up to 7 numbers are added one after another; up to 128 with eight
 * running sums, combined as ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7)), and the remainder added
 * one by one; longer arrays are split in two halves (at a multiple of 8) recursively. Results differ from
 * a plain running sum only in the last bits, which is exactly what this function is here to reproduce:
 * a probability that differs in its last bit can, once in a long while, turn a draw into another note.
 * (web/tests/test_web.py compares it with np.sum on arrays of many lengths.)
 */
export function npSum(values) {
  return values.length === 0 ? 0 : pairwiseSum(values, 0, values.length);
}

function pairwiseSum(a, start, n) {
  if (n < 8) {
    let result = -0.0;                    // NumPy starts from -0.0, which keeps the sign of a sum of -0.0s
    for (let i = 0; i < n; i++) result += a[start + i];
    return result;
  }
  if (n <= 128) {
    const r = [a[start], a[start + 1], a[start + 2], a[start + 3],
      a[start + 4], a[start + 5], a[start + 6], a[start + 7]];
    let i = 8;
    for (; i < n - (n % 8); i += 8) {
      for (let j = 0; j < 8; j++) r[j] += a[start + i + j];
    }
    let result = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) result += a[start + i];
    return result;
  }
  let half = Math.floor(n / 2);
  half -= half % 8;
  return pairwiseSum(a, start, half) + pairwiseSum(a, start + half, n - half);
}

function maximum(values) {
  let best = -Infinity;
  for (let i = 0; i < values.length; i++) if (values[i] > best) best = values[i];
  return best;
}

/**
 * For note tokens given in id order: for every token id, the row of its pitch among the distinct
 * pitches of the vocabulary (the rest counts as a pitch), and the row of the rest (-1 without one).
 * The pitches are numbered in the alphabetical order of their names, as Python's sorted() orders
 * strings (by code point), because the pitch is drawn by its row.
 */
export function pitchRows(words) {
  const names = words.map((word) => word.slice(0, word.lastIndexOf('_')));
  const distinct = [...new Set(names)].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  const rows = new Map(distinct.map((name, row) => [name, row]));
  const tokenPitch = Int32Array.from(names, (name) => rows.get(name));
  return { tokenPitch, rowCount: distinct.length, restRow: rows.has(REST) ? rows.get(REST) : -1 };
}

/** Restricts probabilities to the smallest set whose sum reaches topP (nucleus sampling), renormalised. */
function nucleus(probabilities, topP) {
  const order = Array.from(probabilities.keys()).sort((i, j) => probabilities[j] - probabilities[i]);
  // np.argsort(-p) is not a stable sort, but ties among the kept probabilities do not change the result.
  const cumulative = new Float64Array(order.length);
  let running = 0;
  for (let k = 0; k < order.length; k++) {
    running += probabilities[order[k]];
    cumulative[k] = running;
  }
  // np.searchsorted(cumulative, topP) (left side) + 1 entries are kept.
  let keep = 0;
  while (keep < cumulative.length && cumulative[keep] < topP) keep++;
  keep = Math.min(keep + 1, order.length);
  const result = new Float64Array(probabilities.length);
  for (let k = 0; k < keep; k++) result[order[k]] = probabilities[order[k]];
  const total = npSum(result);
  for (let i = 0; i < result.length; i++) result[i] /= total;
  return result;
}

/**
 * Temperature sampling from the scores of every token, optionally restricted to the top_p nucleus.
 * Returns [top probability, token id]. sampling.sample.
 */
export function sample(rng, logits, temperature = 1.0, topP = 1.0) {
  let prediction = Float64Array.from(logits, (score) => score / temperature);
  const top = maximum(prediction);
  for (let i = 0; i < prediction.length; i++) prediction[i] = Math.exp(prediction[i] - top);
  const total = npSum(prediction);
  for (let i = 0; i < prediction.length; i++) prediction[i] /= total;
  const probabilityMax = maximum(prediction);
  if (topP < 1.0) prediction = nucleus(prediction, topP);
  return [probabilityMax, rng.choice(prediction)];
}

/** p ** (1 / temperature), renormalised; sampling._sharpen. */
export function sharpen(probabilities, temperature) {
  const top = maximum(probabilities);
  const powered = Float64Array.from(probabilities, (p) => Math.pow(p / top, 1.0 / temperature));
  const total = npSum(powered);
  for (let i = 0; i < powered.length; i++) powered[i] /= total;
  return powered;
}

/**
 * Samples a note token in three stages, so that melody and rhythm have their own temperatures: rest or
 * note (rhythm temperature), then the pitch (melody temperature), then the duration among the tokens
 * of that pitch (rhythm temperature). sampling.sample_staged; see there for why.
 *
 * rows is what pitchRows returns. Returns [top probability, token id].
 */
export function sampleStaged(rng, logits, rows, temperature = 1.0, rhythmTemperature = 1.0, topP = 1.0) {
  const { tokenPitch, rowCount, restRow } = rows;
  const n = logits.length;
  const tokenProbability = Float64Array.from(logits);
  const top = maximum(tokenProbability);
  for (let i = 0; i < n; i++) tokenProbability[i] = Math.exp(tokenProbability[i] - top);
  const total = npSum(tokenProbability);
  for (let i = 0; i < n; i++) tokenProbability[i] /= total;
  const probabilityMax = maximum(sharpen(tokenProbability, temperature));
  // np.bincount(token_pitch, weights=...): one running sum per pitch row, in token order.
  const pitchProbability = new Float64Array(rowCount);
  for (let i = 0; i < n; i++) pitchProbability[tokenPitch[i]] += tokenProbability[i];

  // Stage 1: rest or note.
  let isRest = false;
  if (restRow >= 0) {
    const rest = Math.min(Math.max(pitchProbability[restRow], 0.0), 1.0);
    const restOrNote = sharpen(Float64Array.of(rest, 1.0 - rest), rhythmTemperature);
    isRest = rng.random() < restOrNote[0];
  }

  // Stage 2: the pitch.
  let row;
  if (isRest) {
    row = restRow;
  } else {
    let notes = Float64Array.from(pitchProbability);
    if (restRow >= 0) notes[restRow] = 0.0;
    const sum = npSum(notes);
    for (let i = 0; i < notes.length; i++) notes[i] /= sum;
    notes = sharpen(notes, temperature);
    if (topP < 1.0) notes = nucleus(notes, topP);
    row = rng.choice(notes);
  }

  // Stage 3: the duration, among the tokens that have the chosen pitch.
  const candidates = [];
  for (let i = 0; i < n; i++) if (tokenPitch[i] === row) candidates.push(i);
  const chosen = Float64Array.from(candidates, (i) => tokenProbability[i]);
  const chosenTotal = npSum(chosen);
  for (let i = 0; i < chosen.length; i++) chosen[i] /= chosenTotal;
  const durations = sharpen(chosen, rhythmTemperature);
  return [probabilityMax, candidates[rng.choice(durations)]];
}
