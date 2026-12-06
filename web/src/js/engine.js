// The trained network in the browser: gui/engine.py (the NumPy engine of the single-file program),
// carried over to JavaScript, with the one heavy operation in WebAssembly (kernel.wasm, see
// web/kernel.py).
//
// The model arrives as one file written by the build (web/build_web.py, "model files"): a short JSON
// header that names the arrays and the few numbers the network's shape depends on, followed by the
// arrays themselves as little-endian float32 (weights) and int32 (look-up tables). The arrays are those
// of the engine file of gui/engine.py, so the weights are exactly the PyTorch model's.
//
// What happens per note, as in gui/engine.py: the LSTM runs over the last 128 tokens from a zero state
// (as in training), then attention, layer norm and the output layer give one score per token, and the
// pitch-relation scores are added. Only the position after the last token is worked out to the end.
//
// One step is arranged differently from engine.py, to the same effect. Self-attention of the last
// position needs every position's key and value, keys = states . Wk^T and values = states . Wv^T, which
// is a 128 x 192 by 192 x 384 product: as much work again as the whole LSTM. But only sums of them are
// ever used: query . key_t and sum_t weight_t * value_t. Both can be moved through the matrices:
//     query . (Wk s_t + bk) = (Wk^T query) . s_t + query . bk
//     sum_t w_t (Wv s_t + bv) = Wv (sum_t w_t s_t) + bv          (the weights sum to 1)
// which needs some 250 thousand multiplications instead of 9 million. The results are the same up to
// rounding in the last bits, like any other change of the order of additions.
//
// Agreement with the desktop is checked by the build's check page (check.html) and by web/tests, which
// compare the scores with the Python engine's and whole pieces note for note.

export const MODEL_FORMAT = 1;
const MAGIC = 'B21WEB1\0';
const ALIGN = 16;                      // bytes; arrays in the file and in the WebAssembly memory start at multiples of it
const PAGE = 65536;                    // bytes per WebAssembly memory page

/** Reads a model file (an ArrayBuffer) into {meta, arrays}: typed arrays by name. */
export function readModelFile(buffer) {
  const bytes = new Uint8Array(buffer);
  const magic = String.fromCharCode(...bytes.subarray(0, 8));
  if (magic !== MAGIC) throw new Error('This is not a bach21 model file for the web.');
  const headerLength = new DataView(buffer).getUint32(8, true);
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + headerLength)));
  if (header.format !== MODEL_FORMAT) {
    throw new Error(`This model file has format ${header.format}, the page reads format ${MODEL_FORMAT}.`);
  }
  const arrays = {};
  for (const [name, entry] of Object.entries(header.arrays)) {
    const Type = entry.dtype === 'float32' ? Float32Array : Int32Array;
    // A copy (slice), so that arrays are independent of the downloaded buffer and properly aligned.
    arrays[name] = new Type(buffer.slice(entry.offset, entry.offset + entry.length * 4));
    arrays[name].shape = entry.shape;
  }
  return { meta: header.meta, arrays };
}

/** 1 / (1 + exp(-x)), rounded to float32 after each step as NumPy's float32 operations are. */
function sigmoid(x) {
  return Math.fround(1 / Math.fround(1 + Math.fround(Math.exp(-x))));
}

/** The matrix-vector product without WebAssembly, for browsers that lack its SIMD instructions. */
function matvecScript(f32, w, x, y, rows, cols) {
  const wi = w >> 2, xi = x >> 2, yi = y >> 2;
  for (let r = 0; r < rows; r++) {
    let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    const o = wi + r * cols;
    for (let k = 0; k < cols; k += 4) {
      s0 += f32[o + k] * f32[xi + k];
      s1 += f32[o + k + 1] * f32[xi + k + 1];
      s2 += f32[o + k + 2] * f32[xi + k + 2];
      s3 += f32[o + k + 3] * f32[xi + k + 3];
    }
    f32[yi + r] = (s0 + s1) + (s2 + s3);
  }
}

/**
 * The network, ready to score windows of token ids. Create it with Engine.create(modelBuffer,
 * kernelBytes); kernelBytes may be null (or fail to load), and the engine then multiplies in plain
 * JavaScript, about seven times slower.
 */
export class Engine {
  static async create(modelBuffer, kernelBytes) {
    const { meta, arrays } = readModelFile(modelBuffer);
    let kernel = null;
    if (kernelBytes && WebAssembly.validate(kernelBytes)) kernel = kernelBytes;
    const engine = new Engine(meta, arrays);
    await engine._allocate(kernel);
    return engine;
  }

  constructor(meta, arrays) {
    this.meta = meta;
    this.hidden = meta.hidden_size;
    this.context = meta.number_of_steps;
    this.weights = meta.weights;
    this.heads = meta.attention_heads;
    this.relations = meta.pitch_relations;
    this.pointers = meta.pattern_pointers;
    this.vocabularySize = arrays.output_bias.length;
    this.arrays = arrays;
  }

  /** Builds the look-up tables and puts the matrices the kernel multiplies into its memory. */
  async _allocate(kernelBytes) {
    const H = this.hidden, G = 4 * H, V = this.vocabularySize, a = this.arrays;
    // The kernel works on rows whose length is a multiple of 8 floats: pad the hidden size if needed.
    const stride = Math.ceil(H / 8) * 8;
    this.stride = stride;

    // The LSTM's input weights applied to every token once, as in engine.py (there in float64, then
    // rounded to float32): row t of the LSTM's input is then a table look-up, plus the row of the
    // interval from the previous note. toGates is (H, 4H): Wih^T. With LoRA on the embedding, the
    // token vectors (width E) first pass through emb_post (H x E), and toGates becomes emb_post^T Wih^T.
    const toGates = new Float64Array(H * G);
    for (let g = 0; g < G; g++) for (let j = 0; j < H; j++) toGates[j * G + g] = a.lstm_ih[g * H + j];
    const E = a.input_table.length / V;        // width of the token vectors
    let gates = toGates;
    if (a.emb_post) {                          // emb_post^T . toGates: (E, 4H)
      gates = new Float64Array(E * G);
      for (let i = 0; i < E; i++) {
        for (let j = 0; j < H; j++) {
          const factor = a.emb_post[j * E + i];
          if (factor === 0) continue;
          for (let g = 0; g < G; g++) gates[i * G + g] += factor * toGates[j * G + g];
        }
      }
    }
    const bias = new Float64Array(G);
    for (let g = 0; g < G; g++) bias[g] = a.lstm_bias_ih[g] + a.lstm_bias_hh[g];
    this.tokenGates = tableTimes(a.input_table, V, E, gates, G, bias);
    if (this.relations) {
      const intervalWidth = a.interval_table.length / (a.interval_table.shape ? a.interval_table.shape[0] : 1);
      this.intervalGates = tableTimes(a.interval_table, a.interval_table.shape[0], intervalWidth, gates, G, null);
    }

    // The WebAssembly memory: the recurrent matrix, the output matrix, the attention's query and output
    // matrices, and the vectors they multiply. A bump allocator hands out aligned byte addresses.
    const outputTable = a.output_table || a.input_table;
    const sizes = [G * stride, V * stride, H * stride, H * stride, stride, G, V, H, H, H, stride];
    const bytes = sizes.reduce((sum, size) => sum + Math.ceil(size * 4 / ALIGN) * ALIGN, ALIGN);
    this.memory = new WebAssembly.Memory({ initial: Math.ceil(bytes / PAGE) + 1 });
    let next = ALIGN;
    const allocate = (floats) => {
      const address = next;
      next += Math.ceil(floats * 4 / ALIGN) * ALIGN;
      return address;
    };
    this.f32 = new Float32Array(this.memory.buffer);
    const putMatrix = (source, rows, cols) => {
      const address = allocate(rows * stride);
      const base = address >> 2;
      for (let r = 0; r < rows; r++) this.f32.set(source.subarray(r * cols, (r + 1) * cols), base + r * stride);
      return address;
    };
    this.at = {
      recurrent: putMatrix(a.lstm_hh, G, H),
      output: putMatrix(outputTable, V, H),
    };
    if (this.heads) {
      this.at.query = putMatrix(a.attention_in.subarray(0, H * H), H, H);
      this.at.attentionOut = putMatrix(a.attention_out, H, H);
    }
    this.at.state = allocate(stride);          // the vector multiplied (padding stays zero)
    this.at.total = allocate(G);               // the recurrent product
    this.at.logits = allocate(V);
    this.at.query_out = allocate(H);
    this.at.attended = allocate(stride);
    this.at.attention_result = allocate(H);
    this.at.final = allocate(stride);

    this.matvec = null;
    if (kernelBytes) {
      try {
        const { instance } = await WebAssembly.instantiate(kernelBytes, { env: { memory: this.memory } });
        this.matvec = instance.exports.matvec;
      } catch (error) {
        this.matvec = null;                    // fall back to plain JavaScript below
      }
    }
    this.usesWebAssembly = this.matvec !== null;
    if (!this.matvec) {
      const f32 = this.f32;
      this.matvec = (w, x, y, rows, cols) => matvecScript(f32, w, x, y, rows, cols);
    }

    if (this.relations || this.pointers) {
      this.tokenMidi = a.token_midi;
      this.tokenPitch = a.token_pitch;
      this.tokenDuration = a.token_duration;
      this.pitchMidi = a.pitch_midi;
      this.durationCount = Math.max(...a.token_duration) + 1;
    }
    if (this.relations) this.maxInterval = this.meta.max_interval;
    if (this.pointers) {
      this.span = this.meta.pointer_span;
      this.midiRow = new Int32Array(128).fill(-1);
      a.pitch_midi.forEach((number, row) => { if (number >= 0) this.midiRow[number] = row; });
    }
    this.states = new Float32Array(this.context * H);
    this.cell = new Float32Array(H);
  }

  /** f32 view of the WebAssembly memory at a byte address. */
  view(address, length) {
    return this.f32.subarray(address >> 2, (address >> 2) + length);
  }

  /**
   * The network's scores (logits) for the token that follows the window of token ids: a Float32Array
   * of one score per token (a view that the next call overwrites). network.TorchModule.forward for one
   * window, of which only the last position is worked out to the end.
   */
  scores(ids) {
    const H = this.hidden, G = 4 * H, T = ids.length, a = this.arrays;
    const states = this.states.length >= T * H ? this.states : (this.states = new Float32Array(T * H));
    const stateVector = this.view(this.at.state, H);
    const total = this.view(this.at.total, G);
    const cell = this.cell;
    stateVector.fill(0);
    cell.fill(0);

    // The pitch of the last note at or before each position (for the intervals), as engine._last_notes.
    let midi = null, last = null, hasLast = null;
    if (this.relations || this.pointers) {
      midi = Int32Array.from(ids, (id) => this.tokenMidi[id]);
      last = new Int32Array(T);
      hasLast = new Uint8Array(T);
      let lastNote = -1;
      for (let t = 0; t < T; t++) {
        if (midi[t] >= 0) lastNote = t;
        last[t] = lastNote >= 0 ? midi[lastNote] : midi[0];
        hasLast[t] = lastNote >= 0 ? 1 : 0;
      }
    }

    // The LSTM, one token at a time. PyTorch's order of the four gate blocks: input, forget, cell
    // candidate, output.
    for (let t = 0; t < T; t++) {
      this.matvec(this.at.recurrent, this.at.state, this.at.total, G, this.stride);
      const tokenRow = ids[t] * G;
      let intervalRow = -1;
      if (this.relations && t > 0 && midi[t] >= 0 && hasLast[t - 1]) {
        const maximum = this.maxInterval;
        const interval = Math.max(-maximum, Math.min(maximum, midi[t] - last[t - 1]));
        intervalRow = (interval + maximum + 1) * G;
      } else if (this.relations) {
        intervalRow = 0;                       // row 0: no interval
      }
      // engine.py first adds the token's row and the interval's row (gates_in), then adds that to the
      // recurrent product; in float32 the order matters to the last bit, so it is kept.
      for (let g = 0; g < G; g++) {
        let input = this.tokenGates[tokenRow + g];
        if (intervalRow >= 0) input = Math.fround(input + this.intervalGates[intervalRow + g]);
        total[g] = Math.fround(total[g] + input);
      }
      const base = t * H;
      for (let k = 0; k < H; k++) {
        const inputGate = sigmoid(total[k]);
        const forgetGate = sigmoid(total[H + k]);
        const candidate = Math.fround(Math.tanh(total[2 * H + k]));
        const outputGate = sigmoid(total[3 * H + k]);
        cell[k] = Math.fround(Math.fround(cell[k] * forgetGate) + Math.fround(inputGate * candidate));
        const value = Math.fround(outputGate * Math.fround(Math.tanh(cell[k])));
        states[base + k] = value;
        stateVector[k] = value;
      }
    }
    const final = this.view(this.at.final, H);
    final.set(states.subarray((T - 1) * H, T * H));

    if (this.heads) this._attend(states, T, final);

    // The output layer.
    this.matvec(this.at.output, this.at.final, this.at.logits, this.vocabularySize, this.stride);
    const logits = this.view(this.at.logits, this.vocabularySize);
    for (let v = 0; v < this.vocabularySize; v++) logits[v] = Math.fround(logits[v] + a.output_bias[v]);

    // The music-aware scores, collected per pitch and per duration and handed to the tokens.
    let perPitch = null, perDuration = null;
    if (this.relations && hasLast[T - 1]) {
      // One score per interval from the last note; pitch row p gets the score of the interval that leads
      // from the last note to it. The rest's row gets nothing.
      const relativeRows = a.relative_bias.length;
      const relative = new Float64Array(relativeRows);
      for (let r = 0; r < relativeRows; r++) {
        let sum = 0;
        const o = r * H;
        for (let k = 0; k < H; k++) sum += a.relative[o + k] * final[k];
        relative[r] = Math.fround(sum + a.relative_bias[r]);
      }
      const maximum = this.maxInterval, lastMidi = last[T - 1];
      perPitch = new Float64Array(this.pitchMidi.length);
      for (let p = 0; p < perPitch.length; p++) {
        if (this.pitchMidi[p] < 0) continue;
        const index = Math.max(0, Math.min(2 * maximum, this.pitchMidi[p] - lastMidi + maximum));
        perPitch[p] = relative[index];
      }
    }
    if (this.pointers) {
      const [pointerPitch, pointerDuration] = this._pointerScores(ids, midi, final);
      if (perPitch) for (let p = 0; p < perPitch.length; p++) perPitch[p] += pointerPitch[p];
      else perPitch = pointerPitch;
      perDuration = pointerDuration;
    }
    if (perPitch) {
      for (let v = 0; v < this.vocabularySize; v++) logits[v] = Math.fround(logits[v] + perPitch[this.tokenPitch[v]]);
    }
    if (perDuration) {
      for (let v = 0; v < this.vocabularySize; v++) logits[v] = Math.fround(logits[v] + perDuration[this.tokenDuration[v]]);
    }
    return logits;
  }

  /** Causal self-attention for the last position, residual connection and LayerNorm; updates final. */
  _attend(states, T, final) {
    const H = this.hidden, heads = this.heads, width = H / heads, a = this.arrays;
    const keyWeights = a.attention_in.subarray(H * H, 2 * H * H);         // rows H .. 2H: keys
    const valueWeights = a.attention_in.subarray(2 * H * H, 3 * H * H);   // rows 2H .. 3H: values
    const keyBias = a.attention_in_bias.subarray(H, 2 * H);
    const valueBias = a.attention_in_bias.subarray(2 * H, 3 * H);

    // The query of the last position, scaled by 1 / sqrt(head width).
    this.matvec(this.at.query, this.at.final, this.at.query_out, H, this.stride);
    const query = this.view(this.at.query_out, H);
    const scale = Math.fround(width ** -0.5);
    for (let i = 0; i < H; i++) query[i] = Math.fround(Math.fround(query[i] + a.attention_in_bias[i]) * scale);

    const attended = this.view(this.at.attended, H);
    const u = new Float64Array(H), weights = new Float64Array(T), mean = new Float64Array(H);
    for (let h = 0; h < heads; h++) {
      const first = h * width;
      // u = Wk_h^T q_h and the constant q_h . bk_h, so that query . key_t = u . s_t + constant.
      u.fill(0);
      let constant = 0;
      for (let i = first; i < first + width; i++) {
        const q = query[i];
        const row = i * H;
        for (let j = 0; j < H; j++) u[j] += keyWeights[row + j] * q;
        constant += q * keyBias[i];
      }
      let top = -Infinity;
      for (let t = 0; t < T; t++) {
        let sum = constant;
        const o = t * H;
        for (let j = 0; j < H; j++) sum += u[j] * states[o + j];
        weights[t] = sum;
        if (sum > top) top = sum;
      }
      let total = 0;
      for (let t = 0; t < T; t++) {
        weights[t] = Math.exp(weights[t] - top);
        total += weights[t];
      }
      // The weighted mean of the states; the head's values are Wv_h applied to it, plus bv_h.
      mean.fill(0);
      for (let t = 0; t < T; t++) {
        const w = weights[t] / total;
        const o = t * H;
        for (let j = 0; j < H; j++) mean[j] += w * states[o + j];
      }
      for (let i = first; i < first + width; i++) {
        let sum = valueBias[i];
        const row = i * H;
        for (let j = 0; j < H; j++) sum += valueWeights[row + j] * mean[j];
        attended[i] = sum;
      }
    }
    // The attention's output layer, the residual connection and LayerNorm (variance over H, not H - 1).
    this.matvec(this.at.attentionOut, this.at.attended, this.at.attention_result, H, this.stride);
    const result = this.view(this.at.attention_result, H);
    const mixed = new Float64Array(H);
    let average = 0;
    for (let i = 0; i < H; i++) {
      mixed[i] = Math.fround(final[i] + Math.fround(result[i] + a.attention_out_bias[i]));
      average += mixed[i];
    }
    average /= H;
    let variance = 0;
    for (let i = 0; i < H; i++) {
      mixed[i] -= average;
      variance += mixed[i] * mixed[i];
    }
    const deviation = Math.sqrt(variance / H + this.meta.norm_eps);
    for (let i = 0; i < H; i++) final[i] = (mixed[i] / deviation) * a.norm_weight[i] + a.norm_bias[i];
  }

  /** The pattern_pointers scores for the last position: [per pitch row, per duration row]. See
   * engine.Engine._pointer_scores, which this follows. */
  _pointerScores(ids, midi, final) {
    const H = this.hidden, span = this.span, a = this.arrays;
    const perPitch = new Float64Array(this.pitchMidi.length);
    const perDuration = new Float64Array(this.durationCount);
    const project = (name) => {
      const weights = a[name], bias = a[`${name}_bias`];
      return Float64Array.from(bias, (b, r) => {
        let sum = 0;
        for (let k = 0; k < H; k++) sum += weights[r * H + k] * final[k];
        return Math.fround(sum + b);
      });
    };
    const againPitch = project('ptr_pitch'), againInterval = project('ptr_interval'), againDuration = project('ptr_duration');
    const recent = [];                          // recent[k]: the pitch of the note k notes back
    for (let t = midi.length - 1; t >= 0 && recent.length < span + 1; t--) if (midi[t] >= 0) recent.push(midi[t]);
    for (let back = 1; back <= Math.min(span, recent.length - 1); back++) {
      perPitch[this.midiRow[recent[back]]] += againPitch[back - 1];
      const target = recent[0] + recent[back - 1] - recent[back];
      if (target >= 0 && target <= 127 && this.midiRow[target] >= 0) perPitch[this.midiRow[target]] += againInterval[back - 1];
    }
    for (let back = 1; back <= Math.min(span, ids.length); back++) {
      perDuration[this.tokenDuration[ids[ids.length - back]]] += againDuration[back - 1];
    }
    return [perPitch, perDuration];
  }
}

/** rows x inner table times an (inner, cols) Float64 matrix, plus a bias, rounded to float32. */
function tableTimes(table, rows, inner, matrix, cols, bias) {
  const out = new Float32Array(rows * cols);
  const row = new Float64Array(cols);
  for (let r = 0; r < rows; r++) {
    if (bias) row.set(bias); else row.fill(0);
    for (let j = 0; j < inner; j++) {
      const factor = table[r * inner + j];
      if (factor === 0) continue;
      const o = j * cols;
      for (let c = 0; c < cols; c++) row[c] += factor * matrix[o + c];
    }
    out.set(row, r * cols);
  }
  return out;
}
