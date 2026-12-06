// NumPy's random number generator, so that the web page draws the same notes as the GUI.
//
// The GUI (and the single-file program) draw every note with np.random: np.random.random() and
// np.random.choice(n, p=...) on the global generator, seeded with np.random.seed(variation) before a
// composition (see sampling.py and gui/engine.py). That generator is the Mersenne Twister MT19937, and
// NumPy's "legacy" seeding from an integer is the reference algorithm's init_genrand. Reproducing it
// here bit for bit means that the same seed phrase, settings and variation give the same piece in the
// browser as on the desktop, as long as the network's scores agree too (see engine.js).
//
// Nothing else in the page should use this generator: every extra number drawn from it would shift all
// the notes that follow. The synthesizer has its own, simpler one (synth.js).

const N = 624;                       // words of state
const M = 397;                       // the twist's offset
const MATRIX_A = 0x9908b0df;
const UPPER_MASK = 0x80000000;
const LOWER_MASK = 0x7fffffff;

export class MT19937 {
  /** @param {number} seed a whole number from 0 to 2**32 - 1, as np.random.seed accepts it */
  constructor(seed = 0) {
    this.state = new Uint32Array(N);
    this.index = N;
    this.seed(seed);
  }

  /** np.random.seed(seed): init_genrand of the reference implementation. */
  seed(seed) {
    if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) {
      throw new RangeError('The seed must be a whole number from 0 to 2**32 - 1.');
    }
    const mt = this.state;
    mt[0] = seed >>> 0;
    for (let i = 1; i < N; i++) {
      const previous = mt[i - 1] ^ (mt[i - 1] >>> 30);
      // 1812433253 * previous + i, modulo 2**32. Math.imul multiplies as 32-bit integers, which a plain
      // multiplication of two such large numbers would not (it would lose bits in a double).
      mt[i] = (Math.imul(1812433253, previous) + i) >>> 0;
    }
    this.index = N;                  // the first draw twists the whole state, as NumPy does
  }

  /** Regenerates the 624 words of state (the "twist"). */
  _twist() {
    const mt = this.state;
    for (let i = 0; i < N; i++) {
      const y = (mt[i] & UPPER_MASK) | (mt[(i + 1) % N] & LOWER_MASK);
      mt[i] = mt[(i + M) % N] ^ (y >>> 1) ^ ((y & 1) ? MATRIX_A : 0);
    }
    this.index = 0;
  }

  /** The next 32-bit output, tempered. */
  nextUint32() {
    if (this.index >= N) this._twist();
    let y = this.state[this.index++];
    y ^= y >>> 11;
    y ^= (y << 7) & 0x9d2c5680;
    y ^= (y << 15) & 0xefc60000;
    y ^= y >>> 18;
    return y >>> 0;
  }

  /** np.random.random(): a double in [0, 1) made of 53 random bits from two outputs (27 + 26). */
  random() {
    const a = this.nextUint32() >>> 5;
    const b = this.nextUint32() >>> 6;
    return (a * 67108864 + b) / 9007199254740992;
  }

  /**
   * np.random.choice(p.length, p=p) for probabilities p (a Float64Array or array of numbers): the
   * index i of the first entry of the cumulative sum, divided by its last entry, that exceeds one
   * random() number. Exactly NumPy's steps: a running sum in order, the division, and a binary search
   * for the right side (np.searchsorted(cdf, u, side='right')).
   */
  choice(p) {
    const n = p.length;
    const cdf = new Float64Array(n);
    let running = 0;
    for (let i = 0; i < n; i++) {
      running += p[i];
      cdf[i] = running;
    }
    const last = cdf[n - 1];
    for (let i = 0; i < n; i++) cdf[i] /= last;
    const u = this.random();
    // The first index whose value is greater than u.
    let low = 0;
    let high = n;
    while (low < high) {
      const middle = (low + high) >>> 1;
      if (cdf[middle] <= u) low = middle + 1;
      else high = middle;
    }
    return low;
  }
}
