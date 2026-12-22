/* Silent Siren: signal processing and inference engine.
 *
 * No UI code lives here. Everything is exposed on window.SilentSiren:
 *   maths       FFT, aWeightingDb, resample, rms, toDb, cosineSimilarity
 *   model       YamnetClassifier, loadClassMap
 *   cleaning    BackgroundFilter, FaintSounds
 *   decisions   TemporalSmoother, HysteresisDetector, LoudnessTrend, SettledRanking,
 *               PersonalSoundBank
 *   metering    NoiseDosimeter
 *   audio I/O   AudioEngine, decodeToMono16k, LAB_SOUNDS
 */
(function () {
  'use strict';

  const SAMPLE_RATE = 16000;
  const FRAME_SAMPLES = 15600;            // 0.975 s, exactly one YAMNet patch
  const HOP_SECONDS = 0.5;                // live inference interval
  const PATCH_HOP_SAMPLES = 7680;         // 0.48 s, YAMNet's internal patch hop
  const NUM_CLASSES = 521;
  const EMBEDDING_SIZE = 1024;

  const TFJS_VERSION = '4.22.0';
  const TFJS_INTEGRITY = 'sha384-vE8hbVJ4lezako5rlvE7bY0BVzWlFhZncPlckrqNwcUQpVtgbENTgZ8TBbnPjZre';
  const TFJS_MIRRORS = [
    `https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@${TFJS_VERSION}/dist/tf.min.js`,
    `https://unpkg.com/@tensorflow/tfjs@${TFJS_VERSION}/dist/tf.min.js`
  ];
  const YAMNET_URL = 'https://tfhub.dev/google/tfjs-model/yamnet/tfjs/1';
  const YAMNET_CACHE = 'indexeddb://silent-siren-yamnet-v1';
  const CLASS_MAP_CSV =
    'https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv';

  /* ------------------------------------------------------------- maths */

  const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

  function rms(x) {
    let s = 0;
    for (let i = 0; i < x.length; i++) s += x[i] * x[i];
    return Math.sqrt(s / Math.max(1, x.length));
  }

  /** RMS amplitude to dBFS. AES17 convention: a full-scale sine reads 0 dBFS. */
  const toDb = (r) => 20 * Math.log10(Math.max(r, 1e-7) * Math.SQRT2);

  /** In-place iterative radix-2 FFT with precomputed twiddles. */
  class FFT {
    constructor(size) {
      if (size < 2 || (size & (size - 1))) throw new RangeError('FFT size must be a power of two');
      this.size = size;
      this.cos = new Float64Array(size / 2);
      this.sin = new Float64Array(size / 2);
      for (let i = 0; i < size / 2; i++) {
        this.cos[i] = Math.cos((2 * Math.PI * i) / size);
        this.sin[i] = Math.sin((2 * Math.PI * i) / size);
      }
      const bits = Math.log2(size);
      this.rev = new Uint32Array(size);
      for (let i = 0; i < size; i++) {
        let r = 0;
        for (let b = 0; b < bits; b++) if (i & (1 << b)) r |= 1 << (bits - 1 - b);
        this.rev[i] = r;
      }
    }

    transform(re, im) {
      const n = this.size;
      for (let i = 0; i < n; i++) {
        const j = this.rev[i];
        if (j > i) {
          const a = re[i]; re[i] = re[j]; re[j] = a;
          const b = im[i]; im[i] = im[j]; im[j] = b;
        }
      }
      for (let len = 2; len <= n; len <<= 1) {
        const half = len >> 1;
        const step = n / len;
        for (let i = 0; i < n; i += len) {
          for (let k = 0, t = 0; k < half; k++, t += step) {
            const c = this.cos[t], s = this.sin[t];
            const p = i + k, q = p + half;
            const xr = re[q] * c + im[q] * s;
            const xi = im[q] * c - re[q] * s;
            re[q] = re[p] - xr; im[q] = im[p] - xi;
            re[p] += xr; im[p] += xi;
          }
        }
      }
    }
  }

  /** IEC 61672 A-weighting in dB at frequency f (Hz). */
  function aWeightingDb(f) {
    if (f <= 0) return -Infinity;
    const f2 = f * f;
    const num = 12194 ** 2 * f2 * f2;
    const den = (f2 + 20.6 ** 2) * (f2 + 12194 ** 2) *
      Math.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2));
    return 20 * Math.log10(num / den) + 2.0;
  }

  /**
   * Windowed-sinc resampler (Hann window, 16 zero crossings per side).
   * The cutoff follows the lower of the two Nyquist limits, so downsampling
   * is anti-aliased. Returns `length` samples when given, padding with zeros.
   */
  function resample(input, fromRate, toRate, length) {
    const outLength = length === undefined ? Math.round((input.length * toRate) / fromRate) : length;
    if (fromRate === toRate) {
      const copy = new Float32Array(outLength);
      copy.set(input.subarray(0, outLength));
      return copy;
    }
    const bank = polyphaseBank(fromRate, toRate);
    const { phases, step, taps, half } = bank;
    const out = new Float32Array(outLength);
    for (let i = 0; i < outLength; i++) {
      const pos = i * step;                          // position in units of 1/phases input samples
      const base = Math.floor(pos / phases) - half;
      const kernel = bank.kernels[pos % phases];
      const from = Math.max(0, -base);
      const to = Math.min(taps, input.length - base);
      let acc = 0;
      for (let k = from; k < to; k++) acc += input[base + k] * kernel[k];
      out[i] = acc;
    }
    return out;
  }

  /** Filter kernels for a rational rate change, built once per rate pair. */
  const polyphaseCache = new Map();
  function polyphaseBank(fromRate, toRate) {
    const key = `${fromRate}:${toRate}`;
    if (polyphaseCache.has(key)) return polyphaseCache.get(key);
    let a = fromRate, b = toRate;
    while (b) [a, b] = [b, a % b];
    const phases = toRate / a, step = fromRate / a;
    const cutoff = Math.min(1, toRate / fromRate) * 0.95;
    const reach = 16 / cutoff;
    const half = Math.ceil(reach);
    const taps = 2 * half + 2;
    const kernels = Array.from({ length: phases }, (_, p) => Float32Array.from({ length: taps }, (_, k) => {
      const d = k - half - p / phases;
      if (Math.abs(d) >= reach) return 0;
      const x = Math.PI * d * cutoff;
      const sinc = Math.abs(x) < 1e-9 ? 1 : Math.sin(x) / x;
      return cutoff * sinc * (0.5 + 0.5 * Math.cos((Math.PI * d) / reach));
    }));
    const bank = { phases, step, taps, half, kernels };
    polyphaseCache.set(key, bank);
    return bank;
  }

  function cosineSimilarity(a, b) {
    let dot = 0, na = 0, nb = 0;
    for (let i = 0; i < a.length; i++) {
      dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i];
    }
    return na && nb ? dot / Math.sqrt(na * nb) : 0;
  }

  /* --------------------------------------------------------- class map */

  function parseCsvLine(line) {
    const cells = [];
    let cell = '', quoted = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (quoted) {
        if (ch === '"' && line[i + 1] === '"') { cell += '"'; i++; }
        else if (ch === '"') quoted = false;
        else cell += ch;
      } else if (ch === '"') quoted = true;
      else if (ch === ',') { cells.push(cell); cell = ''; }
      else cell += ch;
    }
    cells.push(cell);
    return cells;
  }

  /**
   * Load the 521 classes from the bundled JSON. Browsers block fetch() on
   * file:// pages, so opening index.html directly falls back to Google's CSV.
   */
  async function loadClassMap(url = 'yamnet_class_map.json') {
    let classes;
    try {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      classes = (await res.json()).classes;
    } catch (bundledError) {
      const res = await fetch(CLASS_MAP_CSV);
      if (!res.ok) throw bundledError;
      classes = (await res.text()).trim().split(/\r?\n/).slice(1).map((line) => {
        const [index, mid, name] = parseCsvLine(line);
        return { index: Number(index), mid, name };
      });
    }
    if (!Array.isArray(classes) || classes.length !== NUM_CLASSES || classes.some((c, i) => c.index !== i)) {
      throw new Error('The class map is incomplete: expected 521 ordered AudioSet classes.');
    }
    return classes;
  }

  /* ------------------------------------------------------------ model */

  function loadScript(src, integrity) {
    return new Promise((resolve, reject) => {
      const el = document.createElement('script');
      el.src = src;
      el.integrity = integrity;
      el.crossOrigin = 'anonymous';
      el.onload = resolve;
      el.onerror = () => { el.remove(); reject(new Error(`Could not load ${src}`)); };
      document.head.append(el);
    });
  }

  async function loadTensorFlow() {
    for (const src of TFJS_MIRRORS) {
      if (window.tf) return window.tf;
      try { await loadScript(src, TFJS_INTEGRITY); } catch (e) { console.warn(e.message); }
    }
    if (window.tf) return window.tf;
    throw new Error('TensorFlow.js could not be downloaded. Check your connection and reload.');
  }

  class YamnetClassifier {
    constructor() {
      this.model = null;
      this.backend = '';
      this.fromCache = false;
      this.queue = Promise.resolve();
    }

    get ready() { return Boolean(this.model); }

    /** onStatus(message, fraction|null) reports download progress. */
    async load(onStatus = () => {}) {
      onStatus('Loading TensorFlow.js', null);
      const tf = this.tf = await loadTensorFlow();
      await tf.ready();

      let model = null;
      try {
        model = await tf.loadGraphModel(YAMNET_CACHE);
        this.fromCache = true;
      } catch (_) { /* first visit, or IndexedDB is unavailable */ }

      if (!model) {
        onStatus('Downloading YAMNet', 0);
        model = await tf.loadGraphModel(YAMNET_URL, {
          fromTFHub: true,
          onProgress: (f) => onStatus('Downloading YAMNet', f)
        });
        try { await model.save(YAMNET_CACHE); } catch (e) { console.warn('YAMNet was not cached:', e.message); }
      }

      onStatus('Warming up', null);
      this.model = model;
      if (!(await this.selfTest())) {
        // Some mobile GPUs only offer 16-bit floats, which breaks the log-mel front end.
        console.warn(`YAMNet self-test failed on ${tf.getBackend()}; switching to the CPU backend.`);
        await tf.setBackend('cpu');
        if (!(await this.selfTest())) {
          this.model = null;
          throw new Error('YAMNet produced invalid output on this device.');
        }
      }
      this.backend = tf.getBackend();
      return this;
    }

    /** A 1 kHz tone must give 521 valid probabilities and a usable embedding. */
    async selfTest() {
      const tone = new Float32Array(FRAME_SAMPLES);
      for (let i = 0; i < tone.length; i++) tone[i] = 0.3 * Math.sin((2 * Math.PI * 1000 * i) / SAMPLE_RATE);
      try {
        const [f] = await this.run(tone);
        const top = Math.max(...f.scores);
        return f.scores.length === NUM_CLASSES && f.embedding.length === EMBEDDING_SIZE &&
          f.scores.every((v) => v >= 0 && v <= 1) && top > 0.05 && rms(f.embedding) > 1e-4;
      } catch (e) {
        console.warn(e);
        return false;
      }
    }

    /** Serialise calls so live inference, scans and enrolment never interleave on the GPU. */
    run(waveform) {
      const job = this.queue.then(() => this.infer(waveform));
      this.queue = job.catch(() => {});
      return job;
    }

    async infer(waveform) {
      const tf = this.tf;
      const outputs = tf.tidy(() => {
        const result = this.model.predict(tf.tensor1d(waveform));
        return Array.isArray(result) ? result : Object.values(result);
      });
      const scoresT = outputs.find((t) => t.shape[t.shape.length - 1] === NUM_CLASSES);
      const embedT = outputs.find((t) => t.shape[t.shape.length - 1] === EMBEDDING_SIZE);
      try {
        const [scores, embeddings] = await Promise.all([scoresT.data(), embedT.data()]);
        const frames = scores.length / NUM_CLASSES;
        return Array.from({ length: frames }, (_, i) => ({
          scores: scores.slice(i * NUM_CLASSES, (i + 1) * NUM_CLASSES),
          embedding: embeddings.slice(i * EMBEDDING_SIZE, (i + 1) * EMBEDDING_SIZE)
        }));
      } finally {
        tf.dispose(outputs);
      }
    }

    /** Classify one 15,600-sample window. */
    async classify(window16k) {
      const started = performance.now();
      const [frame] = await this.run(window16k);
      frame.ms = performance.now() - started;
      return frame;
    }

    /**
     * Classify a whole recording at YAMNet's native 0.48 s hop.
     * Fixed-size chunks avoid recompiling GPU programs for every new shape.
     */
    async scan(samples, onProgress = () => {}, isCancelled = () => false) {
      const perChunk = 16;
      const total = Math.max(1, Math.ceil((samples.length - FRAME_SAMPLES) / PATCH_HOP_SAMPLES) + 1);
      const frames = [];
      while (frames.length < total && !isCancelled()) {
        const start = frames.length * PATCH_HOP_SAMPLES;
        const chunk = new Float32Array(FRAME_SAMPLES + (perChunk - 1) * PATCH_HOP_SAMPLES);
        chunk.set(samples.subarray(start, start + chunk.length));
        const result = await this.run(chunk);
        for (const f of result.slice(0, Math.min(perChunk, total - frames.length))) {
          f.time = (frames.length * PATCH_HOP_SAMPLES) / SAMPLE_RATE;
          frames.push(f);
        }
        onProgress(frames.length / total);
      }
      return frames;
    }
  }

  function topK(scores, k) {
    return Array.from(scores, (score, index) => ({ index, score }))
      .sort((a, b) => b.score - a.score).slice(0, k);
  }

  /* ------------------------------------------------ background removal */

  /**
   * Takes steady background sound (a fountain, rain, a fan) out of a window so
   * that quieter, changing sounds such as birdsong can be classified.
   *
   * It keeps ten seconds of short-time spectra. The median power of each
   * frequency over that time is the background: water is there all the time, a
   * chirp is not. Each window is then attenuated wherever it does not rise
   * clearly above that background (spectral subtraction with a gain floor).
   * A sound that never pauses counts as background too, so the untouched
   * window must always be classified as well.
   */
  class BackgroundFilter {
    constructor({ strength = 4, floor = 0.2, seconds = 10, warmup = 3 } = {}) {
      Object.assign(this, { strength, floor });
      this.size = 512; this.hop = 128; this.bins = 257;
      this.fft = new FFT(this.size);
      this.window = Float64Array.from({ length: this.size }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / this.size));
      this.perPush = 31;                                    // spectra kept from each new half second
      this.capacity = Math.round(seconds / HOP_SECONDS) * this.perPush;
      this.needed = Math.round(warmup / HOP_SECONDS) * this.perPush;
      this.past = Array.from({ length: this.bins }, () => new Float32Array(this.capacity));
      this.reset();
    }

    reset() { this.count = 0; this.next = 0; }

    /** Takes the newest 0.975 s window, every half second. Returns it cleaned, or null while still learning. */
    push(x) {
      const { size, hop, bins, fft, window } = this;
      const frames = Math.floor((x.length - size) / hop) + 1;
      const re = [], im = [], power = [];
      for (let f = 0; f < frames; f++) {
        const r = new Float64Array(size), m = new Float64Array(size), p = new Float64Array(bins);
        for (let i = 0; i < size; i++) r[i] = x[f * hop + i] * window[i];
        fft.transform(r, m);
        for (let k = 0; k < bins; k++) p[k] = r[k] * r[k] + m[k] * m[k];
        re.push(r); im.push(m); power.push(p);
      }
      // Windows overlap, so only every second spectrum of the newest half second is remembered.
      for (let j = this.perPush - 1; j >= 0; j--) {
        const p = power[frames - 1 - 2 * j];
        for (let k = 0; k < bins; k++) this.past[k][this.next] = p[k];
        this.next = (this.next + 1) % this.capacity;
        this.count = Math.min(this.capacity, this.count + 1);
      }
      if (this.count < this.needed) return null;

      // For noise the median power is ln 2 times the mean.
      const noise = this.past.map((h) => h.slice(0, this.count).sort()[this.count >> 1] / Math.LN2);
      const out = new Float64Array(x.length), norm = new Float64Array(x.length);
      const smooth = power[0].slice(), gain = new Float64Array(bins);
      for (let f = 0; f < frames; f++) {
        const r = re[f], m = im[f];
        for (let k = 0; k < bins; k++) smooth[k] = 0.6 * smooth[k] + 0.4 * power[f][k];
        for (let k = 0; k < bins; k++) {
          const local = (smooth[Math.max(0, k - 1)] + smooth[k] + smooth[Math.min(bins - 1, k + 1)]) / 3;
          gain[k] = Math.max(this.floor, 1 - (this.strength * noise[k]) / (local + 1e-12));
        }
        // Inverse FFT by conjugation: forward transform of the conjugate, real part only.
        for (let k = 0; k < size; k++) {
          const g = gain[k < bins ? k : size - k];
          r[k] *= g; m[k] *= -g;
        }
        fft.transform(r, m);
        for (let i = 0; i < size; i++) {
          out[f * hop + i] += (r[i] / size) * window[i];
          norm[f * hop + i] += window[i] * window[i];
        }
      }
      return Float32Array.from(out, (v, i) => (norm[i] > 0.05 ? v / norm[i] : 0));
    }
  }

  /* ------------------------------------------------- temporal decisions */

  const EMA_FRAMES = 3;
  const EMA_ALPHA = 2 / (EMA_FRAMES + 1);  // 0.5

  /** 1 minus the coefficient of variation of recent scores, clamped to [0, 1]. */
  function stabilityOf(history) {
    if (history.length < 2) return 0;
    const mean = history.reduce((a, b) => a + b, 0) / history.length;
    if (mean < 0.01) return 0;
    const variance = history.reduce((a, b) => a + (b - mean) ** 2, 0) / history.length;
    return clamp(1 - Math.sqrt(variance) / mean, 0, 1);
  }

  /** 3-frame exponential moving average over every class at once. */
  class TemporalSmoother {
    constructor(size = NUM_CLASSES, historyLength = 6) {
      this.ema = new Float32Array(size);
      this.historyLength = historyLength;
      this.history = [];
    }
    update(scores) {
      for (let i = 0; i < this.ema.length; i++) this.ema[i] += EMA_ALPHA * (scores[i] - this.ema[i]);
      this.history.push(Float32Array.from(scores));
      if (this.history.length > this.historyLength) this.history.shift();
      return this.ema;
    }
    stability(index) { return stabilityOf(this.history.map((h) => h[index])); }
    reset() { this.ema.fill(0); this.history = []; }
  }

  /**
   * A readable top list. Raw scores reorder themselves every half second, so
   * this ranks a slower average, and a class must lead by a clear margin before
   * it takes another's place. For display only: alerts never wait for it.
   */
  class SettledRanking {
    constructor({ size = 5, alpha = 0.25, margin = 0.05 } = {}) { Object.assign(this, { size, alpha, margin }); this.reset(); }
    reset() {
      this.average = new Float32Array(NUM_CLASSES); this.sum = new Float32Array(NUM_CLASSES);
      this.frames = 0; this.order = [];
    }
    /** Returns the current list as [{ index, score }]. */
    update(scores) {
      this.frames++;
      // Starts as a plain mean, so the first seconds are not biased towards zero.
      const a = Math.max(this.alpha, 1 / this.frames);
      for (let i = 0; i < NUM_CLASSES; i++) {
        this.average[i] += a * (scores[i] - this.average[i]);
        this.sum[i] += scores[i];
      }
      const rank = (i) => this.average[i] + (this.order.includes(i) ? this.margin : 0);
      const chosen = topK(this.average.map((_, i) => rank(i)), this.size).map((t) => t.index);
      const next = [...this.order.filter((i) => chosen.includes(i)), ...chosen.filter((i) => !this.order.includes(i))];
      for (let pass = 0; pass < next.length; pass++) {
        for (let k = 1; k < next.length; k++) {
          if (this.average[next[k]] > this.average[next[k - 1]] + this.margin) [next[k - 1], next[k]] = [next[k], next[k - 1]];
        }
      }
      this.order = next;
      return this.current();
    }
    current() { return this.order.map((index) => ({ index, score: this.average[index] })); }
    /** The top list over everything heard since the last reset. */
    overall() { return this.frames ? topK(this.sum, this.size).map(({ index, score }) => ({ index, score: score / this.frames })) : []; }
  }

  /**
   * Lists the classes that only stand out once the background is removed: a
   * smoothed cleaned score of at least `on` for two frames, while the untouched
   * score stays below `heard`. Entries stay for `hold` frames, as chirps are short.
   */
  class FaintSounds {
    constructor({ on = 0.4, heard = 0.2, hold = 8, ignore = [] } = {}) {
      Object.assign(this, { on, heard, hold, ignore: new Set(ignore) });
      this.reset();
    }
    reset() {
      this.raw = new Float32Array(NUM_CLASSES); this.clean = new Float32Array(NUM_CLASSES);
      this.run = new Uint8Array(NUM_CLASSES); this.found = new Map(); this.frame = 0;
    }
    /** `cleaned` may be null while the filter is learning. Returns [{ index, score }], strongest first. */
    update(scores, cleaned) {
      this.frame++;
      for (let i = 0; i < NUM_CLASSES; i++) {
        this.raw[i] += EMA_ALPHA * (scores[i] - this.raw[i]);
        this.clean[i] += EMA_ALPHA * ((cleaned ? cleaned[i] : 0) - this.clean[i]);
        const faint = this.clean[i] >= this.on && this.raw[i] < this.heard && !this.ignore.has(i);
        this.run[i] = faint ? Math.min(2, this.run[i] + 1) : 0;
        if (this.run[i] === 2) this.found.set(i, { index: i, score: this.clean[i], frame: this.frame });
      }
      for (const [i, f] of this.found) {
        if (this.frame - f.frame > this.hold || this.raw[i] >= this.heard) this.found.delete(i);
      }
      return [...this.found.values()].sort((a, b) => b.score - a.score);
    }
  }

  /**
   * Schmitt trigger over an EMA-smoothed score.
   *   onset:  smoothed score at or above `on` for `confirm` consecutive frames
   *   offset: smoothed score below `off` for `release` consecutive frames
   * The EMA starts at zero, so one isolated frame peaks at 0.5 and has decayed
   * to 0.25 by the next. With `on` above 0.25 it can never confirm an onset.
   */
  class HysteresisDetector {
    constructor({ on = 0.3, off = on * 0.6, confirm = 2, release = 4, initial = 0 } = {}) {
      Object.assign(this, { confirm, release, initial });
      this.setThresholds(on, off);
      this.reset();
    }
    setThresholds(on, off = on * 0.6) { this.on = on; this.off = off; }
    reset() {
      this.value = this.initial; this.active = false;
      this.above = 0; this.below = 0; this.history = [];
    }
    /** Returns 'onset', 'offset' or null. */
    update(raw) {
      this.raw = raw;
      this.value += EMA_ALPHA * (raw - this.value);
      this.history.push(raw);
      if (this.history.length > 6) this.history.shift();
      if (!this.active) {
        this.above = this.value >= this.on ? this.above + 1 : 0;
        if (this.above >= this.confirm) { this.active = true; this.below = 0; return 'onset'; }
      } else {
        this.below = this.value < this.off ? this.below + 1 : 0;
        if (this.below >= this.release) { this.active = false; this.above = 0; return 'offset'; }
      }
      return null;
    }
    get stability() { return stabilityOf(this.history); }
  }

  /**
   * Says whether an ongoing sound is getting louder or quieter. It compares the
   * loudest moment of the last three seconds with that of the three before, so
   * the gaps in a pulsing alarm do not count as changes. One microphone cannot
   * measure distance: a rising level only suggests that a sound is approaching.
   */
  class LoudnessTrend {
    constructor({ frames = 6, margin = 3 } = {}) { this.frames = frames; this.margin = margin; this.levels = []; }
    reset() { this.levels = []; }
    /** Returns 'louder', 'quieter', 'steady', or null until six seconds have been heard. */
    push(db) {
      this.levels.push(db);
      if (this.levels.length > 2 * this.frames) this.levels.shift();
      if (this.levels.length < 2 * this.frames) return null;
      const change = Math.max(...this.levels.slice(this.frames)) - Math.max(...this.levels.slice(0, this.frames));
      return change >= this.margin ? 'louder' : change <= -this.margin ? 'quieter' : 'steady';
    }
  }

  /* ----------------------------------------------- few-shot embeddings */

  function encodeFloats(array) {
    const bytes = new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
    let s = '';
    for (let i = 0; i < bytes.length; i++) s += String.fromCharCode(bytes[i]);
    return btoa(s);
  }
  function decodeFloats(text) {
    const s = atob(text);
    const bytes = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) bytes[i] = s.charCodeAt(i);
    return new Float32Array(bytes.buffer);
  }

  /** Nearest-template classifier over YAMNet's 1024-D embeddings. */
  class PersonalSoundBank {
    constructor(storageKey = 'silent-siren.personal.v1') {
      this.storageKey = storageKey;
      this.sounds = [];
      try {
        this.sounds = JSON.parse(localStorage.getItem(storageKey) || '[]')
          .map((s) => ({ ...s, templates: s.templates.map(decodeFloats) }));
      } catch (e) { console.warn('Saved sounds could not be read:', e.message); }
    }

    save() {
      try {
        localStorage.setItem(this.storageKey, JSON.stringify(
          this.sounds.map((s) => ({ ...s, templates: s.templates.map(encodeFloats) }))));
        return true;
      } catch (e) { return false; }
    }

    /**
     * Turn a 16 kHz clip into embedding templates using overlapping windows.
     * Windows more than 25 dB below the loudest one are treated as silence.
     */
    static async embed(classifier, samples) {
      const windows = [];
      const hop = SAMPLE_RATE / 4;
      for (let s = 0; s === 0 || s + FRAME_SAMPLES <= samples.length; s += hop) {
        const w = new Float32Array(FRAME_SAMPLES);
        w.set(samples.subarray(s, s + FRAME_SAMPLES));
        windows.push({ w, db: toDb(rms(w)) });
      }
      const loudest = Math.max(...windows.map((x) => x.db));
      if (loudest < -60) throw new Error('That recording was almost silent. Move closer to the sound and try again.');
      const templates = [];
      for (const { w, db } of windows) {
        if (db > loudest - 25) templates.push((await classifier.classify(w)).embedding);
      }
      return templates;
    }

    add({ name, badge, severity, threshold, templates }) {
      const sound = {
        id: `personal-${Date.now().toString(36)}`, name, badge, severity, threshold, templates,
        created: new Date().toISOString()
      };
      this.sounds.push(sound);
      return sound;
    }
    remove(id) { this.sounds = this.sounds.filter((s) => s.id !== id); }

    match(embedding) {
      return this.sounds.map((sound) => ({
        sound, similarity: Math.max(...sound.templates.map((t) => cosineSimilarity(t, embedding)))
      }));
    }
  }

  /* -------------------------------------------------- noise dosimetry */

  const NOISE_LIMITS = {
    elevated: 80,    // WHO-ITU H.870 adult reference level (40 h per week)
    hazardous: 85    // OSHA 29 CFR 1910.95 action level (8 h TWA)
  };
  /** OSHA permissible hours: 90 dBA criterion, 5 dB exchange rate. */
  const oshaHours = (dba) => 8 / 2 ** ((dba - 90) / 5);
  /** WHO-ITU H.870 weekly allowance: 80 dBA for 40 h, 3 dB exchange rate. */
  const whoWeeklyHours = (dba) => 40 / 2 ** ((dba - 80) / 3);

  /**
   * Block-based A-weighted level meter. Weighting is applied in the frequency
   * domain and integrated with Parseval's theorem. Estimated SPL is
   * dBFS(A) + calibration, so absolute accuracy depends on calibration.
   */
  class NoiseDosimeter {
    constructor(sampleRate = SAMPLE_RATE, calibration = 110) {
      this.calibration = calibration;
      this.configure(sampleRate);
      this.reset();
    }

    configure(sampleRate) {
      if (this.sampleRate === sampleRate) return;
      this.sampleRate = sampleRate;
      const n = this.size = 2 ** Math.round(Math.log2(sampleRate * 0.128));
      this.blockSeconds = n / sampleRate;
      this.fft = new FFT(n);
      this.window = Float64Array.from({ length: n }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n));
      this.windowPower = this.window.reduce((a, w) => a + w * w, 0);
      this.weights = Float64Array.from({ length: n / 2 + 1 }, (_, k) =>
        k === 0 ? 0 : 10 ** (aWeightingDb((k * sampleRate) / n) / 10));
      this.re = new Float64Array(n);
      this.im = new Float64Array(n);
      this.buffer = new Float32Array(n);
      this.fill = 0;
    }

    reset() {
      this.history = [];           // last 60 s of { seconds, dbfsA, power }
      this.peakDbfs = -Infinity;
      this.oshaDose = 0; this.whoDose = 0; this.exposureSeconds = 0;
      this.dbfs = -120; this.dbfsA = -120; this.fill = 0;
    }

    /** Clears levels but keeps accumulated dose, for use when the source changes. */
    clearLevels() {
      const { oshaDose, whoDose, exposureSeconds } = this;
      this.reset();
      Object.assign(this, { oshaDose, whoDose, exposureSeconds });
    }

    /** Dose accumulates only when `countsAsExposure` is true (live microphone). */
    push(samples, countsAsExposure) {
      for (let i = 0; i < samples.length;) {
        const n = Math.min(samples.length - i, this.size - this.fill);
        this.buffer.set(samples.subarray(i, i + n), this.fill);
        this.fill += n; i += n;
        if (this.fill === this.size) { this.fill = 0; this.measure(countsAsExposure); }
      }
    }

    measure(countsAsExposure) {
      const n = this.size;
      let peak = 0, square = 0;
      for (let i = 0; i < n; i++) {
        const x = this.buffer[i];
        peak = Math.max(peak, Math.abs(x));
        square += x * x;
        this.re[i] = x * this.window[i];
        this.im[i] = 0;
      }
      this.fft.transform(this.re, this.im);
      let weighted = 0;
      for (let k = 1; k <= n / 2; k++) {
        const p = this.re[k] ** 2 + this.im[k] ** 2;
        weighted += (k === n / 2 ? 1 : 2) * p * this.weights[k];
      }
      const power = weighted / (n * this.windowPower);
      this.dbfs = toDb(Math.sqrt(square / n));
      this.dbfsA = toDb(Math.sqrt(power));
      this.peakDbfs = Math.max(this.peakDbfs, 20 * Math.log10(Math.max(peak, 1e-7)));
      this.history.push({ dbfsA: this.dbfsA, power });
      const limit = Math.round(60 / this.blockSeconds);
      if (this.history.length > limit) this.history.splice(0, this.history.length - limit);

      if (countsAsExposure) {
        const dba = this.dbfsA + this.calibration;
        const hours = this.blockSeconds / 3600;
        this.exposureSeconds += this.blockSeconds;
        if (dba >= 80) this.oshaDose += (100 * hours) / oshaHours(dba);
        this.whoDose += (100 * hours) / whoWeeklyHours(dba);
      }
    }

    /** Energy-average level over the last `seconds`. */
    leq(seconds) {
      const recent = this.history.slice(-Math.max(1, Math.round(seconds / this.blockSeconds)));
      if (!recent.length) return null;
      const mean = recent.reduce((a, b) => a + b.power, 0) / recent.length;
      return toDb(Math.sqrt(mean)) + this.calibration;
    }

    read() {
      if (!this.history.length) return null;
      const sorted = this.history.map((h) => h.dbfsA).sort((a, b) => a - b);
      const dba = this.leq(1);
      const slow = this.leq(3);
      const status = slow >= NOISE_LIMITS.hazardous ? 'hazardous' : slow >= NOISE_LIMITS.elevated ? 'elevated' : 'safe';
      return {
        dbfs: this.dbfs,
        dba, slow, status,
        laeq60: this.leq(60),
        // L90: the level exceeded 90% of the time over the last minute.
        floor: sorted[Math.floor(sorted.length * 0.1)] + this.calibration,
        peak: this.peakDbfs + this.calibration,
        oshaHours: oshaHours(slow), whoWeeklyHours: whoWeeklyHours(slow),
        oshaDose: this.oshaDose, whoDose: this.whoDose, exposureSeconds: this.exposureSeconds
      };
    }
  }

  /* --------------------------------------------------- Web Audio synths */

  function noiseBuffer(ctx, seconds, pink) {
    const buffer = ctx.createBuffer(1, Math.ceil(ctx.sampleRate * seconds), ctx.sampleRate);
    const d = buffer.getChannelData(0);
    let b0 = 0, b1 = 0, b2 = 0;
    for (let i = 0; i < d.length; i++) {
      const w = Math.random() * 2 - 1;
      if (pink) {                                  // Paul Kellet's economy filter
        b0 = 0.99765 * b0 + w * 0.0990460;
        b1 = 0.96300 * b1 + w * 0.2965164;
        b2 = 0.57000 * b2 + w * 1.0526913;
        d[i] = (b0 + b1 + b2 + w * 0.1848) * 0.12;
      } else d[i] = w * 0.35;
    }
    return buffer;
  }

  /** Small helper that remembers every node it starts, so a sound can be stopped at once. */
  class Patch {
    constructor(ctx, out) {
      this.ctx = ctx; this.t0 = ctx.currentTime + 0.03; this.nodes = [];
      this.out = ctx.createGain();
      this.out.connect(out);
    }
    osc(type, freq, dest, from = 0, to = 8) {
      const o = this.ctx.createOscillator();
      o.type = type; o.frequency.value = freq;
      o.connect(dest); o.start(this.t0 + from); o.stop(this.t0 + to);
      this.nodes.push(o);
      return o;
    }
    noise(dest, from = 0, to = 8, pink = false) {
      const s = this.ctx.createBufferSource();
      s.buffer = noiseBuffer(this.ctx, Math.min(4, to - from + 0.05), pink);
      s.loop = true; s.connect(dest); s.start(this.t0 + from); s.stop(this.t0 + to);
      this.nodes.push(s);
    }
    buffer(buffer, dest, at) {
      const s = this.ctx.createBufferSource();
      s.buffer = buffer; s.connect(dest); s.start(this.t0 + at);
      this.nodes.push(s);
    }
    /** A dry path plus a diffuse reverb tail; returns the node to feed. */
    room(seconds, wet) {
      const ir = this.ctx.createBuffer(1, Math.ceil(this.ctx.sampleRate * seconds), this.ctx.sampleRate);
      const d = ir.getChannelData(0);
      for (let i = 64; i < d.length; i++) d[i] = (Math.random() * 2 - 1) * 10 ** ((-3 * i) / d.length);
      const reverb = this.ctx.createConvolver();
      reverb.buffer = ir;
      reverb.connect(this.gain(wet));
      const input = this.gain(0.7);
      input.connect(reverb);
      return input;
    }
    gain(value, dest = this.out) {
      const g = this.ctx.createGain(); g.gain.value = value; g.connect(dest); return g;
    }
    filter(type, freq, q, dest = this.out) {
      const f = this.ctx.createBiquadFilter();
      f.type = type; f.frequency.value = freq; f.Q.value = q; f.connect(dest); return f;
    }
    gate(param, on, off, level) {
      param.setTargetAtTime(level, this.t0 + on, 0.004);
      param.setTargetAtTime(0, this.t0 + off, 0.008);
    }
    decay(param, at, level, tau) {
      param.setValueAtTime(0.00001, this.t0 + at);
      param.linearRampToValueAtTime(level, this.t0 + at + 0.003);
      param.setTargetAtTime(0, this.t0 + at + 0.003, tau);
    }
    stop() {
      this.nodes.forEach((n) => { try { n.stop(); } catch (_) { /* already stopped */ } });
      this.out.disconnect();
    }
  }

  /** Glass break-up: each fragment is a contact click plus a few damped plate modes. */
  function fragments(ctx, count) {
    const sr = ctx.sampleRate;
    const buffer = ctx.createBuffer(1, Math.ceil(sr * 2), sr);
    const x = buffer.getChannelData(0);
    for (let i = 0; i < count; i++) {
      const delay = -Math.log(1 - Math.random()) * 0.34;
      if (delay > 1.7) continue;
      const amp = (0.15 + Math.random() * 0.65) * Math.exp(-delay / 0.5);
      const start = Math.floor(delay * sr), click = Math.round(sr * 0.003);
      for (let k = 0; k < click; k++) x[start + k] += 2.23 * amp * (Math.random() * 2 - 1) * (1 - k / click);
      if (i % 3) continue;                         // only some fragments ring audibly
      const f = 1700 + Math.random() * 5100, tau = 0.004 + Math.random() * 0.018;
      const length = Math.min(x.length - start, Math.ceil(tau * 6 * sr));
      for (const [ratio, level] of [[1, 1], [1.47, 0.6], [2.09, 0.45]]) {
        if (f * ratio > 7600) continue;
        const w = (2 * Math.PI * f * ratio) / sr;
        for (let k = 0; k < length; k++) x[start + k] += amp * level * Math.sin(w * k) * Math.exp(-k / (tau * sr));
      }
    }
    return buffer;
  }

  const LAB_SOUNDS = [
    { id: 'siren', name: 'Emergency siren', detail: 'Sawtooth wail, 650 to 1,450 Hz', build(p) {
      const body = p.filter('bandpass', 1500, 0.6, p.gain(0.5));
      const a = p.osc('sawtooth', 1050, body);
      const lfo = p.gain(400, a.frequency);
      p.osc('sine', 0.35, lfo);
    } },
    { id: 'smoke', name: 'Smoke alarm', detail: '3.2 kHz temporal-3 pulses', build(p) {
      const g = p.gain(0);
      p.osc('sine', 3200, g);
      p.osc('sine', 6400, p.gain(0.2, g));
      for (const c of [0, 4]) for (let k = 0; k < 3; k++) p.gate(g.gain, c + k, c + k + 0.5, 0.45);
    } },
    { id: 'horn', name: 'Car horn', detail: '415 + 508 Hz dual tone', build(p) {
      const g = p.gain(0, p.filter('peaking', 2300, 0.8));
      p.osc('sawtooth', 415, g); p.osc('sawtooth', 508, g);
      for (const [a, b] of [[0, .3], [.6, 2], [3, 3.3], [3.6, 5], [6, 7.6]]) p.gate(g.gain, a, b, 0.2);
    } },
    { id: 'doorbell', name: 'Doorbell', detail: 'Two-note ding-dong chime', build(p) {
      const partials = [[1, .4, .68], [2.594, .235, .34], [6.585, .055, .17]];     // struck metal bar
      for (const at of [0, 2.7, 5.4]) for (const [d, f] of [[0, 673], [.854, 551]]) {
        for (const [r, a, tau] of partials) {
          const g = p.gain(0);
          p.decay(g.gain, at + d, a, tau);
          p.osc('sine', f * r, g, at + d, at + d + 2.4);
        }
      }
    } },
    { id: 'phone', name: 'Telephone bell', detail: 'Two gongs, 20 Hz striker', build(p) {
      const g = p.gain(0);
      const am = p.gain(0.65, g);
      p.osc('sine', 20.3, p.gain(0.35, am.gain));
      for (const [f, a] of [[1189, .35], [1626, .35], [3353, .136], [4586, .136]]) p.osc('sine', f, p.gain(a, am));
      for (const c of [0, 3, 6]) p.gate(g.gain, c, c + 1.9, 0.5);
    } },
    { id: 'glass', name: 'Glass shatter', detail: 'Noise crack, 114 fragments, room echo', build(p) {
      const room = p.room(0.78, 0.093);
      for (const [at, size] of [[.2, 1], [.85, .7], [3, .95], [3.6, .65], [5.6, .9], [6.2, .65]]) {
        const crack = p.gain(0, p.filter('highpass', 2350, 0.7, room));
        p.decay(crack.gain, at, size, 0.015);
        p.noise(crack, at, at + 0.2);
        const thump = p.gain(0, room);
        p.decay(thump.gain, at, 0.12 * size, 0.03);
        p.osc('sine', 170, thump, at, at + 0.3);
        p.buffer(fragments(p.ctx, 114), p.gain(0.348 * size, room), at);
      }
    } },
    { id: 'pink', name: 'Pink noise', detail: 'Sounds like a waterfall', build(p) { p.noise(p.gain(0.7), 0, 8, true); } },
    { id: 'tone', name: '1 kHz tone', detail: '−20 dBFS, for calibration', build(p) { p.osc('sine', 1000, p.gain(0.1)); } },
    { id: 'sweep', name: 'Sine sweep', detail: '100 Hz to 7 kHz, logarithmic', build(p) {
      const o = p.osc('sine', 100, p.gain(0.3));
      o.frequency.setValueAtTime(100, p.t0);
      o.frequency.exponentialRampToValueAtTime(7000, p.t0 + 8);
    } }
  ];
  const LAB_SECONDS = 8;

  /** Render a lab sound to 16 kHz samples without playing it. Useful for testing patches. */
  async function renderLabSound(sound, seconds = LAB_SECONDS) {
    const Offline = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    const ctx = new Offline(1, seconds * SAMPLE_RATE, SAMPLE_RATE);
    sound.build(new Patch(ctx, ctx.destination));
    return (await ctx.startRendering()).getChannelData(0);
  }

  /* ------------------------------------------------------- audio engine */

  /** Decode any browser-supported audio file to a mono 16 kHz AudioBuffer. */
  async function decodeToMono16k(arrayBuffer) {
    const Offline = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    const ctx = new Offline(1, 1, SAMPLE_RATE);      // decodeAudioData resamples to the context rate
    let decoded;
    try { decoded = await ctx.decodeAudioData(arrayBuffer); }
    catch (_) { throw new Error('This file could not be decoded. Try a WAV or MP3 file.'); }
    const mono = new Float32Array(decoded.length);
    for (let c = 0; c < decoded.numberOfChannels; c++) {
      const d = decoded.getChannelData(c);
      for (let i = 0; i < d.length; i++) mono[i] += d[i] / decoded.numberOfChannels;
    }
    const samples = decoded.sampleRate === SAMPLE_RATE ? mono : resample(mono, decoded.sampleRate, SAMPLE_RATE);
    const buffer = ctx.createBuffer(1, samples.length, SAMPLE_RATE);
    buffer.copyToChannel(samples, 0);
    return buffer;
  }

  const TAP_WORKLET = `
    class Tap extends AudioWorkletProcessor {
      constructor() { super(); this.buf = new Float32Array(1024); this.n = 0; }
      process(inputs) {
        const x = inputs[0][0];
        for (let i = 0; i < 128; i++) this.buf[this.n++] = x ? x[i] : 0;
        if (this.n === 1024) { this.port.postMessage(this.buf); this.n = 0; }
        return true;
      }
    }
    registerProcessor('silent-siren-tap', Tap);`;

  /**
   * Owns the audio graph:
   *   source -> bus -> analyser
   *                 -> tap -> ring buffer -> 16 kHz inference windows
   *          -> monitor -> speakers   (never for the microphone)
   * Inference is clocked by audio samples rather than by setInterval, so it
   * keeps its 500 ms cadence when the tab is in the background.
   *
   * Events: 'block' {samples}, 'window' {samples, level}, 'state', 'ended', 'miclost'
   */
  class AudioEngine extends EventTarget {
    constructor() {
      super();
      this.ctx = null;
      this.kind = null;               // 'mic' | 'clip' | 'lab' | null
      this.volume = 0.5;
      this.clip = null;
    }

    emit(type, detail) { this.dispatchEvent(new CustomEvent(type, { detail })); }
    get active() { return this.kind !== null; }
    get sampleRate() { return this.ctx ? this.ctx.sampleRate : SAMPLE_RATE; }

    async open(nativeRate = false) {
      if (this.ctx && this.ctx.state !== 'closed') { await this.ctx.resume(); return; }
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) throw new Error('This browser does not support Web Audio.');
      try { this.ctx = nativeRate ? new Ctx() : new Ctx({ sampleRate: SAMPLE_RATE }); }
      catch (_) { this.ctx = new Ctx(); }
      const ctx = this.ctx;
      this.bus = ctx.createGain();
      this.analyser = ctx.createAnalyser();
      this.analyser.fftSize = 2 ** Math.round(Math.log2(ctx.sampleRate / 16));   // about 16 Hz per bin
      this.analyser.smoothingTimeConstant = 0.5;
      this.analyser.minDecibels = -100;
      this.analyser.maxDecibels = -15;
      this.monitor = ctx.createGain();
      this.monitor.gain.value = this.volume;
      this.monitor.connect(ctx.destination);
      this.bus.connect(this.analyser);
      await this.attachTap();
      this.ring = new Float32Array(Math.ceil(ctx.sampleRate * 2.5));
      this.clearRing();
      await ctx.resume();
    }

    async attachTap() {
      const ctx = this.ctx;
      const mute = ctx.createGain();
      mute.gain.value = 0;
      mute.connect(ctx.destination);
      if (ctx.audioWorklet) {
        const url = URL.createObjectURL(new Blob([TAP_WORKLET], { type: 'text/javascript' }));
        try {
          await ctx.audioWorklet.addModule(url);
          this.tap = new AudioWorkletNode(ctx, 'silent-siren-tap', { channelCount: 1, channelCountMode: 'explicit' });
          this.tap.port.onmessage = (e) => this.receive(e.data);
        } catch (e) { console.warn('AudioWorklet unavailable, using ScriptProcessor:', e.message); }
        finally { URL.revokeObjectURL(url); }
      }
      if (!this.tap || this.tap.context !== ctx) {
        this.tap = ctx.createScriptProcessor(1024, 1, 1);
        this.tap.onaudioprocess = (e) => this.receive(e.inputBuffer.getChannelData(0).slice());
      }
      this.bus.connect(this.tap);
      this.tap.connect(mute);
    }

    clearRing() { this.ring.fill(0); this.head = 0; this.filled = 0; this.sinceWindow = 0; }

    receive(samples) {
      if (!this.active) return;
      const ring = this.ring;
      const first = Math.min(samples.length, ring.length - this.head);
      ring.set(samples.subarray(0, first), this.head);
      ring.set(samples.subarray(first), 0);
      this.head = (this.head + samples.length) % ring.length;
      this.filled = Math.min(ring.length, this.filled + samples.length);
      this.sinceWindow += samples.length;
      this.emit('block', { samples });

      const hop = HOP_SECONDS * this.sampleRate;
      if (this.filled >= 0.975 * this.sampleRate && this.sinceWindow >= hop) {
        this.sinceWindow = this.sinceWindow >= 2 * hop ? 0 : this.sinceWindow - hop;
        const latest = this.latest(0.975);
        const win = resample(latest, this.sampleRate, SAMPLE_RATE, FRAME_SAMPLES);
        this.emit('window', { samples: win, level: toDb(rms(win)), position: this.position });
      }
    }

    /** The most recent `seconds` of audio at the context's own rate. */
    latest(seconds) {
      const n = Math.min(this.filled, Math.round(seconds * this.sampleRate));
      const out = new Float32Array(n);
      const start = (this.head - n + this.ring.length) % this.ring.length;
      const first = Math.min(n, this.ring.length - start);
      out.set(this.ring.subarray(start, start + first));
      out.set(this.ring.subarray(0, n - first), first);
      return out;
    }

    setVolume(v) {
      this.volume = v;
      if (this.monitor) this.monitor.gain.setTargetAtTime(v, this.ctx.currentTime, 0.02);
    }

    begin(kind) {
      this.clearRing();
      this.kind = kind;
      this.emit('state', { kind });
    }

    async startMic() {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error('The microphone needs a secure page. Open Silent Siren over https or on localhost.');
      }
      const request = this.request = Symbol('mic');
      this.stop();
      this.request = request;
      const stream = await navigator.mediaDevices.getUserMedia({
        // Voice processing would suppress exactly the sounds we need to hear.
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 }
      });
      if (this.request !== request) { stream.getTracks().forEach((t) => t.stop()); return; }
      await this.open();
      let node;
      try { node = this.ctx.createMediaStreamSource(stream); }
      catch (_) {
        // Firefox cannot bridge a 48 kHz microphone into a 16 kHz context.
        await this.ctx.close();
        this.tap = null;
        await this.open(true);
        node = this.ctx.createMediaStreamSource(stream);
      }
      if (this.request !== request) { stream.getTracks().forEach((t) => t.stop()); return; }
      node.connect(this.bus);
      this.stream = stream;
      this.source = { stop: () => { node.disconnect(); stream.getTracks().forEach((t) => t.stop()); } };
      stream.getAudioTracks()[0].addEventListener('ended', () => {
        if (this.stream === stream && this.kind === 'mic') { this.stop(); this.emit('miclost'); }
      });
      this.begin('mic');
    }

    async playClip(buffer, offset = 0, loop = false) {
      this.stop();
      const request = this.request = Symbol('clip');
      await this.open();
      if (this.request !== request) return;
      const node = this.ctx.createBufferSource();
      node.buffer = buffer;
      node.loop = loop;
      node.connect(this.bus);
      node.connect(this.monitor);
      const from = clamp(offset, 0, Math.max(0, buffer.duration - 0.01));
      node.start(0, from);
      this.clip = { buffer, from, startedAt: this.ctx.currentTime, loop };
      this.source = { stop: () => { node.onended = null; node.stop(); node.disconnect(); } };
      node.onended = () => { this.stop(); this.emit('ended', { kind: 'clip' }); };
      this.begin('clip');
    }

    get position() {
      if (this.kind !== 'clip') return null;
      const t = this.clip.from + this.ctx.currentTime - this.clip.startedAt;
      return this.clip.loop ? t % this.clip.buffer.duration : Math.min(t, this.clip.buffer.duration);
    }

    async playLab(id) {
      const sound = LAB_SOUNDS.find((s) => s.id === id);
      this.stop();
      const request = this.request = Symbol('lab');
      await this.open();
      if (this.request !== request) return;
      const mix = this.ctx.createGain();
      mix.connect(this.bus);
      mix.connect(this.monitor);
      const patch = new Patch(this.ctx, mix);
      sound.build(patch);
      const timer = setTimeout(() => { this.stop(); this.emit('ended', { kind: 'lab' }); }, LAB_SECONDS * 1000 + 100);
      this.source = { stop: () => { clearTimeout(timer); patch.stop(); mix.disconnect(); } };
      this.begin('lab');
    }

    stop() {
      this.request = null;
      if (this.source) { this.source.stop(); this.source = null; }
      this.stream = null;
      const was = this.kind;
      this.kind = null;
      if (was) this.emit('state', { kind: null, was });
    }

    /** Capture the next `seconds` of whatever source is running, at 16 kHz. */
    capture(seconds, onProgress = () => {}) {
      if (!this.active) return Promise.reject(new Error('Start the microphone or play a clip first.'));
      const rate = this.sampleRate;
      const out = new Float32Array(Math.round(seconds * rate));
      let n = 0;
      return new Promise((resolve, reject) => {
        const finish = () => { this.removeEventListener('block', onBlock); this.removeEventListener('state', onState); };
        const onBlock = (e) => {
          const s = e.detail.samples.subarray(0, out.length - n);
          out.set(s, n); n += s.length;
          onProgress(n / out.length);
          if (n === out.length) { finish(); resolve(resample(out, rate, SAMPLE_RATE)); }
        };
        const onState = () => { finish(); reject(new Error('The sound stopped before two seconds were recorded. Try again.')); };
        this.addEventListener('block', onBlock);
        this.addEventListener('state', onState);
      });
    }
  }

  window.SilentSiren = {
    SAMPLE_RATE, FRAME_SAMPLES, HOP_SECONDS, NUM_CLASSES, EMBEDDING_SIZE, NOISE_LIMITS, LAB_SOUNDS,
    clamp, rms, toDb, FFT, aWeightingDb, resample, cosineSimilarity, topK, oshaHours, whoWeeklyHours,
    loadClassMap, YamnetClassifier, BackgroundFilter, FaintSounds, SettledRanking, TemporalSmoother, HysteresisDetector, LoudnessTrend, PersonalSoundBank,
    NoiseDosimeter, decodeToMono16k, renderLabSound, AudioEngine
  };
})();
