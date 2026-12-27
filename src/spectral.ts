// Spectral identity evidence (Tiago, 2026-12-27): compare the whole
// word's frequency drawing against a native reference recording of
// the same word — hertz against hertz — BEFORE phoneme credit.
// Two analyses, in his order: (1) whole word: is this the word that
// was asked? (2) phoneme by phoneme, only if (1) passes. Saying
// "truco" for think is nothing against nothing; the tutor must say
// "I didn't understand, say it again", not grade phonemes.
//
// Method (spectral exercise 2026-12-27): log-mel 40 bands
// (80-7600 Hz), 25 ms window / 10 ms shift, CMVN per recording
// (removes volume/channel — mandatory, raw spectrum did not
// separate), temporal delta appended, DTW distance per step
// against the native reference embedding. References are generated
// at the factory (scripts/generate-references.mjs) from native
// recordings and bundled as quantized embeddings in
// src/referenceEmbeddings.ts — scalable word by word; words without
// a reference fall back to the sequence-identity features alone.
// Honest limit: one native voice per word, so distance also carries
// timbre/microphone. It is identity evidence, never the grade.
import { REFERENCE_EMBEDDINGS } from './referenceEmbeddings';

export const SPECTRAL_BANDS = 40;
export const SPECTRAL_DIM = SPECTRAL_BANDS * 2; // static + delta

const FRAME = 400; // 25 ms at 16 kHz
const SHIFT = 160; // 10 ms
const FFT = 512;

function fft(re: Float64Array, im: Float64Array) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wr = Math.cos(ang);
    const wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cwr = 1;
      let cwi = 0;
      for (let k = 0; k < len / 2; k++) {
        const ur = re[i + k];
        const ui = im[i + k];
        const vr = re[i + k + len / 2] * cwr - im[i + k + len / 2] * cwi;
        const vi = re[i + k + len / 2] * cwi + im[i + k + len / 2] * cwr;
        re[i + k] = ur + vr;
        im[i + k] = ui + vi;
        re[i + k + len / 2] = ur - vr;
        im[i + k + len / 2] = ui - vi;
        const nwr = cwr * wr - cwi * wi;
        cwi = cwr * wi + cwi * wr;
        cwr = nwr;
      }
    }
  }
}

let melFilters: Float32Array[] | null = null;
function getMelFilters(): Float32Array[] {
  if (melFilters) return melFilters;
  const mel = (f: number) => 1127 * Math.log(1 + f / 700);
  const low = mel(80);
  const high = mel(7600);
  const bins: number[] = [];
  for (let i = 0; i < SPECTRAL_BANDS + 2; i++) {
    const m = low + ((high - low) * i) / (SPECTRAL_BANDS + 1);
    const freq = 700 * (Math.exp(m / 1127) - 1);
    bins.push(Math.floor((freq / 16000) * FFT));
  }
  melFilters = [];
  for (let i = 0; i < SPECTRAL_BANDS; i++) {
    const fb = new Float32Array(FFT / 2 + 1);
    const [a, b, c] = [bins[i], bins[i + 1], bins[i + 2]];
    for (let j = a; j < b; j++) fb[j] = (j - a) / Math.max(b - a, 1);
    for (let j = b; j < c; j++) fb[j] = (c - j) / Math.max(c - b, 1);
    melFilters.push(fb);
  }
  return melFilters;
}

const hann = (() => {
  const w = new Float64Array(FRAME);
  for (let i = 0; i < FRAME; i++) w[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (FRAME - 1));
  return w;
})();

// Log-mel + delta features, CMVN-normalized per band. Returns
// row-major [frames x SPECTRAL_DIM]. Same function runs in the app
// (learner segment) and at the factory (native reference), so both
// sides of the comparison are drawn with the same ruler.
export function spectralFeatures(samples16k: Float32Array): {
  frames: number;
  features: Float32Array;
} {
  const x = samples16k;
  if (x.length < FRAME) return { frames: 0, features: new Float32Array(0) };
  const frames = 1 + Math.floor((x.length - FRAME) / SHIFT);
  const statik = new Float32Array(frames * SPECTRAL_BANDS);
  const filters = getMelFilters();
  // Pre-emphasis, same as the exercise prototype.
  const pre = new Float64Array(x.length);
  pre[0] = x[0];
  for (let i = 1; i < x.length; i++) pre[i] = x[i] - 0.97 * x[i - 1];
  const re = new Float64Array(FFT);
  const im = new Float64Array(FFT);
  for (let t = 0; t < frames; t++) {
    re.fill(0);
    im.fill(0);
    const start = t * SHIFT;
    for (let i = 0; i < FRAME; i++) re[i] = pre[start + i] * hann[i];
    fft(re, im);
    for (let b = 0; b < SPECTRAL_BANDS; b++) {
      const fb = filters[b];
      let e = 0;
      for (let i = 0; i <= FFT / 2; i++) {
        if (fb[i] !== 0) e += (re[i] * re[i] + im[i] * im[i]) * fb[i];
      }
      statik[t * SPECTRAL_BANDS + b] = Math.log(Math.max(e, 1e-10));
    }
  }
  // CMVN per band: removes volume/channel. Without it the exercise
  // showed correct and wrong overlapping completely.
  for (let b = 0; b < SPECTRAL_BANDS; b++) {
    let mean = 0;
    for (let t = 0; t < frames; t++) mean += statik[t * SPECTRAL_BANDS + b];
    mean /= frames;
    let varSum = 0;
    for (let t = 0; t < frames; t++) {
      const d = statik[t * SPECTRAL_BANDS + b] - mean;
      varSum += d * d;
    }
    const std = Math.sqrt(varSum / frames) + 1e-8;
    for (let t = 0; t < frames; t++) {
      statik[t * SPECTRAL_BANDS + b] = (statik[t * SPECTRAL_BANDS + b] - mean) / std;
    }
  }
  const features = new Float32Array(frames * SPECTRAL_DIM);
  for (let t = 0; t < frames; t++) {
    for (let b = 0; b < SPECTRAL_BANDS; b++) {
      features[t * SPECTRAL_DIM + b] = statik[t * SPECTRAL_BANDS + b];
      features[t * SPECTRAL_DIM + SPECTRAL_BANDS + b] =
        t === 0
          ? 0
          : statik[t * SPECTRAL_BANDS + b] - statik[(t - 1) * SPECTRAL_BANDS + b];
    }
  }
  return { frames, features };
}

// DTW distance per step between two feature sequences. Frame cost is
// euclidean / sqrt(dim), so the scale is comparable across dims.
export function dtwDistance(
  a: { frames: number; features: Float32Array },
  b: { frames: number; features: Float32Array },
): number {
  const n = a.frames;
  const m = b.frames;
  if (!n || !m) return Infinity;
  const dim = SPECTRAL_DIM;
  const cost = (i: number, j: number): number => {
    let s = 0;
    const ao = i * dim;
    const bo = j * dim;
    for (let d = 0; d < dim; d++) {
      const diff = a.features[ao + d] - b.features[bo + d];
      s += diff * diff;
    }
    return Math.sqrt(s / dim);
  };
  // Two-row DP; step count of the optimal path tracked alongside so
  // the distance is per step, not per frame pair.
  let prevD = new Float64Array(m + 1).fill(Infinity);
  let prevS = new Int32Array(m + 1);
  prevD[0] = 0;
  for (let i = 1; i <= n; i++) {
    const curD = new Float64Array(m + 1).fill(Infinity);
    const curS = new Int32Array(m + 1);
    for (let j = 1; j <= m; j++) {
      let best = prevD[j - 1];
      let steps = prevS[j - 1];
      if (prevD[j] < best) {
        best = prevD[j];
        steps = prevS[j];
      }
      if (curD[j - 1] < best) {
        best = curD[j - 1];
        steps = curS[j - 1];
      }
      curD[j] = best + cost(i - 1, j - 1);
      curS[j] = steps + 1;
    }
    prevD = curD;
    prevS = curS;
  }
  return prevD[m] / Math.max(prevS[m], 1);
}

const B64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
function decodeInt8Base64(s: string): Int8Array {
  const out: number[] = [];
  let acc = 0;
  let bits = 0;
  for (const ch of s) {
    if (ch === '=') break;
    const v = B64.indexOf(ch);
    if (v < 0) continue;
    acc = (acc << 6) | v;
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push((acc >> bits) & 0xff);
    }
  }
  return Int8Array.from(out.map((v) => (v > 127 ? v - 256 : v)));
}

// Quantization used by the factory generator: int8 at scale 32
// (feature range roughly +-4 after CMVN). Keep in sync with
// scripts/generate-references.mjs.
export const REFERENCE_SCALE = 32;

const referenceCache = new Map<string, { frames: number; features: Float32Array } | null>();

export function referenceFeatures(
  wordText: string,
): { frames: number; features: Float32Array } | null {
  const key = wordText.toLowerCase();
  if (referenceCache.has(key)) return referenceCache.get(key) ?? null;
  const entry = REFERENCE_EMBEDDINGS[key];
  if (!entry) {
    referenceCache.set(key, null);
    return null;
  }
  const q = decodeInt8Base64(entry.data);
  const frames = entry.frames;
  const features = new Float32Array(frames * SPECTRAL_DIM);
  for (let i = 0; i < Math.min(q.length, features.length); i++) {
    features[i] = q[i] / REFERENCE_SCALE;
  }
  const ref = { frames, features };
  referenceCache.set(key, ref);
  return ref;
}

export function hasReference(wordText: string): boolean {
  return wordText.toLowerCase() in REFERENCE_EMBEDDINGS;
}

export function referenceCoverage(): number {
  return Object.keys(REFERENCE_EMBEDDINGS).length;
}

// Whole-word spectral distance of a learner segment (16 kHz) against
// the bundled native reference for the target word. Null when the
// word has no reference yet — identity then rests on the sequence
// features alone (fallback, never a silent pass/fail change).
export function spectralDistance(
  wordText: string,
  samples16k: Float32Array,
): number | null {
  const ref = referenceFeatures(wordText);
  if (!ref) return null;
  const mine = spectralFeatures(samples16k);
  if (!mine.frames) return null;
  return dtwDistance(mine, ref);
}

// Acoustic identity evidence beyond the posterior (gate v6,
// 2026-12-27): Tiago said "Cheetos" for sheep and passed 69 —
// ZIPA posteriors rank it like his correct sheep, but the SOUND
// differs in ways a waveform shows plainly: Cheetos ends in a
// strong fricative tail (/s/, zero-crossing rate 0.71, tail RMS
// 0.77 of whole) while sheep ends in a quiet stop (/p/, ZCR
// 0.08, RMS 0.05), and it carries extra energy nuclei after the
// main peak (second syllable). Same-language neighbors part ways
// in manner and syllable count; measure both, generically.
export type AcousticEvidence = {
  tailZcr: number; // zero-crossing rate, last 150 ms of segment
  tailRmsRel: number; // tail RMS / whole-segment RMS
  nuclei: number; // energy peaks >25% of max, >=120 ms apart
  extraNuclei: number; // strong peaks after main peak, deep valley
};

export function acousticEvidence(samples16k: Float32Array): AcousticEvidence {
  const x = samples16k;
  if (x.length < 1600) return { tailZcr: 0, tailRmsRel: 0, nuclei: 0, extraNuclei: 0 };
  const segStats = (a: number, b: number) => {
    let e = 0;
    let z = 0;
    for (let i = a; i < b; i++) {
      e += x[i] * x[i];
      if (i > a && (x[i] >= 0) !== (x[i - 1] >= 0)) z++;
    }
    return { rms: Math.sqrt(e / Math.max(b - a, 1)), zcr: z / Math.max(b - a, 1) };
  };
  const whole = segStats(0, x.length);
  const tail = segStats(Math.max(0, x.length - 2400), x.length);
  // Energy envelope nuclei: 10 ms hop RMS, 50 ms smoothing.
  const hop = 160;
  const win = 400;
  const env: number[] = [];
  for (let i = 0; i + win < x.length; i += hop) {
    let s = 0;
    for (let j = 0; j < win; j++) s += x[i + j] * x[i + j];
    env.push(Math.sqrt(s / win));
  }
  const sm = env.map((_, i) => {
    let s = 0;
    let c = 0;
    for (let k = -2; k <= 2; k++) {
      const j = i + k;
      if (j >= 0 && j < env.length) {
        s += env[j];
        c++;
      }
    }
    return s / c;
  });
  const max = Math.max(...sm, 1e-9);
  const peaks: number[] = [];
  for (let i = 1; i < sm.length - 1; i++) {
    if (sm[i] >= sm[i - 1] && sm[i] >= sm[i + 1] && sm[i] > 0.25 * max) {
      if (peaks.length && i - peaks[peaks.length - 1] < 12) {
        if (sm[i] > sm[peaks[peaks.length - 1]]) peaks[peaks.length - 1] = i;
      } else peaks.push(i);
    }
  }
  const mainIdx = peaks.reduce(
    (best, p, i) => (sm[p] > sm[peaks[best]] ? i : best),
    0,
  );
  let extraNuclei = 0;
  for (let k = mainIdx + 1; k < peaks.length; k++) {
    let valley = Infinity;
    for (let i = peaks[k - 1]; i <= peaks[k]; i++) valley = Math.min(valley, sm[i]);
    if (sm[peaks[k]] >= 0.4 * max && valley <= 0.5 * Math.min(sm[peaks[k - 1]], sm[peaks[k]]))
      extraNuclei++;
  }
  return {
    tailZcr: tail.zcr,
    tailRmsRel: whole.rms > 0 ? tail.rms / whole.rms : 0,
    nuclei: peaks.length,
    extraNuclei,
  };
}
