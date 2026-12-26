// Kaldi-style 80-bin log-mel fbank, 16 kHz, 25 ms window / 10 ms shift,
// povey window, pre-emphasis 0.97, DC removal. This exact front end was
// verified against the ZIPA q4 model on sherpa-onnx test wavs (English
// decoded phoneme-perfect) before being ported here.
export function resampleTo16k(samples: Float32Array, fromRate: number): Float32Array {
  if (fromRate === 16000) return samples;
  const ratio = fromRate / 16000;
  const out = new Float32Array(Math.floor(samples.length / ratio));
  for (let i = 0; i < out.length; i++) {
    const pos = i * ratio;
    const lo = Math.floor(pos);
    const hi = Math.min(lo + 1, samples.length - 1);
    out[i] = samples[lo] + (samples[hi] - samples[lo]) * (pos - lo);
  }
  return out;
}

const FRAME = 400;
const SHIFT = 160;
const FFT = 512;
const BINS = 80;

// Iterative radix-2 FFT, in place on real/imag arrays.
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
  const low = mel(20);
  const high = mel(8000);
  const bins: number[] = [];
  for (let i = 0; i < BINS + 2; i++) {
    const m = low + ((high - low) * i) / (BINS + 1);
    const freq = 700 * (Math.exp(m / 1127) - 1);
    bins.push(Math.floor((freq / 16000) * FFT));
  }
  melFilters = [];
  for (let i = 0; i < BINS; i++) {
    const fb = new Float32Array(FFT / 2 + 1);
    const [a, b, c] = [bins[i], bins[i + 1], bins[i + 2]];
    for (let j = a; j < b; j++) fb[j] = (j - a) / Math.max(b - a, 1);
    for (let j = b; j < c; j++) fb[j] = (c - j) / Math.max(c - b, 1);
    melFilters.push(fb);
  }
  return melFilters;
}

const povey = (() => {
  const w = new Float64Array(FRAME);
  for (let i = 0; i < FRAME; i++) {
    w[i] = Math.pow(0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (FRAME - 1)), 0.85);
  }
  return w;
})();

// Returns [frames, features] with features row-major frames x 80.
export function computeFbank(samples16k: Float32Array): { frames: number; features: Float32Array } {
  const x = samples16k;
  if (x.length < FRAME) return { frames: 0, features: new Float32Array(0) };
  const frames = 1 + Math.floor((x.length - FRAME) / SHIFT);
  const features = new Float32Array(frames * BINS);
  const filters = getMelFilters();
  const frame = new Float64Array(FRAME);
  for (let t = 0; t < frames; t++) {
    const start = t * SHIFT;
    let mean = 0;
    for (let i = 0; i < FRAME; i++) mean += x[start + i] * 32768;
    mean /= FRAME;
    for (let i = 0; i < FRAME; i++) frame[i] = x[start + i] * 32768 - mean;
    for (let i = FRAME - 1; i > 0; i--) frame[i] -= 0.97 * frame[i - 1];
    frame[0] *= 0.03;
    const re = new Float64Array(FFT);
    const im = new Float64Array(FFT);
    for (let i = 0; i < FRAME; i++) re[i] = frame[i] * povey[i];
    fft(re, im);
    const power = new Float64Array(FFT / 2 + 1);
    for (let i = 0; i <= FFT / 2; i++) power[i] = re[i] * re[i] + im[i] * im[i];
    for (let b = 0; b < BINS; b++) {
      const fb = filters[b];
      let e = 0;
      for (let i = 0; i <= FFT / 2; i++) if (fb[i] !== 0) e += power[i] * fb[i];
      features[t * BINS + b] = Math.log(Math.max(e, 1e-10));
    }
  }
  return { frames, features };
}
