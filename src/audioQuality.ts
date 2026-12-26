// Audio quality pipeline: clean the incoming sound BEFORE analysis.
// Tiago's hypothesis (2026-12-26): it's not the ruler, it's the sound
// entering — capture/environment. So: high-pass rumble, energy VAD trim,
// spectral subtraction using the silence segment as noise profile,
// gentle noise gate, peak normalize, and an honest quality verdict.
// If quality is bad, the tutor asks for a retry instead of grading
// garbage. All local, no cost, voice never leaves the phone.

export type AudioQuality = {
  snrDb: number;
  peak: number;
  clippingPct: number;
  speechRms: number;
  noiseRms: number;
  verdict: 'clear' | 'too quiet' | 'noisy room' | 'clipping';
  bad: boolean;
};

export type CleanResult = {
  samples: Float32Array; // cleaned, trimmed, 16 kHz mono
  trimmedSeconds: number;
  originalSeconds: number;
  quality: AudioQuality;
};

const SR = 16000;
const FRAME = 160; // 10 ms

function frameRms(x: Float32Array): Float32Array {
  const n = Math.floor(x.length / FRAME);
  const rms = new Float32Array(n);
  for (let f = 0; f < n; f++) {
    let sum = 0;
    for (let i = 0; i < FRAME; i++) {
      const v = x[f * FRAME + i];
      sum += v * v;
    }
    rms[f] = Math.sqrt(sum / FRAME);
  }
  return rms;
}

function percentile(sorted: Float32Array, p: number): number {
  if (!sorted.length) return 0;
  return sorted[Math.min(sorted.length - 1, Math.floor(p * sorted.length))];
}

// One-pole high-pass ~70 Hz: kills rumble/handling noise below voice.
function highPass(x: Float32Array): Float32Array {
  const out = new Float32Array(x.length);
  const alpha = 0.972; // fc ≈ 70 Hz at 16 kHz
  let prevIn = 0;
  let prevOut = 0;
  for (let i = 0; i < x.length; i++) {
    const y = alpha * (prevOut + x[i] - prevIn);
    out[i] = y;
    prevIn = x[i];
    prevOut = y;
  }
  return out;
}

// --- Spectral subtraction (STFT 512 / hop 160, Hann) ---
const FFT = 512;
const HOP = 160;

function fft(re: Float64Array, im: Float64Array, inverse: boolean) {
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
    const ang = ((inverse ? 2 : -2) * Math.PI) / len;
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
  if (inverse) {
    for (let i = 0; i < n; i++) {
      re[i] /= n;
      im[i] /= n;
    }
  }
}

function spectralSubtract(x: Float32Array, noiseMag: Float64Array): Float32Array {
  const win = new Float64Array(FFT);
  for (let i = 0; i < FFT; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (FFT - 1));
  const out = new Float32Array(x.length + FFT);
  const norm = new Float32Array(x.length + FFT);
  const alpha = 0.6; // subtraction factor (1.0 created artifacts in validation)
  const beta = 0.05; // spectral floor (musical-noise guard)
  for (let start = 0; start + FFT <= x.length + HOP; start += HOP) {
    const re = new Float64Array(FFT);
    const im = new Float64Array(FFT);
    for (let i = 0; i < FFT; i++) {
      const v = start + i < x.length ? x[start + i] : 0;
      re[i] = v * win[i];
    }
    fft(re, im, false);
    for (let k = 0; k < FFT; k++) {
      const bin = k <= FFT / 2 ? k : FFT - k;
      const mag = Math.hypot(re[k], im[k]);
      if (mag > 0) {
        const clean = Math.max(mag - alpha * noiseMag[bin], beta * mag);
        const g = clean / mag;
        re[k] *= g;
        im[k] *= g;
      }
    }
    fft(re, im, true);
    for (let i = 0; i < FFT; i++) {
      out[start + i] += re[i] * win[i];
      norm[start + i] += win[i] * win[i];
    }
  }
  const result = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) {
    result[i] = norm[i] > 1e-6 ? out[i] / norm[i] : 0;
  }
  return result;
}

function noiseProfile(x: Float32Array, speech: boolean[]): Float64Array {
  // Mean magnitude spectrum of non-speech frames; falls back to the
  // quietest 20% of frames when VAD found speech everywhere.
  const win = new Float64Array(FFT);
  for (let i = 0; i < FFT; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (FFT - 1));
  const mag = new Float64Array(FFT / 2 + 1);
  let count = 0;
  const addFrame = (start: number) => {
    const re = new Float64Array(FFT);
    const im = new Float64Array(FFT);
    for (let i = 0; i < FFT; i++) re[i] = (start + i < x.length ? x[start + i] : 0) * win[i];
    fft(re, im, false);
    for (let k = 0; k <= FFT / 2; k++) mag[k] += Math.hypot(re[k], im[k]);
    count++;
  };
  for (let start = 0; start + FFT <= x.length; start += HOP) {
    const f = Math.floor(start / FRAME);
    if (!speech[f] && !speech[f + 1]) addFrame(start);
  }
  if (count === 0) {
    const rms = frameRms(x);
    const order = Array.from(rms.keys()).sort((a, b) => rms[a] - rms[b]);
    for (const f of order.slice(0, Math.max(1, Math.floor(order.length * 0.2)))) {
      addFrame(Math.min(f * FRAME, Math.max(0, x.length - FFT)));
    }
  }
  for (let k = 0; k < mag.length; k++) mag[k] /= Math.max(count, 1);
  return mag;
}

export function cleanAudio(input: Float32Array): CleanResult {
  const originalSeconds = input.length / SR;
  let peak = 0;
  let clipped = 0;
  for (let i = 0; i < input.length; i++) {
    const a = Math.abs(input[i]);
    if (a > peak) peak = a;
    if (a > 0.98) clipped++;
  }
  const clippingPct = input.length ? (clipped / input.length) * 100 : 0;

  const hp = highPass(input);
  const rms = frameRms(hp);
  const sorted = Float32Array.from(rms).sort();
  const noiseRms = Math.max(percentile(sorted, 0.2), 1e-6);
  const peakRms = percentile(sorted, 0.98);
  // VAD: speech frames well above noise floor and a fraction of peak.
  const thresh = Math.max(noiseRms * 2, peakRms * 0.03, 0.003);
  const speech: boolean[] = Array.from(rms, (r) => r > thresh);
  // Fill gaps shorter than 300 ms inside speech (stop consonants and
  // quiet syllables must not split the word), then expand each speech
  // region by 100 ms so soft onsets (s, θ, w) are not eaten by trim.
  let gap = 0;
  for (let f = 0; f < speech.length; f++) {
    if (!speech[f]) {
      gap++;
    } else {
      if (gap > 0 && gap <= 30) for (let g = f - gap; g < f; g++) speech[g] = true;
      gap = 0;
    }
  }
  const expanded = speech.slice();
  speech.forEach((s, f) => {
    if (s) for (let g = Math.max(0, f - 10); g <= Math.min(speech.length - 1, f + 10); g++) expanded[g] = true;
  });
  for (let f = 0; f < speech.length; f++) speech[f] = expanded[f];
  const firstSpeech = speech.indexOf(true);
  const lastSpeech = speech.lastIndexOf(true);
  let speechSum = 0;
  let speechCount = 0;
  speech.forEach((s, f) => {
    if (s) {
      speechSum += rms[f] * rms[f];
      speechCount++;
    }
  });
  const speechRms = speechCount ? Math.sqrt(speechSum / speechCount) : 0;
  const snrDb = speechRms > 0 ? 20 * Math.log10(speechRms / noiseRms) : 0;

  const verdict: AudioQuality['verdict'] =
    clippingPct > 2 ? 'clipping' : peak < 0.01 ? 'too quiet' : snrDb < 8 ? 'noisy room' : 'clear';
  // Only refuse to grade truly unusable audio; borderline still grades
  // but the verdict is shown so Tiago sees the environment's effect.
  const bad = peak < 0.005 || snrDb < 3 || clippingPct > 5 || firstSpeech < 0;
  const quality: AudioQuality = {
    snrDb,
    peak,
    clippingPct,
    speechRms,
    noiseRms,
    verdict,
    bad,
  };

  if (firstSpeech < 0) {
    return { samples: hp, trimmedSeconds: originalSeconds, originalSeconds, quality };
  }

  // Clean: spectral subtraction with silence noise profile, then a
  // gentle gate on non-speech frames, then VAD trim (80 ms context).
  let cleaned = spectralSubtract(hp, noiseProfile(hp, speech));
  const crms = frameRms(cleaned);
  let gain = 1;
  for (let f = 0; f < crms.length; f++) {
    const target = speech[f]
      ? 1
      : Math.min(1, Math.max(0.08, (crms[f] - noiseRms * 1.5) / Math.max(crms[f], 1e-6)));
    gain += (target - gain) * 0.35; // smooth, no pumping clicks
    for (let i = 0; i < FRAME; i++) cleaned[f * FRAME + i] *= gain;
  }
  const pad = Math.floor(0.08 * SR);
  const start = Math.max(0, firstSpeech * FRAME - pad);
  const end = Math.min(cleaned.length, (lastSpeech + 1) * FRAME + pad);
  cleaned = cleaned.slice(start, end);

  // Peak normalize for the recognizer.
  let cpeak = 0;
  for (let i = 0; i < cleaned.length; i++) cpeak = Math.max(cpeak, Math.abs(cleaned[i]));
  if (cpeak > 0) {
    const g = 0.9 / cpeak;
    for (let i = 0; i < cleaned.length; i++) cleaned[i] *= g;
  }
  return {
    samples: cleaned,
    trimmedSeconds: cleaned.length / SR,
    originalSeconds,
    quality,
  };
}
