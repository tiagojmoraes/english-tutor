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
  cleaningApplied: boolean; // spectral subtraction ran (noisy room only)
};

export type SegmentInfo = {
  count: number; // speech islands found
  chosenSeconds: number; // chosen island/window, incl. 100 ms context
  chosenStartSeconds: number;
  expectedSeconds: number;
  expectedMs: number;
  expectedFastMs: number;
  expectedSlowMs: number;
  chosenMs: number;
  candidateSeconds: number[];
  candidateStartsSeconds: number[];
  onsetMs: number; // chosen segment onset in raw recording
  offsetMs: number; // chosen segment offset in raw recording
  candidateOnsetMs: number[];
  candidateOffsetMs: number[];
};

export type CleanResult = {
  samples: Float32Array; // cleaned chosen segment, 16 kHz mono
  // Up to 4 candidate segments (best heuristic first). When the caller
  // knows the expected word, model.ts scores each candidate with the
  // recognizer and keeps the best-matching one — talking before/after
  // the word must not destroy alignment (Tiago's 5.9 s "easy").
  candidates: Float32Array[];
  segment: SegmentInfo;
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

function frameZcr(x: Float32Array): Float32Array {
  const n = Math.floor(x.length / FRAME);
  const zcr = new Float32Array(n);
  for (let f = 0; f < n; f++) {
    let crossings = 0;
    let prev = x[f * FRAME] >= 0 ? 1 : -1;
    for (let i = 1; i < FRAME; i++) {
      const sign = x[f * FRAME + i] >= 0 ? 1 : -1;
      if (sign !== prev) crossings++;
      prev = sign;
    }
    zcr[f] = crossings / FRAME;
  }
  return zcr;
}

function percentile(sorted: Float32Array, p: number): number {
  if (!sorted.length) return 0;
  return sorted[Math.min(sorted.length - 1, Math.floor(p * sorted.length))];
}

// One-pole high-pass 100 Hz: kills rumble/handling noise below voice.
// Chat-approved denoise layer (Tiago listened, 2026-12-27): HP100 +
// noise profile from the quietest frames + spectral gain floor +
// gentle edge gate. Prototyped in chat on his session audios first,
// then transferred here; raw export stays untouched.
function highPass(x: Float32Array): Float32Array {
  const out = new Float32Array(x.length);
  const alpha = Math.exp((-2 * Math.PI * 100) / SR); // fc = 100 Hz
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

// Chat-approved denoise (clean2 in chat): STFT 1024/hop 256, noise
// magnitude = median spectrum of the quietest 20% of frames, gain
// max(1 - 1.6*noise/mag, 0.03), then a gentle edge gate from a
// 25 ms moving envelope so the road-noise head/tail fades out
// without eating the first sound.
function denoiseChat(x: Float32Array): Float32Array {
  const N = 1024;
  const H = 256;
  if (x.length < N) return x;
  const win = new Float64Array(N);
  for (let i = 0; i < N; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (N - 1));
  const starts: number[] = [];
  for (let s = 0; s + N <= x.length; s += H) starts.push(s);
  const specs: { re: Float64Array; im: Float64Array; energy: number }[] = starts.map((s) => {
    const re = new Float64Array(N);
    const im = new Float64Array(N);
    let energy = 0;
    for (let i = 0; i < N; i++) {
      re[i] = x[s + i] * win[i];
      energy += re[i] * re[i];
    }
    fft(re, im, false);
    return { re, im, energy };
  });
  const order = specs.map((_, i) => i).sort((a, b) => specs[a].energy - specs[b].energy);
  const quiet = order.slice(0, Math.max(3, Math.floor(specs.length / 5)));
  const noise = new Float64Array(N / 2 + 1);
  for (let k = 0; k <= N / 2; k++) {
    const mags = quiet
      .map((i) => Math.hypot(specs[i].re[k], specs[i].im[k]))
      .sort((a, b) => a - b);
    noise[k] = mags[Math.floor(mags.length / 2)];
  }
  const out = new Float32Array(x.length + N);
  const norm = new Float32Array(x.length + N);
  specs.forEach((sp, idx) => {
    const re = Float64Array.from(sp.re);
    const im = Float64Array.from(sp.im);
    for (let k = 0; k < N; k++) {
      const bin = k <= N / 2 ? k : N - k;
      const mag = Math.hypot(re[k], im[k]);
      if (mag > 0) {
        const gain = Math.min(1, Math.max(1 - (1.6 * noise[bin]) / mag, 0.03));
        re[k] *= gain;
        im[k] *= gain;
      }
    }
    fft(re, im, true);
    const s = starts[idx];
    for (let i = 0; i < N; i++) {
      out[s + i] += re[i] * win[i];
      norm[s + i] += win[i] * win[i];
    }
  });
  const result = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) result[i] = norm[i] > 1e-6 ? out[i] / norm[i] : 0;
  // Gentle edge gate: 400-sample moving envelope, fade below speech.
  const W = 400;
  const env = new Float32Array(x.length);
  let acc = 0;
  for (let i = 0; i < x.length; i++) {
    acc += Math.abs(result[i]);
    if (i >= W) acc -= Math.abs(result[i - W]);
    env[i] = acc / Math.min(i + 1, W);
  }
  for (let i = 0; i < x.length; i++) {
    const gate = Math.min(1, Math.max(0, (env[i] - 0.004) / 0.01));
    result[i] *= gate;
  }
  return result;
}

type Island = { startF: number; endF: number; meanRms: number; meanZcr: number };

// Adaptive endpointing (Tiago, 2026-12-27): detect where speech truly
// starts/ends instead of a fixed cut. Hysteresis VAD — onset threshold
// higher than offset — with 250 ms hangover so stop closures and soft
// tails don't end the word early, and backtracking from the onset
// trigger through low-energy fricative frames (ʃ s θ f) so the first
// sound is not eaten. His "ship" sample: ʃ onset ~0.6 s at low RMS was
// cut, only 0.34 s analyzed, ʃ and p scored as errors they never made.
function detectSpeech(
  rms: Float32Array,
  zcr: Float32Array,
  noiseRms: number,
  peakRms: number,
): { speech: boolean[]; onsetThresh: number; offsetThresh: number } {
  const onsetThresh = Math.max(noiseRms * 3.5, peakRms * 0.07, 0.004);
  const offsetThresh = Math.max(noiseRms * 1.8, peakRms * 0.022, 0.002);
  const speech = new Array(rms.length).fill(false);
  let active = false;
  let below = 0;
  let lastActive = -1;
  for (let f = 0; f < rms.length; f++) {
    if (!active) {
      if (rms[f] > onsetThresh) {
        active = true;
        below = 0;
        lastActive = f;
        // Backtrack through fricative/soft onset frames.
        let b = f;
        while (
          b > 0 &&
          f - b < 35 &&
          (rms[b - 1] > offsetThresh ||
            (zcr[b - 1] > 0.28 && rms[b - 1] > noiseRms * 1.3) ||
            // Nasal/voiced murmur (m n ŋ w l ɹ): low-energy,
            // periodic (low ZCR) frames before the vowel — Tiago's
            // "music" m scored 0 because this onset was eaten.
            (zcr[b - 1] < 0.18 && rms[b - 1] > noiseRms * 1.6))
        ) b--;
        for (let g = b; g <= f; g++) speech[g] = true;
      }
    } else if (
      rms[f] > offsetThresh ||
      (zcr[f] > 0.3 && rms[f] > noiseRms * 1.5) ||
      (zcr[f] < 0.18 && rms[f] > noiseRms * 1.8)
    ) {
      speech[f] = true;
      lastActive = f;
      below = 0;
    } else {
      below++;
      if (below > 25) {
        // 250 ms hangover elapsed: word ended at lastActive; keep a
        // 100 ms tail for final consonant release.
        for (let g = lastActive + 11; g < f; g++) speech[g] = false;
        active = false;
        below = 0;
      } else {
        speech[f] = true; // inside hangover, provisionally speech
      }
    }
  }
  return { speech, onsetThresh, offsetThresh };
}

// Expected speaking-time model (Tiago, 2026-12-27): estimate how long
// the person will take from the phoneme units themselves, per sound
// class, with a fast/slow range — never a fixed cut. Phrases scale by
// summing units plus a gap per word boundary ('|' unit or spaces in
// the unit list), so the same prior works word -> phrase.
export type ExpectedDuration = { expectedMs: number; fastMs: number; slowMs: number };

const DIPHTHONGS = new Set(['aɪ', 'aʊ', 'ɔɪ', 'eɪ', 'oʊ']);
const VOWELS = new Set(['i', 'ɪ', 'e', 'ɛ', 'æ', 'a', 'ɑ', 'ɔ', 'o', 'ʊ', 'u', 'ʌ', 'ɝ', 'ɚ']);
const FRICATIVES = new Set(['f', 'v', 'θ', 'ð', 's', 'z', 'ʃ', 'ʒ', 'h']);
const AFFRICATES = new Set(['tʃ', 'dʒ']);
const NASALS = new Set(['m', 'n', 'ŋ']);
const STOPS = new Set(['p', 'b', 't', 'd', 'k', 'ɡ', 'g']);
const APPROXIMANTS = new Set(['w', 'j', 'l', 'ɹ', 'r']);

export function estimateExpectedDuration(units: string[]): ExpectedDuration {
  let ms = 0;
  for (const u of units) {
    if (u === '|' || u === ' ') ms += 120; // word gap in a phrase
    else if (DIPHTHONGS.has(u)) ms += 170;
    else if (u === 'ə') ms += 70;
    else if (VOWELS.has(u)) ms += 115;
    else if (FRICATIVES.has(u)) ms += 135;
    else if (AFFRICATES.has(u)) ms += 155;
    else if (NASALS.has(u)) ms += 95;
    else if (STOPS.has(u)) ms += 75;
    else if (APPROXIMANTS.has(u)) ms += 85;
    else ms += 100;
  }
  if (ms <= 0) ms = 450;
  return {
    expectedMs: Math.round(ms),
    fastMs: Math.round(ms * 0.62),
    slowMs: Math.round(ms * 1.65),
  };
}

function speechIslands(speech: boolean[], rms: Float32Array, zcr: Float32Array): Island[] {
  // Fill gaps <=150 ms (stop closures inside a word) — shorter than the
  // old 300 ms fill + 100 ms expansion that merged separate talk into
  // one 5.9 s blob.
  const filled = speech.slice();
  let gap = 0;
  for (let f = 0; f < filled.length; f++) {
    if (!filled[f]) gap++;
    else {
      if (gap > 0 && gap <= 15) for (let g = f - gap; g < f; g++) filled[g] = true;
      gap = 0;
    }
  }
  const islands: Island[] = [];
  let start = -1;
  for (let f = 0; f <= filled.length; f++) {
    const on = f < filled.length && filled[f];
    if (on && start < 0) start = f;
    if (!on && start >= 0) {
      let sum = 0;
      let zsum = 0;
      for (let g = start; g < f; g++) { sum += rms[g]; zsum += zcr[g]; }
      const len = Math.max(f - start, 1);
      islands.push({ startF: start, endF: f, meanRms: sum / len, meanZcr: zsum / len });
      start = -1;
    }
  }
  // Merge a fricative island into a neighbour within 300 ms: ʃ/s/θ
  // onsets often detach from the vowel at low energy and must travel
  // with the word, not be discarded as breath.
  const merged: Island[] = [];
  for (const isl of islands) {
    const prev = merged[merged.length - 1];
    if (
      prev &&
      isl.startF - prev.endF <= 30 &&
      (prev.meanZcr > 0.3 || isl.meanZcr > 0.3 || prev.meanZcr < 0.18 || isl.meanZcr < 0.18)
    ) {
      const len = isl.endF - prev.startF;
      prev.meanRms =
        (prev.meanRms * (prev.endF - prev.startF) + isl.meanRms * (isl.endF - isl.startF)) / len;
      prev.meanZcr =
        (prev.meanZcr * (prev.endF - prev.startF) + isl.meanZcr * (isl.endF - isl.startF)) / len;
      prev.endF = isl.endF;
    } else merged.push({ ...isl });
  }
  // Breath/click rejection: short, weak, noise-like bursts (high ZCR,
  // low energy) are breathing or handling clicks, not a word — drop
  // them when a real island exists. Short strong bursts (<80 ms) too.
  const maxMean = Math.max(...merged.map((i) => i.meanRms), 1e-6);
  const real = merged.filter((i) => {
    const dur = i.endF - i.startF;
    if (dur < 8) return false;
    if (dur < 20 && i.meanZcr > 0.42 && i.meanRms < maxMean * 0.35) return false;
    return dur >= 12;
  });
  return real.length ? real : merged;
}

function rankIslands(islands: Island[], expected: ExpectedDuration): Island[] {
  const maxRms = Math.max(...islands.map((i) => i.meanRms), 1e-6);
  const totalF = Math.max(...islands.map((i) => i.endF), 1);
  return islands
    .map((isl) => {
      const durMs = (isl.endF - isl.startF) * 10;
      // Duration prior: no penalty inside the fast–slow range the
      // phonemes predict, log penalty outside it. Energy next; slight
      // preference for the later island (talk first, then the word).
      const durPenalty =
        durMs < expected.fastMs
          ? Math.log(expected.fastMs / Math.max(durMs, 1))
          : durMs > expected.slowMs
            ? Math.log(durMs / expected.slowMs)
            : 0;
      const score =
        -durPenalty * 2.5 +
        (isl.meanRms / maxRms) * 0.7 +
        (isl.startF / totalF) * 0.15 -
        (isl.meanZcr > 0.42 && isl.meanRms < maxRms * 0.35 ? 0.9 : 0); // breath-like
      return { isl, score };
    })
    .sort((a, b) => b.score - a.score)
    .map((x) => x.isl);
}

// A single island far longer than one word (continuous talking / noise
// everywhere): slide an expected-length window and keep the strongest
// few as candidates for recognizer scoring.
function longIslandWindows(isl: Island, rms: Float32Array, expectedSec: number): Island[] {
  const winF = Math.round(Math.min(1.8, Math.max(0.45, expectedSec * 1.35)) * 100);
  const stepF = 25; // 250 ms
  const windows: { isl: Island; energy: number }[] = [];
  for (let s = isl.startF; s + winF <= isl.endF + stepF; s += stepF) {
    const startF = Math.min(s, Math.max(isl.startF, isl.endF - winF));
    const endF = Math.min(isl.endF, startF + winF);
    let sum = 0;
    for (let f = startF; f < endF; f++) sum += rms[f];
    windows.push({
      isl: { startF, endF, meanRms: sum / Math.max(endF - startF, 1), meanZcr: isl.meanZcr },
      energy: sum,
    });
    if (startF + winF >= isl.endF) break;
  }
  windows.sort((a, b) => b.energy - a.energy);
  const picked: Island[] = [];
  for (const w of windows) {
    if (picked.length >= 4) break;
    // Avoid near-duplicate overlapping windows.
    if (picked.some((p) => Math.abs(p.startF - w.isl.startF) < winF / 2)) continue;
    picked.push(w.isl);
  }
  return picked.length ? picked : [isl];
}

// Expand a chosen island: 150 ms pre-roll + 200 ms post-roll retained,
// and enforce a minimum duration from the expected word length by
// growing into adjacent low-energy/fricative frames (preferring the
// side that still looks like speech). A 3-sound word must never be
// analyzed as a 0.34 s slice of its middle.
function expandIsland(
  isl: Island,
  rms: Float32Array,
  zcr: Float32Array,
  expectedSec: number,
  offsetThresh: number,
): Island {
  let startF = Math.max(0, isl.startF - 15);
  let endF = Math.min(rms.length, isl.endF + 20);
  const minF = Math.round(expectedSec * 0.85 * 100);
  const sideScore = (f: number) =>
    f < 0 || f >= rms.length ? -1 : rms[f] / Math.max(offsetThresh, 1e-6) + zcr[f];
  while (endF - startF < minF && (startF > 0 || endF < rms.length)) {
    if (sideScore(startF - 1) >= sideScore(endF)) startF = Math.max(0, startF - 1);
    else endF = Math.min(rms.length, endF + 1);
  }
  return { ...isl, startF, endF };
}

export type NoiseMode = 'chat' | 'auto' | 'always' | 'never' | 'gentle';

export function cleanAudio(
  input: Float32Array,
  units: string[] = [],
  opts: { noiseMode?: NoiseMode } = {},
): CleanResult {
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
  const zcr = frameZcr(hp);
  const sorted = Float32Array.from(rms).sort();
  const noiseRms = Math.max(percentile(sorted, 0.2), 1e-6);
  const peakRms = percentile(sorted, 0.98);
  const { speech: rawSpeech, offsetThresh } = detectSpeech(rms, zcr, noiseRms, peakRms);
  // Segment selection: speech islands from the RAW VAD (150 ms gap fill
  // inside speechIslands). The old 300 ms fill + 100 ms expansion merged
  // talking around the word into one blob — Tiago's 5.9 s "easy" was
  // analyzed whole and alignment died. Now only the island that best
  // matches the expected word duration is analyzed (+100 ms context),
  // with up to 4 candidates for recognizer scoring in model.ts.
  const expected = estimateExpectedDuration(units);
  const expectedSec = expected.expectedMs / 1000;
  const islands = speechIslands(rawSpeech, rms, zcr);
  const ranked = islands.length ? rankIslands(islands, expected) : [];
  let candidateIslands: Island[] = [];
  if (ranked.length) {
    const bestDur = (ranked[0].endF - ranked[0].startF) / 100;
    if (islands.length === 1 && bestDur * 1000 > expected.slowMs * 1.35 + 250) {
      candidateIslands = longIslandWindows(ranked[0], rms, expectedSec);
    } else {
      candidateIslands = ranked.slice(0, 4);
      // A long top candidate among several islands also gets windowed.
      if (bestDur * 1000 > expected.slowMs * 1.35 + 250) {
        candidateIslands = [
          ...longIslandWindows(ranked[0], rms, expectedSec).slice(0, 3),
          ...ranked.slice(1, 2),
        ];
      }
    }
  }
  candidateIslands = candidateIslands.map((isl) =>
    expandIsland(isl, rms, zcr, expectedSec, offsetThresh),
  );
  // Speech mask for noise profile / gate: islands expanded 100 ms so
  // soft onsets (s, θ, w) survive cleaning.
  const speech: boolean[] = new Array(rms.length).fill(false);
  islands.forEach((isl) => {
    for (let f = Math.max(0, isl.startF - 10); f < Math.min(rms.length, isl.endF + 10); f++) {
      speech[f] = true;
    }
  });
  const firstSpeech = speech.indexOf(true);
  let speechSum = 0;
  let speechCount = 0;
  rawSpeech.forEach((on, f) => {
    if (on) {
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
  // Spectral cleaning is medicine for a noisy room, not a default:
  // deep analysis 2026-12-27 showed subtraction+gate eating fricative
  // and nasal onsets in clean audio (Tiago's measure raw heard almost
  // right, cleaned heard /baɪaɪʃoʊ/). Clean environment -> bypass.
  const noiseMode = opts.noiseMode ?? 'chat';
  const cleaningApplied = noiseMode !== 'never';
  const quality: AudioQuality = {
    snrDb,
    peak,
    clippingPct,
    speechRms,
    noiseRms,
    verdict,
    bad,
    cleaningApplied,
  };

  if (firstSpeech < 0 || !candidateIslands.length) {
    return {
      samples: hp,
      candidates: [hp],
      segment: {
        count: 0,
        chosenSeconds: originalSeconds,
        chosenStartSeconds: 0,
        expectedSeconds: expectedSec,
        expectedMs: expected.expectedMs,
        expectedFastMs: expected.fastMs,
        expectedSlowMs: expected.slowMs,
        chosenMs: Math.round(originalSeconds * 1000),
        candidateSeconds: [originalSeconds],
        candidateStartsSeconds: [0],
        onsetMs: 0,
        offsetMs: Math.round(originalSeconds * 1000),
        candidateOnsetMs: [0],
        candidateOffsetMs: [Math.round(originalSeconds * 1000)],
      },
      trimmedSeconds: originalSeconds,
      originalSeconds,
      quality,
    };
  }

  // Clean only when the room is noisy: spectral subtraction with the
  // silence noise profile, then a gentle gate on non-speech frames.
  // In a clean room this only eats low-energy fricative/nasal onsets.
  // Chat-approved denoise layer, always applied before analysis
  // (Tiago approved it by ear on his session audios, 2026-12-27).
  // Raw export is the original captured file, untouched.
  const cleaned = cleaningApplied ? denoiseChat(hp) : hp;
  // Slice each candidate island/window, then set recognizer gain.
  // Gain target is corpus level, NOT the ceiling: peak-normalizing to
  // 0.9 fed the fbank (x32768, Kaldi-style) far hotter than training
  // levels and crushed onset posteriors — deep analysis 2026-12-27:
  // -12 dB improved the first sound on nearly every sample, native
  // included; +6 dB clipping made it worse. Speak softer, not louder.
  const pad = 0; // pre/post-roll retained in expandIsland
  const sliceCandidate = (isl: Island): Float32Array => {
    const start = Math.max(0, isl.startF * FRAME - pad);
    const end = Math.min(cleaned.length, isl.endF * FRAME + pad);
    const out = cleaned.slice(start, end);
    let cpeak = 0;
    let sumSq = 0;
    for (let i = 0; i < out.length; i++) {
      cpeak = Math.max(cpeak, Math.abs(out[i]));
      sumSq += out[i] * out[i];
    }
    const rmsOut = out.length ? Math.sqrt(sumSq / out.length) : 0;
    if (cpeak > 0) {
      // Peak ~0.25 and RMS ~0.03, whichever asks for less gain; cap
      // boost so quiet noise is never amplified into fake speech.
      const g = Math.min(0.25 / cpeak, rmsOut > 0 ? 0.03 / rmsOut : Infinity, 8);
      for (let i = 0; i < out.length; i++) out[i] *= g;
    }
    return out;
  };
  const candidates = candidateIslands.map(sliceCandidate);
  const chosen = candidates[0];
  return {
    samples: chosen,
    candidates,
    segment: {
      count: islands.length,
      chosenSeconds: chosen.length / SR,
      chosenStartSeconds: Math.max(0, candidateIslands[0].startF * FRAME - pad) / SR,
      expectedSeconds: expectedSec,
      expectedMs: expected.expectedMs,
      expectedFastMs: expected.fastMs,
      expectedSlowMs: expected.slowMs,
      chosenMs: Math.round((chosen.length / SR) * 1000),
      candidateSeconds: candidates.map((c) => c.length / SR),
      candidateStartsSeconds: candidateIslands.map(
        (isl) => Math.max(0, isl.startF * FRAME - pad) / SR,
      ),
      onsetMs: candidateIslands[0].startF * 10,
      offsetMs: candidateIslands[0].endF * 10,
      candidateOnsetMs: candidateIslands.map((isl) => isl.startF * 10),
      candidateOffsetMs: candidateIslands.map((isl) => isl.endF * 10),
    },
    trimmedSeconds: chosen.length / SR,
    originalSeconds,
    quality,
  };
}
