// CTC forced alignment (Viterbi) of the expected phoneme tokens against
// frame log-probs, then a GOP-style score per display unit: mean log-prob
// of its tokens over the frames aligned to them.
//
// Honest v1 note: this is ZIPA + our alignment only. The Pronunciada system
// (adapters + calibration on top of the same ZIPA) scores ~0.840 vs ~0.621
// for ZIPA with standard GOP on their benchmark, so these colors are a
// first measurement, not a calibrated judgment. Calibration comes later.
import { VOCAB, Word, unitTokens } from './words';

export type UnitScore = { unit: string; score: number; color: 'good' | 'mid' | 'work' };
export type ScoreResult = {
  units: UnitScore[];
  heard: string;
  overall: number;
};

export function greedyDecode(logProbs: Float32Array, frames: number, vocabSize: number): string {
  const out: string[] = [];
  let prev = -1;
  for (let t = 0; t < frames; t++) {
    let best = 0;
    let bestVal = -Infinity;
    for (let v = 0; v < vocabSize; v++) {
      const val = logProbs[t * vocabSize + v];
      if (val > bestVal) {
        bestVal = val;
        best = v;
      }
    }
    if (best !== prev && best !== 0) out.push(VOCAB[best]);
    prev = best;
  }
  return out.join('').replaceAll('▁', ' ').trim();
}

export function scoreWord(
  word: Word,
  logProbsIn: Float32Array,
  framesIn: number,
  vocabSize: number,
): ScoreResult {
  // Hard bounds: Viterbi allocates per frame; a bogus frame count must
  // never hang/OOM the return path. One word is at most ~20s of frames.
  if (!word.units.length) throw new Error('Word has no sounds');
  if (!Number.isFinite(vocabSize) || vocabSize <= 0) throw new Error('Bad vocab size');
  const frames = Math.max(
    0,
    Math.min(framesIn, Math.floor(logProbsIn.length / vocabSize), 2000),
  );
  if (frames < 1) throw new Error('No audio frames to score');
  const logProbs = logProbsIn;
  // Token sequence with unit index per token.
  const tokens: number[] = [];
  const tokenUnit: number[] = [];
  word.units.forEach((unit, ui) => {
    for (const id of unitTokens(unit)) {
      tokens.push(id);
      tokenUnit.push(ui);
    }
  });
  // CTC extended sequence: blank, tok, blank, tok, ..., blank
  const ext: number[] = [0];
  const extToken: number[] = [-1];
  tokens.forEach((id, i) => {
    ext.push(id, 0);
    extToken.push(i, -1);
  });
  const S = ext.length;
  const NEG = -1e30;
  let dp = new Float64Array(S).fill(NEG);
  dp[0] = logProbs[0];
  if (S > 1) dp[1] = logProbs[ext[1]];
  const back: Int16Array[] = [];
  for (let t = 1; t < frames; t++) {
    const next = new Float64Array(S).fill(NEG);
    const bp = new Int16Array(S);
    for (let s = 0; s < S; s++) {
      let bestPrev = s;
      let bestVal = dp[s];
      if (s - 1 >= 0 && dp[s - 1] > bestVal) {
        bestVal = dp[s - 1];
        bestPrev = s - 1;
      }
      // Skip-blank transition, only when tokens differ (CTC rule).
      if (s - 2 >= 0 && ext[s] !== 0 && ext[s] !== ext[s - 2] && dp[s - 2] > bestVal) {
        bestVal = dp[s - 2];
        bestPrev = s - 2;
      }
      next[s] = bestVal + logProbs[t * vocabSize + ext[s]];
      bp[s] = bestPrev;
    }
    back.push(bp);
    dp = next;
  }
  let state = S - 1;
  if (S > 1 && dp[S - 2] > dp[S - 1]) state = S - 2;
  const path = new Int16Array(frames);
  path[frames - 1] = state;
  for (let t = frames - 1; t > 0; t--) {
    state = back[t - 1][state];
    path[t - 1] = state;
  }
  // Per-token GOP: PEAK log-prob over frames aligned to the token.
  // CTC emits each sound as a 1-2 frame spike; averaging over every
  // aligned frame (mostly blank-dominated, log-prob ~ -9) crushed every
  // score to ~0 — Tiago got grade zero for real speech. Peak validated
  // off-device on LibriSpeech audio through this exact pipeline:
  // correct transcript grade 90, wrong word 65, mean-based 39/49.
  const peaks = new Float64Array(tokens.length).fill(-Infinity);
  const counts = new Int32Array(tokens.length);
  for (let t = 0; t < frames; t++) {
    const tok = extToken[path[t]];
    if (tok >= 0) {
      const v = logProbs[t * vocabSize + tokens[tok]];
      if (v > peaks[tok]) peaks[tok] = v;
      counts[tok]++;
    }
  }
  const unitScores: UnitScore[] = word.units.map((unit, ui) => {
    let sum = 0;
    let count = 0;
    tokens.forEach((_, ti) => {
      if (tokenUnit[ti] === ui && counts[ti] > 0) {
        sum += peaks[ti];
        count++;
      }
    });
    // No aligned frame = sound not found in the audio.
    const gop = count > 0 ? sum / count : -12;
    const score = Math.exp(Math.max(gop, -12)); // 0..1-ish confidence
    const color = score >= 0.45 ? 'good' : score >= 0.12 ? 'mid' : 'work';
    return { unit, score, color };
  });
  const overall =
    unitScores.reduce((a, u) => a + u.score, 0) / Math.max(unitScores.length, 1);
  return { units: unitScores, heard: greedyDecode(logProbs, frames, vocabSize), overall };
}
