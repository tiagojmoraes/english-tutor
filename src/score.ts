// CTC forced alignment (Viterbi) of the expected phoneme tokens against
// frame log-probs, then a GOP-style score per display unit: peak log-prob
// in the aligned span, variant-aware, logistic-graded (calibration v2).
//
// Honest v1 note: this is ZIPA + our alignment only. The Pronunciada system
// (adapters + calibration on top of the same ZIPA) scores ~0.840 vs ~0.621
// for ZIPA with standard GOP on their benchmark, so these colors are a
// first measurement, not a calibrated judgment. Calibration comes later.
import { VOCAB, Word, unitTokens } from './words';

// Accepted native/learner variants per unit (partial credit, -1 nat).
const VARIANTS: Record<string, string[]> = {
  'ʊ': ['o', 'u'], 'ə': ['a', 'ʌ'], 't': ['ɾ', 'd'], 'ɹ': ['r'],
  'ɚ': ['ə'], 'ɝ': ['ɜ'], 'ɪ': ['i'], 'ɛ': ['e'], 'ɔ': ['o', 'ɑ'],
  'æ': ['ɛ'], 'ð': ['d'], 'θ': ['t'], 'ŋ': ['n'], 'ɑ': ['ɔ'],
  'ʌ': ['a', 'ə'], 'eɪ': ['e'], 'oʊ': ['o'], 'aɪ': ['a'], 'aʊ': ['a'],
  'w': ['ʊ'], 'd': ['ɾ'],
};

// Softer logistic grade from peak GOP log-prob. exp(gop) was razor-
// harsh: a clearly-heard accented sound (peak -2.8) scored 6/100 and
// Tiago's close "woman" (/omana/ heard) graded 14. Logistic center
// -3.5, scale 1.2: peak 0 -> 95, -0.75 -> 91, -1.8 -> 80, -2.8 -> 64,
// -4.6 -> 29, -9 -> 1. Correct ~75-95, accented ~50-75, absent ~0.
export function gradeFromGop(gop: number): number {
  return 1 / (1 + Math.exp(-(gop + 3.5) / 1.2));
}

export type UnitScore = {
  unit: string;
  score: number;
  color: 'good' | 'mid' | 'work';
  gop: number; // peak log-prob before logistic grade (debug export)
  startMs: number | null; // aligned span, 10 ms model frames
  endMs: number | null;
};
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
  // Per-unit GOP: PEAK log-prob over the frames aligned to the unit
  // (CTC emits each sound as a 1-2 frame spike; averaging over blank-
  // dominated frames crushed grades to zero). Variants: a native-like
  // alternate realization (flap for t, o for ʊ, a for ə...) earns
  // partial credit with a 1-nat penalty, searched in the unit's aligned
  // span +-2 frames — the native-variants principle, not one ideal.
  const spans = new Map<number, number[]>();
  for (let t = 0; t < frames; t++) {
    const tok = extToken[path[t]];
    if (tok >= 0) {
      const ui = tokenUnit[tok];
      const arr = spans.get(ui) ?? [];
      arr.push(t);
      spans.set(ui, arr);
    }
  }
  const peakIn = (unit: string, lo: number, hi: number) => {
    const ids = unitTokens(unit);
    let sum = 0;
    for (const id of ids) {
      let best = -Infinity;
      for (let t = lo; t < hi; t++) best = Math.max(best, logProbs[t * vocabSize + id]);
      sum += best;
    }
    return sum / ids.length;
  };
  const unitScores: UnitScore[] = word.units.map((unit, ui) => {
    const ts = spans.get(ui);
    if (!ts?.length)
      return { unit, score: gradeFromGop(-12), color: 'work' as const, gop: -12, startMs: null, endMs: null };
    const lo = Math.max(0, Math.min(...ts) - 2);
    const hi = Math.min(frames, Math.max(...ts) + 3);
    let gop = peakIn(unit, lo, hi);
    for (const variant of VARIANTS[unit] ?? []) {
      gop = Math.max(gop, peakIn(variant, lo, hi) - 1.0);
    }
    const score = gradeFromGop(gop);
    const color = score >= 0.65 ? 'good' : score >= 0.35 ? 'mid' : 'work';
    return {
      unit,
      score,
      color,
      gop,
      startMs: Math.min(...ts) * 10,
      endMs: (Math.max(...ts) + 1) * 10,
    };
  });
  // Overall: mean with the weakest unit at half weight — one hard sound
  // shouldn't sink an otherwise clear word, but a wrong word (several
  // weak units) still grades low. Validated off-device (LibriSpeech,
  // single-phrase crop): correct 82, wrong words 23-58.
  const weights = unitScores.map(() => 1);
  if (unitScores.length > 2) {
    let weakest = 0;
    unitScores.forEach((u, i) => {
      if (u.score < unitScores[weakest].score) weakest = i;
    });
    weights[weakest] = 0.5;
  }
  const overall =
    unitScores.reduce((a, u, i) => a + u.score * weights[i], 0) /
    weights.reduce((a, w) => a + w, 0);
  return { units: unitScores, heard: greedyDecode(logProbs, frames, vocabSize), overall };
}
