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
  // Distance penalty (nats/frame) for peaks found outside the aligned
  // span +-2: the widened window must rescue a real onset peak sitting
  // in the blank gap without letting a wrong word harvest strong peaks
  // from anywhere in the segment. 0.1 validated off-device on Tiago's
  // easy/music/ship exports (first unit 33->66, 3->41, 21->24;
  // wrong-word controls stayed below the correct word).
  const DIST_PENALTY = 0.1;
  const peakIn = (unit: string, lo: number, hi: number, spanMinF: number, spanMaxF: number) => {
    const ids = unitTokens(unit);
    let sum = 0;
    let peakFrame = lo;
    for (const id of ids) {
      let best = -Infinity;
      let bestFrame = lo;
      for (let t = lo; t < hi; t++) {
        const dist = Math.max(0, spanMinF - 2 - t, t - (spanMaxF + 2));
        const val = logProbs[t * vocabSize + id] - DIST_PENALTY * dist;
        if (val > best) {
          best = val;
          bestFrame = t;
        }
      }
      sum += best;
      peakFrame = Math.min(peakFrame === lo ? bestFrame : peakFrame, bestFrame);
    }
    return { gop: sum / ids.length, peakFrame };
  };
  // Peak-search window per unit. The aligned span alone is too narrow
  // at the edges: the segment carries pre-roll/context frames, CTC
  // assigns the first token to those opening frames (easy: initial i
  // span 0-20 ms, scored 33 while the real vowel sat in the blank gap
  // before z; music m=0, ship ʃ lost — same pattern). Blank frames
  // between two tokens belong to either neighbor, so each unit may
  // search its half of the adjacent blank gaps; the first unit may
  // search from frame 0 up to the next unit's span (leading context
  // is blank-allowed, no penalty), the last up to the segment end.
  const spanMin = word.units.map((_, ui) => {
    const ts = spans.get(ui);
    return ts?.length ? Math.min(...ts) : null;
  });
  const spanMax = word.units.map((_, ui) => {
    const ts = spans.get(ui);
    return ts?.length ? Math.max(...ts) : null;
  });
  const unitScores: UnitScore[] = word.units.map((unit, ui) => {
    const ts = spans.get(ui);
    if (!ts?.length)
      return { unit, score: gradeFromGop(-12), color: 'work' as const, gop: -12, startMs: null, endMs: null };
    const min = spanMin[ui]!;
    const max = spanMax[ui]!;
    // Boundaries at the nearest *separated* neighbor span. When the
    // word starts late in the segment, CTC parks several initial
    // tokens in the first frames (music: m/j/u at 0/10/20 ms, z at
    // 260 ms) — a window bounded by the immediate neighbor would be
    // 1 frame wide and the real peaks, sitting in the blank gap,
    // stay invisible. Search up to the first later span that is
    // really separated (>5 frames past this span), and from the
    // last earlier separated span.
    let lo = 0;
    for (let j = ui - 1; j >= 0; j--) {
      if (spanMax[j] != null && spanMax[j]! < min - 5) {
        lo = Math.floor((spanMax[j]! + min) / 2);
        break;
      }
    }
    let hi = frames;
    for (let j = ui + 1; j < word.units.length; j++) {
      if (spanMin[j] != null && spanMin[j]! > max + 5) {
        hi = Math.ceil((max + spanMin[j]!) / 2) + 1;
        break;
      }
    }
    if (ui > 0 && lo === 0) lo = Math.max(0, min - 2);
    lo = Math.min(lo, min);
    hi = Math.max(hi, max + 1);
    let { gop, peakFrame } = peakIn(unit, lo, Math.max(hi, lo + 1), min, max);
    for (const variant of VARIANTS[unit] ?? []) {
      const v = peakIn(variant, lo, Math.max(hi, lo + 1), min, max);
      if (v.gop - 1.0 > gop) {
        gop = v.gop - 1.0;
        peakFrame = v.peakFrame;
      }
    }
    const score = gradeFromGop(gop);
    const color = score >= 0.65 ? 'good' : score >= 0.35 ? 'mid' : 'work';
    return {
      unit,
      score,
      color,
      gop,
      // Real onset: where the unit's peak actually sits, not where
      // the alignment parked it in the context frames.
      startMs: peakFrame * 10,
      endMs: (Math.max(max, peakFrame) + 1) * 10,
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
