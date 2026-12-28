// Pronunciation scoring, calibration v3 (deep analysis 2026-12-27).
// ZIPA was trained on phrases, not isolated words, and its onset
// posteriors are systematically weak — native US sheep/ship score the
// same low ʃ as Tiago. So the grade combines three evidences:
//  1. Peak GOP in the aligned span, logistic-graded with a center
//     calibrated per phoneme class x position (onset fricative ceiling
//     is real motor behavior, not learner error).
//  2. Alignment-free CTC evidence (mini-Pronunciada): forward logP of
//     the correct sequence vs the same sequence with this unit dropped
//     or substituted by an accepted variant. Said sounds hurt when
//     dropped; omitted sounds don't. Robust at word edges, and the
//     same machinery scales to phrases/connected speech.
//  3. Optional leading space token (▁) in alignment and forward: the
//     model emits ▁ at utterance start and it must not compete with
//     the first real sound.
// Model output frames are 20 ms (Zipformer subsampling 2 over 10 ms
// fbank shift) — rhythm durations use FRAME_MS, not 10.
import { VOCAB, WORDS, Word, unitTokens } from './words';
import { nameSpoken } from './naming';

// Accepted native/learner variants per unit (partial credit, -1 nat).
const VARIANTS: Record<string, string[]> = {
  'ʊ': ['o', 'u'], 'ə': ['a', 'ʌ'], 't': ['ɾ', 'd'], 'ɹ': ['r'],
  'ɚ': ['ə', 'ɹ'], 'ɝ': ['ɚ', 'ə'], 'ɪ': ['i'], 'ɛ': ['e'], 'ɔ': ['o', 'ɑ'],
  'æ': ['ɛ'], 'ð': ['d'], 'θ': ['t'], 'ŋ': ['n'], 'ɑ': ['ɔ'],
  'ʌ': ['a', 'ə'], 'eɪ': ['e'], 'oʊ': ['o'], 'aɪ': ['a'], 'aʊ': ['a'],
  'w': ['ʊ'], 'd': ['ɾ'],
};

export const FRAME_MS = 20; // model output frame (subsampling 2)
const SPACE_ID = 3; // ▁ word-boundary token

// Softer logistic grade from peak GOP log-prob. exp(gop) was razor-
// harsh: a clearly-heard accented sound (peak -2.8) scored 6/100 and
// Tiago's close "woman" (/omana/ heard) graded 14. Base logistic
// center -3.5, scale 1.2: peak 0 -> 95, -0.75 -> 91, -1.8 -> 80,
// -2.8 -> 64, -4.6 -> 29, -9 -> 1.
export function gradeFromGop(gop: number, center = -3.5): number {
  return 1 / (1 + Math.exp(-(gop - center) / 1.2));
}

// Per class x position center offsets (nats), from native controls in
// the 2026-12-27 deep analysis: onset fricatives top out near -4.4
// even for native US speech (sheep ʃ native -4.35, Tiago -4.37), so
// the ruler must know that ceiling instead of calling it learner
// error. Medial sounds keep the base center; final stops release
// weakly and get a smaller allowance.
const FRICATIVE = new Set(['f', 'v', 'θ', 'ð', 's', 'z', 'ʃ', 'ʒ', 'h']);
const AFFRICATE = new Set(['tʃ', 'dʒ']);
const NASAL = new Set(['m', 'n', 'ŋ']);
const STOP = new Set(['p', 'b', 't', 'd', 'k', 'ɡ', 'g']);
const APPROX = new Set(['w', 'j', 'l', 'ɹ', 'r']);
export type Position = 'onset' | 'medial' | 'final';
export function calibrationCenter(unit: string, pos: Position): number {
  let offset = 0;
  if (pos === 'onset') {
    // Phoneme-specific, not class-wide: the measured ceiling is ʃ/θ/ð
    // (gradual, low-energy); s/z/k/m onsets harvest look-alike peaks
    // in wrong-word controls if given the same allowance.
    if (unit === 'ʃ' || unit === 'θ' || unit === 'ð' || unit === 'ʒ') offset = -2.4;
    else if (FRICATIVE.has(unit)) offset = -1.2;
    else if (AFFRICATE.has(unit)) offset = -2.0;
    else if (NASAL.has(unit)) offset = -0.9;
    else if (unit === 'ɹ') offset = -1.2;
    else if (APPROX.has(unit)) offset = -0.7;
    else if (STOP.has(unit)) offset = -0.4;
    else offset = -0.6; // onset vowel
  } else if (pos === 'final') {
    if (STOP.has(unit)) offset = -1.5;
    else if (AFFRICATE.has(unit)) offset = -1.4;
    else if (unit === 'ɚ') offset = -1.2;
    else if (FRICATIVE.has(unit)) offset = -0.7;
    else if (NASAL.has(unit)) offset = -1.0;
    else offset = -0.3;
  } else {
    // Corpus20 (2026-12-27): native US hits the same ceiling as
    // Tiago on medial ɝ (church native 32), æ (cat native 29) and
    // ɪ (ship/sit/sing natives 56-59) — model ceiling, not error.
    if (unit === 'ɝ') offset = -1.8;
    else if (unit === 'æ') offset = -1.2;
    else if (unit === 'ɪ') offset = -0.9;
    else if (unit === 'ʒ') offset = -1.0;
    else if (unit === 'ŋ') offset = -0.8;
    else if (unit === 'ɛ') offset = -0.7;
    else if (FRICATIVE.has(unit) || AFFRICATE.has(unit)) offset = -0.5;
    else if (unit === 'ə' || unit === 'ɚ') offset = -0.6;
  }
  return -3.5 + offset;
}

export type UnitScore = {
  unit: string;
  score: number;
  color: 'good' | 'mid' | 'work';
  gop: number; // peak log-prob before logistic grade (debug export)
  startMs: number | null; // peak position, 20 ms model frames
  endMs: number | null;
  // Alignment-free evidence (nats): logP(correct) - logP(unit dropped)
  // and - logP(best variant substitution). Debug export / calibration.
  evidenceDrop: number;
  evidenceSub: number | null;
  evidenceAlt: number; // logP(correct) - logP(best other sound here)
  center: number; // calibration center used for this unit
};
export type IdentityVerdict = 'ok' | 'borderline' | 'wrong';
export type ScoreResult = {
  units: UnitScore[];
  heard: string;
  overall: number; // after identity gate cap
  overallRaw: number; // phoneme grade before identity gate
  logPPerFrame: number; // sequence evidence, debug/calibration
  // Word-identity gate (2026-12-27): Tiago said "texugo" for target
  // together and got 50 — phoneme harvesting graded a different word.
  // Identity is a logistic over sequence evidence (see scoreWord);
  // 'wrong' caps overall at 25, 'borderline' at 35. Identity first:
  // on wrong/borderline the screen hides/greys the phoneme bars.
  identity: number; // 0..1, calibrated on corpus20 + native controls
  identityVerdict: IdentityVerdict;
  identityFeatures: {
    logPPerFrame: number;
    deltaAltPerFrame: number; // target vs best other common word
    bestAltWord: string;
    deltaHeardPerToken: number; // target vs free greedy decode
    heardDistance: number; // normalized token edit distance
    meanAlt: number;
    meanGop: number;
    frames: number;
    targetTokens: number;
    heardTokens: number;
    minUnitScore: number;
    // Gate v3 (2026-12-27): Tiago said "shit" for sheep and graded
    // 70 identity 0.70 — a minimal pair slipped through because no
    // feature asked whether a NEIGHBOR word (ʃɪt) explains the audio
    // better than the target (ʃip). deltaNeighborPerToken is target
    // vs best generated minimal-pair neighbor (1-2 confusable
    // substitutions, final consonant included); negative means the
    // neighbor fits the lock better than the key presented.
    deltaNeighborPerToken: number;
    bestNeighbor: string; // neighbor IPA units, space-joined
    weightedHeardDistance: number; // confusability-weighted edit dist
    finalAlt: number; // substitution evidence of the final unit
    deltaFinalNeighbor: number; // target vs best final-only swap (nats)
    bestFinalNeighbor: string;
    minimalPairSuspect: number; // 0/1 for export // high grade, far decode, neighbor ties
    // Gate v5 (2026-12-27): Tiago said "crise" (Portuguese) for easy
    // and graded 91 identity 0.99 — the target (izi) is the tail of
    // the word he said (kɹeɪzi), so every target sound is present
    // and substitution neighbors cannot see the extra onset
    // syllable. deltaExtensionPerToken is target vs best word made
    // by ADDING a syllable before/after the target; strongly
    // negative means he said a longer word containing the target.
    deltaExtensionPerToken: number;
    bestExtension: string; // extension IPA units, space-joined
    extraSyllableSuspect: number; // 0/1 for export
    // Spectral whole-word identity (src/spectral.ts): DTW distance
    // of the raw recording against the bundled native reference.
    // -1 when the word has no reference yet (fallback).
    spectralDistance: number;
    hasReference: number; // 0/1
    // Gate v6 (2026-12-27): same-language neighbors. Cheetos/sheep
    // passed 69 and thought/think was borderline — substitution
    // neighbors alone cannot spell tʃitos or θɔt. Expanded neighbor
    // competition: confusable + vowel swaps (ceiling units
    // included: ʃ->tʃ, θ->t), deletions, onset/coda insertions,
    // extension syllables, and pairs/combos of those edits.
    // deltaNeighborExpandedPerToken is target vs best expanded
    // neighbor; acoustic tail/nuclei evidence (spectral.ts) joins
    // it — manner and syllable count part same-language neighbors
    // where posteriors tie.
    deltaNeighborExpandedPerToken: number;
    bestNeighborExpanded: string;
    neighborExpandedEdits: number;
    tailZcr: number;
    tailRmsRel: number;
    nuclei: number;
    extraNuclei: number;
    neighborSuspect: number; // 0/1 for export
    // Layered semantic wall (gate v7-v9, 2026-12-27): five sieves
    // vote against identity; no layer alone convicts. Total >=
    // block threshold wrong cap25, >= doubt threshold borderline
    // cap35 (7/6 with spectral reference, 6/5 without — absent
    // layer redistributes weight, v9).
    layerStructure: number;
    layerSequence: number;
    layerFrequency: number;
    layerLanguage: number;
    layerNeighbor: number;
    layerTotal: number;
    layerBlockThreshold: number;
    layerDoubtThreshold: number;
    // Gate v8: free-decode naming — best dictionary word explaining
    // the sound and its CTC margin over the target.
    namedWord: string;
    namedDelta: number;
  };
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

// CTC forward log-probability of a token sequence (alignment-free).
// Optional leading ▁: the model starts utterances with the space
// token, so P(seq) and P(▁+seq) are combined — the first real sound
// never has to beat the space token to count as said.
export function ctcForward(
  tokens: number[],
  logProbs: Float32Array,
  frames: number,
  vocabSize: number,
): number {
  const one = (seq: number[]): number => {
    const ext: number[] = [0];
    seq.forEach((id) => ext.push(id, 0));
    const S = ext.length;
    const NEG = -1e30;
    let alpha = new Float64Array(S).fill(NEG);
    alpha[0] = logProbs[0];
    if (S > 1) alpha[1] = logProbs[ext[1]];
    const lse = (a: number, b: number) => {
      const m = Math.max(a, b);
      return m <= NEG / 2 ? NEG : m + Math.log(Math.exp(a - m) + Math.exp(b - m));
    };
    for (let t = 1; t < frames; t++) {
      const next = new Float64Array(S).fill(NEG);
      for (let s = 0; s < S; s++) {
        let v = alpha[s];
        if (s - 1 >= 0) v = lse(v, alpha[s - 1]);
        if (s - 2 >= 0 && ext[s] !== 0 && ext[s] !== ext[s - 2]) v = lse(v, alpha[s - 2]);
        next[s] = v + logProbs[t * vocabSize + ext[s]];
      }
      alpha = next;
    }
    return S > 1 ? lse(alpha[S - 1], alpha[S - 2]) : alpha[0];
  };
  const plain = one(tokens);
  const spaced = one([SPACE_ID, ...tokens]);
  const m = Math.max(plain, spaced);
  return m + Math.log(Math.exp(plain - m) + Math.exp(spaced - m));
}

export function scoreWord(
  word: Word,
  logProbsIn: Float32Array,
  framesIn: number,
  vocabSize: number,
  // Whole-word spectral distance vs the native reference, computed
  // by the caller on the raw recording (src/spectral.ts). Null when
  // the word has no bundled reference — identity then rests on the
  // sequence features alone.
  spectralDist: number | null = null,
  // Acoustic manner/syllable evidence from the cleaned segment
  // (src/spectral.ts acousticEvidence). Null = not measured;
  // neighbor suspect then rests on sequence evidence alone.
  acoustic: {
    tailZcr: number;
    tailRmsRel: number;
    nuclei: number;
    extraNuclei: number;
  } | null = null,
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
  // CTC extended sequence with OPTIONAL leading space token:
  // blank, ▁, blank, tok, blank, tok, ..., blank. The space state may
  // be skipped entirely (dp seeds past it), so ▁ never competes with
  // the first real sound for the opening frames.
  const ext: number[] = [0, SPACE_ID, 0];
  const extToken: number[] = [-1, -1, -1];
  tokens.forEach((id, i) => {
    ext.push(id, 0);
    extToken.push(i, -1);
  });
  const S = ext.length;
  const NEG = -1e30;
  let dp = new Float64Array(S).fill(NEG);
  dp[0] = logProbs[0];
  dp[1] = logProbs[SPACE_ID];
  dp[2] = logProbs[0];
  if (S > 3) dp[3] = logProbs[ext[3]];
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
  const peakIn = (
    unit: string,
    lo: number,
    hi: number,
    spanMinF: number,
    spanMaxF: number,
    pos: Position,
  ) => {
    const ids = unitTokens(unit);
    let sum = 0;
    let peakFrame = lo;
    // Asymmetric window: onset sounds peak LATE (gradual fricative /
    // nasal murmur, CTC blank delay), final sounds peak EARLY. Search
    // toward the word interior at half penalty; outward stays full.
    const fwdPenalty = pos === 'onset' ? DIST_PENALTY / 2 : DIST_PENALTY;
    const backPenalty = pos === 'final' ? DIST_PENALTY / 2 : DIST_PENALTY;
    for (const id of ids) {
      let best = -Infinity;
      let bestFrame = lo;
      for (let t = lo; t < hi; t++) {
        const back = Math.max(0, spanMinF - 2 - t) * backPenalty;
        const fwd = Math.max(0, t - (spanMaxF + 2)) * fwdPenalty;
        const val = logProbs[t * vocabSize + id] - back - fwd;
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
  // Alignment-free evidence per unit: forward logP of the correct
  // sequence vs dropped / variant-substituted at this position.
  const logPCorrect = ctcForward(tokens, logProbs, frames, vocabSize);
  const unitTokenRange: [number, number][] = [];
  {
    let at = 0;
    word.units.forEach((unit) => {
      const n = unitTokens(unit).length;
      unitTokenRange.push([at, at + n]);
      at += n;
    });
  }
  // Free-substitution alternatives: if some other sound explains this
  // position far better than the expected one, the learner said that
  // other sound — peak harvesting must not grade it as correct.
  const ALT_UNITS = [
    'i', 'ɪ', 'e', 'ɛ', 'æ', 'a', 'ɑ', 'ɔ', 'o', 'ʊ', 'u', 'ʌ', 'ə', 'ɚ',
    'p', 'b', 't', 'd', 'k', 'ɡ', 'f', 'v', 'θ', 'ð', 's', 'z', 'ʃ', 'ʒ',
    'h', 'm', 'n', 'ŋ', 'w', 'j', 'l', 'ɹ', 'tʃ', 'dʒ', 'aɪ', 'aʊ', 'eɪ', 'oʊ',
  ];
  const evidence = word.units.map((unit, ui) => {
    const [a, b] = unitTokenRange[ui];
    const dropped = [...tokens.slice(0, a), ...tokens.slice(b)];
    const drop = logPCorrect - ctcForward(dropped, logProbs, frames, vocabSize);
    let sub: number | null = null;
    for (const variant of VARIANTS[unit] ?? []) {
      const seq = [...tokens.slice(0, a), ...unitTokens(variant), ...tokens.slice(b)];
      const e = logPCorrect - ctcForward(seq, logProbs, frames, vocabSize);
      if (sub === null || e < sub) sub = e;
    }
    let alt = Infinity;
    for (const other of ALT_UNITS) {
      if (other === unit || (VARIANTS[unit] ?? []).includes(other)) continue;
      const seq = [...tokens.slice(0, a), ...unitTokens(other), ...tokens.slice(b)];
      const e = logPCorrect - ctcForward(seq, logProbs, frames, vocabSize);
      if (e < alt) alt = e;
    }
    return { drop, sub, alt };
  });

  const unitScores: UnitScore[] = word.units.map((unit, ui) => {
    const pos: Position =
      ui === 0 ? 'onset' : ui === word.units.length - 1 ? 'final' : 'medial';
    const center = calibrationCenter(unit, pos);
    const ev = evidence[ui];
    const ts = spans.get(ui);
    if (!ts?.length)
      return {
        unit, score: gradeFromGop(-12, center), color: 'work' as const, gop: -12,
        startMs: null, endMs: null, evidenceDrop: ev.drop, evidenceSub: ev.sub, evidenceAlt: ev.alt, center,
      };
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
    // Cap the search window: an onset peak lives within ~240 ms of
    // its aligned span; wider windows harvest look-alike peaks from
    // other sounds (wrong-word controls graded high that way).
    lo = Math.max(lo, min - 12);
    hi = Math.min(hi, max + 13);
    let { gop, peakFrame } = peakIn(unit, lo, Math.max(hi, lo + 1), min, max, pos);
    for (const variant of VARIANTS[unit] ?? []) {
      const v = peakIn(variant, lo, Math.max(hi, lo + 1), min, max, pos);
      if (v.gop - 1.0 > gop) {
        gop = v.gop - 1.0;
        peakFrame = v.peakFrame;
      }
    }
    // Blend calibrated peak GOP with alignment-free evidence. A said
    // sound makes dropping it expensive (drop evidence >> 0); an
    // omitted/wrong sound barely changes sequence likelihood. Variant
    // substitution close to correct (sub evidence near 0 or negative)
    // means a native-like alternate was said — partial credit, never
    // full: the evidence grade reads the better of drop/sub stories.
    const gopGrade = gradeFromGop(gop, center);
    // Drop evidence is class/position biased too: the model prefers
    // dropping a native onset ʃ (evidence ~-1 even when said), while a
    // said medial vowel costs ~+2 to drop. Shift the evidence center
    // by the same ceiling logic as the GOP calibration.
    const evShift =
      pos === 'onset' && (unit === 'ʃ' || unit === 'θ' || unit === 'ð' || unit === 'ʒ') ? 3.0
      : pos === 'onset' && AFFRICATE.has(unit) ? 2.0
      : pos === 'onset' && FRICATIVE.has(unit) ? 1.5
      : pos === 'onset' ? 1.0
      : pos === 'final' && (STOP.has(unit) || AFFRICATE.has(unit)) ? 2.0
      : pos === 'final' && unit === 'ɚ' ? 1.5
      : pos === 'final' && NASAL.has(unit) ? 1.5
      : pos === 'medial' && unit === 'ɝ' ? 2.5
      : pos === 'medial' && unit === 'æ' ? 1.0
      : pos === 'medial' && unit === 'ɪ' ? 1.0
      : FRICATIVE.has(unit) || AFFRICATE.has(unit) ? 1.0
      : 0;
    const dropGrade = 1 / (1 + Math.exp(-(ev.drop + evShift - 1.5) / 2.5));
    const subGrade =
      ev.sub === null ? 0 : 0.75 / (1 + Math.exp(-(-ev.sub - 0.5) / 2.5));
    const evidenceGrade = Math.max(dropGrade, subGrade);
    let score = 0.6 * gopGrade + 0.4 * evidenceGrade;
    // Free-substitution veto, mild: alt evidence is negative even for
    // correct sounds at this motor's ceiling, so only an extreme
    // alternative (another sound explains the position >5 nats
    // better) caps the unit.
    if (ev.alt < -8) score *= 0.8;
    const color = score >= 0.65 ? 'good' : score >= 0.35 ? 'mid' : 'work';
    return {
      unit,
      score,
      color,
      gop,
      // Real onset: where the unit's peak actually sits, not where
      // the alignment parked it in the context frames. 20 ms frames.
      startMs: peakFrame * FRAME_MS,
      endMs: (Math.max(max, peakFrame) + 1) * FRAME_MS,
      evidenceDrop: ev.drop,
      evidenceSub: ev.sub,
      evidenceAlt: ev.alt,
      center,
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
  const overallRaw =
    unitScores.reduce((a, u, i) => a + u.score * weights[i], 0) /
    weights.reduce((a, w) => a + w, 0);

  // ---- Word-identity gate -------------------------------------------
  // Semantic identity before phoneme credit: is this audio the target
  // word at all? Features (all sequence-level, alignment-free):
  //  logPPerFrame     CTC forward of target, per frame
  //  deltaAltPerFrame target vs best OTHER common word (WORDS bank)
  //  deltaHeardPerToken target vs free greedy decode sequence
  //  heardDistance    token edit distance, greedy decode vs target
  //  meanAlt/meanGop  per-unit substitution evidence / peak GOP
  // Calibrated 2026-12-27 on corpus20 (Tiago correct) + native US
  // correct vs wrong-target controls, then recalibrated the same
  // day after Tiago said "truco" (Portuguese) for target think and
  // harvested raw 70 / borderline cap 45: wrong word must cap 25,
  // while the 20 correct corpus words stay uncapped. Three changes:
  // ceiling-unit allowance raised (hard correct words ship/this/
  // church were borderline-capped; their weak units are known motor
  // ceilings, not identity evidence), a segment-duration penalty
  // (truco arrived in a 1.42 s segment for a ~0.5 s word — phoneme
  // harvesting over a long segment; frames/token above 13 is
  // penalized, capped so a clear correct word survives), and the
  // texugo rule widened (raw <=58 with heard distance >=0.8 is
  // another word; no correct corpus word graded under 62 raw).
  // Caps: wrong <=25, borderline <=35 (see verdict below).
  const heard = greedyDecode(logProbs, frames, vocabSize);
  const heardTokens: number[] = [];
  {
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
      if (best !== prev && best !== 0 && best !== SPACE_ID) heardTokens.push(best);
      prev = best;
    }
  }
  const logPHeard = heardTokens.length
    ? ctcForward(heardTokens, logProbs, frames, vocabSize)
    : logPCorrect;
  let bestAltPerFrame = -Infinity;
  let bestAltWord = '';
  for (const alt of WORDS) {
    if (alt.text === word.text) continue;
    const altTokens = alt.units.flatMap((u) => unitTokens(u));
    const v = ctcForward(altTokens, logProbs, frames, vocabSize) / frames;
    if (v > bestAltPerFrame) {
      bestAltPerFrame = v;
      bestAltWord = alt.text;
    }
  }
  const lev = (a: number[], b: number[]): number => {
    const d: number[][] = Array.from({ length: a.length + 1 }, (_, i) => [
      i,
      ...Array(b.length).fill(0),
    ]);
    for (let j = 0; j <= b.length; j++) d[0][j] = j;
    for (let i = 1; i <= a.length; i++)
      for (let j = 1; j <= b.length; j++)
        d[i][j] = Math.min(
          d[i - 1][j] + 1,
          d[i][j - 1] + 1,
          d[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1),
        );
    return d[a.length][b.length];
  };
  // Minimal-pair neighbors: substitute 1 (and, for short words, 2)
  // units with confusable sounds — the words a learner actually
  // swaps in (sheep->shit/ship, sit->seat, think->sink...). Accepted
  // variants are excluded: a native-like realization is not another
  // word. Final-consonant neighbors are always included, since a
  // final p/t/k swap is exactly how a wrong word wears the target's
  // clothes (shit for sheep).
  const CONFUSABLE: Record<string, string[]> = {
    p: ['t', 'k', 'b'], t: ['p', 'k', 'd'], k: ['t', 'p', 'ɡ'],
    b: ['p', 'd'], d: ['t', 'b'], 'ɡ': ['k', 'd'],
    'ʃ': ['s', 'tʃ'], s: ['ʃ', 'z'], z: ['s'], 'θ': ['t', 's', 'f'],
    'ð': ['d', 'z'], f: ['v', 'θ'], v: ['f', 'b'], 'ʒ': ['dʒ', 'z'], h: [],
    'tʃ': ['ʃ', 'dʒ'], 'dʒ': ['tʃ', 'ʒ'],
    m: ['n'], n: ['m', 'ŋ'], 'ŋ': ['n'],
    i: ['ɪ', 'e'], 'ɪ': ['i', 'ɛ'], 'ɛ': ['æ', 'ɪ'], 'æ': ['ɛ', 'a'],
    'ʌ': ['a', 'ə'], 'ə': ['ʌ', 'a'], 'ɑ': ['ɔ', 'a'], 'ɔ': ['ɑ', 'o'],
    'ʊ': ['u', 'o'], u: ['ʊ'], 'aɪ': ['a'], 'aʊ': ['a'], 'eɪ': ['e'],
    'oʊ': ['o'], 'ɚ': ['ə'], 'ɝ': ['ə'],
    w: ['v'], 'ɹ': ['w', 'l'], l: ['ɹ'], j: [],
  };
  let bestNeighborLogP = -Infinity;
  let bestNeighbor = '';
  let bestFinalNeighborLogP = -Infinity;
  let bestFinalNeighbor = '';
  {
    const subs: { ui: number; alt: string }[] = [];
    // Ceiling units (ʃ/θ/ð/ʒ/tʃ/dʒ/æ/ɝ) are excluded as swap
    // sources: the motor hears s for a correct ʃ onset (best
    // neighbor of both sheep-correct and shit was "s i b"), so
    // those swaps measure motor ceiling, not word identity.
    const CEILING_SWAP = new Set(['ʃ', 'θ', 'ð', 'ʒ', 'tʃ', 'dʒ', 'æ', 'ɝ']);
    word.units.forEach((unit, ui) => {
      if (CEILING_SWAP.has(unit)) return;
      for (const alt of CONFUSABLE[unit] ?? []) {
        if ((VARIANTS[unit] ?? []).includes(alt)) continue;
        subs.push({ ui, alt });
      }
    });
    const neighborSeq = (changes: { ui: number; alt: string }[]) => {
      const units = [...word.units];
      changes.forEach((c) => (units[c.ui] = c.alt));
      return { units, tokens: units.flatMap((u) => unitTokens(u)) };
    };
    const consider = (changes: { ui: number; alt: string }[]) => {
      const { units, tokens: seq } = neighborSeq(changes);
      const v = ctcForward(seq, logProbs, frames, vocabSize);
      if (v > bestNeighborLogP) {
        bestNeighborLogP = v;
        bestNeighbor = units.join(' ');
      }
    };
    subs.forEach((s) => consider([s]));
    // Final-only neighbor tracked separately: p->t at the end is
    // the minimal-pair swap that matters most (sheep/shit).
    subs
      .filter((s) => s.ui === word.units.length - 1)
      .forEach((s) => {
        const { units, tokens: seq } = neighborSeq([s]);
        const v = ctcForward(seq, logProbs, frames, vocabSize);
        if (v > bestFinalNeighborLogP) {
          bestFinalNeighborLogP = v;
          bestFinalNeighbor = units.join(' ');
        }
      });
    // Two swaps for short words: shit differs from sheep in vowel
    // AND final consonant; single-swap neighbors (ship, ʃit) each
    // capture only half the evidence.
    if (word.units.length <= 4) {
      for (let i = 0; i < subs.length; i++)
        for (let j = i + 1; j < subs.length; j++)
          if (subs[i].ui !== subs[j].ui) consider([subs[i], subs[j]]);
    }
  }
  // Extension neighbors (gate v5): target with an extra syllable
  // glued before or after — crise = kɹi + easy-tail, Cheetos =
  // sheep + os. Substitution neighbors keep the same length and
  // are blind to this; the free decode is not (crazy heard
  // /kaɾizi/, 6 tokens vs 3 target), but no feature priced the
  // extra syllable. Onsets include common clusters (kɹ, tɹ...).
  let bestExtensionLogP = -Infinity;
  let bestExtension = '';
  {
    const ONSETS = [
      'p', 't', 'k', 'b', 'd', 'ɡ', 'f', 'v', 's', 'z', 'ʃ', 'tʃ', 'dʒ',
      'm', 'n', 'l', 'ɹ', 'w', 'h',
      'kɹ', 'tɹ', 'pɹ', 'bɹ', 'dɹ', 'ɡɹ', 'fɹ', 'kl', 'pl', 'bl', 'ɡl',
      'st', 'sp', 'sk',
    ];
    const VOWELS = ['a', 'e', 'ɪ', 'i', 'ə', 'ʌ', 'o', 'ɛ', 'æ'];
    const considerExt = (units: string[]) => {
      const seq = units.flatMap((u) => unitTokens(u));
      const v = ctcForward(seq, logProbs, frames, vocabSize);
      if (v > bestExtensionLogP) {
        bestExtensionLogP = v;
        bestExtension = units.join(' ');
      }
    };
    for (const onset of ONSETS)
      for (const vowel of VOWELS) considerExt([onset, vowel, ...word.units]);
    for (const vowel of VOWELS)
      for (const coda of ONSETS) considerExt([...word.units, vowel, coda]);
    // Bare onset/coda without vowel (clipped extra consonant).
    for (const onset of ONSETS) {
      considerExt([onset, ...word.units]);
      considerExt([...word.units, onset]);
    }
  }
  // Expanded neighbor competition (gate v6): same-language words
  // differ by vowel swaps, a dropped consonant, an affricate onset
  // or an extra syllable — thought = θɔt vs think θɪŋk (vowel swap
  // + deletion + final swap), Cheetos = tʃitos vs sheep ʃip
  // (affricate onset + final swap + extra syllable). Generate
  // neighbors by edit operations, not by word list: confusable and
  // vowel substitutions (ceiling units included here — ʃ->tʃ and
  // θ->t are exactly how neighbors differ), deletions, onset/coda
  // insertions and extension syllables, combined up to 3 edits via
  // beam over the best partial neighbors. Accepted variants stay
  // excluded: a native-like realization is not another word.
  let bestExpandedLogP = -Infinity;
  let bestExpanded = '';
  let bestExpandedEdits = 0;
  {
    const VOWEL_SET = ['i', 'ɪ', 'e', 'ɛ', 'æ', 'a', 'ɑ', 'ɔ', 'o', 'ʊ', 'u', 'ʌ', 'ə'];
    const VOWEL_SWAPS: Record<string, string[]> = {
      i: ['ɪ', 'e'], 'ɪ': ['i', 'ɛ', 'ʌ'], e: ['ɛ', 'ɪ'], 'ɛ': ['æ', 'ɪ', 'e'],
      'æ': ['ɛ', 'a'], a: ['æ', 'ʌ', 'ɑ'], 'ɑ': ['ɔ', 'a', 'ʌ'], 'ɔ': ['ɑ', 'o', 'ʌ'],
      o: ['ɔ', 'ʊ'], 'ʊ': ['u', 'o', 'ʌ'], u: ['ʊ', 'o'], 'ʌ': ['a', 'ə', 'ɔ'], 'ə': ['ʌ', 'a'],
    };
    const CONF2: Record<string, string[]> = {
      ...CONFUSABLE,
      'ʃ': ['tʃ', 's'], 'θ': ['t', 's', 'f'], 'ð': ['d', 'z'],
      'ʒ': ['dʒ', 'z'], 'tʃ': ['ʃ', 'dʒ'], 'dʒ': ['tʃ', 'ʒ'],
      'æ': ['ɛ', 'a'], 'ɝ': ['ə'], 'ɚ': ['ə'],
    };
    type Cand = { units: string[]; edits: number; logP: number; inserted: boolean };
    const seen = new Map<string, number>();
    const evaluate = (units: string[], edits: number, inserted: boolean): Cand | null => {
      if (units.length < 2 || units.join(' ') === word.units.join(' ')) return null;
      const key = units.join(' ');
      if (seen.has(key) && seen.get(key)! <= edits) return null;
      seen.set(key, edits);
      const seq = units.flatMap((u) => unitTokens(u));
      const logP = ctcForward(seq, logProbs, frames, vocabSize);
      if (logP > bestExpandedLogP) {
        bestExpandedLogP = logP;
        bestExpanded = key;
        bestExpandedEdits = edits;
      }
      return { units, edits, logP, inserted };
    };
    const editsOf = (units: string[], inserted: boolean): { units: string[]; inserted: boolean }[] => {
      const out: { units: string[]; inserted: boolean }[] = [];
      const push = (u: string[], ins = inserted) => out.push({ units: u, inserted: ins });
      units.forEach((unit, ui) => {
        const alts = new Set<string>(CONF2[unit] ?? []);
        if (VOWEL_SET.includes(unit)) (VOWEL_SWAPS[unit] ?? []).forEach((v) => alts.add(v));
        alts.delete(unit);
        for (const alt of alts) {
          if ((VARIANTS[unit] ?? []).includes(alt)) continue;
          const next = [...units];
          next[ui] = alt;
          push(next);
        }
        // Deletion (thought drops the ŋ of think).
        if (units.length > 2) push(units.filter((_, j) => j !== ui));
      });
      // Onset/coda single-consonant insertion + extension syllable.
      if (!inserted) {
        for (const c of ['p', 't', 'k', 's', 'z', 'ʃ', 'tʃ', 'm', 'n', 'l', 'ɹ', 'w']) {
          push([c, ...units], true);
          push([...units, c], true);
        }
        for (const v of ['a', 'o', 'ə', 'ɪ', 'i'])
          for (const c of ['s', 't', 'n', 'm', 'l', 'k', 'p']) {
            push([...units, v, c], true);
            push([c, v, ...units], true);
          }
      }
      return out;
    };
    let beam: Cand[] = [{ units: word.units, edits: 0, logP: logPCorrect, inserted: false }];
    for (let depth = 1; depth <= 3; depth++) {
      const next: Cand[] = [];
      for (const cand of beam)
        for (const e of editsOf(cand.units, cand.inserted)) {
          const c = evaluate(e.units, depth, e.inserted);
          if (c) next.push(c);
        }
      next.sort((a, b) => b.logP - a.logP);
      beam = next.slice(0, depth === 1 ? 16 : 10);
      if (!beam.length) break;
    }
  }
  // Confusability-weighted edit distance, greedy decode vs target:
  // swapping within a sound class costs less than crossing classes,
  // and a final-token mismatch costs double — the end of the word
  // is where minimal pairs part ways.
  const tokenClass = (id: number): string => {
    const ch = VOCAB[id] ?? '';
    if ('iɪeɛæaɑɔoʊuʌəɚɝ'.includes(ch)) return 'vowel';
    if ('ptkbdɡg'.includes(ch)) return 'stop';
    if ('fvθðszʃʒh'.includes(ch)) return 'fricative';
    if ('mnŋ'.includes(ch)) return 'nasal';
    return 'approx';
  };
  const weightedLev = (a: number[], b: number[]): number => {
    const d: number[][] = Array.from({ length: a.length + 1 }, (_, i) => [
      i,
      ...Array(b.length).fill(0),
    ]);
    for (let j = 0; j <= b.length; j++) d[0][j] = j;
    for (let i = 1; i <= a.length; i++)
      for (let j = 1; j <= b.length; j++) {
        const subCost =
          a[i - 1] === b[j - 1]
            ? 0
            : (tokenClass(a[i - 1]) === tokenClass(b[j - 1]) ? 0.5 : 1) *
              (i === a.length ? 2 : 1);
        d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + subCost);
      }
    return d[a.length][b.length];
  };
  const mean = (xs: number[]) => xs.reduce((a, x) => a + x, 0) / Math.max(xs.length, 1);
  const CEILING_UNITS = new Set(['tʃ', 'dʒ', 'æ', 'ɝ', 'ʃ', 'θ', 'ð', 'ʒ']);
  const identityFeatures = {
    logPPerFrame: logPCorrect / frames,
    deltaAltPerFrame: logPCorrect / frames - bestAltPerFrame,
    bestAltWord,
    deltaHeardPerToken: (logPCorrect - logPHeard) / Math.max(tokens.length, 1),
    heardDistance:
      lev(tokens, heardTokens) / Math.max(tokens.length, heardTokens.length, 1),
    meanAlt: mean(unitScores.map((u) => u.evidenceAlt)),
    meanGop: mean(unitScores.map((u) => u.gop)),
    frames,
    targetTokens: tokens.length,
    heardTokens: heardTokens.length,
    minUnitScore: Math.min(...unitScores.map((u) => u.score)),
    deltaNeighborPerToken:
      bestNeighborLogP === -Infinity
        ? 0
        : (logPCorrect - bestNeighborLogP) / Math.max(tokens.length, 1),
    bestNeighbor,
    weightedHeardDistance:
      weightedLev(tokens, heardTokens) / Math.max(tokens.length, heardTokens.length, 1),
    finalAlt: unitScores[unitScores.length - 1]?.evidenceAlt ?? 0,
    deltaFinalNeighbor:
      bestFinalNeighborLogP === -Infinity ? 0 : logPCorrect - bestFinalNeighborLogP,
    bestFinalNeighbor,
    minimalPairSuspect: 0,
    deltaExtensionPerToken:
      bestExtensionLogP === -Infinity
        ? 0
        : (logPCorrect - bestExtensionLogP) / Math.max(tokens.length, 1),
    bestExtension,
    extraSyllableSuspect: 0,
    spectralDistance: spectralDist ?? -1,
    hasReference: spectralDist === null ? 0 : 1,
    deltaNeighborExpandedPerToken:
      bestExpandedLogP === -Infinity
        ? 0
        : (logPCorrect - bestExpandedLogP) / Math.max(tokens.length, 1),
    bestNeighborExpanded: bestExpanded,
    neighborExpandedEdits: bestExpandedEdits,
    tailZcr: acoustic?.tailZcr ?? -1,
    tailRmsRel: acoustic?.tailRmsRel ?? -1,
    nuclei: acoustic?.nuclei ?? -1,
    extraNuclei: acoustic?.extraNuclei ?? -1,
    neighborSuspect: 0,
    layerStructure: 0,
    layerSequence: 0,
    layerFrequency: 0,
    layerLanguage: 0,
    layerNeighbor: 0,
    layerTotal: 0,
    layerBlockThreshold: 7,
    layerDoubtThreshold: 6,
    namedWord: '',
    namedDelta: 0,
  };
  // Minimal-pair suspicion (gate v3): a HIGH phoneme grade harvested
  // while the free decode is far from the target (confusability-
  // weighted, final mismatch double) AND a generated minimal-pair
  // neighbor explains the audio nearly as well as the target
  // (deltaNeighbor >= -0.35/token) means identity is not proven —
  // the key resembles the lock but may be the neighbor's key
  // (shit for sheep: raw 70, wDist 1.13, neighbor ʃib -0.31).
  // Bench 2026-12-27: fires on shit/sheep + 1 wrong control, on
  // zero correct corpus/native words. Cap 35, verdict borderline.
  // Honest ceiling: ZIPA posteriors alone rank shit CLOSER to sheep
  // than Tiago's correct sheep (neighbor -0.31 vs -0.44); this rule
  // is suspicion, not proof of the neighbor word.
  identityFeatures.minimalPairSuspect =
    overallRaw >= 0.68 &&
    identityFeatures.weightedHeardDistance >= 1.05 &&
    identityFeatures.deltaNeighborPerToken >= -0.35 &&
    bestNeighbor !== ''
      ? 1
      : 0;
  // Extra-syllable suspect (gate v5): free decode has at least 3
  // more tokens than the target AND an extension word (extra
  // syllable glued on) explains the audio much better
  // (deltaExtension <= -1.0/token). Bench 2026-12-27: fires on
  // crise/easy (6 vs 3 tokens, -1.31) and 6 already-wrong controls,
  // on zero correct corpus/native/session words (native judge
  // 8 vs 5 tokens but extension only -0.68). Verdict: wrong —
  // another word was said, semantic wall stops phoneme grading.
  identityFeatures.extraSyllableSuspect =
    identityFeatures.heardTokens >= identityFeatures.targetTokens + 3 &&
    identityFeatures.deltaExtensionPerToken <= -1.0
      ? 1
      : 0;
  // Same-language neighbor suspect (gate v6): an expanded neighbor
  // (vowel swap / deletion / affricate / extra syllable, up to 3
  // edits) explains the audio much better than the target AND
  // independent evidence agrees — either the waveform manner
  // contradicts the target ending (strong fricative tail where the
  // word ends in a stop/nasal/vowel: Cheetos /s/ vs sheep /p/), or
  // identity is already weak with a far free decode (thought vs
  // think). Posterior alone ties on correct ceiling words (ship's
  // best neighbor ʃit beats ship by -1.31/token), so sequence
  // evidence alone never convicts here. Bench 2026-12-27 v6.
  const finalUnit = word.units[word.units.length - 1];
  const fricativeTail =
    acoustic !== null &&
    acoustic.tailZcr >= 0.4 &&
    acoustic.tailRmsRel >= 0.5 &&
    !FRICATIVE.has(finalUnit) &&
    !AFFRICATE.has(finalUnit);
  identityFeatures.neighborSuspect =
    identityFeatures.deltaNeighborExpandedPerToken <= -0.7 && fricativeTail &&
    (acoustic?.extraNuclei ?? 0) >= 2
      ? 1
      : 0;
  const ceilingFrac =
    word.units.filter((u) => CEILING_UNITS.has(u)).length / word.units.length;
  const framesPerToken = frames / Math.max(tokens.length, 1);
  const durationPenalty = Math.min(
    1.2,
    5 * Math.max(0, Math.log(framesPerToken / 13)),
  );
  const z =
    1.1 * (identityFeatures.logPPerFrame + 1.35) +
    1.8 * (identityFeatures.deltaAltPerFrame + 0.08) +
    0.35 * (identityFeatures.meanAlt + 2.2) -
    1.6 * (identityFeatures.heardDistance - 0.85) +
    0.5 * (identityFeatures.meanGop + 2.85) +
    3.2 * ceilingFrac +
    0.35 * (identityFeatures.deltaHeardPerToken + 2.2) -
    durationPenalty +
    0.65;
  const identity = 1 / (1 + Math.exp(-z));
  // Layered wall v9 (Tiago-approved refinement, 2026-12-27):
  // v8 strong structure/sequence + naming, plus — absent frequency
  // layer redistributes weight (no reference: block >=6, doubt
  // >=5 instead of silent 0 = approval); proportional structure
  // (extra nucleus on a 1-syllable word with far decode, or >=3
  // extra heard tokens); neighbor strong margin votes past the
  // cap of 2; added final vowel votes in language without needing
  // another counter; earlier honest doubt. Ceiling-sound words
  // (θ/ð/ʃ/…) are guarded: the engine under-hears them even from
  // natives, so proportional/language votes skip them.
  // Bench: session6b bit/box doubt, learn/waitin' blocked;
  // correct 24 none blocked; prior tricks blocked/thought doubt.
  {
    const VOWELS = new Set(['i','ɪ','e','ɛ','æ','a','ɑ','ɔ','o','ʊ','u','ʌ','ə','ɚ','ɝ','aɪ','aʊ','ɔɪ','eɪ','oʊ']);
    const extraNuclei = Math.max(0, identityFeatures.extraNuclei);
    const heardTrim = heard.replace(/[\s▁]+$/g, '');
    const heardLast = heardTrim.slice(-1);
    const naming = nameSpoken(heardTokens, word.text, (toks) =>
      ctcForward(toks, logProbs, frames, vocabSize),
    );
    identityFeatures.namedWord = naming.namedWord;
    identityFeatures.namedDelta = naming.namedDelta;
    const expectedSyllables = word.units.filter((u) => VOWELS.has(u)).length;
    const nucleiDiff = identityFeatures.nuclei - expectedSyllables;
    const wd = identityFeatures.weightedHeardDistance - 0.35 * ceilingFrac;
    const heardExcess =
      identityFeatures.heardTokens - identityFeatures.targetTokens;
    identityFeatures.layerStructure = Math.max(
      extraNuclei >= 1 ? 3 : 0,
      nucleiDiff >= 3 ? 4 : nucleiDiff >= 2 ? 2 : 0,
      heardExcess >= 3 ? 2 : 0,
      ceilingFrac < 0.5 && identity >= 0.55 && expectedSyllables <= 1 &&
        nucleiDiff >= 1 && wd >= 0.85
        ? 1
        : 0,
    );
    identityFeatures.layerSequence =
      (wd >= 1 ? 3 : wd >= 0.8 ? 2 : wd >= 0.6 ? 1 : 0) +
      (identity < 0.55 ? 2 : identity < 0.7 ? 1 : 0);
    identityFeatures.layerFrequency =
      spectralDist !== null && spectralDist > 0.55 ? 1 : 0;
    const finalVowelAdded =
      VOWELS.has(heardLast) && !VOWELS.has(finalUnit);
    identityFeatures.layerLanguage =
      (finalVowelAdded &&
      (extraNuclei >= 1 ||
        (ceilingFrac < 0.5 && identity >= 0.55 && wd >= 0.8))
        ? 1
        : 0) +
      (heard.includes('ɾ') ? 1 : 0);
    const namedAdj = naming.namedDelta - 10 * ceilingFrac;
    const neighborStrong =
      namedAdj >= 4.5 &&
      identityFeatures.weightedHeardDistance >= 0.9 && identity >= 0.55 ? 1 : 0;
    identityFeatures.layerNeighbor =
      Math.min(
        2,
        (namedAdj >= 6 ? 3 : namedAdj >= 3 ? 2 : namedAdj >= 1.5 ? 1 : 0) +
          (identityFeatures.deltaNeighborExpandedPerToken <= -0.7 ? 1 : 0),
      ) + neighborStrong;
    identityFeatures.layerTotal =
      identityFeatures.layerStructure + identityFeatures.layerSequence +
      identityFeatures.layerFrequency + identityFeatures.layerLanguage +
      identityFeatures.layerNeighbor;
    if (spectralDist === null) {
      identityFeatures.layerBlockThreshold = 6;
      identityFeatures.layerDoubtThreshold = 5;
    }
  }
  // Process inversion (Tiago, 2026-12-27): two analyses — whole
  // word first (semantic identity: is this the word that was
  // asked?), phoneme analysis only if identity passes. The verdict
  // below is therefore decided BEFORE any phoneme grade is
  // presented as valid; the screen hides/greys the bars on
  // wrong/borderline and the tutor asks for the word again.
  //
  // Spectral evidence joins the sequence features here. Bench
  // 2026-12-27, this pipeline (raw recording vs native reference
  // segment): Tiago's 20 correct words 0.486-0.585, "truco" for
  // think 0.626, "Cheetos" for sheep 0.518 (spectral passes it;
  // the minimal-pair suspect above is what blocks it), texugo
  // proxy ~0.55 (sequence gate blocks it). So spectral distance
  // alone is supporting evidence, never sole judge: >0.60 only
  // convicts when sequence identity is also weak (<0.8), which
  // keeps a correct word in a different voice/microphone from
  // being barred by timbre. Words without a reference (most of
  // the dictionary) fall back to sequence identity alone.
  const spectralWrong =
    spectralDist !== null && spectralDist > 0.6 && identity < 0.8;
  // A near-identical spectral match (<0.20; Tiago's correct words
  // measure 0.486+) is the reference voice itself — sequence
  // identity alone must not convict it (native judge, bench v5:
  // spectral 0.028, identity 0.139 after denoise). Borderline, not
  // wrong. Extra-syllable suspect still convicts regardless.
  const spectralStrong = spectralDist !== null && spectralDist < 0.2;
  const spectralBorderline =
    spectralDist !== null && spectralDist > 0.59 && identity < 0.8;
  const identityVerdict: IdentityVerdict =
    identityFeatures.layerTotal >= identityFeatures.layerBlockThreshold ||
    identityFeatures.extraSyllableSuspect === 1 ||
    (!spectralStrong &&
      (identity < 0.15 ||
        spectralWrong ||
        (overallRaw <= 0.58 &&
          identityFeatures.heardDistance >= 0.8 &&
          identity < 0.8) ||
    // Another common word explains the audio far better than the
    // target and the phoneme grade is low: it was that other word
    // (bench v4: water said, together asked, raw 45, deltaAlt
    // -0.49; no correct corpus/native word graded under 61 raw).
        (overallRaw <= 0.58 && identityFeatures.deltaAltPerFrame < -0.35)))
      ? 'wrong'
      : identityFeatures.layerTotal >= identityFeatures.layerDoubtThreshold ||
          identity < 0.28 ||
          identityFeatures.minimalPairSuspect === 1 ||
          identityFeatures.neighborSuspect === 1 ||
          spectralBorderline
        ? 'borderline'
        : 'ok';
  // Caps: wrong <=25 ("I didn't understand — say it again"),
  // borderline <=35 (ask to repeat; identity not proven).
  const overall =
    identityVerdict === 'wrong'
      ? Math.min(overallRaw, 0.25)
      : identityVerdict === 'borderline'
        ? Math.min(overallRaw, 0.35)
        : overallRaw;
  return {
    units: unitScores,
    heard,
    overall,
    overallRaw,
    logPPerFrame: logPCorrect / Math.max(frames, 1),
    identity,
    identityVerdict,
    identityFeatures,
  };
}
