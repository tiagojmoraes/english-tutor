// Three analyses (Tiago, 2026-12-27), prototyped in chat on his
// session audios and transferred to the app:
//  1. Semantic — did he say the word that was asked? Wrong word
//     stops here; phoneme grade is not presented as valid.
//  2. Whole word — how did the whole sound? Spectral distance to
//     the native reference, duration vs expected, speaking speed,
//     stressed vowel (longest vowel stretch between sound peaks).
//  3. Phonetic — each sound inside the word: score + duration.
// Together they name the bottleneck: wrong word, rhythm, or one
// specific sound — a doctor's exam, not a single number.
import type { SegmentInfo } from './audioQuality';
import type { ScoreResult } from './score';
import type { Word } from './words';

const VOWEL_UNITS = new Set([
  'i', 'ɪ', 'e', 'ɛ', 'æ', 'a', 'ɑ', 'ɔ', 'o', 'ʊ', 'u', 'ʌ', 'ə', 'ɚ', 'ɝ',
  'aɪ', 'aʊ', 'ɔɪ', 'eɪ', 'oʊ',
]);

export type ThreeAnalyses = {
  semantic: {
    verdict: 'ok' | 'borderline' | 'wrong';
    identity: number; // 0..1
    heard: string;
    extraSyllableSuspect: boolean;
    namedWord: string; // free-decode naming (gate v8)
    namedDelta: number;
    layerVotes: {
      structure: number;
      sequence: number;
      frequency: number;
      language: number;
      neighbor: number;
      total: number;
      decision: 'pass' | 'borderline' | 'block';
    };
  };
  wholeWord: {
    spectralDistance: number | null; // DTW vs native reference
    durationMs: number; // chosen segment
    expectedMs: number;
    expectedFastMs: number;
    expectedSlowMs: number;
    speedRatio: number; // duration / expected; >1 slower
    speed: 'fast' | 'natural' | 'slow';
    stressedUnit: string | null; // longest vowel stretch
  };
  phonetic: {
    unit: string;
    score: number; // 0..100
    durationMs: number | null; // peak-to-next-peak stretch
  }[];
  bottleneck: string; // 'semantic' | 'speed' | unit symbol
};

export function buildAnalyses(
  word: Word,
  scored: ScoreResult,
  segment: SegmentInfo,
  spectralDistance: number | null,
): ThreeAnalyses {
  const phonetic = scored.units.map((u, i) => {
    const next = scored.units[i + 1];
    const durationMs =
      u.startMs !== null && next?.startMs != null
        ? Math.max(0, next.startMs - u.startMs)
        : u.startMs !== null && u.endMs !== null
          ? Math.max(0, u.endMs - u.startMs)
          : null;
    return { unit: u.unit, score: Math.round(u.score * 100), durationMs };
  });
  let stressedUnit: string | null = null;
  let longestVowel = -1;
  phonetic.forEach((p) => {
    if (VOWEL_UNITS.has(p.unit) && (p.durationMs ?? 0) > longestVowel) {
      longestVowel = p.durationMs ?? 0;
      stressedUnit = p.unit;
    }
  });
  const speedRatio = segment.chosenMs / Math.max(segment.expectedMs, 1);
  const speed: ThreeAnalyses['wholeWord']['speed'] =
    segment.chosenMs < segment.expectedFastMs
      ? 'fast'
      : segment.chosenMs > segment.expectedSlowMs
        ? 'slow'
        : 'natural';
  const weakest = phonetic.reduce(
    (a, b) => (b.score < a.score ? b : a),
    phonetic[0] ?? { unit: '', score: 100, durationMs: null },
  );
  const bottleneck =
    scored.identityVerdict === 'wrong'
      ? 'semantic'
      : speed !== 'natural' && weakest.score >= 65
        ? 'speed'
        : weakest.unit;
  void word;
  return {
    semantic: {
      verdict: scored.identityVerdict,
      identity: scored.identity,
      heard: scored.heard,
      extraSyllableSuspect: scored.identityFeatures.extraSyllableSuspect === 1,
      namedWord: scored.identityFeatures.namedWord,
      namedDelta: Math.round(scored.identityFeatures.namedDelta * 10) / 10,
      layerVotes: {
        structure: scored.identityFeatures.layerStructure,
        sequence: scored.identityFeatures.layerSequence,
        frequency: scored.identityFeatures.layerFrequency,
        language: scored.identityFeatures.layerLanguage,
        neighbor: scored.identityFeatures.layerNeighbor,
        total: scored.identityFeatures.layerTotal,
        decision:
          scored.identityFeatures.layerTotal >=
          scored.identityFeatures.layerBlockThreshold
            ? 'block'
            : scored.identityFeatures.layerTotal >=
                scored.identityFeatures.layerDoubtThreshold
              ? 'borderline'
              : 'pass',
      },
    },
    wholeWord: {
      spectralDistance,
      durationMs: segment.chosenMs,
      expectedMs: segment.expectedMs,
      expectedFastMs: segment.expectedFastMs,
      expectedSlowMs: segment.expectedSlowMs,
      speedRatio: Math.round(speedRatio * 100) / 100,
      speed,
      stressedUnit,
    },
    phonetic,
    bottleneck,
  };
}

// Compact lines for the result screen, in analysis order. Wrong word
// shows only the semantic line — phonemes of another word are not
// graded (Tiago: "truco contra together é nada com nada").
export function analysisLines(a: ThreeAnalyses): string[] {
  const semantic =
    a.semantic.verdict === 'ok'
      ? `1 · Word: yes, that was the word`
      : a.semantic.verdict === 'borderline'
        ? `1 · Word: not sure that was the word`
        : `1 · Word: that wasn't the word`;
  if (a.semantic.verdict === 'wrong') return [semantic];
  const whole =
    `2 · Whole word: ${a.wholeWord.speed} · ${a.wholeWord.durationMs} ms` +
    ` (expected ${a.wholeWord.expectedFastMs}–${a.wholeWord.expectedSlowMs})` +
    (a.wholeWord.stressedUnit ? ` · stress on /${a.wholeWord.stressedUnit}/` : '');
  const phonetic =
    `3 · Sounds: ` +
    a.phonetic.map((p) => `${p.unit} ${p.score}`).join(' · ') +
    (a.bottleneck !== 'speed' ? ` · bottleneck /${a.bottleneck}/` : ' · bottleneck: speed');
  return [semantic, whole, phonetic];
}
