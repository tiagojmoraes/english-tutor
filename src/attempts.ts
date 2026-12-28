// Doubt-repeat as second-sample evidence (Tiago, 2026-12-27):
// "na dúvida pede pra pessoa repetir, a pessoa não vai fazer
// exatamente igual." A repeat is NOT the same exam again — nobody
// speaks identically twice. It is a second, independent sample:
//   - samples pointing at the same word together pass, even when
//     speed/force/sound differ between them (variation is natural,
//     never punished);
//   - a second sample that is still far blocks, or stays in honest
//     doubt with guidance — never a full grade invented from doubt.
// Attempts are tracked per word for the sitting and exported, so
// the calibration map sees every sample, not only the last one.
import type { IdentityVerdict } from './score';

export type AttemptEvidence = {
  attempt: number; // 1-based, per word, this sitting
  word: string;
  verdict: IdentityVerdict;
  identity: number; // 0..1
  overallRaw: number; // phoneme grade before identity cap, 0..1
  layerTotal: number;
  layerDoubtThreshold: number;
  layerBlockThreshold: number;
  namedWord: string; // free-decode naming, '' when none
  heard: string;
  at: string; // ISO timestamp
};

export type CombinedDecision = {
  status: 'pass' | 'doubt' | 'block';
  attempts: number; // samples combined in this sequence
  combinedIdentity: number; // mean identity across samples
  combinedGrade: number | null; // 0..1 when pass, else null
  resolvedBySecondSample: boolean;
  guidance: string; // tutor speech
};

const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / Math.max(xs.length, 1);

// Combine the current sequence of attempts on ONE word (the learner
// stayed on the word after doubt/wrong and spoke again). Pure and
// benchable: the bench feeds correct/doubt/wrong sequences through
// exactly this function.
export function combineAttempts(sequence: AttemptEvidence[]): CombinedDecision {
  const last = sequence[sequence.length - 1];
  const combinedIdentity = mean(sequence.map((a) => a.identity));
  const base = {
    attempts: sequence.length,
    combinedIdentity: Math.round(combinedIdentity * 1000) / 1000,
  };
  if (!last || sequence.length === 1) {
    const v = last?.verdict ?? 'wrong';
    return {
      ...base,
      status: v === 'ok' ? 'pass' : v === 'borderline' ? 'doubt' : 'block',
      combinedGrade: v === 'ok' ? last.overallRaw : null,
      resolvedBySecondSample: false,
      guidance:
        v === 'ok'
          ? ''
          : v === 'borderline'
            ? `I'm not sure that was the word.\nListen, then say “${last.word}” again — a second sample helps me decide. It doesn't need to sound identical.`
            : `I didn't understand — that wasn't the word.\nListen, then say “${last.word}” again.`,
    };
  }
  const prior = sequence.slice(0, -1);
  const anyOk = sequence.some((a) => a.verdict === 'ok');
  // A clear sample after doubt/wrong: the samples together point at
  // the word. Grade is the mean raw grade — variation between
  // samples is averaged, never punished as inconsistency.
  if (last.verdict === 'ok') {
    return {
      ...base,
      status: 'pass',
      combinedGrade: mean(sequence.map((a) => a.overallRaw)),
      resolvedBySecondSample: prior.some((a) => a.verdict !== 'ok'),
      guidance: `Two samples, same word — that was “${last.word}”.`,
    };
  }
  // Still far on the second sample: block, with guidance.
  if (last.verdict === 'wrong') {
    return {
      ...base,
      status: 'block',
      combinedGrade: null,
      resolvedBySecondSample: false,
      guidance: `That still wasn't “${last.word}”.\nListen slowly, then try again — or move to the next word and come back.`,
    };
  }
  // Borderline again. Consistent doubt can resolve ONLY when every
  // sample independently points at the target: high identity, the
  // free decode naming the target (or naming nothing), and layer
  // votes at the doubt line, never near block. A repeated neighbor
  // (thought for think) names another word and stays in doubt.
  const consistent =
    !anyOk &&
    sequence.every(
      (a) =>
        a.verdict === 'borderline' &&
        a.identity >= 0.75 &&
        (a.namedWord === '' || a.namedWord === a.word) &&
        a.layerTotal <= a.layerDoubtThreshold,
    );
  if (consistent) {
    return {
      ...base,
      status: 'pass',
      combinedGrade: mean(sequence.map((a) => a.overallRaw)),
      resolvedBySecondSample: true,
      guidance: `Two samples, same word — that was “${last.word}”.`,
    };
  }
  return {
    ...base,
    status: 'doubt',
    combinedGrade: null,
    resolvedBySecondSample: false,
    guidance:
      sequence.length >= 3
        ? `I'm still not sure that was “${last.word}”.\nListen slowly once more, or move on and come back to it.`
        : `I'm still not sure that was “${last.word}”.\nListen slowly, then say it once more.`,
  };
}
