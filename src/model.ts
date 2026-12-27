// ZIPA small CR-CTC phoneme recognizer (CC BY 4.0), official int8 ONNX
// from anyspeech on Hugging Face. The 52 MB q4 copy used MatMulNBits
// (com.microsoft contrib op, 293 nodes) and white-screened on Tiago's
// phone during scoring; this int8 file uses only standard ai.onnx ops
// (MatMulInteger/DynamicQuantizeLinear), same [1,T,80]+x_lens ->
// log_probs [1,T,127] spec, verified in desktop onnxruntime.
// Downloaded once on first use into
// the app document directory; never committed to git, voice never leaves
// the phone. Inference: onnxruntime-react-native, input fbank [1,T,80].
// Native modules are lazy-required inside functions: importing ORT at
// startup crashed the app on launch before any tab rendered.
import { computeFbank, resampleTo16k } from './fbank';
import { clearStep, markStep } from './diag';
import { AudioQuality, SegmentInfo, cleanAudio } from './audioQuality';
import { spectralDistance } from './spectral';
import type { Word } from './words';

const MODEL_URL =
  'https://huggingface.co/anyspeech/zipa-small-crctc-500k/resolve/main/model.int8.onnx';
export const MODEL_BYTES = 70677672;
function fs(): any { return require('expo-file-system/legacy'); }
function modelPath(): string { return `${fs().documentDirectory}zipa-small-int8-v2.onnx`; }

let session: any = null;

export async function modelReady(): Promise<boolean> {
  const info = await fs().getInfoAsync(modelPath());
  return info.exists && info.size === MODEL_BYTES;
}

export async function downloadModel(onProgress: (fraction: number) => void): Promise<void> {
  const task = fs().createDownloadResumable(MODEL_URL, modelPath(), {}, (p: any) => {
    if (p.totalBytesExpectedToWrite > 0) {
      onProgress(p.totalBytesWritten / p.totalBytesExpectedToWrite);
    }
  });
  const result = await task.downloadAsync();
  if (!result) throw new Error('Download did not finish');
  const info = await fs().getInfoAsync(modelPath());
  if (!info.exists || info.size !== MODEL_BYTES) {
    await fs().deleteAsync(modelPath(), { idempotent: true });
    throw new Error('Downloaded model has wrong size, please try again');
  }
}

async function getSession(): Promise<any> {
  if (!session) {
    // Verify the downloaded file before handing its path to native code:
    // a missing/truncated file must be a JS error, never a native crash.
    const info = await fs().getInfoAsync(modelPath());
    if (!info.exists || info.size !== MODEL_BYTES) {
      throw new Error(
        `Model file missing or wrong size (${info.exists ? info.size : 'absent'}), download it again`,
      );
    }
    await markStep(`Opening engine… ${modelPath()} (${info.size} bytes)`);
    const { InferenceSession } = require('onnxruntime-react-native');
    // Absolute minimal create, NO options: invalid EP/option combos can
    // native-crash some ORT RN builds. Defaults are CPU anyway.
    session = await InferenceSession.create(modelPath().replace('file://', ''));
  }
  return session;
}

export type StepCallback = (step: string) => void;

export async function recognize(
  samples: Float32Array,
  sampleRate: number,
  onStep?: StepCallback,
  word?: Word,
): Promise<{
  logProbs: Float32Array;
  frames: number;
  vocabSize: number;
  quality: AudioQuality;
  trimmedSeconds: number;
  originalSeconds: number;
  segment: SegmentInfo;
  // Debug export artifacts: full recording at 16 kHz before cleaning,
  // and the exact cleaned segment the recognizer analyzed.
  raw16k: Float32Array;
  cleanedSamples: Float32Array;
  // Whole-word spectral distance vs the native reference (null =
  // no reference bundled for this word, sequence identity alone).
  spectralDistance: number | null;
}> {
  const step = async (label: string) => {
    onStep?.(label);
    await markStep(label);
  };
  if (!samples || samples.length === 0) throw new Error('No audio captured');
  if (!Number.isFinite(sampleRate) || sampleRate < 4000 || sampleRate > 192000) {
    throw new Error(`Bad sample rate: ${sampleRate}`);
  }
  // Hard caps, whatever the mic reports: max 8s of audio. A misreported
  // sample rate must never explode fbank frames / memory / Viterbi.
  const MAX_SAMPLES_16K = 128000; // 8s at 16 kHz
  const MAX_FRAMES = 800; // 8s at 10ms shift
  const capped = samples.length > sampleRate * 8 ? samples.slice(0, sampleRate * 8) : samples;
  await step('Preparing audio…');
  let mono16k = resampleTo16k(capped, sampleRate);
  if (mono16k.length > MAX_SAMPLES_16K) mono16k = mono16k.slice(0, MAX_SAMPLES_16K);
  // Sanitize: garbage/NaN samples (wrong encoding) must not poison fbank.
  for (let i = 0; i < mono16k.length; i++) {
    const v = mono16k[i];
    if (!Number.isFinite(v)) mono16k[i] = 0;
    else if (v > 1) mono16k[i] = 1;
    else if (v < -1) mono16k[i] = -1;
  }
  // Audio quality pipeline (Tiago: "it's the sound entering"): high-pass,
  // VAD trim, spectral subtraction from the silence noise profile, gate,
  // peak normalize, quality verdict. Bad audio is refused with a tutor
  // message instead of grading garbage. No CMVN (verified unnecessary).
  const cleaned = cleanAudio(mono16k, word?.units ?? []);
  const { quality } = cleaned;
  if (quality.bad) {
    const why =
      quality.verdict === 'too quiet'
        ? "I could barely hear you. Speak close to the phone, in a quiet room, and try again."
        : quality.verdict === 'clipping'
          ? 'That was too loud and distorted. A little farther from the phone, and try again.'
          : "The room is too noisy for me to hear you well. A quieter place, close to the phone, and try again.";
    throw new Error(why);
  }
  await step('Opening engine…');
  const sess = await getSession();
  await step('Engine ready. Analyzing…');
  const { Tensor } = require('onnxruntime-react-native');

  const runCandidate = async (audio: Float32Array) => {
    const fbank = computeFbank(audio);
    const frames = Math.min(fbank.frames, MAX_FRAMES);
    const features = fbank.features.slice(0, frames * 80);
    if (frames < 5) throw new Error('Too short, try again');
    for (let i = 0; i < features.length; i++) {
      if (!Number.isFinite(features[i])) features[i] = 0;
    }
    const x = new Tensor('float32', features, [1, frames, 80]);
    const xLens = new Tensor('int64', BigInt64Array.from([BigInt(frames)]), [1]);
    const out = await sess.run({ x, x_lens: xLens });
    const logProbsTensor = out.log_probs;
    if (!logProbsTensor) throw new Error(`No log_probs in output: ${Object.keys(out).join(',')}`);
    const lenData = out.log_probs_len?.data as BigInt64Array | undefined;
    const outFrames = lenData ? Number(lenData[0]) : logProbsTensor.dims[1];
    const data = logProbsTensor.data as Float32Array;
    const vocabSize = logProbsTensor.dims[2];
    if (!Number.isFinite(vocabSize) || vocabSize <= 0 || vocabSize > 1024) {
      throw new Error(`Bad vocab size: ${vocabSize}`);
    }
    // Bound frames by every source of truth, and COPY the data out of
    // the ORT tensor: its buffer is native-backed and may be freed
    // after run() returns; scoring freed memory = white screen.
    const boundedFrames = Math.max(
      0,
      Math.min(
        Number.isFinite(outFrames) ? outFrames : 0,
        logProbsTensor.dims[1] ?? 0,
        Math.floor(data.length / vocabSize),
        2000,
      ),
    );
    if (boundedFrames < 1) throw new Error('Engine returned no frames');
    return {
      logProbs: new Float32Array(data.subarray(0, boundedFrames * vocabSize)),
      frames: boundedFrames,
      vocabSize,
    };
  };

  // Whole-word spectral identity, computed once on the RAW
  // recording (bench: raw-vs-reference separated truco/think;
  // cleaned-slice CMVN stats did not). Null without a reference.
  const spectralDist = word ? spectralDistance(word.text, mono16k) : null;
  // Segment selection (Tiago, 2026-12-27): the island is where the
  // word is — chosen by duration fit and energy (audioQuality
  // heuristic rank), then identity judges THAT island. Never by
  // phoneme grade: selecting by raw grade was the process error he
  // named, searching the audio for the slice that most resembled
  // the target and grading that. Selecting by identity verdict
  // across candidates proved to be the same harvesting in bench
  // v4 (Cheetos/sheep escaped to ok 67 through another slice), so
  // no candidate shopping at all: first island, identity verdict,
  // phonemes only if identity passes.
  const candidates = cleaned.candidates.length ? cleaned.candidates : [cleaned.samples];
  const chosenIdx = 0;
  const best = await runCandidate(candidates[0]);
  await step('Analysis done');
  await clearStep();
  const segment: SegmentInfo = {
    ...cleaned.segment,
    chosenSeconds: cleaned.segment.candidateSeconds[chosenIdx] ?? cleaned.trimmedSeconds,
    chosenStartSeconds: cleaned.segment.candidateStartsSeconds[chosenIdx] ?? 0,
    chosenMs: Math.round((cleaned.segment.candidateSeconds[chosenIdx] ?? cleaned.trimmedSeconds) * 1000),
    onsetMs: cleaned.segment.candidateOnsetMs[chosenIdx] ?? cleaned.segment.onsetMs,
    offsetMs: cleaned.segment.candidateOffsetMs[chosenIdx] ?? cleaned.segment.offsetMs,
  };
  return {
    logProbs: best.logProbs,
    frames: best.frames,
    vocabSize: best.vocabSize,
    quality,
    trimmedSeconds: segment.chosenSeconds,
    originalSeconds: cleaned.originalSeconds,
    segment,
    raw16k: mono16k,
    cleanedSamples: candidates[chosenIdx],
    spectralDistance: spectralDist,
  };
}

// Diagnostic: create the ORT session and run inference on 1s of silence,
// no microphone involved. Isolates engine vs audio capture.
export async function testEngine(onStep?: StepCallback): Promise<string> {
  const silence = new Float32Array(16000);
  for (let i = 0; i < silence.length; i++) silence[i] = Math.sin(i / 20) * 0.01;
  const { frames, vocabSize } = await recognize(silence, 16000, onStep);
  return `Engine OK: ${frames} frames, ${vocabSize} sounds`;
}
