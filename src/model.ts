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
    const { InferenceSession } = require('onnxruntime-react-native');
    session = await InferenceSession.create(modelPath().replace('file://', ''), {
      executionProviders: ['cpu'],
      graphOptimizationLevel: 'basic',
      intraOpNumThreads: 2,
      interOpNumThreads: 1,
    });
  }
  return session;
}

export async function recognize(
  samples: Float32Array,
  sampleRate: number,
): Promise<{ logProbs: Float32Array; frames: number; vocabSize: number }> {
  if (!samples || samples.length === 0) throw new Error('No audio captured');
  if (!Number.isFinite(sampleRate) || sampleRate < 4000 || sampleRate > 192000) {
    throw new Error(`Bad sample rate: ${sampleRate}`);
  }
  // Cap at 8 seconds: one word never needs more, and it bounds memory.
  const capped = samples.length > sampleRate * 8 ? samples.slice(0, sampleRate * 8) : samples;
  const mono16k = resampleTo16k(capped, sampleRate);
  const { frames, features } = computeFbank(mono16k);
  if (frames < 5) throw new Error('Too short, try again');
  const sess = await getSession();
  const { Tensor } = require('onnxruntime-react-native');
  const x = new Tensor('float32', features, [1, frames, 80]);
  const xLens = new Tensor('int64', BigInt64Array.from([BigInt(frames)]), [1]);
  const out = await sess.run({ x, x_lens: xLens });
  const logProbsTensor = out.log_probs;
  const outFrames = Number((out.log_probs_len.data as BigInt64Array)[0]);
  const data = logProbsTensor.data as Float32Array;
  const vocabSize = logProbsTensor.dims[2];
  return { logProbs: data, frames: Math.min(outFrames, logProbsTensor.dims[1]), vocabSize };
}
