// ZIPA small CR-CTC phoneme recognizer (CC BY 4.0), 52 MB q4 ONNX copy from
// the Pronunciada repo on Hugging Face. Downloaded once on first use into
// the app document directory; never committed to git, voice never leaves
// the phone. Inference: onnxruntime-react-native, input fbank [1,T,80].
import * as FileSystem from 'expo-file-system/legacy';
import { InferenceSession, Tensor } from 'onnxruntime-react-native';
import { computeFbank, resampleTo16k } from './fbank';

const MODEL_URL =
  'https://huggingface.co/kimitonatsu/pronunciada/resolve/main/zipa-small-crctc-500k/model.q4-fast.onnx';
export const MODEL_BYTES = 52257124;
const MODEL_PATH = `${FileSystem.documentDirectory}zipa-small-q4.onnx`;

let session: InferenceSession | null = null;

export async function modelReady(): Promise<boolean> {
  const info = await FileSystem.getInfoAsync(MODEL_PATH);
  return info.exists && info.size === MODEL_BYTES;
}

export async function downloadModel(onProgress: (fraction: number) => void): Promise<void> {
  const task = FileSystem.createDownloadResumable(MODEL_URL, MODEL_PATH, {}, (p) => {
    if (p.totalBytesExpectedToWrite > 0) {
      onProgress(p.totalBytesWritten / p.totalBytesExpectedToWrite);
    }
  });
  const result = await task.downloadAsync();
  if (!result) throw new Error('Download did not finish');
  const info = await FileSystem.getInfoAsync(MODEL_PATH);
  if (!info.exists || info.size !== MODEL_BYTES) {
    await FileSystem.deleteAsync(MODEL_PATH, { idempotent: true });
    throw new Error('Downloaded model has wrong size, please try again');
  }
}

async function getSession(): Promise<InferenceSession> {
  if (!session) {
    session = await InferenceSession.create(MODEL_PATH.replace('file://', ''));
  }
  return session;
}

export async function recognize(
  samples: Float32Array,
  sampleRate: number,
): Promise<{ logProbs: Float32Array; frames: number; vocabSize: number }> {
  const mono16k = resampleTo16k(samples, sampleRate);
  const { frames, features } = computeFbank(mono16k);
  if (frames < 5) throw new Error('Too short, try again');
  const sess = await getSession();
  const x = new Tensor('float32', features, [1, frames, 80]);
  const xLens = new Tensor('int64', BigInt64Array.from([BigInt(frames)]), [1]);
  const out = await sess.run({ x, x_lens: xLens });
  const logProbsTensor = out.log_probs;
  const outFrames = Number((out.log_probs_len.data as BigInt64Array)[0]);
  const data = logProbsTensor.data as Float32Array;
  const vocabSize = logProbsTensor.dims[2];
  return { logProbs: data, frames: Math.min(outFrames, logProbsTensor.dims[1]), vocabSize };
}
