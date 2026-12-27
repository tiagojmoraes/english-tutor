// Audio capture via WAV file written by the native stream, NOT via
// onBuffer ArrayBuffers. Why: expo-audio Android emits each buffer as a
// NativeArrayBuffer over a sliced ByteBuffer whose capacity is the full
// 100ms read size; if the JNI layer exposes capacity instead of the
// trimmed limit, every chunk arrives padded with trailing zeros and the
// speech is time-stretched with silence gaps (Tiago: "water" heard as
// /poraa/, grade 0). The file writer appends exactly bytesRead per read,
// so the WAV on disk is sample-exact. Encoding int16 (safest PCM path),
// converted here Int16 -> Float32 /32768.

export type CapturedAudio = {
  samples: Float32Array;
  sampleRate: number;
  channels: number;
  encoding: string;
  seconds: number;
  peak: number;
  fileBytes: number;
  // Original WAV file bytes, untouched: raw export ships THESE, never
  // a re-encode of converted/resampled samples (Tiago, 2026-12-27:
  // exported raw already sounded cut, not fluid as spoken).
  rawBytes: Uint8Array;
  frames: number;
  discontinuities: number; // sample-to-sample jumps > 0.5 (splice/gap sign)
  maxJump: number;
  longestZeroRunMs: number; // longest run of exact-zero samples
  zeroPct: number;
};

const B64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
const B64REV: Record<string, number> = {};
for (let i = 0; i < B64.length; i++) B64REV[B64[i]] = i;

export function base64ToBytes(b64: string): Uint8Array {
  const clean = b64.replace(/[^A-Za-z0-9+/=]/g, '');
  const len = Math.floor((clean.length * 3) / 4);
  const out = new Uint8Array(len);
  let o = 0;
  for (let i = 0; i < clean.length; i += 4) {
    const a = B64REV[clean[i]] ?? 0;
    const b = B64REV[clean[i + 1]] ?? 0;
    const c = clean[i + 2] === '=' ? 0 : B64REV[clean[i + 2]] ?? 0;
    const d = clean[i + 3] === '=' ? 0 : B64REV[clean[i + 3]] ?? 0;
    if (o < len) out[o++] = (a << 2) | (b >> 4);
    if (o < len && clean[i + 2] !== '=') out[o++] = ((b & 15) << 4) | (c >> 2);
    if (o < len && clean[i + 3] !== '=') out[o++] = ((c & 3) << 6) | d;
  }
  return out.subarray(0, o);
}

// Parse a WAV (RIFF) file: walk chunks, read fmt + data, convert to mono
// Float32 in [-1, 1]. Supports PCM int16 (format 1) and float32 (format 3).
export function parseWav(bytes: Uint8Array): CapturedAudio {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const tag = (off: number) =>
    String.fromCharCode(bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]);
  if (bytes.length < 44 || tag(0) !== 'RIFF' || tag(8) !== 'WAVE') {
    throw new Error('Recording file is not WAV');
  }
  let format = 1;
  let channels = 1;
  let sampleRate = 16000;
  let bits = 16;
  let dataOff = -1;
  let dataLen = 0;
  let off = 12;
  while (off + 8 <= bytes.length) {
    const id = tag(off);
    const size = view.getUint32(off + 4, true);
    if (id === 'fmt ') {
      format = view.getUint16(off + 8, true);
      channels = view.getUint16(off + 10, true);
      sampleRate = view.getUint32(off + 12, true);
      bits = view.getUint16(off + 22, true);
    } else if (id === 'data') {
      dataOff = off + 8;
      dataLen = Math.min(size, bytes.length - dataOff);
      break;
    }
    off += 8 + size + (size % 2);
  }
  if (dataOff < 0) throw new Error('WAV has no data chunk');
  const bytesPerSample = bits / 8;
  const frames = Math.floor(dataLen / (bytesPerSample * Math.max(channels, 1)));
  const samples = new Float32Array(frames);
  let peak = 0;
  let discontinuities = 0;
  let maxJump = 0;
  let zeroRun = 0;
  let longestZeroRun = 0;
  let zeroCount = 0;
  let prev = 0;
  for (let i = 0; i < frames; i++) {
    let sum = 0;
    for (let ch = 0; ch < channels; ch++) {
      const p = dataOff + (i * channels + ch) * bytesPerSample;
      sum +=
        format === 3 && bits === 32
          ? view.getFloat32(p, true)
          : view.getInt16(p, true) / 32768;
    }
    const v = sum / Math.max(channels, 1);
    samples[i] = v;
    peak = Math.max(peak, Math.abs(v));
    if (i > 0) {
      const jump = Math.abs(v - prev);
      if (jump > maxJump) maxJump = jump;
      if (jump > 0.5) discontinuities++;
    }
    prev = v;
    if (v === 0) {
      zeroCount++;
      zeroRun++;
      if (zeroRun > longestZeroRun) longestZeroRun = zeroRun;
    } else zeroRun = 0;
  }
  return {
    samples,
    sampleRate,
    channels,
    encoding: format === 3 ? 'float32' : 'int16',
    seconds: sampleRate > 0 ? frames / sampleRate : 0,
    peak,
    fileBytes: bytes.length,
    rawBytes: bytes,
    frames,
    discontinuities,
    maxJump,
    longestZeroRunMs: sampleRate > 0 ? (longestZeroRun / sampleRate) * 1000 : 0,
    zeroPct: frames ? (zeroCount / frames) * 100 : 0,
  };
}

function fs(): any {
  return require('expo-file-system/legacy');
}

// Unique URI per recording: the native writer APPENDS to an existing
// file, so reusing a name would concatenate old audio.
export function recordingUri(): string {
  return `${fs().cacheDirectory}capture-${Date.now()}.wav`;
}

export async function readCapturedWav(uri: string): Promise<CapturedAudio> {
  const b64: string = await fs().readAsStringAsync(uri, { encoding: 'base64' });
  const audio = parseWav(base64ToBytes(b64));
  try {
    await fs().deleteAsync(uri, { idempotent: true });
  } catch {
    // ignore cleanup failure
  }
  return audio;
}
