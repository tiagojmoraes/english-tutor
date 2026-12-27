// Debug export (Tiago's idea, 2026-12-26): one shareable file with
// EVERYTHING from the last attempt — raw recording, cleaned segment
// that was actually analyzed, per-phoneme scores with timing, heard
// phonemes, quality verdict — so he can send it to the assistant and
// we analyze rhythm/pronunciation together against the real audio.
// Format: single .json with WAVs embedded base64 (no zip lib in APK,
// expo-sharing not native in current build; RN Share + Android
// content:// URI from expo-file-system). Assistant decodes:
//   python3 -c "import json,base64; d=json.load(open(f)); \
//     open('raw.wav','wb').write(base64.b64decode(d['audio']['rawWavBase64']))"
import { Share } from 'react-native';

function fs(): any {
  return require('expo-file-system/legacy');
}

const B64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';

export function bytesToBase64(bytes: Uint8Array): string {
  let out = '';
  const CHUNK = 0x8000;
  for (let i = 0; i < bytes.length; i += CHUNK) {
    const slice = bytes.subarray(i, i + CHUNK);
    let s = '';
    for (let j = 0; j < slice.length; j += 3) {
      const a = slice[j];
      const b = j + 1 < slice.length ? slice[j + 1] : 0;
      const c = j + 2 < slice.length ? slice[j + 2] : 0;
      s += B64[a >> 2];
      s += B64[((a & 3) << 4) | (b >> 4)];
      s += j + 1 < slice.length ? B64[((b & 15) << 2) | (c >> 6)] : '=';
      s += j + 2 < slice.length ? B64[c & 63] : '=';
    }
    out += s;
  }
  return out;
}

// 16-bit mono WAV from float samples in [-1, 1].
export function encodeWavBase64(samples: Float32Array, sampleRate: number): string {
  const dataBytes = samples.length * 2;
  const bytes = new Uint8Array(44 + dataBytes);
  const view = new DataView(bytes.buffer);
  const tag = (off: number, s: string) => {
    for (let i = 0; i < 4; i++) bytes[off + i] = s.charCodeAt(i);
  };
  tag(0, 'RIFF');
  view.setUint32(4, 36 + dataBytes, true);
  tag(8, 'WAVE');
  tag(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  tag(36, 'data');
  view.setUint32(40, dataBytes, true);
  for (let i = 0; i < samples.length; i++) {
    const v = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, Math.round(v * 32767), true);
  }
  return bytesToBase64(bytes);
}

export type AnalysisReport = {
  format: 'english-tutor-analysis';
  formatVersion: 1;
  exportedAt: string;
  appVersion: string;
  word: string;
  focus: string;
  ipaUnits: string[];
  overallGrade: number | null; // 0..100
  heard: string | null;
  units: {
    unit: string;
    score: number; // 0..100
    color: string;
    gop: number; // peak log-prob before logistic grade
    startMs: number | null; // aligned span in cleaned segment, 10 ms frames
    endMs: number | null;
  }[];
  error: string | null;
  audio: {
    captureSampleRate: number;
    captureSeconds: number;
    capturePeak: number;
    encoding: string;
    buffers: number;
    bufferBytes: number;
    segments: number | null;
    chosenSeconds: number | null;
    chosenStartSeconds: number | null;
    expectedSeconds: number | null;
    candidateSeconds: number[] | null;
    snrDb: number | null;
    qualityPeak: number | null;
    clippingPct: number | null;
    speechRms: number | null;
    noiseRms: number | null;
    verdict: string | null;
    // Raw = full recording resampled to 16 kHz mono, before cleaning.
    // Cleaned = exact segment the recognizer analyzed (16 kHz mono).
    rawWavBase64: string;
    cleanedWavBase64: string | null;
    wavSampleRate: 16000;
  };
};

export function appVersion(): string {
  try {
    const Constants = require('expo-constants').default;
    return String(
      Constants.expoConfig?.version ?? Constants.nativeApplicationVersion ?? 'unknown',
    );
  } catch {
    return 'unknown';
  }
}

// Write the report JSON to document directory and open the Android
// share sheet with its content:// URI. Returns the file path so the
// UI can show it as fallback if sharing is unavailable.
export type ProofBundle = {
  format: 'english-tutor-proof';
  formatVersion: 1;
  exportedAt: string;
  appVersion: string;
  wordCount: number;
  results: AnalysisReport[];
};

export async function shareProof(bundle: ProofBundle): Promise<string> {
  const stamp = bundle.exportedAt.replace(/[:.]/g, '-');
  return shareJson(`proof-test-${stamp}.json`, bundle, 'English Tutor proof test');
}

export async function shareAnalysis(report: AnalysisReport): Promise<string> {
  const stamp = report.exportedAt.replace(/[:.]/g, '-');
  const name = `analysis-${report.word}-${stamp}.json`;
  return shareJson(
    name,
    report,
    `English Tutor analysis: ${report.word}`,
    `English Tutor analysis: ${report.word} (grade ${report.overallGrade ?? '—'})`,
  );
}

async function shareJson(
  name: string,
  payload: unknown,
  title: string,
  message?: string,
): Promise<string> {
  const uri = `${fs().documentDirectory}${name}`;
  await fs().writeAsStringAsync(uri, JSON.stringify(payload));
  let shareUrl = uri;
  try {
    shareUrl = await fs().getContentUriAsync(uri);
  } catch {
    // file:// fallback; some targets still accept it
  }
  await Share.share({ title, message: message ?? title, url: shareUrl });
  return uri;
}
