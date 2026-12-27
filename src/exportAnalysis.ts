// Debug export (Tiago's idea, 2026-12-26): one shareable file with
// EVERYTHING from the last attempt — raw recording, cleaned segment
// that was actually analyzed, per-phoneme scores with timing, heard
// phonemes, quality verdict — so he can send it to the assistant and
// we analyze rhythm/pronunciation together against the real audio.
// Format: single .json with WAVs embedded base64 (no zip lib in APK).
// Primary save is user-visible Downloads through Android SAF; a copy
// also stays in the app document directory for Share/fallback.
// Assistant decodes:
//   python3 -c "import json,base64; d=json.load(open(f)); \
//     open('raw.wav','wb').write(base64.b64decode(d['audio']['rawWavBase64']))"
import { Platform, Share } from 'react-native';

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

export type ProofBundle = {
  format: 'english-tutor-proof';
  formatVersion: 1;
  exportedAt: string;
  appVersion: string;
  wordCount: number;
  results: AnalysisReport[];
};

export type SavedExport = {
  filename: string;
  documentUri: string;
  downloadsUri: string | null;
  savedToDownloads: boolean;
  locationLabel: string;
  message: string;
};

const EXPORT_DIRECTORY_FILE = 'export-directory-uri.txt';

function exportStamp(exportedAt: string): string {
  const date = new Date(exportedAt);
  const valid = Number.isNaN(date.getTime()) ? new Date() : date;
  const pad = (value: number) => String(value).padStart(2, '0');
  return (
    `${valid.getFullYear()}${pad(valid.getMonth() + 1)}${pad(valid.getDate())}` +
    `-${pad(valid.getHours())}${pad(valid.getMinutes())}`
  );
}

function exportDirectoryPath(): string {
  return `${fs().documentDirectory}${EXPORT_DIRECTORY_FILE}`;
}

async function rememberedDirectoryUri(): Promise<string | null> {
  try {
    const info = await fs().getInfoAsync(exportDirectoryPath());
    if (!info.exists) return null;
    const uri = (await fs().readAsStringAsync(exportDirectoryPath())).trim();
    return uri.startsWith('content://') ? uri : null;
  } catch {
    return null;
  }
}

async function rememberDirectoryUri(uri: string): Promise<void> {
  try {
    await fs().writeAsStringAsync(exportDirectoryPath(), uri);
  } catch {
    // The export itself already succeeded; the picker may appear next time.
  }
}

async function forgetDirectoryUri(): Promise<void> {
  try {
    await fs().deleteAsync(exportDirectoryPath(), { idempotent: true });
  } catch {
    // A stale URI is retried/replaced on the next export.
  }
}

function decodedUri(uri: string): string {
  try {
    return decodeURIComponent(uri);
  } catch {
    return uri;
  }
}

function isDownloadsUri(uri: string): boolean {
  const decoded = decodedUri(uri).toLowerCase();
  return (
    decoded.includes('primary:download') ||
    decoded.includes('primary:downloads') ||
    decoded.includes('/download/') ||
    decoded.includes('/downloads/')
  );
}

function actualFilename(uri: string, fallback: string): string {
  const decoded = decodedUri(uri);
  const tail = decoded.split('/').pop()?.split(':').pop()?.trim();
  return tail && tail.toLowerCase().endsWith('.json') ? tail : fallback;
}

async function writeToDirectory(
  directoryUri: string,
  filename: string,
  contents: string,
): Promise<string> {
  const saf = fs().StorageAccessFramework;
  // Expo/Android SAF expects the display name without its extension;
  // the JSON MIME type supplies `.json` (passing it can duplicate it).
  const fileUri = await saf.createFileAsync(
    directoryUri,
    filename.replace(/\.json$/i, ''),
    'application/json',
  );
  await saf.writeAsStringAsync(fileUri, contents);
  return fileUri;
}

async function saveJson(filename: string, payload: unknown): Promise<SavedExport> {
  const contents = JSON.stringify(payload);
  const documentUri = `${fs().documentDirectory}${filename}`;

  // Always keep the internal copy first. If SAF is denied/unavailable,
  // the analysis is still preserved and Share remains possible.
  await fs().writeAsStringAsync(documentUri, contents);

  if (Platform.OS !== 'android') {
    return {
      filename,
      documentUri,
      downloadsUri: null,
      savedToDownloads: false,
      locationLabel: 'the app',
      message: `Saved in the app: ${filename}`,
    };
  }

  const saf = fs().StorageAccessFramework;
  let directoryUri = await rememberedDirectoryUri();

  if (directoryUri) {
    try {
      const downloadsUri = await writeToDirectory(directoryUri, filename, contents);
      const savedFilename = actualFilename(downloadsUri, filename);
      const inDownloads = isDownloadsUri(directoryUri) || isDownloadsUri(downloadsUri);
      return {
        filename: savedFilename,
        documentUri,
        downloadsUri,
        savedToDownloads: inDownloads,
        locationLabel: inDownloads ? 'Downloads' : 'the selected folder',
        message: inDownloads
          ? `Saved in Downloads: ${savedFilename}\nAttach this file from Downloads.`
          : `Saved in the selected folder: ${savedFilename}`,
      };
    } catch {
      // Permission may have been revoked or the folder removed. Clear
      // it and ask once below instead of failing the whole export.
      await forgetDirectoryUri();
      directoryUri = null;
    }
  }

  try {
    // Android's folder is named `Download` internally and shown as
    // Downloads. Opening the picker there makes the choice obvious.
    const initialUri = saf.getUriForDirectoryInRoot('Download');
    const permissions = await saf.requestDirectoryPermissionsAsync(initialUri);
    if (!permissions.granted) {
      return {
        filename,
        documentUri,
        downloadsUri: null,
        savedToDownloads: false,
        locationLabel: 'the app',
        message:
          `Downloads was not selected. Saved in the app: ${filename}\n` +
          'Tap Save again and choose Downloads to put it where you can find it.',
      };
    }

    const grantedDirectoryUri = permissions.directoryUri;
    const downloadsUri = await writeToDirectory(
      grantedDirectoryUri,
      filename,
      contents,
    );
    await rememberDirectoryUri(grantedDirectoryUri);
    const savedFilename = actualFilename(downloadsUri, filename);
    const inDownloads =
      isDownloadsUri(grantedDirectoryUri) || isDownloadsUri(downloadsUri);
    return {
      filename: savedFilename,
      documentUri,
      downloadsUri,
      savedToDownloads: inDownloads,
      locationLabel: inDownloads ? 'Downloads' : 'the selected folder',
      message: inDownloads
        ? `Saved in Downloads: ${savedFilename}\nAttach this file from Downloads.`
        : `Saved in the selected folder: ${savedFilename}`,
    };
  } catch {
    return {
      filename,
      documentUri,
      downloadsUri: null,
      savedToDownloads: false,
      locationLabel: 'the app',
      message:
        `Could not save to Downloads. Saved in the app: ${filename}\n` +
        'Tap Save again and choose Downloads.',
    };
  }
}

export async function saveProof(bundle: ProofBundle): Promise<SavedExport> {
  return saveJson(
    `english-tutor-proof-${exportStamp(bundle.exportedAt)}.json`,
    bundle,
  );
}

export async function saveAnalysis(report: AnalysisReport): Promise<SavedExport> {
  const safeWord = report.word.toLowerCase().replace(/[^a-z0-9]+/g, '-');
  return saveJson(
    `english-tutor-analysis-${safeWord}-${exportStamp(report.exportedAt)}.json`,
    report,
  );
}

// Secondary path only: Android/RN Share can drop attachments in some
// targets, so saving to Downloads above is the reliable route.
export async function shareSavedExport(
  saved: SavedExport,
  title: string,
  message?: string,
): Promise<void> {
  let shareUrl = saved.downloadsUri ?? saved.documentUri;
  if (!saved.downloadsUri) {
    try {
      shareUrl = await fs().getContentUriAsync(saved.documentUri);
    } catch {
      // file:// fallback; some targets still accept it
    }
  }
  await Share.share({ title, message: message ?? title, url: shareUrl });
}
