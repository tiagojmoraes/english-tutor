// Reference pronunciation audio with layered free sources, cached per
// word so repeat listens work offline. Played with expo-audio (already
// in the APK — no new native dependency). Native modules lazy-required.
//
// Sources, in order:
//   1. dictionaryapi.dev (US recording preferred, then any accent)
//   2. Wikimedia Commons / Wiktionary recordings (En-us-<word>.ogg …)
//   3. Google dictionary static audio (Oxford pattern, then dated one)
// Every candidate is verified (HEAD, falling back to a 1-byte range
// GET) before download, downloads carry a real User-Agent (some CDNs
// reject the default downloader), and a file only counts as cached
// when it is big enough to be audio — a tiny error page never poisons
// the cache. The friendly error appears only after every source fails.

function fs(): any { return require('expo-file-system/legacy'); }

let player: any = null;

const UA =
  'Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 (KHTML, like Gecko) ' +
  'Chrome/120.0 Mobile Safari/537.36 EnglishTutor/0.2';
const HEADERS = { 'User-Agent': UA, Accept: 'audio/*,*/*;q=0.8' };
const MIN_AUDIO_BYTES = 2000;

export type PronunciationCandidate = { url: string; source: string };

async function fetchWithTimeout(
  url: string,
  init: RequestInit = {},
  timeoutMs = 8000,
): Promise<Response> {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    return await fetch(url, {
      ...init,
      signal: ctrl.signal,
      headers: { ...HEADERS, ...(init.headers as Record<string, string> | undefined) },
    });
  } finally {
    clearTimeout(timer);
  }
}

// One retry on network/timeout failure; HTTP errors return as-is.
async function fetchRetry(url: string, init: RequestInit = {}): Promise<Response> {
  try {
    return await fetchWithTimeout(url, init);
  } catch {
    return fetchWithTimeout(url, init);
  }
}

async function dictionaryApiCandidates(word: string): Promise<PronunciationCandidate[]> {
  try {
    const res = await fetchRetry(
      `https://api.dictionaryapi.dev/api/v2/entries/en/${encodeURIComponent(word)}`,
    );
    if (!res.ok) return [];
    const entries = await res.json();
    const audios: string[] = (entries ?? [])
      .flatMap((e: any) => e.phonetics ?? [])
      .map((p: any) => p.audio)
      .filter((a: string) => !!a)
      .map((a: string) => (a.startsWith('//') ? `https:${a}` : a));
    const us = audios.filter((a) => a.includes('-us'));
    const rest = audios.filter((a) => !a.includes('-us'));
    return [...us, ...rest].map((url) => ({ url, source: 'dictionaryapi.dev' }));
  } catch {
    return [];
  }
}

async function wikimediaCandidates(word: string): Promise<PronunciationCandidate[]> {
  const titles = [
    `En-us-${word}.ogg`,
    `En-US-${word}.ogg`,
    `en-us-${word}.ogg`,
    `En-uk-${word}.ogg`,
    `En-${word}.ogg`,
  ];
  try {
    const api =
      'https://commons.wikimedia.org/w/api.php?action=query&prop=imageinfo' +
      '&iiprop=url&format=json&titles=' +
      titles.map((t) => encodeURIComponent(`File:${t}`)).join('|');
    const res = await fetchRetry(api);
    if (!res.ok) return [];
    const data = await res.json();
    const pages = Object.values<any>(data?.query?.pages ?? {});
    const byTitle = new Map<string, string>();
    for (const page of pages) {
      const url = page?.imageinfo?.[0]?.url;
      if (url && page.title) byTitle.set(String(page.title).toLowerCase(), url);
    }
    const out: PronunciationCandidate[] = [];
    for (const t of titles) {
      const url = byTitle.get(`file:${t}`.toLowerCase());
      if (url) out.push({ url, source: 'Wikimedia Commons' });
    }
    return out;
  } catch {
    return [];
  }
}

function googleCandidates(word: string): PronunciationCandidate[] {
  const slug = word.toLowerCase().replace(/[^a-z'-]/g, '');
  if (!slug) return [];
  return [
    {
      url: `https://ssl.gstatic.com/dictionary/static/sounds/oxford/${slug}--_us_1.mp3`,
      source: 'Google dictionary',
    },
    {
      url: `https://ssl.gstatic.com/dictionary/static/sounds/20200429/${slug}--_us_1.mp3`,
      source: 'Google dictionary',
    },
  ];
}

// All candidates for a word, best first, de-duplicated. Pure network
// discovery (no expo imports) so it can be exercised from node.
export async function pronunciationCandidates(
  word: string,
): Promise<PronunciationCandidate[]> {
  const clean = word.trim().toLowerCase();
  const [dict, wiki] = await Promise.all([
    dictionaryApiCandidates(clean),
    wikimediaCandidates(clean),
  ]);
  const seen = new Set<string>();
  return [...dict, ...wiki, ...googleCandidates(clean)].filter((c) => {
    if (seen.has(c.url)) return false;
    seen.add(c.url);
    return true;
  });
}

// Verify a candidate really serves audio: HEAD first, 1-byte range GET
// when HEAD is refused. Content-Length, when present, must be audio-sized.
export async function verifyCandidate(url: string): Promise<boolean> {
  try {
    let res = await fetchRetry(url, { method: 'HEAD' });
    if (res.status === 405 || res.status === 403 || res.status === 501) {
      res = await fetchRetry(url, { headers: { Range: 'bytes=0-0' } });
    }
    if (!res.ok && res.status !== 206) return false;
    const len = Number(res.headers.get('content-length') ?? '0');
    const range = res.headers.get('content-range') ?? '';
    const total = Number(range.split('/')[1] ?? '0');
    const size = total || len;
    return size === 0 || size >= MIN_AUDIO_BYTES;
  } catch {
    return false;
  }
}

function extensionOf(url: string): string {
  const m = url.split('?')[0].match(/\.(mp3|ogg|m4a|wav)$/i);
  return m ? m[1].toLowerCase() : 'mp3';
}

async function cachedAudioUri(word: string): Promise<string> {
  const dir = `${fs().documentDirectory}pronunciations/`;
  const base = word.toLowerCase().replace(/[^a-z'-]/g, '');
  await fs().makeDirectoryAsync(dir, { intermediates: true }).catch(() => {});

  // Cache hit only when the file is big enough to be real audio.
  for (const ext of ['mp3', 'ogg', 'm4a', 'wav']) {
    const path = `${dir}${base}.${ext}`;
    const info = await fs().getInfoAsync(path).catch(() => null);
    if (info?.exists) {
      if ((info.size ?? 0) >= MIN_AUDIO_BYTES) return path;
      await fs().deleteAsync(path, { idempotent: true }).catch(() => {});
    }
  }

  const candidates = await pronunciationCandidates(word);
  for (const candidate of candidates) {
    if (!(await verifyCandidate(candidate.url))) continue;
    const path = `${dir}${base}.${extensionOf(candidate.url)}`;
    for (let attempt = 0; attempt < 2; attempt++) {
      try {
        const dl = await fs().downloadAsync(candidate.url, path, { headers: HEADERS });
        const info = await fs().getInfoAsync(path).catch(() => null);
        if (dl?.status === 200 && (info?.size ?? 0) >= MIN_AUDIO_BYTES) return path;
      } catch {
        // fall through to retry / next source
      }
      await fs().deleteAsync(path, { idempotent: true }).catch(() => {});
    }
  }
  throw new Error(
    'No pronunciation found for this word yet. Check your connection and try again.',
  );
}

// Returns a note for the UI when slow playback had to fall back to
// normal speed; null when everything played as asked.
export async function playPronunciation(
  word: string,
  rate = 1,
): Promise<string | null> {
  const uri = await cachedAudioUri(word);
  const { createAudioPlayer, setAudioModeAsync } = require('expo-audio');
  await setAudioModeAsync({ allowsRecording: false, playsInSilentMode: true });
  try { player?.remove?.(); } catch { /* ignore */ }
  player = createAudioPlayer({ uri });
  let note: string | null = null;
  if (rate !== 1) {
    let applied = false;
    try {
      player.setPlaybackRate(rate);
      applied = true;
    } catch { /* try the property below */ }
    if (!applied) {
      try {
        player.playbackRate = rate;
        applied = true;
      } catch { /* rate unsupported on this device */ }
    }
    if (!applied) note = 'Slow playback is not available here — playing at normal speed.';
  }
  player.play();
  return note;
}
