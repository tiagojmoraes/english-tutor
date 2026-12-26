// Reference pronunciation audio: free dictionaryapi.dev (Wikimedia
// recordings, US preferred), cached per word in the document directory
// so repeat listens work offline. Played with expo-audio (already in
// the APK — no new native dependency). Native modules lazy-required.
function fs(): any { return require('expo-file-system/legacy'); }

let player: any = null;

async function cachedAudioUri(word: string): Promise<string> {
  const dir = `${fs().documentDirectory}pronunciations/`;
  const path = `${dir}${word.toLowerCase().replace(/[^a-z'-]/g, '')}.mp3`;
  const info = await fs().getInfoAsync(path);
  if (info.exists && info.size > 0) return path;

  const res = await fetch(
    `https://api.dictionaryapi.dev/api/v2/entries/en/${encodeURIComponent(word)}`,
  );
  if (!res.ok) throw new Error('No pronunciation found for this word yet.');
  const entries = await res.json();
  const audios: string[] = (entries ?? [])
    .flatMap((e: any) => e.phonetics ?? [])
    .map((p: any) => p.audio)
    .filter((a: string) => !!a);
  const url = audios.find((a) => a.includes('-us')) ?? audios[0];
  if (!url) throw new Error('No pronunciation found for this word yet.');

  await fs().makeDirectoryAsync(dir, { intermediates: true }).catch(() => {});
  const dl = await fs().downloadAsync(url, path);
  if (!dl || dl.status !== 200) {
    await fs().deleteAsync(path, { idempotent: true }).catch(() => {});
    throw new Error('Could not download the pronunciation. Check your connection.');
  }
  return path;
}

export async function playPronunciation(word: string, rate = 1): Promise<void> {
  const uri = await cachedAudioUri(word);
  const { createAudioPlayer, setAudioModeAsync } = require('expo-audio');
  await setAudioModeAsync({ allowsRecording: false, playsInSilentMode: true });
  try { player?.remove?.(); } catch { /* ignore */ }
  player = createAudioPlayer({ uri });
  if (rate !== 1) {
    try { player.setPlaybackRate(rate); } catch { /* rate unsupported */ }
  }
  player.play();
}
