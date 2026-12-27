// Free-decode naming (gate v8, 2026-12-27): the free path hears
// without knowing the target, then searches the 125,881-word
// dictionary for the word that best explains the sound. Candidates
// by token edit distance to the greedy decode, re-ranked by CTC.
// Bench: seven/six named "cel", estoico/young named "esau" — the
// free path proves "another word" even when it cannot yet name the
// exact word said. Dictionary parsed once into typed arrays, never
// 125k objects (that parse crashed the app on open in v0.2).
import { DICT } from './dictData';
import { unitTokens } from './words';

type DictIndex = {
  words: string[];
  offsets: Int32Array; // token start per entry, length+1
  tokens: Uint8Array;
  byWord: Map<string, number>;
};

let index: DictIndex | null = null;

function buildIndex(): DictIndex {
  const words: string[] = [];
  const offsets: number[] = [0];
  const tokens: number[] = [];
  const byWord = new Map<string, number>();
  for (const line of DICT.split('\n')) {
    if (!line) continue;
    const parts = line.split(' ');
    const toks: number[] = [];
    let ok = parts.length > 1;
    for (let i = 1; i < parts.length && ok; i++) {
      const t = unitTokens(parts[i]);
      if (!t || !t.length) ok = false;
      else toks.push(...t);
    }
    if (!ok) continue;
    if (!byWord.has(parts[0])) byWord.set(parts[0], words.length);
    words.push(parts[0]);
    tokens.push(...toks);
    offsets.push(tokens.length);
  }
  return {
    words,
    offsets: Int32Array.from(offsets),
    tokens: Uint8Array.from(tokens),
    byWord,
  };
}

function lev(a: number[], b: Uint8Array, start: number, len: number): number {
  let prev = Array.from({ length: len + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const cur = [i];
    for (let j = 1; j <= len; j++) {
      cur[j] = Math.min(
        prev[j] + 1,
        cur[j - 1] + 1,
        prev[j - 1] + (a[i - 1] === b[start + j - 1] ? 0 : 1),
      );
    }
    prev = cur;
  }
  return prev[len];
}

export type Naming = {
  namedWord: string; // best dictionary word explaining the sound
  namedDelta: number; // CTC(named) - CTC(target); >0 another word wins
};

export function nameSpoken(
  heardTokens: number[],
  targetWord: string,
  ctc: (tokens: number[]) => number,
): Naming {
  if (!index) index = buildIndex();
  const { words, offsets, tokens, byWord } = index;
  const cands: { entry: number; dist: number; ntok: number }[] = [];
  for (let e = 0; e < words.length; e++) {
    const ntok = offsets[e + 1] - offsets[e];
    if (Math.abs(ntok - heardTokens.length) > 4) continue;
    const dist = lev(heardTokens, tokens, offsets[e], ntok);
    if (dist <= 5) cands.push({ entry: e, dist, ntok });
  }
  cands.sort((a, b) => a.dist - b.dist || a.ntok - b.ntok);
  let bestWord = '';
  let bestCtc = -Infinity;
  for (const c of cands.slice(0, 300)) {
    const toks = Array.from(tokens.subarray(offsets[c.entry], offsets[c.entry + 1]));
    const v = ctc(toks);
    if (v > bestCtc) {
      bestCtc = v;
      bestWord = words[c.entry];
    }
  }
  const targetEntry = byWord.get(targetWord);
  const targetCtc =
    targetEntry === undefined
      ? null
      : ctc(Array.from(tokens.subarray(offsets[targetEntry], offsets[targetEntry + 1])));
  return {
    namedWord: bestWord,
    namedDelta: bestCtc === -Infinity ? 0 : bestCtc - (targetCtc ?? 0),
  };
}
