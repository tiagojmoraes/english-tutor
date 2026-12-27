// Word bank v1: ~180 common American English words with IPA phoneme units.
// Each unit is one display sound; its characters are ZIPA vocab tokens
// (e.g. "aɪ" = tokens a + ɪ, "tʃ" = t + ʃ). ɚ/ɝ expand to ə˞/ɜ˞.
// American r is written ɹ, matching what ZIPA emits.
export type Word = { text: string; units: string[]; focus: string };

const RAW: [string, string, string][] = [
  // TH sounds
  ['together', 't ə ɡ ɛ ð ɚ', 'TH'], ['think', 'θ ɪ ŋ k', 'TH'], ['this', 'ð ɪ s', 'TH'],
  ['that', 'ð æ t', 'TH'], ['three', 'θ ɹ i', 'TH'], ['thank', 'θ æ ŋ k', 'TH'],
  ['mother', 'm ʌ ð ɚ', 'TH'], ['brother', 'b ɹ ʌ ð ɚ', 'TH'], ['weather', 'w ɛ ð ɚ', 'TH'],
  ['bathroom', 'b æ θ ɹ u m', 'TH'], ['healthy', 'h ɛ l θ i', 'TH'], ['birthday', 'b ɝ θ d eɪ', 'TH'],
  ['the', 'ð ə', 'TH'], ['they', 'ð eɪ', 'TH'], ['them', 'ð ɛ m', 'TH'], ['then', 'ð ɛ n', 'TH'],
  ['thing', 'θ ɪ ŋ', 'TH'], ['through', 'θ ɹ u', 'TH'], ['thousand', 'θ aʊ z ə n d', 'TH'],
  ['other', 'ʌ ð ɚ', 'TH'], ['either', 'i ð ɚ', 'TH'], ['mouth', 'm aʊ θ', 'TH'],
  // ship/sheep, live/leave vowel length
  ['ship', 'ʃ ɪ p', 'short i'], ['sheep', 'ʃ i p', 'long ee'], ['live', 'l ɪ v', 'short i'],
  ['leave', 'l i v', 'long ee'], ['sit', 's ɪ t', 'short i'], ['seat', 's i t', 'long ee'],
  ['fill', 'f ɪ l', 'short i'], ['feel', 'f i l', 'long ee'], ['bit', 'b ɪ t', 'short i'],
  ['beat', 'b i t', 'long ee'], ['rich', 'ɹ ɪ tʃ', 'short i'], ['reach', 'ɹ i tʃ', 'long ee'],
  ['will', 'w ɪ l', 'short i'], ['wheel', 'w i l', 'long ee'], ['pick', 'p ɪ k', 'short i'],
  ['peak', 'p i k', 'long ee'], ['sick', 's ɪ k', 'short i'], ['seek', 's i k', 'long ee'],
  // final R / r-colored
  ['car', 'k ɑ ɹ', 'final R'], ['water', 'w ɔ t ɚ', 'final R'], ['teacher', 't i tʃ ɚ', 'final R'],
  ['work', 'w ɝ k', 'R vowel'], ['world', 'w ɝ l d', 'R vowel'], ['first', 'f ɝ s t', 'R vowel'],
  ['learn', 'l ɝ n', 'R vowel'], ['girl', 'ɡ ɝ l', 'R vowel'], ['morning', 'm ɔ ɹ n ɪ ŋ', 'R'],
  ['door', 'd ɔ ɹ', 'final R'], ['four', 'f ɔ ɹ', 'final R'], ['never', 'n ɛ v ɚ', 'final R'],
  ['better', 'b ɛ t ɚ', 'final R'], ['letter', 'l ɛ t ɚ', 'final R'], ['paper', 'p eɪ p ɚ', 'final R'],
  // -ed endings
  ['missed', 'm ɪ s t', '-ed = t'], ['walked', 'w ɔ k t', '-ed = t'], ['watched', 'w ɑ tʃ t', '-ed = t'],
  ['helped', 'h ɛ l p t', '-ed = t'], ['played', 'p l eɪ d', '-ed = d'], ['lived', 'l ɪ v d', '-ed = d'],
  ['called', 'k ɔ l d', '-ed = d'], ['wanted', 'w ɑ n t ɪ d', '-ed = ɪd'], ['needed', 'n i d ɪ d', '-ed = ɪd'],
  ['started', 's t ɑ ɹ t ɪ d', '-ed = ɪd'], ['worked', 'w ɝ k t', '-ed = t'], ['asked', 'æ s k t', '-ed = t'],
  // clusters
  ['street', 's t ɹ i t', 'cluster'], ['strong', 's t ɹ ɔ ŋ', 'cluster'], ['school', 's k u l', 'cluster'],
  ['speak', 's p i k', 'cluster'], ['spend', 's p ɛ n d', 'cluster'], ['drink', 'd ɹ ɪ ŋ k', 'cluster'],
  ['train', 't ɹ eɪ n', 'cluster'], ['clock', 'k l ɑ k', 'cluster'], ['place', 'p l eɪ s', 'cluster'],
  ['bring', 'b ɹ ɪ ŋ', 'cluster'], ['friend', 'f ɹ ɛ n d', 'cluster'], ['next', 'n ɛ k s t', 'cluster'],
  ['text', 't ɛ k s t', 'cluster'], ['six', 's ɪ k s', 'cluster'], ['box', 'b ɑ k s', 'cluster'],
  // everyday words
  ['hello', 'h ə l oʊ', 'everyday'], ['please', 'p l i z', 'everyday'], ['sorry', 's ɑ ɹ i', 'everyday'],
  ['money', 'm ʌ n i', 'everyday'], ['people', 'p i p ə l', 'everyday'], ['little', 'l ɪ t ə l', 'everyday'],
  ['very', 'v ɛ ɹ i', 'everyday'], ['happy', 'h æ p i', 'everyday'], ['family', 'f æ m ə l i', 'everyday'],
  ['coffee', 'k ɔ f i', 'everyday'], ['today', 't ə d eɪ', 'everyday'], ['tomorrow', 't ə m ɑ ɹ oʊ', 'everyday'],
  ['yesterday', 'j ɛ s t ɚ d eɪ', 'everyday'], ['always', 'ɔ l w eɪ z', 'everyday'], ['nevermind', 'n ɛ v ɚ m aɪ n d', 'everyday'],
  ['question', 'k w ɛ s tʃ ə n', 'everyday'], ['answer', 'æ n s ɚ', 'everyday'], ['listen', 'l ɪ s ə n', 'everyday'],
  ['speak', 's p i k', 'everyday'], ['language', 'l æ ŋ ɡ w ɪ dʒ', 'everyday'], ['english', 'ɪ ŋ ɡ l ɪ ʃ', 'everyday'],
  ['practice', 'p ɹ æ k t ɪ s', 'everyday'], ['important', 'ɪ m p ɔ ɹ t ə n t', 'everyday'],
  ['different', 'd ɪ f ɚ ə n t', 'everyday'], ['beautiful', 'b j u t ɪ f ə l', 'everyday'],
  ['comfortable', 'k ʌ m f t ɚ b ə l', 'everyday'], ['vegetable', 'v ɛ dʒ t ə b ə l', 'everyday'],
  ['chocolate', 'tʃ ɔ k l ə t', 'everyday'], ['business', 'b ɪ z n ə s', 'everyday'],
  ['Wednesday', 'w ɛ n z d eɪ', 'everyday'], ['February', 'f ɛ b ɹ u ɛ ɹ i', 'everyday'],
  ['library', 'l aɪ b ɹ ɛ ɹ i', 'everyday'], ['restaurant', 'ɹ ɛ s t ɚ ɑ n t', 'everyday'],
  ['computer', 'k ə m p j u t ɚ', 'everyday'], ['phone', 'f oʊ n', 'everyday'], ['house', 'h aʊ s', 'everyday'],
  ['home', 'h oʊ m', 'everyday'], ['time', 't aɪ m', 'everyday'], ['year', 'j ɪ ɹ', 'everyday'],
  ['good', 'ɡ ʊ d', 'ʊ vowel'], ['book', 'b ʊ k', 'ʊ vowel'], ['look', 'l ʊ k', 'ʊ vowel'],
  ['food', 'f u d', 'u vowel'], ['school', 's k u l', 'u vowel'], ['blue', 'b l u', 'u vowel'],
  ['cat', 'k æ t', 'æ vowel'], ['bad', 'b æ d', 'æ vowel'], ['man', 'm æ n', 'æ vowel'],
  ['bed', 'b ɛ d', 'ɛ vowel'], ['red', 'ɹ ɛ d', 'ɛ vowel'], ['ten', 't ɛ n', 'ɛ vowel'],
  ['cup', 'k ʌ p', 'ʌ vowel'], ['love', 'l ʌ v', 'ʌ vowel'], ['sun', 's ʌ n', 'ʌ vowel'],
  ['hot', 'h ɑ t', 'ɑ vowel'], ['stop', 's t ɑ p', 'ɑ vowel'], ['job', 'dʒ ɑ b', 'ɑ vowel'],
  ['boy', 'b ɔɪ', 'ɔɪ'], ['toy', 't ɔɪ', 'ɔɪ'], ['voice', 'v ɔɪ s', 'ɔɪ'],
  ['now', 'n aʊ', 'aʊ'], ['how', 'h aʊ', 'aʊ'], ['out', 'aʊ t', 'aʊ'],
  ['day', 'd eɪ', 'eɪ'], ['say', 's eɪ', 'eɪ'], ['way', 'w eɪ', 'eɪ'],
  ['go', 'ɡ oʊ', 'oʊ'], ['know', 'n oʊ', 'oʊ'], ['show', 'ʃ oʊ', 'oʊ'],
  ['my', 'm aɪ', 'aɪ'], ['time', 't aɪ m', 'aɪ'], ['night', 'n aɪ t', 'aɪ'],
  ['judge', 'dʒ ʌ dʒ', 'dʒ'], ['job', 'dʒ ɑ b', 'dʒ'], ['enjoy', 'ɪ n dʒ ɔɪ', 'dʒ'],
  ['watch', 'w ɑ tʃ', 'tʃ'], ['chair', 'tʃ ɛ ɹ', 'tʃ'], ['teacher', 't i tʃ ɚ', 'tʃ'],
  ['she', 'ʃ i', 'ʃ'], ['fish', 'f ɪ ʃ', 'ʃ'], ['wish', 'w ɪ ʃ', 'ʃ'],
  ['zoo', 'z u', 'z'], ['easy', 'i z i', 'z'], ['music', 'm j u z ɪ k', 'z'],
  ['very', 'v ɛ ɹ i', 'v'], ['love', 'l ʌ v', 'v'], ['five', 'f aɪ v', 'v'],
  ['sing', 's ɪ ŋ', 'ŋ'], ['long', 'l ɔ ŋ', 'ŋ'], ['young', 'j ʌ ŋ', 'ŋ'],
  ['window', 'w ɪ n d oʊ', 'w'], ['woman', 'w ʊ m ə n', 'w'], ['week', 'w i k', 'w'],
  ['yellow', 'j ɛ l oʊ', 'j'], ['yes', 'j ɛ s', 'j'], ['you', 'j u', 'j'],
];

export const WORDS: Word[] = RAW.filter(([text], i) => RAW.findIndex(([t]) => t === text) === i).map(
  ([text, ipa, focus]) => ({ text, units: ipa.split(' '), focus }),
);

// Proof corpus (Tiago, 2026-12-26): fixed 20 words covering the sounds
// Brazilians struggle with, spoken in sequence and exported as ONE
// bundle (audio + analysis per word) for joint review with the
// assistant. Coverage: θ think, ð together/this, ʃ sheep/ship,
// ʒ measure, tʃ church, dʒ judge, ŋ think/sing (+ŋk cluster),
// ɪ sit/ship vs i sheep/easy, ʊ woman vs u zoo/music, æ cat, ʌ judge,
// ə together/about, ɚ water/measure, w water/woman, v very, ɹ right/very,
// z zoo/easy/music, s sit/this/sing, aɪ right/light, aʊ about.
export const PROOF_WORDS: Word[] = [
  ['together', 't ə ɡ ɛ ð ɚ'], ['water', 'w ɔ t ɚ'], ['woman', 'w ʊ m ə n'],
  ['music', 'm j u z ɪ k'], ['easy', 'i z i'], ['sit', 's ɪ t'],
  ['sheep', 'ʃ i p'], ['ship', 'ʃ ɪ p'], ['think', 'θ ɪ ŋ k'],
  ['this', 'ð ɪ s'], ['very', 'v ɛ ɹ i'], ['right', 'ɹ aɪ t'],
  ['light', 'l aɪ t'], ['measure', 'm ɛ ʒ ɚ'], ['church', 'tʃ ɝ tʃ'],
  ['judge', 'dʒ ʌ dʒ'], ['sing', 's ɪ ŋ'], ['zoo', 'z u'],
  ['cat', 'k æ t'], ['about', 'ə b aʊ t'],
].map(([text, ipa]) => ({ text, units: ipa.split(' '), focus: 'proof test' }));

// Full dictionary: 125,881 words from the CMU Pronouncing Dictionary,
// converted to IPA units (src/dictData.ts). Never parse it into 125k
// objects (freeze/OOM risk on phone): precompute line-start offsets once
// as a flat Int32Array and parse only the chosen line.
import { DICT } from './dictData';

let lineOffsets: Int32Array | null = null;

export const DICTIONARY_SIZE = 125881;
export function dictionarySize(): number {
  return DICTIONARY_SIZE;
}

function getLineOffsets(): Int32Array {
  if (lineOffsets) return lineOffsets;
  const offsets: number[] = [];
  let start = 0;
  for (let i = 0; i <= DICT.length; i++) {
    if (i === DICT.length || DICT.charCodeAt(i) === 10) {
      if (i > start) offsets.push(start);
      start = i + 1;
    }
  }
  lineOffsets = Int32Array.from(offsets);
  return lineOffsets;
}

function dictionaryWordAt(index: number): Word {
  const offsets = getLineOffsets();
  const start = offsets[index];
  let end = DICT.indexOf('\n', start);
  if (end === -1) end = DICT.length;
  const [text, ...units] = DICT.slice(start, end).split(' ');
  return { text, units, focus: 'dictionary' };
}

export function randomDictionaryWord(except?: string): Word {
  const count = getLineOffsets().length;
  let w = dictionaryWordAt(Math.floor(Math.random() * count));
  while (w.text === except) w = dictionaryWordAt(Math.floor(Math.random() * count));
  return w;
}

// ZIPA vocab (anyspeech/zipa-small-crctc-500k tokens.txt), id = index.
export const VOCAB: string[] = [
  '<blk>', '<sos/eos>', '<unk>', '▁', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l',
  'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', 'æ', 'ç', 'ð', 'ø', 'ħ',
  'ŋ', 'œ', 'ǀ', 'ǁ', 'ǂ', 'ǃ', 'ɐ', 'ɑ', 'ɒ', 'ɓ', 'ɔ', 'ɕ', 'ɖ', 'ɗ', 'ɘ', 'ə', 'ɛ', 'ɜ', 'ɞ',
  'ɟ', 'ɠ', 'ɢ', 'ɣ', 'ɤ', 'ɥ', 'ɦ', 'ɧ', 'ɨ', 'ɪ', 'ɬ', 'ɭ', 'ɮ', 'ɯ', 'ɰ', 'ɱ', 'ɲ', 'ɳ', 'ɴ',
  'ɵ', 'ɶ', 'ɸ', 'ɹ', 'ɺ', 'ɻ', 'ɽ', 'ɾ', 'ʀ', 'ʁ', 'ʂ', 'ʃ', 'ʄ', 'ʈ', 'ʉ', 'ʊ', 'ʋ', 'ʌ', 'ʍ',
  'ʎ', 'ʏ', 'ʐ', 'ʑ', 'ʒ', 'ʔ', 'ʕ', 'ʘ', 'ʙ', 'ʛ', 'ʜ', 'ʝ', 'ʟ', 'ʡ', 'ʢ', 'ʰ', 'ʲ', 'ʷ', 'ʼ',
  'ː', '˞', 'ˠ', 'ˤ', '̃', '̚', '̥', '̩', '̪', '̴', '̺', 'β', 'θ', 'χ', 'ᶑ', 'ⱱ',
];

const TOKEN_ID = new Map(VOCAB.map((t, i) => [t, i]));

// One display unit -> ZIPA token ids. g is the ASCII token for ɡ sound.
export function unitTokens(unit: string): number[] {
  const expanded = unit.replace('ɚ', 'ə˞').replace('ɝ', 'ɜ˞').replace('ɡ', 'g');
  return [...expanded].map((ch) => {
    const id = TOKEN_ID.get(ch);
    if (id === undefined) throw new Error(`No ZIPA token for ${ch}`);
    return id;
  });
}

export function wordTokenIds(word: Word): number[] {
  return word.units.flatMap(unitTokens);
}
