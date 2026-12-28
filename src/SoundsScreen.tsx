import { useCallback, useEffect, useRef, useState } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';
import { requestRecordingPermissionsAsync, setAudioModeAsync, useAudioStream } from 'expo-audio';
import { PROOF_WORDS, WORDS, Word, dictionarySize, randomDictionaryWord } from './words';
import { downloadModel, modelReady, recognize, testEngine } from './model';
import { clearStep, markStep, readLastStep } from './diag';
import { ScoreResult, scoreWord } from './score';
import { acousticEvidence } from './spectral';
import { ThreeAnalyses, analysisLines, buildAnalyses } from './analyses';
import { AttemptEvidence, CombinedDecision, combineAttempts } from './attempts';
import { saveAttempt } from './db';
import { CapturedAudio, readCapturedWav, recordingUri } from './audioCapture';
import { playPronunciation } from './pronounce';
import {
  AnalysisReport,
  appVersion,
  bytesToBase64,
  encodeWavBase64,
  prepareAnalysis,
  prepareProof,
  prepareSession,
  saveAnalysis,
  saveProof,
  sharePreparedExport,
} from './exportAnalysis';

type Phase = 'checking' | 'needModel' | 'downloading' | 'ready' | 'recording' | 'scoring';

function randomWord(except?: string): Word {
  let w = WORDS[Math.floor(Math.random() * WORDS.length)];
  while (w.text === except) w = WORDS[Math.floor(Math.random() * WORDS.length)];
  return w;
}

export default function SoundsScreen() {
  const [phase, setPhase] = useState<Phase>('checking');
  const [progress, setProgress] = useState(0);
  const [word, setWord] = useState<Word>(() => WORDS[0]);
  const [result, setResult] = useState<ScoreResult | null>(null);
  const [analyses, setAnalyses] = useState<ThreeAnalyses | null>(null);
  const [combined, setCombined] = useState<CombinedDecision | null>(null);
  // Doubt-repeat (Tiago): a repeat is a second sample, not the same
  // exam — nobody speaks identically twice. Attempts tracked per
  // word for the sitting (exported); the live sequence resets when
  // he leaves the word, so stale doubt never combines across words.
  const attemptsByWord = useRef<Map<string, AttemptEvidence[]>>(new Map());
  const attemptSequence = useRef<AttemptEvidence[]>([]);
  const [error, setError] = useState('');
  const [stepText, setStepText] = useState('');
  const [lastStep, setLastStep] = useState('');
  const [testResult, setTestResult] = useState('');
  const bufferCount = useRef(0);
  const bufferBytes = useRef(0);
  const rateRef = useRef(16000);
  const fileUriRef = useRef('');
  const startGapMsRef = useRef(0);
  const [audioDiag, setAudioDiag] = useState('');
  const [listenMsg, setListenMsg] = useState('');
  const [exportMsg, setExportMsg] = useState('');
  const [hasExport, setHasExport] = useState(false);
  const lastReport = useRef<AnalysisReport | null>(null);
  // Session bundle: every analysis of this sitting, so several words
  // share in ONE file instead of one share per word (repeated
  // same-file deliveries, Tiago 2026-12-27). The collection persists
  // across word changes, results and errors with NO time limit: the
  // button stays visible while he keeps speaking, and the bundle is
  // cleared only after a successful share or an explicit clear
  // (Tiago 2026-12-27: "enquanto eu estiver falando tem que aparecer
  // continuar o botão... se passou um minuto não tem nada a ver").
  const sessionReports = useRef<AnalysisReport[]>([]);
  const [sessionCount, setSessionCount] = useState(0);
  const collectSession = (report: AnalysisReport) => {
    sessionReports.current = [...sessionReports.current, report];
    setSessionCount(sessionReports.current.length);
  };
  const clearSession = useCallback(() => {
    sessionReports.current = [];
    setSessionCount(0);
    setExportMsg('');
  }, []);
  // Proof test: fixed corpus spoken in sequence, exported as one bundle.
  const [proofIndex, setProofIndex] = useState<number | null>(null);
  const [proofDone, setProofDone] = useState(false);
  const proofReports = useRef<(AnalysisReport | null)[]>(
    PROOF_WORDS.map(() => null),
  );
  const proofIndexRef = useRef<number | null>(null);
  proofIndexRef.current = proofIndex;
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const [level, setLevel] = useState(0); // live input level 0..1 (peak)
  const [secondsLeft, setSecondsLeft] = useState(4);
  const recordingRef = useRef(false);
  const speechSeenRef = useRef(false);
  const silenceMsRef = useRef(0);
  const recordedMsRef = useRef(0);
  const stopRef = useRef<() => void>(() => {});

  const { stream } = useAudioStream({
    sampleRate: 16000,
    channels: 1,
    // int16 + WAV file capture: onBuffer ArrayBuffers may arrive padded
    // to the native 100ms read capacity (time-stretched speech, grade 0).
    // Samples come from the file; buffers drive the live level meter and
    // silence auto-stop (Tiago's 5.9s recording was mostly silence).
    encoding: 'int16',
    onBuffer: (buffer) => {
      rateRef.current = buffer.sampleRate;
      bufferCount.current += 1;
      bufferBytes.current += buffer.data.byteLength;
      if (!recordingRef.current) return;
      const view = new Int16Array(buffer.data);
      let peak = 0;
      let sum = 0;
      // Padded tail is zeros, so peak/RMS over the buffer is still a
      // usable level signal (never overstates the voice).
      for (let i = 0; i < view.length; i++) {
        const v = view[i] / 32768;
        const a = Math.abs(v);
        if (a > peak) peak = a;
        sum += v * v;
      }
      const rms = view.length ? Math.sqrt(sum / view.length) : 0;
      setLevel(peak);
      const bufferMs = (view.length / Math.max(buffer.sampleRate, 1)) * 1000;
      recordedMsRef.current += bufferMs;
      if (rms > 0.015 || peak > 0.08) {
        speechSeenRef.current = true;
        silenceMsRef.current = 0;
      } else if (speechSeenRef.current) {
        silenceMsRef.current += bufferMs;
        // ~0.9s of silence after speech: stop by itself. Shorter
        // window = less talking around the word in the capture.
        if (silenceMsRef.current > 900 && recordedMsRef.current > 700) {
          recordingRef.current = false;
          stopRef.current();
        }
      }
    },
  });

  useEffect(() => {
    modelReady()
      .then((ok) => setPhase(ok ? 'ready' : 'needModel'))
      .catch(() => setPhase('needModel'));
    void readLastStep().then(setLastStep);
  }, []);

  const runEngineTest = useCallback(async () => {
    setTestResult('');
    setError('');
    setPhase('scoring');
    try {
      setTestResult(await testEngine(setStepText));
    } catch (e) {
      const detail = e instanceof Error ? e.message : String(e);
      setTestResult(`Engine test failed: ${detail}`);
    } finally {
      setStepText('');
      setPhase('ready');
    }
  }, []);

  const startDownload = useCallback(async () => {
    setPhase('downloading');
    setError('');
    try {
      await downloadModel(setProgress);
      setPhase('ready');
    } catch (e) {
      setError('Download failed. Check your connection and try again.');
      setPhase('needModel');
    }
  }, []);

  const captureDiag = (a: CapturedAudio) => ({
    captureFrames: a.frames,
    captureChannels: a.channels,
    captureFileBytes: a.fileBytes,
    discontinuities: a.discontinuities,
    maxJump: a.maxJump,
    longestZeroRunMs: Math.round(a.longestZeroRunMs),
    zeroPct: Math.round(a.zeroPct * 10) / 10,
    bufferFrames: Math.floor(bufferBytes.current / 2),
    frameDelta: Math.floor(bufferBytes.current / 2) - a.frames,
    startGapMs: startGapMsRef.current,
  });

  const stopAndScore = useCallback(async () => {
    if (timer.current) clearTimeout(timer.current);
    recordingRef.current = false;
    setLevel(0);
    setStepText('Got it — analyzing your sounds…');
    setPhase('scoring');
    let captured: CapturedAudio | null = null;
    try {
      const meta = await stream.stopFileRecordingAsync();
      try { stream.stop(); } catch { /* already stopped */ }
      const audio = await readCapturedWav(meta.uri);
      captured = audio;
      const diag =
        `audio: ${audio.sampleRate} Hz · ${audio.seconds.toFixed(1)}s · ` +
        `${audio.samples.length} samples · peak ${audio.peak.toFixed(2)} · ` +
        `${audio.encoding} · buffers ${bufferCount.current} (${bufferBytes.current} B)`;
      setAudioDiag(diag);
      await markStep(diag);
      if (audio.seconds < 0.3) throw new Error('short');
      const {
        logProbs, frames, vocabSize, quality, trimmedSeconds, segment,
        cleanedSamples, spectralDistance,
      } = await recognize(audio.samples, audio.sampleRate, setStepText, word);
      setAudioDiag(
        `${diag} · segments ${segment.count} · chosen ${segment.chosenSeconds.toFixed(1)}s ` +
          `(expected ${segment.expectedFastMs}–${segment.expectedSlowMs} ms, ` +
          `${segment.onsetMs}–${segment.offsetMs} ms) · ` +
          `SNR ${quality.snrDb.toFixed(0)} dB · audio ${quality.verdict}`,
      );
      await markStep('Scoring sounds…');
      setStepText('Scoring sounds…');
      // Identity first, phonemes second (Tiago): scoreWord decides
      // the whole-word verdict before any phoneme grade is valid.
      const scored = scoreWord(
        word, logProbs, frames, vocabSize, spectralDistance,
        acousticEvidence(cleanedSamples),
      );
      if (!scored.units.length) throw new Error('No sounds scored');
      await markStep('Showing grade…');
      setStepText('Showing grade…');
      const history = attemptsByWord.current.get(word.text) ?? [];
      const evidence: AttemptEvidence = {
        attempt: history.length + 1,
        word: word.text,
        verdict: scored.identityVerdict,
        identity: scored.identity,
        overallRaw: scored.overallRaw,
        layerTotal: scored.identityFeatures.layerTotal,
        layerDoubtThreshold: scored.identityFeatures.layerDoubtThreshold,
        layerBlockThreshold: scored.identityFeatures.layerBlockThreshold,
        namedWord: scored.identityFeatures.namedWord,
        heard: scored.heard,
        at: new Date().toISOString(),
      };
      attemptsByWord.current.set(word.text, [...history, evidence]);
      attemptSequence.current = [...attemptSequence.current, evidence];
      const decision = combineAttempts(attemptSequence.current);
      setCombined(decision);
      // Second sample resolved the doubt: present the combined pass
      // (mean raw grade, variation averaged, never punished).
      const presented =
        decision.status === 'pass' && decision.combinedGrade !== null
          ? { ...scored, identityVerdict: 'ok' as const, overall: decision.combinedGrade }
          : decision.status === 'block' && scored.identityVerdict !== 'wrong'
            ? { ...scored, identityVerdict: 'wrong' as const, overall: Math.min(scored.overallRaw, 0.25) }
            : scored;
      setResult(presented);
      const three = buildAnalyses(word, scored, segment, spectralDistance);
      setAnalyses(three);
      // Debug export bundle: raw + cleaned audio, scores with timing,
      // quality/segment diagnostics — one shareable JSON (Tiago sends
      // it to the assistant for joint rhythm/pronunciation analysis).
      lastReport.current = {
        format: 'english-tutor-analysis',
        formatVersion: 1,
        exportedAt: new Date().toISOString(),
        appVersion: appVersion(),
        word: word.text,
        focus: word.focus,
        ipaUnits: word.units,
        overallGrade: Math.round(presented.overall * 100),
        overallRawGrade: Math.round(scored.overallRaw * 100),
        identity: scored.identity,
        identityVerdict: presented.identityVerdict,
        identityFeatures: scored.identityFeatures,
        spectralDistance,
        hasReference: spectralDistance !== null,
        heard: scored.heard,
        analyses: three,
        attemptHistory: attemptsByWord.current.get(word.text) ?? [],
        combinedDecision: decision,
        units: scored.units.map((u) => ({
          unit: u.unit,
          score: Math.round(u.score * 100),
          color: u.color,
          gop: u.gop,
          startMs: u.startMs,
          endMs: u.endMs,
          evidenceDrop: u.evidenceDrop,
          evidenceSub: u.evidenceSub,
          evidenceAlt: u.evidenceAlt,
          center: u.center,
        })),
        error: null,
        audio: {
          captureSampleRate: audio.sampleRate,
          captureSeconds: audio.seconds,
          capturePeak: audio.peak,
          encoding: audio.encoding,
          buffers: bufferCount.current,
          bufferBytes: bufferBytes.current,
          ...captureDiag(audio),
          segments: segment.count,
          chosenSeconds: segment.chosenSeconds,
          chosenStartSeconds: segment.chosenStartSeconds,
          expectedSeconds: segment.expectedSeconds,
          expectedMs: segment.expectedMs,
          expectedFastMs: segment.expectedFastMs,
          expectedSlowMs: segment.expectedSlowMs,
          chosenMs: segment.chosenMs,
          candidateSeconds: segment.candidateSeconds,
          onsetMs: segment.onsetMs,
          offsetMs: segment.offsetMs,
          snrDb: quality.snrDb,
          qualityPeak: quality.peak,
          clippingPct: quality.clippingPct,
          speechRms: quality.speechRms,
          noiseRms: quality.noiseRms,
          verdict: quality.verdict,
          cleaningApplied: quality.cleaningApplied,
          rawWavBase64: bytesToBase64(audio.rawBytes),
          cleanedWavBase64: encodeWavBase64(cleanedSamples, 16000),
          wavSampleRate: audio.sampleRate,
          cleanedSampleRate: 16000,
        },
      };
      setHasExport(true);
      setExportMsg('');
      if (lastReport.current) collectSession(lastReport.current);
      if (proofIndexRef.current !== null && lastReport.current) {
        proofReports.current[proofIndexRef.current] = lastReport.current;
      }
      setTimeout(() => {
        saveAttempt(word.text, word.focus, presented.overall, scored.heard, JSON.stringify(scored.units));
      }, 300);
    } catch (e) {
      try { stream.stop(); } catch { /* ignore */ }
      const detail = e instanceof Error ? e.message : String(e);
      if (captured) {
        lastReport.current = {
          format: 'english-tutor-analysis',
          formatVersion: 1,
          exportedAt: new Date().toISOString(),
          appVersion: appVersion(),
          word: word.text,
          focus: word.focus,
          ipaUnits: word.units,
          overallGrade: null,
          heard: null,
          units: [],
          error: detail,
          audio: {
            captureSampleRate: captured.sampleRate,
            captureSeconds: captured.seconds,
            capturePeak: captured.peak,
            encoding: captured.encoding,
            buffers: bufferCount.current,
            bufferBytes: bufferBytes.current,
            ...captureDiag(captured),
            segments: null,
            chosenSeconds: null,
            chosenStartSeconds: null,
            expectedSeconds: null,
            expectedMs: null,
            expectedFastMs: null,
            expectedSlowMs: null,
            chosenMs: null,
            candidateSeconds: null,
            onsetMs: null,
            offsetMs: null,
            snrDb: null,
            qualityPeak: null,
            clippingPct: null,
            speechRms: null,
            noiseRms: null,
            verdict: null,
            cleaningApplied: null,
            rawWavBase64: bytesToBase64(captured.rawBytes),
            cleanedWavBase64: null,
            wavSampleRate: captured.sampleRate,
            cleanedSampleRate: 16000,
          },
        };
        setHasExport(true);
        setExportMsg('');
        if (lastReport.current) collectSession(lastReport.current);
        }
      // Quality verdicts are tutor speech, shown as-is; other errors keep detail.
      setError(
        /^(I could barely|That was too loud|The room is)/.test(detail)
          ? detail
          : `I couldn't analyze that. Try again. (${detail})`,
      );
    } finally {
      setStepText('');
      setPhase('ready');
    }
  }, [stream, word]);

  const startRecording = useCallback(async () => {
    setError('');
    setResult(null);
    setAnalyses(null);
    setCombined(null);
    setHasExport(false);
    setExportMsg('');
    lastReport.current = null;
    const perm = await requestRecordingPermissionsAsync();
    if (!perm.granted) {
      setError('I need the microphone to hear you.');
      return;
    }
    // doNotMix: exclusive audio focus while recording, other apps pause
    // instead of leaking into the capture.
    await setAudioModeAsync({
      allowsRecording: true,
      playsInSilentMode: true,
      interruptionMode: 'doNotMix',
    });
    bufferCount.current = 0;
    bufferBytes.current = 0;
    speechSeenRef.current = false;
    silenceMsRef.current = 0;
    recordedMsRef.current = 0;
    setLevel(0);
    setAudioDiag('');
    const streamStartedAt = Date.now();
    await stream.start();
    fileUriRef.current = recordingUri();
    recordingRef.current = true;
    await stream.startFileRecordingAsync({ uri: fileUriRef.current, format: 'wav' });
    // Head gap: audio between stream start and file start is heard by
    // the level meter but NOT in the raw file. Measured, exported.
    startGapMsRef.current = Date.now() - streamStartedAt;
    setSecondsLeft(4);
    setPhase('recording');
    timer.current = setTimeout(() => void stopAndScore(), 4000);
  }, [stream, stopAndScore]);

  useEffect(() => {
    stopRef.current = () => void stopAndScore();
  }, [stopAndScore]);

  // Visible countdown while recording (max 4s, silence stops sooner).
  useEffect(() => {
    if (phase !== 'recording') return;
    const started = Date.now();
    const id = setInterval(() => {
      setSecondsLeft(Math.max(0, 4 - (Date.now() - started) / 1000));
    }, 100);
    return () => clearInterval(id);
  }, [phase]);

  const nextWord = useCallback(() => {
    attemptSequence.current = [];
    setResult(null);
    setAnalyses(null);
    setCombined(null);
    setError('');
    setListenMsg('');
    setHasExport(false);
    setExportMsg('');
    lastReport.current = null;
    if (proofIndex !== null) {
      const next = proofIndex + 1;
      if (next >= PROOF_WORDS.length) {
        setProofDone(true);
      } else {
        setProofIndex(next);
        setWord(PROOF_WORDS[next]);
      }
      return;
    }
    // Half focused practice words, half any of the 125,881 dictionary words:
    // the app must recognize far beyond a small list.
    setWord((w) => (Math.random() < 0.5 ? randomWord(w.text) : randomDictionaryWord(w.text)));
  }, [proofIndex]);

  const startProof = useCallback(() => {
    attemptSequence.current = [];
    proofReports.current = PROOF_WORDS.map(() => null);
    setProofDone(false);
    setProofIndex(0);
    setWord(PROOF_WORDS[0]);
    setResult(null);
    setAnalyses(null);
    setCombined(null);
    setError('');
    setListenMsg('');
    setHasExport(false);
    setExportMsg('');
    lastReport.current = null;
  }, []);

  const exitProof = useCallback(() => {
    attemptSequence.current = [];
    setProofIndex(null);
    setProofDone(false);
    setResult(null);
    setAnalyses(null);
    setCombined(null);
    setError('');
    setHasExport(false);
    setExportMsg('');
    lastReport.current = null;
    setWord(randomWord());
  }, []);

  const proofBundle = useCallback(() => {
    const results = proofReports.current.filter(
      (r): r is AnalysisReport => r !== null,
    );
    return {
      results,
      bundle: {
        format: 'english-tutor-proof' as const,
        formatVersion: 1 as const,
        exportedAt: new Date().toISOString(),
        appVersion: appVersion(),
        wordCount: results.length,
        results,
      },
    };
  }, []);

  const sendProof = useCallback(async () => {
    const { results, bundle } = proofBundle();
    setExportMsg('Preparing proof test file…');
    try {
      const prepared = await prepareProof(bundle);
      await sharePreparedExport(prepared, 'English Tutor proof test');
      setExportMsg(
        `Sent file: ${prepared.filename}\n${results.length} words included.`,
      );
    } catch (e) {
      setExportMsg(e instanceof Error ? e.message : String(e));
    }
  }, [proofBundle]);

  const exportProof = useCallback(async () => {
    const { results, bundle } = proofBundle();
    setExportMsg('Saving proof test… If asked, choose Downloads.');
    try {
      const saved = await saveProof(bundle);
      setExportMsg(`${saved.message}\n${results.length} words included.`);
    } catch (e) {
      setExportMsg(`Export failed: ${e instanceof Error ? e.message : String(e)}`);
    }
  }, [proofBundle]);

  const listen = useCallback(
    async (rate: number) => {
      setListenMsg(rate < 1 ? 'Loading slow pronunciation…' : 'Loading pronunciation…');
      try {
        const note = await playPronunciation(word.text, rate);
        setListenMsg(note ?? '');
      } catch (e) {
        setListenMsg(e instanceof Error ? e.message : 'No pronunciation available.');
      }
    },
    [word],
  );

  const sendAnalysis = useCallback(async () => {
    if (!lastReport.current) return;
    const report = lastReport.current;
    setExportMsg('Preparing analysis file…');
    try {
      const prepared = await prepareAnalysis(report);
      await sharePreparedExport(
        prepared,
        `English Tutor analysis: ${report.word}`,
      );
      setExportMsg(`Sent file: ${prepared.filename}`);
    } catch (e) {
      setExportMsg(e instanceof Error ? e.message : String(e));
    }
  }, []);

  const sendSession = useCallback(async () => {
    const results = sessionReports.current;
    if (!results.length) return;
    setExportMsg('Preparing session file…');
    try {
      const prepared = await prepareSession({
        format: 'english-tutor-session',
        formatVersion: 1,
        exportedAt: new Date().toISOString(),
        appVersion: appVersion(),
        wordCount: results.length,
        results,
      });
      await sharePreparedExport(prepared, 'English Tutor session');
      // Sent: clear only the reports that went in this file. Anything
      // spoken while the share sheet was open stays collected.
      sessionReports.current = sessionReports.current.filter(
        (r) => !results.includes(r),
      );
      setSessionCount(sessionReports.current.length);
      setExportMsg(
        `Sent file: ${prepared.filename}\n${results.length} words included: ${results.map((r) => r.word).join(', ')}`,
      );
    } catch (e) {
      setExportMsg(e instanceof Error ? e.message : String(e));
    }
  }, []);

  const exportAnalysis = useCallback(async () => {
    if (!lastReport.current) return;
    const report = lastReport.current;
    setExportMsg('Saving analysis… If asked, choose Downloads.');
    try {
      const saved = await saveAnalysis(report);
      setExportMsg(saved.message);
    } catch (e) {
      setExportMsg(
        `Export failed: ${e instanceof Error ? e.message : String(e)}`,
      );
    }
  }, []);

  // Grade rendered successfully: clear the crash marker.
  useEffect(() => {
    if (result) void clearStep();
  }, [result]);

  const weakest =
    result && result.units.length
      ? result.units.reduce((a, u) => (u.score < a.score ? u : a), result.units[0])
      : undefined;

  return (
    <View>
      <Text style={styles.kicker}>
        {proofIndex !== null
          ? `Proof test · ${Math.min(proofIndex + 1, PROOF_WORDS.length)} of ${PROOF_WORDS.length}`
          : `Sound by sound · ${word.focus} · ${dictionarySize().toLocaleString('en-US')} words`}
      </Text>
      <Text style={[styles.title, styles.center]}>{word.text}</Text>
      <Text style={styles.ipa}>
        {word.units.map((unit, i) => {
          const color = result?.units[i]?.color;
          return (
            <Text
              key={i}
              style={
                color === 'good'
                  ? styles.good
                  : color === 'mid'
                    ? styles.mid
                    : color === 'work'
                      ? styles.needsWork
                      : styles.neutral
              }
            >
              {unit}
            </Text>
          );
        })}
      </Text>

      <View style={styles.listenRow}>
        <Pressable style={styles.listenBtn} onPress={() => void listen(1)}>
          <Text style={styles.listenText}>🔊 Listen</Text>
        </Pressable>
        <Pressable style={styles.listenBtn} onPress={() => void listen(0.6)}>
          <Text style={styles.listenText}>🐢 Slow</Text>
        </Pressable>
      </View>
      {!!listenMsg && <Text style={[styles.small, styles.center]}>{listenMsg}</Text>}

      {phase === 'checking' && <Text style={[styles.body, styles.center]}>One moment…</Text>}

      {phase === 'needModel' && (
        <>
          <Text style={[styles.body, styles.center]}>
            First time, I download my ears: 71 MB, once. After that I listen
            on this phone only — your voice never leaves it.
          </Text>
          <Pressable style={styles.primary} onPress={() => void startDownload()}>
            <Text style={styles.primaryText}>Download my ears (71 MB)</Text>
          </Pressable>
        </>
      )}

      {phase === 'downloading' && (
        <>
          <View style={styles.progressTrack}>
            <View style={[styles.progressFill, { width: `${Math.round(progress * 100)}%` }]} />
          </View>
          <Text style={[styles.body, styles.center]}>
            Downloading… {Math.round(progress * 100)}%
          </Text>
        </>
      )}

      {(phase === 'ready' || phase === 'recording' || phase === 'scoring') && (
        <>
          {result && !result.units.length && (
            <Text style={[styles.error, styles.center]}>
              I couldn't score that. Try again, a little closer.
            </Text>
          )}
          {result && !result.heard && (
            <Text style={[styles.body, styles.center]}>
              I didn't hear you. Tap the microphone and say the word out loud.
            </Text>
          )}
          {/* Identity first (Tiago): whole word before phonemes.
              Wrong word = no phoneme grade presented as valid —
              grade and bars hidden, tutor asks for the word again.
              Borderline = capped grade, bars greyed, ask to repeat.
              Only a passed identity earns sound-by-sound bars. */}
          {result && result.heard && result.identityVerdict === 'wrong' && (
            <Text style={[styles.body, styles.center]}>
{combined && combined.attempts > 1 && combined.guidance
                ? combined.guidance
                : `I didn't understand — that wasn't the word.\nListen, then say “${word.text}” again.`}
            </Text>
          )}
          {result && result.heard && weakest && result.identityVerdict !== 'wrong' && (
            <>
              <Text style={[styles.grade, styles.center]}>
                {Math.round(result.overall * 100)}
                <Text style={styles.gradeMax}> / 100</Text>
              </Text>
              <View style={styles.bars}>
                {result.units.map((u, i) => {
                  const pct = Math.round(u.score * 100);
                  const grey = result.identityVerdict === 'borderline';
                  const barColor = grey
                    ? '#5a6b7d'
                    : u.color === 'good'
                      ? '#43ffa1'
                      : u.color === 'mid'
                        ? '#ffd166'
                        : '#ff5d8f';
                  return (
                    <View key={i} style={styles.barRow}>
                      <Text style={[styles.barUnit, { color: barColor }]}>{u.unit}</Text>
                      <View style={styles.barTrack}>
                        <View
                          style={[styles.barFill, { width: `${pct}%`, backgroundColor: barColor }]}
                        />
                      </View>
                      <Text style={styles.barScore}>{grey ? '—' : pct}</Text>
                    </View>
                  );
                })}
              </View>
              <Text style={[styles.body, styles.center]}>
                {combined && combined.attempts > 1 && combined.guidance
                  ? combined.guidance
                  : result.identityVerdict === 'borderline'
                    ? combined?.guidance ??
                      "I'm not sure that was the word.\nListen and say it again."
                    : weakest.color === 'good'
                      ? 'That sounded clear. Beautiful.'
                      : `I understood you.\nLet's work on this sound: ${weakest.unit}`}
              </Text>
            </>
          )}
          {result && (
            <Text style={[styles.small, styles.center]}>
              {result.heard ? `I heard: /${result.heard}/` : 'I heard: (silence)'}
            </Text>
          )}
          {result && analyses &&
            analysisLines(analyses).map((line, i) => (
              <Text key={i} style={[styles.small, styles.center]}>
                {line}
              </Text>
            ))}
          {!!audioDiag && <Text style={[styles.small, styles.center]}>{audioDiag}</Text>}
          <View style={styles.micWrap}>
            <Pressable
              style={[styles.mic, phase === 'recording' && styles.micRecording]}
              disabled={phase === 'scoring'}
              onPress={() =>
                phase === 'recording' ? void stopAndScore() : void startRecording()
              }
              accessibilityLabel={phase === 'recording' ? 'Stop' : 'Speak'}
            >
              <Text style={styles.micIcon}>🎙</Text>
            </Pressable>
            <Text style={styles.micLabel}>
              {phase === 'recording'
                ? `Listening… speak now (${secondsLeft.toFixed(1)}s)`
                : phase === 'scoring'
                  ? stepText || 'Analyzing your sounds…'
                  : result
                    ? "Try again. Let's try again."
                    : `Tap and say: “${word.text}”`}
            </Text>
            {phase === 'recording' && (
              <>
                <View style={styles.levelTrack}>
                  <View
                    style={[
                      styles.levelFill,
                      {
                        width: `${Math.min(100, Math.round(level * 100))}%`,
                        backgroundColor:
                          level > 0.92 ? '#ff5d8f' : level > 0.08 ? '#43ffa1' : '#ffd166',
                      },
                    ]}
                  />
                </View>
                <Text style={[styles.small, styles.center]}>
                  {level > 0.92
                    ? 'Too loud — a little farther'
                    : level > 0.08
                      ? 'Good level'
                      : 'Too quiet — speak close to the phone'}
                </Text>
              </>
            )}
            <Text style={[styles.small, styles.center]}>
              Speak close to the phone, in a quiet room.
            </Text>
          </View>
          {proofDone ? (
            <>
              <Text style={[styles.body, styles.center]}>
                Proof test complete:{'\n'}
                {PROOF_WORDS.map((w, i) => {
                  const r = proofReports.current[i];
                  return `${w.text} ${r?.overallGrade ?? '—'}`;
                }).join(' · ')}
              </Text>
              <Pressable style={styles.exportBtn} onPress={() => void sendProof()}>
                <Text style={styles.exportText}>📤 Send proof test file</Text>
              </Pressable>
              <Pressable style={styles.secondary} onPress={() => void exportProof()}>
                <Text style={styles.secondaryText}>⬇️ Save proof test to Downloads</Text>
              </Pressable>
              <Pressable style={styles.secondary} onPress={exitProof}>
                <Text style={styles.secondaryText}>Back to practice</Text>
              </Pressable>
            </>
          ) : (
            <Pressable style={styles.primary} onPress={nextWord}>
              <Text style={styles.primaryText}>
                {proofIndex !== null
                  ? proofIndex + 1 >= PROOF_WORDS.length
                    ? 'Finish proof test'
                    : `Next (${proofIndex + 1} of ${PROOF_WORDS.length})`
                  : 'Next word'}
              </Text>
            </Pressable>
          )}
          {proofIndex === null && !proofDone && (
            <Pressable style={styles.secondary} onPress={startProof}>
              <Text style={styles.secondaryText}>
                🎯 Proof test ({PROOF_WORDS.length} words)
              </Text>
            </Pressable>
          )}
          {proofIndex !== null && !proofDone && (
            <Pressable style={styles.secondary} onPress={exitProof}>
              <Text style={styles.secondaryText}>Exit proof test</Text>
            </Pressable>
          )}
          {hasExport && !proofDone && (
            <>
              <Pressable
                style={styles.exportBtn}
                disabled={phase === 'scoring'}
                onPress={() => void sendAnalysis()}
              >
                <Text style={styles.exportText}>📤 Send analysis file</Text>
              </Pressable>
              <Pressable
                style={styles.secondary}
                disabled={phase === 'scoring'}
                onPress={() => void exportAnalysis()}
              >
                <Text style={styles.secondaryText}>⬇️ Save analysis to Downloads</Text>
              </Pressable>
            </>
          )}
          {sessionCount >= 1 && (
            <>
              <Pressable
                style={styles.exportBtn}
                disabled={phase === 'scoring'}
                onPress={() => void sendSession()}
              >
                <Text style={styles.exportText}>
                  📤 Send session file ({sessionCount}{' '}
                  {sessionCount === 1 ? 'word' : 'words'})
                </Text>
              </Pressable>
              <Pressable style={styles.secondary} onPress={clearSession}>
                <Text style={styles.secondaryText}>
                  Clear session ({sessionCount}{' '}
                  {sessionCount === 1 ? 'word' : 'words'})
                </Text>
              </Pressable>
            </>
          )}
          {!!exportMsg && (
            <Text style={[styles.exportMsg, styles.center]}>{exportMsg}</Text>
          )}
          <Pressable
            style={styles.secondary}
            disabled={phase === 'scoring'}
            onPress={() => void runEngineTest()}
          >
            <Text style={styles.secondaryText}>Test engine</Text>
          </Pressable>
          {!!testResult && <Text style={[styles.small, styles.center]}>{testResult}</Text>}
        </>
      )}

      {!!lastStep && (
        <Text style={[styles.error, styles.center]}>
          Last step before crash: {lastStep}
        </Text>
      )}
      {!!error && <Text style={[styles.error, styles.center]}>{error}</Text>}
    </View>
  );
}

const styles = StyleSheet.create({
  kicker: { color: '#31e8ff', fontSize: 12, fontWeight: '800', letterSpacing: 2, textTransform: 'uppercase', marginBottom: 14 },
  title: { color: '#f4fbff', fontSize: 44, fontWeight: '900', lineHeight: 48, marginBottom: 16 },
  center: { textAlign: 'center' },
  body: { color: '#b9c9dc', fontSize: 17, lineHeight: 25, marginBottom: 18 },
  small: { color: '#7e93ad', fontSize: 14, marginBottom: 10 },
  error: { color: '#ff5d8f', fontSize: 15, marginTop: 14 },
  ipa: { fontSize: 40, fontWeight: '800', textAlign: 'center', letterSpacing: 3, marginBottom: 22 },
  grade: { color: '#43ffa1', fontSize: 56, fontWeight: '900', lineHeight: 60, marginBottom: 4 },
  gradeMax: { color: '#7e93ad', fontSize: 22, fontWeight: '800' },
  neutral: { color: '#d7e6f5' },
  good: { color: '#43ffa1' },
  mid: { color: '#ffd166' },
  needsWork: { color: '#ff5d8f' },
  micWrap: { alignItems: 'center', marginVertical: 22 },
  mic: {
    width: 92, height: 92, borderRadius: 46, backgroundColor: '#123a2e',
    borderWidth: 2, borderColor: '#43ffa1', alignItems: 'center', justifyContent: 'center',
  },
  micRecording: { backgroundColor: '#4a1030', borderColor: '#ff5d8f' },
  micIcon: { fontSize: 38 },
  micLabel: { color: '#b9c9dc', fontSize: 15, marginTop: 12, textAlign: 'center' },
  primary: {
    backgroundColor: '#43ffa1', borderRadius: 16, paddingVertical: 16,
    alignItems: 'center', marginTop: 10,
  },
  primaryText: { color: '#04111d', fontSize: 17, fontWeight: '900' },
  exportBtn: {
    borderRadius: 16, paddingVertical: 14, alignItems: 'center', marginTop: 10,
    borderWidth: 1, borderColor: '#ffd166', backgroundColor: '#2a2110',
  },
  exportText: { color: '#ffd166', fontSize: 16, fontWeight: '800' },
  exportMsg: { color: '#d7e6f5', fontSize: 15, lineHeight: 22, marginTop: 12 },
  secondary: {
    borderRadius: 16, paddingVertical: 12, alignItems: 'center', marginTop: 10,
    borderWidth: 1, borderColor: '#2a4a6b',
  },
  secondaryText: { color: '#7e93ad', fontSize: 15, fontWeight: '800' },
  listenRow: { flexDirection: 'row', justifyContent: 'center', gap: 12, marginBottom: 18 },
  listenBtn: {
    borderRadius: 999, paddingVertical: 10, paddingHorizontal: 22,
    borderWidth: 1, borderColor: '#31e8ff', backgroundColor: '#0d2233',
  },
  listenText: { color: '#31e8ff', fontSize: 16, fontWeight: '800' },
  bars: { marginBottom: 16, paddingHorizontal: 6 },
  barRow: { flexDirection: 'row', alignItems: 'center', marginBottom: 7 },
  barUnit: { width: 34, fontSize: 20, fontWeight: '800', textAlign: 'center' },
  barTrack: {
    flex: 1, height: 12, borderRadius: 6, backgroundColor: '#16263d',
    overflow: 'hidden', marginHorizontal: 10,
  },
  barFill: { height: '100%', borderRadius: 6 },
  barScore: { width: 36, color: '#b9c9dc', fontSize: 15, fontWeight: '800', textAlign: 'right' },
  levelTrack: {
    width: 220, height: 12, borderRadius: 6, backgroundColor: '#16263d',
    overflow: 'hidden', marginTop: 14, marginBottom: 8,
  },
  levelFill: { height: '100%', borderRadius: 6 },
  progressTrack: { height: 10, borderRadius: 5, backgroundColor: '#16263d', overflow: 'hidden', marginBottom: 14 },
  progressFill: { height: '100%', backgroundColor: '#43ffa1' },
});
