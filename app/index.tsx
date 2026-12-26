import { Component, ReactNode, useEffect, useState } from 'react';
import { loadPlacement, savePlacement } from '../src/db';
import { Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

type Screen = 'session' | 'speak' | 'sounds' | 'path';

const tabs: { id: Screen; label: string }[] = [
  { id: 'session', label: 'Session' },
  { id: 'speak', label: 'Speak' },
  { id: 'sounds', label: 'Sounds' },
  { id: 'path', label: 'Your path' },
];

function MicButton({ label, onPress }: { label: string; onPress: () => void }) {
  return (
    <View style={styles.micWrap}>
      <Pressable style={styles.mic} onPress={onPress} accessibilityLabel={label}>
        <Text style={styles.micIcon}>🎙</Text>
      </Pressable>
      <Text style={styles.micLabel}>{label}</Text>
    </View>
  );
}

function Choice({ letter, text, selected, onPress }: {
  letter: string; text: string; selected?: boolean; onPress: () => void;
}) {
  return (
    <Pressable style={[styles.choice, selected && styles.choiceSelected]} onPress={onPress}>
      <Text style={styles.choiceLetter}>{letter}</Text>
      <Text style={styles.choiceText}>{text}</Text>
    </Pressable>
  );
}

const placementSteps = [
  { prompt: 'Read this to me.', sentence: 'I live in Brazil.', ipa: 'aɪ lɪv ɪn brəˈzɪl', options: ['I live in Brazil.', 'I lives in Brazil.', 'I living Brazil.'], correct: 0 },
  { prompt: 'What is the right answer?', sentence: 'She ___ coffee every morning.', ipa: 'ʃi drɪŋks ˈkɔfi', options: ['drink', 'drinks', 'drinking'], correct: 1 },
  { prompt: 'Read this to me.', sentence: 'I missed the bus, so I had to walk to work.', ipa: 'aɪ mɪst ðə bʌs', options: ['I missed the bus.', 'I lost the bus yesterday morning.', 'I felt the bus.'], correct: 0 },
  { prompt: 'What is the right answer?', sentence: 'If it rains tomorrow, we ___ at home.', ipa: 'ɪf ɪt reɪnz', options: ['would stay', 'will stay', 'stayed'], correct: 1 },
  { prompt: 'Read this to me.', sentence: 'Pick it up and turn it off.', ipa: 'ˈpɪk‿ɪt‿ˈʌp ən ˈtɝn‿ɪt‿ˈɔf', options: ['Pick it up.', 'Pick up it yesterday.', 'Picking it off.'], correct: 0 },
  { prompt: 'What is the right answer?', sentence: 'The report ___ before the meeting started.', ipa: 'ðə rɪˈpɔrt', options: ['has finished', 'had been finished', 'finish'], correct: 1 },
  { prompt: 'Tell me the best answer.', sentence: 'I have lived here ___ 2020.', ipa: 'aɪ həv lɪvd hɪr', options: ['for', 'since', 'from'], correct: 1 },
  { prompt: 'Read this to me.', sentence: 'Together, we can make it work.', ipa: 'təˈɡɛðɚ wi kən meɪk ɪt wɝk', options: ['Together, we can.', 'Together, we cans.', 'Together, we working.'], correct: 0 },
  { prompt: 'What is the right answer?', sentence: 'Hardly ___ the door when the phone rang.', ipa: 'ˈhɑrdli', options: ['I had opened', 'had I opened', 'I open'], correct: 1 },
  { prompt: 'Tell me the best answer.', sentence: 'She suggested ___ the meeting to Friday.', ipa: 'ʃi səɡˈdʒɛstɪd', options: ['to move', 'move', 'moving'], correct: 2 },
  { prompt: 'Read this to me.', sentence: 'The more you practice, the easier it gets.', ipa: 'ðə mɔr ju ˈpræktɪs', options: ['The more you practice.', 'More practice easy.', 'The most practice easier.'], correct: 0 },
  { prompt: 'What is the right answer?', sentence: 'By this time next year, I ___ the exam.', ipa: 'baɪ ðɪs taɪm', options: ['will have taken', 'take yesterday', 'am take'], correct: 0 },
];

function levelFromScore(score: number) {
  if (score <= 3) return { level: 'A2', ielts: 'below 4.0', next: 'everyday sentences and clear sounds' };
  if (score <= 6) return { level: 'B1', ielts: '4.5–5.0', next: 'grammar patterns in real use' };
  if (score <= 9) return { level: 'B2', ielts: '5.5–6.5', next: 'sound links and precise grammar' };
  return { level: 'C1', ielts: '7.0–8.0', next: 'register: natural voice, formal exam' };
}


// Sounds pulls native audio/ORT modules; require it only when the tab opens
// so a native failure there can never crash app launch.
class SoundsBoundary extends Component<{ children: ReactNode }, { failed: string }> {
  state = { failed: '' };
  static getDerivedStateFromError(e: Error) { return { failed: e.message }; }
  render() {
    if (this.state.failed) {
      return (
        <Text style={styles.body}>
          Sounds hit a problem: {this.state.failed}. Close and reopen the app, then try again.
        </Text>
      );
    }
    return this.props.children;
  }
}

function LazySounds() {
  try {
    const SoundsScreen = require('../src/SoundsScreen').default;
    return (
      <SoundsBoundary>
        <SoundsScreen />
      </SoundsBoundary>
    );
  } catch (e) {
    return (
      <Text style={styles.body}>
        Sounds is unavailable right now: {e instanceof Error ? e.message : String(e)}
      </Text>
    );
  }
}

export default function Home() {
  const [stage, setStage] = useState<'welcome' | 'test' | 'diagnosis' | 'app'>('welcome');
  const [step, setStep] = useState(0);
  const [score, setScore] = useState(0);
  const [screen, setScreen] = useState<Screen>('session');
  const [answer, setAnswer] = useState<string | null>(null);
  const [heard, setHeard] = useState('');
  useEffect(() => { if (loadPlacement()) setStage('app'); }, []);
  useEffect(() => { if (stage === 'diagnosis') { const r = levelFromScore(score); savePlacement(r.level, r.ielts, score); } }, [stage, score]);

  return (
    <SafeAreaView style={styles.safe}>
      <ScrollView contentContainerStyle={styles.page}>
        {stage === 'welcome' && (
          <>
            <Text style={styles.kicker}>First time here</Text>
            <Text style={styles.title}>Let's find{`\n`}your level.</Text>
            <Text style={styles.body}>No typing. Just talk to me for a few minutes.</Text>
            <View style={styles.chips}>
              {['Listening', 'Speaking', 'Grammar'].map((chip) => (
                <Text key={chip} style={styles.chip}>{chip}</Text>
              ))}
            </View>
            <MicButton label="Say: “I'm ready.”" onPress={() => setStage('test')} />
          </>
        )}

        {stage === 'test' && (
          <>
            <Text style={styles.kicker}>Your level · {step + 1} of {placementSteps.length}</Text>
            <View style={styles.progressTrack}>
              <View style={[styles.progressFill, { width: `${((step + 1) / placementSteps.length) * 100}%` }]} />
            </View>
            <Text style={styles.title}>{placementSteps[step].prompt}</Text>
            <Text style={[styles.body, styles.strong]}>{placementSteps[step].sentence}</Text>
            <Text style={[styles.body, { marginTop: 8 }]}>{placementSteps[step].ipa}</Text>
            {placementSteps[step].options.map((option, index) => (
              <Choice
                key={option}
                letter={String.fromCharCode(65 + index)}
                text={option}
                onPress={() => {
                  if (index === placementSteps[step].correct) setScore((value) => value + 1);
                  if (step + 1 >= placementSteps.length) setStage('diagnosis');
                  else setStep(step + 1);
                }}
              />
            ))}
            <MicButton label="Answer by speaking" onPress={() => {
              setScore((value) => value + 1);
              if (step + 1 >= placementSteps.length) setStage('diagnosis');
              else setStep(step + 1);
            }} />
          </>
        )}

        {stage === 'diagnosis' && (
          <>
            <View style={styles.pathHead}>
              <Text style={styles.kicker}>Your starting point</Text>
              <Text style={styles.level}>{levelFromScore(score).level}</Text>
            </View>
            <Text style={styles.title}>Here's where{`\n`}we begin.</Text>
            <View style={styles.feedback}>
              <Text style={styles.feedbackTitle}>Pronunciation · strong</Text>
              <Text style={styles.body}>Next key point: {levelFromScore(score).next}.</Text>
            </View>
            <View style={styles.metrics}>
              <View style={styles.metric}>
                <Text style={styles.metricValue}>{levelFromScore(score).ielts}</Text>
                <Text style={styles.metricLabel}>IELTS estimate</Text>
              </View>
              <View style={styles.metric}>
                <Text style={[styles.metricValue, styles.pink]}>17 min</Text>
                <Text style={styles.metricLabel}>today, together</Text>
              </View>
            </View>
            <Text style={[styles.small, { marginTop: 18 }]}>
              This is day one of your path. It only moves forward.
            </Text>
            <Pressable style={styles.primary} onPress={() => setStage('app')}>
              <Text style={styles.primaryText}>Start today's session</Text>
            </Pressable>
          </>
        )}

        {stage === 'app' && screen === 'session' && (
          <>
            <Text style={styles.kicker}>Today's dose</Text>
            <Text style={styles.title}>Today,{`\n`}17 minutes.</Text>
            <Text style={styles.body}>
              We work on <Text style={styles.strong}>miss</Text>, sound links,
              grammar patterns and one short dialogue.
            </Text>
            <View style={styles.chips}>
              {['Listening', 'Speaking', 'Grammar', 'No typing'].map((chip) => (
                <Text key={chip} style={styles.chip}>{chip}</Text>
              ))}
            </View>
            <MicButton label="Tap and say one" onPress={() => setHeard('Yes, let’s go.')} />
            <Choice letter="A" text="“Yes, let's go.”" onPress={() => setHeard('Yes, let’s go.')} />
            <Choice letter="B" text="“Seventeen is too much today.”" onPress={() => setHeard('Seventeen is too much today.')} />
            {!!heard && <Text style={styles.heard}>I heard: “{heard}”</Text>}
            <Pressable style={styles.primary} onPress={() => setScreen('speak')}>
              <Text style={styles.primaryText}>Start speaking</Text>
            </Pressable>
          </>
        )}

        {stage === 'app' && screen === 'speak' && (
          <>
            <Text style={styles.kicker}>Speak · Grammar in use</Text>
            <Text style={styles.title}>I ___ the bus{`\n`}this morning.</Text>
            <Text style={styles.body}>What is the right answer?</Text>
            {[
              ['A', 'lost'], ['B', 'missed'], ['C', 'felt'], ['D', 'forgot'],
            ].map(([letter, text]) => (
              <Choice
                key={letter}
                letter={letter}
                text={text}
                selected={answer === letter}
                onPress={() => setAnswer(letter)}
              />
            ))}
            <MicButton
              label="Answer by speaking"
              onPress={() => setAnswer('B')}
            />
            {answer && (
              <View style={styles.feedback}>
                <Text style={styles.feedbackTitle}>
                  {answer === 'B' ? 'That’s the pattern.' : 'Try again. Let’s try again.'}
                </Text>
                <Text style={styles.body}>
                  <Text style={styles.strong}>miss + transport</Text> means you arrived too late.
                  Now read the full sentence to me.
                </Text>
              </View>
            )}
            <Pressable style={styles.primary} onPress={() => setScreen('sounds')}>
              <Text style={styles.primaryText}>Check my sounds</Text>
            </Pressable>
          </>
        )}

        {stage === 'app' && screen === 'sounds' && <LazySounds />}

        {stage === 'app' && screen === 'path' && (
          <>
            <View style={styles.pathHead}>
              <Text style={styles.kicker}>Your path</Text>
              <Text style={styles.level}>B2</Text>
            </View>
            <Text style={styles.title}>Next key point</Text>
            <Text style={styles.body}>
              Words with sound links: <Text style={styles.strong}>pick it up</Text>,{' '}
              <Text style={styles.strong}>turn it off</Text>. Grammar patterns for IELTS:
              conditionals and relative clauses.
            </Text>
            <View style={styles.metrics}>
              <View style={styles.metric}>
                <Text style={styles.metricValue}>6.0–6.5</Text>
                <Text style={styles.metricLabel}>IELTS estimate</Text>
              </View>
              <View style={styles.metric}>
                <Text style={[styles.metricValue, styles.pink]}>17 min</Text>
                <Text style={styles.metricLabel}>today's dose</Text>
              </View>
            </View>
            <View style={styles.progressTrack}>
              <View style={styles.progressFill} />
            </View>
            <Text style={styles.small}>
              Last practice: today · Next level at this pace: 8–11 months
            </Text>
            <View style={styles.feedback}>
              <Text style={styles.feedbackTitle}>This week, we build this together.</Text>
              <Text style={styles.body}>
                Pronunciation, vocabulary and grammar move on the same score —
                slowly, honestly, and without going back to zero.
              </Text>
            </View>
          </>
        )}
      </ScrollView>

      {stage === 'app' && (<View style={styles.tabBar}>
        {tabs.map((tab) => (
          <Pressable key={tab.id} style={styles.tab} onPress={() => setScreen(tab.id)}>
            <Text style={[styles.tabText, screen === tab.id && styles.tabActive]}>
              {tab.label}
            </Text>
          </Pressable>
        ))}
      </View>)}
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safe: { flex: 1, backgroundColor: '#070b16' },
  page: { padding: 22, paddingBottom: 34 },
  kicker: {
    color: '#31e8ff', fontSize: 12, fontWeight: '800',
    letterSpacing: 2, textTransform: 'uppercase', marginBottom: 14,
  },
  title: { color: '#eef7ff', fontSize: 40, lineHeight: 44, fontWeight: '900', marginBottom: 16 },
  body: { color: '#b9c9dc', fontSize: 17, lineHeight: 25 },
  strong: { color: '#ffffff', fontWeight: '800' },
  center: { textAlign: 'center' },
  chips: { flexDirection: 'row', flexWrap: 'wrap', gap: 8, marginTop: 18 },
  chip: {
    color: '#dffaff', borderColor: '#31e8ff66', borderWidth: 1,
    borderRadius: 999, paddingHorizontal: 11, paddingVertical: 6, overflow: 'hidden',
  },
  choice: {
    flexDirection: 'row', alignItems: 'center', gap: 14, marginTop: 10,
    borderWidth: 1, borderColor: '#ffffff22', backgroundColor: '#ffffff0d',
    borderRadius: 16, padding: 16,
  },
  choiceSelected: { borderColor: '#31e8ff', backgroundColor: '#00e5ff1f' },
  choiceLetter: { color: '#31e8ff', fontSize: 17, fontWeight: '900' },
  choiceText: { color: '#eef7ff', fontSize: 17 },
  micWrap: { alignItems: 'center', marginTop: 28, marginBottom: 10 },
  mic: {
    width: 82, height: 82, borderRadius: 41, alignItems: 'center', justifyContent: 'center',
    backgroundColor: '#ff2ea6', borderWidth: 3, borderColor: '#31e8ff',
    shadowColor: '#00e5ff', shadowOpacity: 0.65, shadowRadius: 18, elevation: 10,
  },
  micIcon: { fontSize: 34 },
  micLabel: { color: '#b9c9dc', marginTop: 10, fontSize: 14 },
  heard: { color: '#43ffa1', textAlign: 'center', marginTop: 16, fontSize: 16 },
  primary: {
    marginTop: 26, borderRadius: 16, padding: 17, alignItems: 'center',
    backgroundColor: '#00c2e8',
  },
  primaryText: { color: '#04111d', fontSize: 17, fontWeight: '900' },
  feedback: {
    marginTop: 18, borderRadius: 18, padding: 17,
    backgroundColor: '#12233a', borderWidth: 1, borderColor: '#31e8ff44',
  },
  feedbackTitle: { color: '#ffffff', fontSize: 19, fontWeight: '900', marginBottom: 8 },
  ipa: { textAlign: 'center', fontSize: 48, fontWeight: '900', letterSpacing: 3, marginVertical: 24 },
  good: { color: '#43ffa1' },
  mid: { color: '#ffd166' },
  needsWork: { color: '#ff5d8f' },
  compare: {
    flexDirection: 'row', justifyContent: 'center', gap: 10, marginTop: 24,
    borderWidth: 1, borderColor: '#ffffff22', borderRadius: 16, padding: 16,
  },
  compareText: { color: '#eef7ff', fontWeight: '800' },
  compareDot: { color: '#31e8ff' },
  pathHead: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' },
  level: {
    color: '#07130c', backgroundColor: '#43ffa1', fontWeight: '900',
    borderRadius: 999, paddingHorizontal: 12, paddingVertical: 5, overflow: 'hidden',
  },
  metrics: { flexDirection: 'row', gap: 14, marginTop: 24 },
  metric: { flex: 1, backgroundColor: '#ffffff0d', borderRadius: 18, padding: 16 },
  metricValue: { color: '#31e8ff', fontSize: 29, fontWeight: '900' },
  pink: { color: '#ff5dcc' },
  metricLabel: { color: '#9fb4ca', marginTop: 5 },
  progressTrack: {
    height: 9, borderRadius: 99, backgroundColor: '#ffffff1c',
    overflow: 'hidden', marginTop: 26, marginBottom: 12,
  },
  progressFill: { width: '68%', height: '100%', backgroundColor: '#43ffa1' },
  small: { color: '#9fb4ca', lineHeight: 20 },
  tabBar: {
    flexDirection: 'row', borderTopWidth: 1, borderTopColor: '#ffffff1c',
    backgroundColor: '#0a1120', paddingHorizontal: 8, paddingVertical: 10,
  },
  tab: { flex: 1, alignItems: 'center', paddingVertical: 7 },
  tabText: { color: '#8fa5bb', fontWeight: '700', fontSize: 13 },
  tabActive: { color: '#31e8ff' },
});
