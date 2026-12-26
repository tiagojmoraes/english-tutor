// Voice capture quality on Android (Tiago: "it's the sound entering").
// expo-audio's AudioStream hardcodes MediaRecorder.AudioSource.MIC and
// exposes no noise-suppression/AGC/echo options in JS (verified in
// AudioStream.types.d.ts + AudioStream.kt, SDK 58). The AudioRecorder
// (MediaRecorder) API has audioSource options but only compressed
// encoders (aac/amr), no PCM WAV — unusable for phoneme analysis.
// So patch AudioStream.kt at prebuild (next APK):
//  - AudioSource.VOICE_RECOGNITION (tuned for speech recognition;
//    devices apply their voice DSP chain to this source)
//  - Attach NoiseSuppressor + AutomaticGainControl +
//    AcousticEchoCanceler to the AudioRecord session when available.
// Takes effect on the next native build; JS update alone cannot do it.
const { withDangerousMod } = require('@expo/config-plugins');
const fs = require('fs');
const path = require('path');

module.exports = (config) =>
  withDangerousMod(config, [
    'android',
    (cfg) => {
      const file = path.join(
        cfg.modRequest.projectRoot,
        'node_modules/expo-audio/android/src/main/java/expo/modules/audio/AudioStream.kt',
      );
      if (!fs.existsSync(file)) return cfg;
      let src = fs.readFileSync(file, 'utf8');
      if (src.includes('VOICE_RECOGNITION')) return cfg; // already patched

      src = src.replace(
        'import android.media.MediaRecorder',
        [
          'import android.media.MediaRecorder',
          'import android.media.audiofx.AcousticEchoCanceler',
          'import android.media.audiofx.AutomaticGainControl',
          'import android.media.audiofx.NoiseSuppressor',
        ].join('\n'),
      );
      src = src.replace(
        'MediaRecorder.AudioSource.MIC,',
        'MediaRecorder.AudioSource.VOICE_RECOGNITION,',
      );
      // Attach voice DSP effects right after successful initialization.
      src = src.replace(
        '    return recorder\n  }',
        [
          '    // English Tutor: voice DSP chain (noise suppression, AGC, echo',
          '    // cancellation) when the device offers it. Best-effort only.',
          '    try {',
          '      val sessionId = recorder.audioSessionId',
          '      if (NoiseSuppressor.isAvailable()) NoiseSuppressor.create(sessionId)?.enabled = true',
          '      if (AutomaticGainControl.isAvailable()) AutomaticGainControl.create(sessionId)?.enabled = true',
          '      if (AcousticEchoCanceler.isAvailable()) AcousticEchoCanceler.create(sessionId)?.enabled = true',
          '    } catch (_: Exception) { /* capture still works without DSP */ }',
          '    return recorder',
          '  }',
        ].join('\n'),
      );
      fs.writeFileSync(file, src);
      return cfg;
    },
  ]);
