// onnxruntime-react-native 1.24.3 android/build.gradle uses Gradle's removed
// VersionNumber API, which breaks evaluation on RN 0.88's Gradle. The check
// only gates fbjni extraction for RN < 0.71; we are far above that, so the
// branch is dead. Patch it to `if (false)` during prebuild (CI included).
const { withDangerousMod } = require('@expo/config-plugins');
const fs = require('fs');
const path = require('path');

module.exports = (config) =>
  withDangerousMod(config, [
    'android',
    (cfg) => {
      const gradle = path.join(
        cfg.modRequest.projectRoot,
        'node_modules/onnxruntime-react-native/android/build.gradle',
      );
      if (fs.existsSync(gradle)) {
        const src = fs.readFileSync(gradle, 'utf8');
        const patched = src.replace(
          'if (VersionNumber.parse(REACT_NATIVE_VERSION) < VersionNumber.parse("0.71"))',
          'if (false) // patched: RN >= 0.71, VersionNumber API removed',
        );
        if (patched !== src) fs.writeFileSync(gradle, patched);
      }
      return cfg;
    },
  ]);
