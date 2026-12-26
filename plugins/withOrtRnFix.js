// Fixes for onnxruntime-react-native 1.24.3 on Expo SDK 58 / RN 0.88:
//
// 1. ROOT CAUSE of white screen at InferenceSession.create: the package
//    ships unimodule.json, so Expo autolinking treats it as an Expo module
//    and leaves it out of the React Native side — OnnxruntimePackage is
//    never registered, OrtApi install() has no native module, and session
//    creation dies natively (diag marker: "Opening engine…").
//    Fix: delete unimodule.json during prebuild AND explicitly register
//    OnnxruntimePackage in MainApplication, so exactly one registration
//    exists regardless of autolinking behavior.
// 2. android/build.gradle uses Gradle's removed VersionNumber API; the
//    check only gates fbjni extraction for RN < 0.71, dead branch here.
const { withDangerousMod, withMainApplication } = require('@expo/config-plugins');
const fs = require('fs');
const path = require('path');

module.exports = (config) => {
  config = withDangerousMod(config, [
    'android',
    (cfg) => {
      const root = cfg.modRequest.projectRoot;
      const unimodule = path.join(
        root,
        'node_modules/onnxruntime-react-native/unimodule.json',
      );
      if (fs.existsSync(unimodule)) fs.unlinkSync(unimodule);
      const gradle = path.join(
        root,
        'node_modules/onnxruntime-react-native/android/build.gradle',
      );
      if (fs.existsSync(gradle)) {
        const src = fs.readFileSync(gradle, 'utf8');
        const patched = src.replace(
          'if (VersionNumber.parse(REACT_NATIVE_VERSION) < VersionNumber.parse("0.71"))',
          'if (false)',
        );
        if (patched !== src) fs.writeFileSync(gradle, patched);
      }
      return cfg;
    },
  ]);

  config = withMainApplication(config, (cfg) => {
    let contents = cfg.modResults.contents;
    if (!contents.includes('OnnxruntimePackage')) {
      // Kotlin MainApplication (Expo SDK 58): packages list is built with
      // PackageList(this).packages.apply { ... } — add ours inside apply.
      if (contents.includes('PackageList(this).packages.apply')) {
        contents = contents.replace(
          'PackageList(this).packages.apply {',
          'PackageList(this).packages.apply {\n          add(ai.onnxruntime.reactnative.OnnxruntimePackage())',
        );
      } else if (contents.includes('val packages = PackageList(this).packages')) {
        contents = contents.replace(
          'val packages = PackageList(this).packages',
          'val packages = PackageList(this).packages\n      packages.add(ai.onnxruntime.reactnative.OnnxruntimePackage())',
        );
      } else {
        throw new Error(
          'withOrtRnFix: could not find package list in MainApplication; ' +
            'ORT package would not be registered. Inspect generated MainApplication.',
        );
      }
      cfg.modResults.contents = contents;
    }
    return cfg;
  });

  return config;
};
