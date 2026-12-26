// Ship arm64-v8a only: ORT bundles every ABI and bloated the APK to 237MB.
// Tiago's phone (and virtually all modern Androids) is arm64.
const { withAppBuildGradle } = require('@expo/config-plugins');

module.exports = (config) =>
  withAppBuildGradle(config, (cfg) => {
    if (!cfg.modResults.contents.includes('abiFilters')) {
      cfg.modResults.contents = cfg.modResults.contents.replace(
        /defaultConfig\s*\{/,
        "defaultConfig {\n        ndk { abiFilters 'arm64-v8a' }",
      );
    }
    return cfg;
  });
