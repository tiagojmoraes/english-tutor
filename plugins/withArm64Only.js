// Ship arm64-v8a only: ORT bundles every ABI and bloated the APK to 237MB.
// Expo/RN read reactNativeArchitectures from gradle.properties; abiFilters
// alone is overridden by it, so set both.
const { withAppBuildGradle, withGradleProperties } = require('@expo/config-plugins');

module.exports = (config) => {
  config = withGradleProperties(config, (cfg) => {
    cfg.modResults = cfg.modResults.filter(
      (item) => !(item.type === 'property' && item.key === 'reactNativeArchitectures'),
    );
    cfg.modResults.push({
      type: 'property',
      key: 'reactNativeArchitectures',
      value: 'arm64-v8a',
    });
    return cfg;
  });
  config = withAppBuildGradle(config, (cfg) => {
    if (!cfg.modResults.contents.includes('abiFilters')) {
      cfg.modResults.contents = cfg.modResults.contents.replace(
        /defaultConfig\s*\{/,
        "defaultConfig {\n        ndk { abiFilters 'arm64-v8a' }",
      );
    }
    return cfg;
  });
  return config;
};
