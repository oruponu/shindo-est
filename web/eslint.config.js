// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import globals from 'globals';
import gts from 'gts';

// ESLint reads the default export of this file.
export default [
  {ignores: ['dist/', 'node_modules/', 'src/wasm/']},
  ...gts,
  {
    // gts reads JavaScript as CommonJS, but this package uses ES modules.
    files: ['*.js', 'scripts/**/*.js'],
    languageOptions: {sourceType: 'module', globals: globals.node},
  },
];
