// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {defineConfig} from 'vitest/config';

const LICENSE = fileURLToPath(new URL('../LICENSE', import.meta.url));

// Vite and Vitest read the default export of this file.
export default defineConfig({
  base: './',
  plugins: [
    {
      // The page's own code is under the repository's license, so the built
      // page carries its text next to THIRD-PARTY-NOTICES.txt.
      name: 'copy-license',
      apply: 'build',
      generateBundle() {
        this.emitFile({
          type: 'asset',
          fileName: 'LICENSE.txt',
          source: readFileSync(LICENSE, 'utf8'),
        });
      },
    },
  ],
  build: {
    // MapLibre GL alone is about 1 MB, and the map cannot draw without it, so
    // splitting it gains little.
    chunkSizeWarningLimit: 1500,
    rolldownOptions: {
      output: {
        // Some static servers, like Python's on Windows, serve .mjs files as
        // text, which browsers refuse to run, so the MapLibre worker is
        // written as .js.
        assetFileNames: asset =>
          asset.names.some(name => name.endsWith('.mjs'))
            ? 'assets/[name]-[hash].js'
            : 'assets/[name]-[hash][extname]',
      },
    },
  },
  test: {
    environment: 'node',
    include: ['src/**/*.test.ts', 'scripts/**/*.test.js'],
  },
});
