// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {defineConfig} from 'vitest/config';

// Vite and Vitest read the default export of this file.
export default defineConfig({
  base: './',
  build: {
    // MapLibre GL alone is about 1 MB, and the page is served from the local
    // computer, where splitting it gains little.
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
