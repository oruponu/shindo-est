// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {defineConfig} from 'vitest/config';

// Vite and Vitest read the default export of this file.
export default defineConfig({
  base: './',
  test: {
    environment: 'node',
    include: ['src/**/*.test.ts'],
  },
});
