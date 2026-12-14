// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview The text the page shows, as one type that each language
 * fills in. The Japanese text is in locales/ja.ts, the one file of the
 * repository that holds Japanese.
 */

/** The text of the page in one language. */
export interface Messages {
  /** The title of the page. */
  pageTitle: string;
  /** The label of each intensity class, 0 (below 1) to 9 (7). */
  classLabels: readonly string[];
}

/** The keys of the messages that are plain text. */
export type TextKey = {
  [K in keyof Messages]: Messages[K] extends string ? K : never;
}[keyof Messages];
