// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview The text the page shows, as one type that each language
 * fills in. The Japanese text is in locales/ja.ts, the one file of the
 * repository that holds Japanese.
 */

/**
 * The text of the page in one language. The keys of plain text are the names
 * that data-i18n and data-i18n-attr use in index.html. A sentence with a link
 * in it is split into the text before the link, the link, and the text after.
 */
export interface Messages {
  /** The title of the page, in the header. */
  pageTitle: string;
  /** The title of the document, in the browser tab. */
  documentTitle: string;
  /** The label of each intensity class, 0 (below 1) to 9 (7). */
  classLabels: readonly string[];

  // The header.
  /** The button that switches to the other language, in that language. */
  languageSwitch: string;
  settingsOpen: string;

  // The row that chooses the quake.
  quakeNavLabel: string;
  quakePrevious: string;
  quakeChoose: string;
  quakeNext: string;
  customSource: string;
  editSource: string;

  // The maps.
  mapsLabel: string;
  mapTabsLabel: string;
  methodModel: string;
  methodEquation: string;
  methodObserved: string;
  /** How to read the maps, for assistive technology. */
  plotsLabel: string;
  mapModelLabel: string;
  mapEquationLabel: string;
  mapObservedLabel: string;
  zoomIn: string;
  zoomOut: string;
  resetView: string;
  /**
   * The attribution in the corner of each map; it links to the sources at the
   * bottom of the page.
   */
  baseMapAttribution: string;

  // Below the maps.
  showEquation: string;
  legendLabel: string;
  legendTitle: string;
  epicenter: string;
  extentLabel: string;
  viewNear: string;
  viewAll: string;

  // The results.
  loading: string;
  detailsMore: string;
  methodsOpen: string;

  // The footer.
  /** The disclaimer in the footer. */
  disclaimer: string;
  /** The short disclaimer pinned to the bottom of the window. */
  disclaimerShort: string;
  /** The one-line summary of the data sources under the disclaimer. */
  attributionShort: string;
  sourcesLink: string;
  sourcesTitle: string;
  sourcesQuakesTerm: string;
  sourcesQuakesBefore: string;
  sourcesQuakesLink: string;
  sourcesQuakesAfter: string;
  sourcesBaseMapTerm: string;
  sourcesBaseMapBefore: string;
  sourcesBaseMapLink: string;
  /** The datasets and versions of the base map, after its link. */
  sourcesBaseMapData: string;
  sourcesLicenseLink: string;
  /**
   * The text after the license link: that shindo-est, not JMA, edited the base
   * map, and the lead-in to JMA's statement.
   */
  sourcesBaseMapEdited: string;
  /** JMA's statement of the GSI approval, with the approval numbers. */
  sourcesApproval: string;
  sourcesModelTerm: string;
  sourcesModelCard: string;
  sourcesNotices: string;

  // The dialogs.
  close: string;
  chooserTitle: string;
  chooserFilter: string;
  methodsTitle: string;
  settingsTitle: string;
}

/** The keys of the messages that are plain text. */
export type TextKey = {
  [K in keyof Messages]: Messages[K] extends string ? K : never;
}[keyof Messages];
