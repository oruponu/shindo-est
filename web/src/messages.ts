// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview The text the page shows, as one type that each language
 * fills in. The Japanese text is in locales/ja.ts, the one file of the
 * repository that holds Japanese.
 */

import {BreakdownPart, CapturePart, ClassDifferencePart} from './compare';
import {SourceField} from './source';

/**
 * The text of the page in one language. The keys of plain text are the names
 * that data-i18n and data-i18n-attr use in index.html. A sentence with a link
 * in it is split into the text before the link, the link, and the text after.
 */
export interface Messages {
  /** The title of the page, in the header. */
  pageTitle: string;
  /** The title of the page and of the form for a hypocenter entered by hand. */
  scenarioTitle: string;
  /** The title of the document, in the browser tab. */
  documentTitle: string;
  /** The label of each intensity class, 0 (below 1) to 9 (7). */
  classLabels: readonly string[];

  // The header.
  /**
   * The name of the language, in that language. The button that switches
   * languages shows the name of the other one.
   */
  languageName: string;
  /**
   * What that button does, as its tooltip. The button's name stays the
   * language name it shows.
   */
  languageSwitchLabel: string;
  settingsOpen: string;

  // The row that chooses the quake.
  quakeNavLabel: string;
  quakePrevious: string;
  quakeChoose: string;
  quakeNext: string;
  customSource: string;
  /**
   * The label before the depth of the chosen quake or the entered hypocenter.
   */
  quakeDepth: string;
  /** The label before the highest observed class of the chosen quake. */
  quakeObservedMax: string;
  /** Shown in place of the highest class of a quake without observations. */
  quakeNoRecord: string;
  /** The notice for a quake within the training period of the models. */
  trainingNotice: string;

  // The maps.
  mapsLabel: string;
  mapTabsLabel: string;
  methodEquation: string;
  methodObserved: string;
  /** The name of a model read from a file. */
  methodLocalModel: string;
  /** How to read the maps, for assistive technology. */
  plotsLabel: string;
  /** The label of a map, given the name of what it shows. */
  mapLabel: (name: string) => string;
  /** The label of a map's list of methods, given the map's position from 1. */
  mapSelect: (position: number) => string;
  /** The buttons of a map's heading, given the name of what the map shows. */
  mapMoveLeft: (name: string) => string;
  mapMoveRight: (name: string) => string;
  mapRemove: (name: string) => string;
  /** The button that adds a map, given the name of what it would show. */
  mapAdd: (name: string) => string;
  zoomIn: string;
  zoomOut: string;
  resetView: string;
  /**
   * The attribution in the corner of each map; it opens the dialog of the full
   * sources.
   */
  baseMapAttribution: string;

  // Below the maps.
  legendLabel: string;
  legendTitle: string;
  epicenter: string;
  extentLabel: string;
  viewNear: string;
  viewAll: string;

  // The results.
  loading: string;
  /** Shown while a model chosen for a map loads, given its name. */
  modelLoading: (name: string) => string;
  /** Shown when a model could not be loaded, given its name and the reason. */
  modelLoadFailed: (name: string, reason: string) => string;
  /** The line shown when the data could not be loaded, given the reason. */
  loadFailed: (reason: string) => string;
  /** The line shown when a quake could not be drawn, given the reason. */
  drawFailed: (reason: string) => string;
  /** The line shown when the page is served without data. */
  noData: string;
  /** The label of the table that compares the predictions with the record. */
  summaryComparisonLabel: string;
  /** The label of the table that counts the predicted stations. */
  summaryCountLabel: string;
  /** The heading of the compared stations, given their count. */
  summaryCompared: (count: string) => string;
  /**
   * Under the comparison table, which stations the same class and the misses
   * cover, and what the misses and the false alarms are.
   */
  summaryComparedNote: string;
  /** The same, for a quake where the equation gives no prediction. */
  summaryComparedNoteModel: string;
  summarySameClass: string;
  /** The heading of the felt stations that were predicted not felt. */
  summaryMiss: string;
  /** The heading of the felt predictions at stations without a record. */
  summaryFalseAlarm: string;
  /** The heading of the highest class, given the highest observed one. */
  summaryMaxObserved: (label: string) => string;
  summaryMax: string;
  /** The heading of the predicted stations, given their count. */
  summaryPredicted: (count: string) => string;
  summaryFelt: string;
  summaryStrong: string;
  /** A number of stations, given the count. */
  summaryStations: (count: string) => string;
  /** The note that every station takes an ARV of 1.0. */
  arvFixed: string;
  /** The note that the ARV comes from the loaded table. */
  arvTable: string;
  /** The note that some models use the station terms as well. */
  stationTermNote: string;
  /** Why the equation is not shown for a quake deeper than its limit. */
  equationSkippedDeep: string;
  /**
   * The button that opens the breakdown and the stations of a past quake, and
   * the label of the tabs on a phone.
   */
  detailsBreakdown: string;
  /**
   * The stations: the button that opens them for an entered hypocenter, their
   * tab on a phone, their heading, and the label of their table.
   */
  detailsStations: string;
  /** The tab of the breakdown on a phone. */
  breakdownTab: string;
  breakdownTitle: string;
  /**
   * The heading of the predicted class minus the observed one at the compared
   * stations, given their count.
   */
  breakdownCompared: (count: string) => string;
  /** Each part of the predicted class minus the observed one. */
  breakdownDifferences: Readonly<Record<ClassDifferencePart, string>>;
  /** The heading of the capture of each observed intensity. */
  breakdownCaptureTitle: string;
  /** The observed intensity of each capture. */
  breakdownCaptures: Readonly<Record<CapturePart, string>>;
  /** What the capture shares mean, under their table. */
  breakdownCaptureNote: string;
  /** The heading of all the stations predicted at. */
  breakdownPredicted: string;
  breakdownFelt: string;
  /** Of the stations predicted at 1 or more, those without a record. */
  breakdownUnrecorded: string;
  breakdownStrong: string;
  /** How to choose the stations of a count. */
  breakdownHelp: string;
  /** The heading of the column of station names. */
  stationsName: string;
  /** Which stations the table lists, and how to mark one on the maps. */
  stationsHelp: string;
  /**
   * What a dash means in the table of a past quake, and class 0 where its
   * label does not say.
   */
  stationsLegend: string;
  /** The same for the table of an entered hypocenter. */
  stationsLegendScenario: string;
  /** The line shown when no station is at intensity 1 or more. */
  stationsNone: string;
  /** The placeholder and label of the search by station name. */
  stationsSearch: string;
  /** The line shown when no station name matches the search. */
  stationsNoMatch: string;
  /**
   * The line above the table when a count other than a capture chose its
   * stations: the name of a method and a condition on its prediction.
   */
  stationsFilter: (method: string, condition: string) => string;
  /**
   * The condition of each count: on the prediction of its method, or for a
   * capture, on the record. In Japanese, each one comes right before the word
   * for the stations, so it must read as a modifier of that word.
   */
  stationsFilterConditions: Readonly<Record<BreakdownPart, string>>;
  /**
   * The line above the table when a capture chose its stations, which are the
   * same for every method, given a condition on the record.
   */
  stationsFilterObserved: (condition: string) => string;
  /** The button that shows every station again. */
  stationsFilterClear: string;
  methodsOpen: string;

  // The footer.
  /** The disclaimer in the footer. */
  disclaimer: string;
  /** The short disclaimer pinned to the bottom of the window. */
  disclaimerShort: string;
  /** The one-line summary of the data sources under the disclaimer. */
  attributionShort: string;
  /** The button that opens the dialog about the page. */
  aboutOpen: string;
  sourcesLink: string;
  sourcesTitle: string;
  sourcesQuakesTerm: string;
  sourcesQuakesBefore: string;
  sourcesQuakesLink: string;
  sourcesQuakesBetween: string;
  /** The link to JMA's page of the station list. */
  sourcesStationsLink: string;
  /** The URL of that page in this language. */
  sourcesStationsHref: string;
  sourcesQuakesAfter: string;
  /** Heads the quakes whose data were retrieved on a date. */
  sourcesRetrieved: (date: string) => string;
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
  /** The number of quakes that match the search, given the count. */
  chooserFound: (count: string) => string;
  /** The title of the group of quakes after the training period. */
  chooserAfter: string;
  /** The title of the group of quakes during the training period. */
  chooserDuring: string;
  chooserNone: string;
  aboutTitle: string;
  /** What the page is for: a demo that verifies the method. */
  aboutPurpose: string;
  /** That the predictions are estimates, neither JMA's nor for safety. */
  aboutEstimate: string;
  /**
   * That the outputs may not be given to others as forecasts: the same as the
   * last line of the disclaimer.
   */
  aboutForecast: string;
  /** The button that closes the dialog about the page. */
  aboutConfirm: string;
  methodsTitle: string;
  methodsModelTitle: string;
  /** The training data of the served models. */
  methodsModel: string;
  /** What a station term is, and what each served model knows of a station. */
  methodsModels: string;
  /** The paragraph on the equation, split around links to its two sources. */
  methodsEquationBefore: string;
  methodsEquationSource: string;
  methodsEquationBetween: string;
  methodsIntensitySource: string;
  methodsEquationAfter: string;
  /** Which ARV the models and the equation take, and why. */
  methodsArv: string;
  /**
   * How many of the stations the equation is scored or counted on are within
   * the data it was fitted to, given both counts.
   */
  methodsRangeCount: (stations: string, withinRange: string) => string;
  /** The range line for a quake deeper than the equation's limit. */
  methodsRangeSkipped: string;
  /** The title of the range of the data the equation was fitted to. */
  methodsRangeTitle: string;
  /** That range, and that the equation is extrapolated outside it. */
  methodsRange: string;
  /** How the moment magnitude and the fault distance are taken. */
  methodsDistance: string;
  methodsComparisonTitle: string;
  /** Which stations the comparison counts, and how classes are compared. */
  methodsComparison: string;
  settingsTitle: string;
  settingsOffsetTitle: string;
  /** That the offset applies to the models only, and what it does. */
  settingsOffsetHelp: string;
  settingsDataTitle: string;
  /** The line of a loaded model, given its name and its model_id. */
  settingsModel: (name: string, modelId: string) => string;
  /** Where the models get their station terms. */
  settingsStationTerm: string;
  /** The station list in use, given its date as written. */
  settingsStations: (stationListDate: string) => string;
  /** The station list read from a file, given its count as written. */
  settingsStationsFile: (count: string) => string;
  /** That every station takes an ARV of 1.0. */
  settingsArvUniform: string;
  /** The ARV table read, given its count of stations as written. */
  settingsArvTable: (count: string) => string;
  /** That a model read waits for an ARV table, given its ID. */
  settingsWaiting: (modelId: string) => string;
  settingsLocalTitle: string;
  /** Which files can be read, and that they stay in the browser. */
  settingsLocalHelp: string;
  settingsChooseFiles: string;
  settingsRestore: string;
  /** Shown while the files are read. */
  fileReading: string;
  fileRead: (name: string) => string;
  /** That a file was not read, given its name and the reason in English. */
  fileFailed: (name: string, reason: string) => string;
  /** That a file is none of the kinds that can be read, given its name. */
  fileUnknown: (name: string) => string;
  settingsResultsTitle: string;
  /** How many stations the models predicted at, given the count as written. */
  settingsSites: (count: string) => string;
  /** How many stations the ARV table lacks, given the count as written. */
  settingsWithoutArv: (count: string) => string;
  settingsSaveCsv: string;
  settingsTimeRuns: string;
  /** Shown while the runs are timed. */
  settingsTiming: string;
  /**
   * The median time of a model's timed runs, given its name, and the
   * milliseconds and the count of stations as written.
   */
  settingsTimed: (name: string, milliseconds: string, count: string) => string;
  /** That a model could not be timed, given its name and the reason. */
  settingsTimingFailed: (name: string, reason: string) => string;
  /**
   * What the scenario predicts, given the date of the station list as written.
   */
  sourceHelpScenario: (stationListDate: string) => string;
  /** What the scenario predicts with a station list read from a file. */
  sourceHelpScenarioFile: string;
  sourceLatitude: string;
  sourceLongitude: string;
  sourceDepth: string;
  sourceMagnitude: string;
  /** What each field takes, shown when its value is not valid. */
  sourceInvalid: Readonly<Record<SourceField, string>>;
  sourceCancel: string;
  sourceSubmit: string;
}

/** The keys of the messages that are plain text. */
export type TextKey = {
  [K in keyof Messages]: Messages[K] extends string ? K : never;
}[keyof Messages];
