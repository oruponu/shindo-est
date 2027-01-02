// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview The English text of the page.
 */

import {LABELS} from '../intensity';
import {Messages} from '../messages';

/** Returns a number of stations as text, given the count as written. */
function stations(count: string): string {
  return count === '1' ? '1 station' : `${count} stations`;
}

/** The English messages of the page. */
export const en: Messages = {
  pageTitle: 'Predicted and observed intensities',
  scenarioTitle: 'Prediction for an entered hypocenter',
  documentTitle: 'Predicted and observed intensities | shindo-est',
  classLabels: LABELS,

  languageName: 'English',
  languageSwitchLabel: 'Show in Japanese',
  settingsOpen: 'Data and settings',

  quakeNavLabel: 'Choose a quake',
  quakePrevious: 'Previous quake',
  quakeChoose: 'Choose a quake',
  quakeNext: 'Next quake',
  customSource: 'Enter a hypocenter',
  quakeDepth: 'Depth ',
  quakeObservedMax: 'Max. intensity ',
  quakeNoRecord: 'No record',
  trainingNotice:
    'This quake occurred during the training period of the published models, so it cannot be used to assess their accuracy on unseen quakes.',

  mapsLabel: 'Intensity maps',
  mapTabsLabel: 'Maps to show',
  methodEquation: 'Attenuation relation',
  methodObserved: 'Observed',
  methodLocalModel: 'Loaded model',
  plotsLabel: 'Maps that color each station by its intensity class',
  mapLabel: name => `Map: ${name}. All maps move together.`,
  mapSelect: position => `What map ${position} shows`,
  mapMoveLeft: name => `Move “${name}” left`,
  mapMoveRight: name => `Move “${name}” right`,
  mapRemove: name => `Close the map of “${name}”`,
  mapAdd: name => `Add a map of “${name}”`,
  zoomIn: 'Zoom in',
  zoomOut: 'Zoom out',
  resetView: 'Reset the map view',
  baseMapAttribution: 'Base map: JMA GIS data (edited)',

  legendLabel: 'Intensity legend',
  legendTitle: 'Intensity',
  epicenter: 'Epicenter',
  extentLabel: 'Extent',
  viewNear: 'Near the epicenter',
  viewAll: 'All',

  loading: 'Loading models and observations…',
  modelLoading: name => `Loading “${name}”…`,
  modelLoadFailed: (name, reason) =>
    `“${name}” could not be loaded (${reason}).`,
  loadFailed: reason => `The data could not be loaded (${reason}).`,
  drawFailed: reason => `This quake could not be shown (${reason}).`,
  noData: 'No data is published.',
  summaryComparisonLabel: 'Predicted and observed intensity classes',
  summaryCountLabel: 'Prediction for an entered hypocenter',
  summaryCompared: count => `Stations compared: ${count}`,
  summaryComparedNote:
    'Same class and misses cover the stations with a record of 1 or more and a prediction from each method. Misses are the share of those stations predicted below 1. False alarms are the share of the stations predicted at 1 or more that have no record.',
  summaryComparedNoteModel:
    'Same class and misses cover the stations with a record of 1 or more and a prediction from each model shown. Misses are the share of those stations predicted below 1. False alarms are the share of the stations predicted at 1 or more that have no record.',
  summarySameClass: 'Same class',
  summaryMiss: 'Misses',
  summaryFalseAlarm: 'False alarms',
  summaryMaxObserved: label => `Max. intensity (observed ${label})`,
  summaryMax: 'Max. intensity',
  summaryPredicted: count => `Stations predicted: ${count}`,
  summaryFelt: 'Intensity 1 or more',
  summaryStrong: 'Intensity 5+ or more',
  summaryStations: count => (count === '1' ? '1 station' : `${count} stations`),
  arvFixed: 'The site amplification (ARV) is set to 1.0 at every station.',
  arvTable: 'The site amplification (ARV) comes from the loaded table.',
  stationTermNote:
    'Models with station terms also use the term of each station.',
  equationSkippedDeep:
    'The hypocenter is deeper than 150 km, so the attenuation relation gives no prediction.',
  detailsBreakdown: 'Breakdown and stations',
  detailsStations: 'Station list',
  breakdownTab: 'Breakdown',
  breakdownTitle: 'Breakdown of the comparison',
  breakdownCompared: count =>
    `Class difference from the record (${count === '1' ? '1 station' : `${count} stations`})`,
  breakdownDifferences: {
    under2: 'Two or more classes lower',
    under1: 'One class lower',
    same: 'Same class',
    over1: 'One class higher',
    over2: 'Two or more classes higher',
  },
  breakdownCaptureTitle: 'Capture rate by observed intensity',
  breakdownCaptures: {
    capture1: 'Observed 1 or more',
    capture4: 'Observed 4 or more',
    capture5Lower: 'Observed 5- or more',
    capture5Upper: 'Observed 5+ or more',
    capture6Lower: 'Observed 6- or more',
  },
  breakdownCaptureNote:
    "Of the stations that recorded the row's intensity or more, the share also predicted at that intensity or more.",
  breakdownPredicted: 'All predicted stations',
  breakdownFelt: 'Intensity 1 or more',
  breakdownUnrecorded: 'Of these, without a record',
  breakdownStrong: 'Intensity 5+ or more',
  breakdownHelp:
    'Choose a number to list only its stations and fade the others on each map.',
  stationsName: 'Station',
  stationsHelp:
    'Stations with an intensity of 1 or more on any map. Choose a row to mark the station on each map.',
  stationsLegend:
    'A dash means no record in the observed column and no prediction in a method column. 0 is a prediction below 1.',
  stationsLegendScenario:
    'A dash means no prediction. 0 is a prediction below 1.',
  stationsNone: 'No station is at intensity 1 or more.',
  stationsSearch: 'Search by station name',
  stationsNoMatch: 'No station matches. Try another station name.',
  stationsFilter: (method, condition) =>
    `Only the stations where ${method} predicts ${condition}.`,
  stationsFilterConditions: {
    under2: 'two or more classes below the observed class',
    under1: 'one class below the observed class',
    same: 'the observed class',
    over1: 'one class above the observed class',
    over2: 'two or more classes above the observed class',
    capture1: '1 or more',
    capture4: '4 or more',
    capture5Lower: '5- or more',
    capture5Upper: '5+ or more',
    capture6Lower: '6- or more',
    felt: 'intensity 1 or more',
    unrecorded: 'intensity 1 or more and there is no record',
    strong: 'intensity 5+ or more',
  },
  stationsFilterObserved: condition =>
    `Only the stations that recorded ${condition}.`,
  stationsFilterClear: 'Show all',
  methodsOpen: 'Methods',

  disclaimer:
    'The models on this page are for verifying the method and are not intended as information for disaster prevention.\nThe predicted intensities are estimates based on past observations, not information from the Japan Meteorological Agency.\nUnder Article 17 of the Meteorological Service Act, forecasting earthquake ground motion as a service requires a license from the Director-General of the Japan Meteorological Agency. Without one, the predicted intensities may not be provided to others repeatedly or continuously as forecasts.',
  disclaimerShort:
    'A demo for verifying the method, not intended as information for disaster prevention. The predicted intensities are not information from the Japan Meteorological Agency.',
  attributionShort:
    'The hypocenters, intensities, stations, and map are edited from data of the Japan Meteorological Agency.',
  aboutOpen: 'About this page',
  sourcesLink: 'Sources and licenses',
  sourcesTitle: 'Sources and licenses',
  sourcesQuakesTerm: 'Hypocenters, intensities, and stations',
  sourcesQuakesBefore:
    'Edited from data of the Japan Meteorological Agency: the ',
  sourcesQuakesLink: 'Seismic Intensity Database',
  sourcesQuakesBetween: ' and the ',
  sourcesStationsLink: 'list of seismic intensity stations',
  sourcesStationsHref:
    'https://www.data.jma.go.jp/eqev/data/bulletin/shindo_e.html',
  sourcesQuakesAfter: '.',
  sourcesRetrieved: date => `Retrieved on ${date}`,
  sourcesBaseMapTerm: 'Map',
  sourcesBaseMapBefore: 'The Japan Meteorological Agency’s ',
  sourcesBaseMapLink: 'GIS data of forecast areas',
  sourcesBaseMapData:
    ' (earthquake information: subdivided areas, version of 2024-05-20, and prefectures, version of 2019-01-25), used under the ',
  sourcesLicenseLink: 'Public Data License (Version 1.0)',
  sourcesBaseMapEdited:
    '. The map was edited by shindo-est, not made by the Japan Meteorological Agency, which states the following about the data (translated).',
  sourcesApproval:
    '“This map was prepared using the Digital Map 25000 (Spatial Data Framework), the Digital Map (Basic Geospatial Information), and the Digital Japan Basic Map (Map Information) published by the Geospatial Information Authority of Japan, with the approval of its Director-General (approval numbers: Heisei 30 Joshi No. 401, Reiwa 2 Joshi No. 125, Reiwa 3 Joshi No. 90, Reiwa 3 Joshi No. 123, Reiwa 3 Joshi No. 648, Reiwa 4 Joshi No. 437, Reiwa 5 Joshi No. 71, Reiwa 6 Joshi No. 382, and Reiwa 7 Joshi No. 395).”',
  sourcesModelTerm: 'Model and software',
  sourcesModelCard: 'Model card',
  sourcesNotices: 'Third-party licenses',

  close: 'Close',
  chooserTitle: 'Choose a quake',
  chooserFilter: 'Search by epicenter region or year',
  chooserFound: count => `${count} found`,
  chooserAfter:
    'After the training period of the published models (2025 onward)',
  chooserDuring:
    'During the training period of the published models (2004 to 2024)',
  chooserNone: 'No quake matches. Try another epicenter region or year.',
  aboutTitle: 'About this page',
  aboutPurpose:
    'This page is a demo for verifying a method: it compares the seismic intensities that trained models predict with those observed in past earthquakes.',
  aboutEstimate:
    'The predicted intensities are estimates based on past observations, not information from the Japan Meteorological Agency. They are not intended as information for disaster prevention.',
  aboutForecast:
    'Under Article 17 of the Meteorological Service Act, forecasting earthquake ground motion as a service requires a license from the Director-General of the Japan Meteorological Agency. Without one, the predicted intensities may not be provided to others repeatedly or continuously as forecasts.',
  aboutConfirm: 'I understand',
  methodsTitle: 'Methods and comparison criteria',
  methodsModelTitle: 'Models',
  methodsModel:
    'The published models were trained on the records of quakes from 2004 to 2024. For a quake during that period, its own records may have been used for training, which may affect the results.',
  methodsModels:
    'A station term is how much more or less a station tends to shake than the stations within 35 km of it, based on past records. The model with station terms uses this value, taking 0 for a station without one. The only station data the model without ARV uses is the position.',
  methodsEquationBefore:
    'With its coefficients for crustal quakes, the attenuation relation of ',
  methodsEquationSource: 'Si and Midorikawa (1999)',
  methodsEquationBetween:
    ' gives the peak velocity on bedrock with an S-wave velocity of 600 m/s. Multiplying the peak velocity by the site amplification and 0.9 gives the peak velocity at the surface, and the equation of ',
  methodsIntensitySource: 'Midorikawa et al. (1999)',
  methodsEquationAfter:
    ' converts that to the instrumental intensity. No corrections are made for individual stations or for deep quakes.',
  methodsArv:
    'The published models were trained with a site amplification (ARV) of 1.0 at every station. For a comparison under the same conditions, the attenuation relation also takes 1.0 at every station. If you load a model that uses the ARV, the attenuation relation also takes the ARV from the loaded table. The attenuation relation never uses station terms.',
  methodsRangeCount: (stations, withinRange) =>
    `Stations within the range of the data used to derive the attenuation relation: ${withinRange} of ${stations}. The results outside the range are shown as well.`,
  methodsRangeSkipped:
    'The hypocenter is deeper than 150 km, so the attenuation relation is not computed.',
  methodsRangeTitle: 'Range of the data used to derive the relation',
  methodsRange:
    'Moment magnitudes (Mw) of 5.8 to 8.3 and depths of 6 to 120 km. Hypocentral distances go up to 300 km for Mw 7.0 or more, 200 km for 6.6 or more, 150 km for 6.3 or more, and 100 km below that. Values outside the range are extrapolated. The attenuation relation gives no prediction for quakes deeper than 150 km.',
  methodsDistance:
    'Mw is taken as the JMA magnitude minus 0.171. The fault distance is the hypocentral distance minus half the fault length estimated from Mw, but at least 3 km.',
  methodsComparisonTitle: 'Agreement of intensity classes',
  methodsComparison:
    'The comparison counts only the stations with a prediction from every model shown, a prediction from the attenuation relation, and an observation. It counts the same stations when the attenuation relation is hidden. For a quake where the attenuation relation is not computed, it counts the stations with a prediction from every model shown and an observation. False alarms are the exception: of all the stations a method predicts at 1 or more, they are the share without a record. A prediction below intensity 1 and an observed intensity of 1 differ by one class. For an entered hypocenter, the predictions are not compared with observations. The maps show the stations at intensity 1 or more.',
  settingsTitle: 'Data and settings',
  settingsOffsetTitle: 'Prediction offset',
  settingsOffsetHelp:
    'The offset applies to every model, not to the attenuation relation, and starts at 0. At +0.2, each model adds 0.2 to the instrumental intensity its regressor estimates and raises the probability of being felt.',
  settingsDataTitle: 'Data in use',
  settingsModel: (name, modelId) => `${name}: ${modelId}`,
  settingsStationTerm:
    'Station terms: from the table in the model (0 for stations not in it)',
  settingsStations: stationListDate => `Station list: as of ${stationListDate}`,
  settingsStationsFile: count =>
    `Station list: loaded file (${stations(count)})`,
  settingsArvUniform: 'ARV: 1.0 at every station',
  settingsArvTable: count => `ARV: loaded table (${stations(count)})`,
  settingsWaiting: modelId =>
    `${modelId} uses the ARV. Load an ARV table to predict with this model.`,
  settingsLocalTitle: 'Use your own data',
  settingsLocalHelp:
    'Choose a model (.bin), an ARV table (.csv), a station list (.dat), or quakes (.json), or drop them on this page. The files are processed only in the browser.',
  settingsChooseFiles: 'Choose files',
  settingsRestore: 'Back to the public data',
  fileReading: 'Reading the files…',
  fileRead: name => `${name}: read`,
  fileFailed: (name, reason) => `${name}: not read, ${reason}`,
  fileUnknown: name =>
    `${name}: not a model, ARV table, station list, or quake file`,
  settingsResultsTitle: 'Results',
  settingsSites: count => `The models predicted at ${stations(count)}.`,
  settingsWithoutArv: count =>
    `Left out of every method: ${stations(count)} missing from the ARV table.`,
  settingsSaveCsv: 'Save the models’ predictions as CSV',
  settingsTimeRuns: 'Time 20 runs',
  settingsTiming: 'Timing 20 runs…',
  settingsTimed: (name, milliseconds, count) =>
    `${name}: Median time of 20 runs: ${milliseconds} ms (${stations(count)})`,
  settingsTimingFailed: (name, reason) => `${name}: Timing failed: ${reason}`,
  sourceHelpScenario: stationListDate =>
    `Predicts for the entered hypocenter at the stations in operation as of ${stationListDate}. For a depth of 150 km or less, the attenuation relation predicts as well.`,
  sourceHelpScenarioFile:
    'Predicts for the entered hypocenter at the stations in operation in the loaded station list. For a depth of 150 km or less, the attenuation relation predicts as well.',
  sourceLatitude: 'Latitude (°)',
  sourceLongitude: 'Longitude (°)',
  sourceDepth: 'Depth (km)',
  sourceMagnitude: 'Magnitude (Mj)',
  sourceInvalid: {
    latitude: 'Enter a latitude from -90 to 90.',
    longitude: 'Enter a longitude from -180 to 180.',
    depth: 'Enter a depth from 0 to 700.',
    magnitude: 'Enter a magnitude above 0 and below 10.',
  },
  sourceCancel: 'Cancel',
  sourceSubmit: 'Predict',
};
