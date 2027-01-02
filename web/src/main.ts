// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Starts the page: loads the data served with it, predicts with
 * the models in WebAssembly, and wires the page's state to the elements.
 */

import 'maplibre-gl/dist/maplibre-gl.css';
import './fonts';

import {Map as MapLibreMap} from 'maplibre-gl';

import {watchAbout} from './about';
import {parseArvTable} from './arv';
import {groupBySource, quakeLink} from './citations';

import {
  BREAKDOWN_PARTS,
  BreakdownChoice,
  Classes,
  MethodClasses,
  breakdownStations,
} from './compare';
import {debounce} from './debounce';
import {closeOnOutsideClick, supportsClosedBy} from './dialogs';
import {
  StationRow,
  classText,
  matchesStationName,
  stationRow,
  stationRows,
} from './details';
import {reserveSpace, watchDisclaimer} from './disclaimer';
import {attenuation, toMethodClasses} from './equation';
import {ModelPrediction, PredictionColumns, predictionCsv} from './export';
import {Field, errorMessage, placementsOf} from './files';
import {
  controlAt,
  editOf,
  focusAfter,
  focusControl,
  renderHeadings,
} from './headings';
import {
  DataIndex,
  ModelEntry,
  dataFetcher,
  fetchDataFile,
  indexFetcher,
  loadDataIndex,
} from './hosted';
import {
  CLASS_LABELS,
  I18n,
  Language,
  MESSAGES,
  applyMessages,
  formatCount,
  formatListDate,
  formatOriginTime,
  formatShortTime,
} from './i18n';
import {COLORS, STATUS_OK} from './intensity';
import {methodClassName, methodName} from './labels';
import {
  LOCAL_MODEL,
  LayoutEdit,
  Method,
  ModelMethod,
  PredictedMethod,
  allMethods,
  choicesFor,
  defaultLayout,
  headingsOf,
  mapsOf,
  modelId,
  modelMethod,
  readLayout,
  readLoadingLayout,
  storeLayout,
  withLocalModel,
} from './layout';
import {modelUsesArv} from './manifest';
import {
  MapGroup,
  PointProperties,
  addAttribution,
  addZoomButtons,
  allInView,
  createMap,
  fadeOtherPoints,
  fitView,
  onPointClick,
  panToShow,
  revealMaps,
  showChosenStation,
  showEpicenter,
  showPoints,
  syncMaps,
  whenLoaded,
} from './map';
import {Messages} from './messages';
import {ModelLoadError, ModelStore} from './models';
import {
  PageState,
  PageView,
  Prediction,
  Results,
  comparedClasses,
  equationNote,
  initialQuake,
  pageResults,
} from './page';
import {
  Panels,
  equationComputed,
  panelsFor,
  shownMaps,
  tabbedMap,
} from './panels';
import {duringTraining, groupQuakes, matchesQuery, neighbor} from './picker';
import {predictColumns, stationTerms} from './predict';
import {Hypocenter, Quake, epicenterName, parseQuake} from './quake';
import {
  LoadedData,
  PageData,
  Timing,
  csvName,
  dropTimings,
  joinLoaded,
  siteArv,
  timeRuns,
  timingLines,
} from './settings';
import {SiteSet, quakeSites, scenarioSites} from './sites';
import {SOURCE_FIELDS, SourceEntry, SourceField, readSource} from './source';
import {Station, parseStationList} from './stations';
import {
  chosenPartText,
  comparedNote,
  renderBreakdown,
  renderSummary,
} from './summary';
import {Bounds, allView, nearView, opensOnAll} from './view';
import init, {Model} from './wasm/shindo_est';

type Points = GeoJSON.FeatureCollection<GeoJSON.Point, PointProperties>;
type Extent = 'near' | 'all';

/** The lowest class the maps draw: intensity 1. */
const LOWEST_DRAWN_CLASS = 1;
/** The padding, in pixels, around each extent. */
const PADDING: Record<Extent, number> = {near: 7, all: 29};
/**
 * The room kept between a chosen station panned into view and the edges of
 * the maps, as a share of their width and height: enough to clear the zoom
 * buttons in a corner.
 */
const STATION_ROOM = 1 / 6;
/** The room, in pixels, kept between that station and its card. */
const CARD_ROOM = 16;
/** The widths at which the page shows one map at a time. */
const PHONE_QUERY = '(max-width: 820px)';
/**
 * The layout shown until the models are known, when none is stored: that of a
 * first visit, with a model without an id in the model's place.
 */
const LOADING_LAYOUT: readonly Method[] = [
  'observed',
  modelMethod(''),
  'equation',
];
/** How long typing in the form pauses before it is checked. */
const TYPING_PAUSE_MS = 200;

/** Returns the stations by their numbers. */
function byNumber(stations: Station[]): ReadonlyMap<string, Station> {
  return new Map(stations.map(station => [station.number, station]));
}

/** Returns the element of a type that the page marks with a data-ref. */
function element<T extends HTMLElement>(ref: string, type: new () => T): T {
  const found = document.querySelector<Element>(`[data-ref="${ref}"]`);
  if (!(found instanceof type)) {
    throw new Error(`the page has no ${type.name} marked ${ref}`);
  }
  return found;
}

/** Returns a new element with text and a class name. */
function create(tag: string, text = '', className = ''): HTMLElement {
  const created = document.createElement(tag);
  created.textContent = text;
  created.className = className;
  return created;
}

/**
 * Fills a container with a paragraph per line. A container that has the lines
 * already is left as it is, so that a live region does not say them again.
 */
function showLines(container: HTMLElement, lines: readonly string[]): void {
  const shown = Array.from(container.children, child => child.textContent);
  if (
    shown.length !== lines.length ||
    lines.some((line, index) => line !== shown[index])
  ) {
    container.replaceChildren(...lines.map(line => create('p', line)));
  }
}

/** Settles once the page has had the chance to be drawn and to take input. */
function pause(): Promise<void> {
  return new Promise(resolve => {
    requestAnimationFrame(() => {
      setTimeout(() => {
        resolve();
      });
    });
  });
}

/** Returns the language the page switches to from another. */
function otherLanguage(language: Language): Language {
  return language === 'ja' ? 'en' : 'ja';
}

/** Returns the browser's storage, or null where it cannot be used. */
function browserStorage(): Storage | null {
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}

/**
 * Shows the maps of the panels in the first slots, or on a phone the slot of
 * the one map chosen with the tabs. The number of columns comes first, since
 * the maps take their width from it.
 */
function showMaps(
  maps: readonly MapLibreMap[],
  group: MapGroup,
  panels: Panels,
  shownMap: Method,
  phone: boolean,
): void {
  element('maps', HTMLElement).style.setProperty(
    '--views',
    String(panels.maps.length),
  );
  const shown = shownMaps(panels, shownMap, phone);
  const figures = [
    ...document.querySelectorAll<HTMLElement>('#plots .plot[data-slot]'),
  ];
  revealMaps(
    group,
    figures.map((figure, slot) => ({
      map: maps[slot],
      visible: shown.includes(panels.maps[slot]),
      hide: (hidden: boolean) => {
        figure.hidden = hidden;
      },
    })),
  );
}

function offsetInputs(): HTMLInputElement[] {
  return [
    ...element(
      'settings',
      HTMLDialogElement,
    ).querySelectorAll<HTMLInputElement>('input[name="offset"]'),
  ];
}

/** Shows the classes the maps draw, below the maps. */
function showLegend(legend: HTMLElement, labels: readonly string[]): void {
  const items = labels.slice(LOWEST_DRAWN_CLASS).map((label, offset) => {
    const swatch = document.createElement('i');
    swatch.style.setProperty('--fill', COLORS[LOWEST_DRAWN_CLASS + offset]);
    const item = document.createElement('span');
    item.append(swatch, label);
    return item;
  });
  legend.replaceChildren(...items);
}

/** The elements of the form for a hypocenter. */
interface SourceForm {
  dialog: HTMLDialogElement;
  form: HTMLFormElement;
  inputs: Record<SourceField, HTMLInputElement>;
  error: HTMLElement;
  submit: HTMLButtonElement;
}

/** Returns the elements of the form for a hypocenter. */
function sourceForm(): SourceForm {
  const form = element('source-fields', HTMLFormElement);
  const input = (field: SourceField) => {
    const found = form.elements.namedItem(field);
    if (!(found instanceof HTMLInputElement)) {
      throw new Error(`the form has no input named ${field}`);
    }
    return found;
  };
  return {
    dialog: element('source-form', HTMLDialogElement),
    form,
    inputs: {
      latitude: input('latitude'),
      longitude: input('longitude'),
      depth: input('depth'),
      magnitude: input('magnitude'),
    },
    error: element('source-error', HTMLElement),
    submit: element('source-submit', HTMLButtonElement),
  };
}

/**
 * Reads the fields of the form, shows why the first field that is not valid
 * is not, and lets only a valid form be sent.
 */
function checkSourceForm(source: SourceForm, messages: Messages): SourceEntry {
  const {inputs} = source;
  const entry = readSource({
    latitude: inputs.latitude.value,
    longitude: inputs.longitude.value,
    depth: inputs.depth.value,
    magnitude: inputs.magnitude.value,
  });
  const invalid = 'invalid' in entry ? entry.invalid : null;
  for (const field of SOURCE_FIELDS) {
    inputs[field].setAttribute('aria-invalid', String(field === invalid));
  }
  source.error.textContent =
    invalid === null ? '' : messages.sourceInvalid[invalid];
  source.submit.disabled = invalid !== null;
  return entry;
}

/** The data the page predicts with. */
type Data = PageData<Model>;

/** A prediction kept, which gains the columns of each model once shown. */
interface KeptPrediction extends Prediction {
  models: Map<ModelMethod, PredictionColumns>;
}

function servedModels(
  models: readonly ModelEntry[],
  methods: readonly Method[],
): ModelEntry[] {
  return models.filter(model => methods.includes(modelMethod(model.id)));
}

/** A model on a map. */
interface ShownModel {
  method: ModelMethod;
  model: Model;
}

/** A line in the settings dialog that tells how reading files went. */
interface FileLine {
  text: (messages: Messages) => string;
  failed: boolean;
}

/**
 * Fetches and reads a model served with the page.
 * @throws {Error} The file could not be loaded or read, or the model takes an
 *     ARV table, which the data served with the page does not have.
 */
async function openModel(entry: ModelEntry): Promise<Model> {
  const file = await fetchDataFile(dataFetcher, entry.file);
  const model = Model.fromBytes(new Uint8Array(await file.arrayBuffer()));
  if (modelUsesArv(model)) {
    model.free();
    throw new Error('the model takes an ARV table, which the data lacks');
  }
  return model;
}

/**
 * Loads the station list and the quakes of a data index.
 * @throws {Error} A file could not be loaded or read.
 */
async function loadData(index: DataIndex): Promise<Data> {
  const text = async (name: string) =>
    (await fetchDataFile(dataFetcher, name)).text();
  const [stations, quakes] = await Promise.all([
    text(index.stations).then(parseStationList),
    Promise.all(index.quakes.map(name => text(name).then(parseQuake))),
  ]);
  return {
    models: index.models,
    local: null,
    arvTable: null,
    stations,
    stationListDate: index.stationListDate,
    quakes,
  };
}

/**
 * Reads a file that goes to a field.
 * @throws {Error} The file could not be read. The message says why, in
 *     English.
 */
async function readLoaded(
  file: File,
  field: Field,
): Promise<LoadedData<Model>> {
  switch (field) {
    case 'model': {
      const model = Model.fromBytes(new Uint8Array(await file.arrayBuffer()));
      return {field, model, usesArv: modelUsesArv(model)};
    }
    case 'arv':
      return {field, table: parseArvTable(await file.text())};
    case 'station':
      return {field, stations: parseStationList(await file.text())};
    case 'quake':
      return {field, quake: parseQuake(await file.text())};
    default: {
      const unknown: never = field;
      throw new Error(`no reader for the field ${String(unknown)}`);
    }
  }
}

/** Returns a point feature for a station and class. */
function point(
  station: Station,
  intensityClass: number,
): Points['features'][number] {
  return {
    type: 'Feature',
    geometry: {
      type: 'Point',
      coordinates: [station.longitude, station.latitude],
    },
    properties: {number: station.number, class: intensityClass},
  };
}

/** Returns the predicted classes of intensity 1 or more as points. */
function predictedPoints(sites: SiteSet, classes: MethodClasses): Points {
  const features: Points['features'] = [];
  sites.stations.forEach((station, index) => {
    const intensityClass = classes.intensityClass[index];
    if (
      classes.status[index] === STATUS_OK &&
      intensityClass >= LOWEST_DRAWN_CLASS
    ) {
      features.push(point(station, intensityClass));
    }
  });
  return {type: 'FeatureCollection', features};
}

/**
 * Returns a method's classes of intensity 1 or more as points, or none where
 * it was not computed.
 */
function methodPoints(prediction: Prediction, method: PredictedMethod): Points {
  const classes =
    method !== 'equation'
      ? prediction.models.get(method)
      : prediction.equation && toMethodClasses(prediction.equation);
  return classes
    ? predictedPoints(prediction.sites, classes)
    : {type: 'FeatureCollection', features: []};
}

/** Returns the observed classes of a quake at listed stations as points. */
function observedPoints(
  quake: Quake,
  stations: ReadonlyMap<string, Station>,
): Points {
  const features: Points['features'] = [];
  for (const [number, intensityClass] of quake.observations) {
    const station = stations.get(number);
    if (station !== undefined) {
      features.push(point(station, intensityClass));
    }
  }
  return {type: 'FeatureCollection', features};
}

/**
 * Returns a magnitude as the page writes it: with one decimal place, or as
 * many as were typed, up to five.
 */
function magnitudeText(magnitude: number): string {
  const digits = magnitude.toLocaleString('en', {
    minimumFractionDigits: 1,
    maximumFractionDigits: 5,
    useGrouping: false,
  });
  return `M${digits}`;
}

/** Returns the label of a quake's highest observed class. */
function peakText(quake: Quake, messages: Messages): string {
  const classes = [...quake.observations.values()];
  return classes.length === 0
    ? messages.quakeNoRecord
    : messages.quakeObservedMax + messages.classLabels[Math.max(...classes)];
}

/** A column of classes in the station card and table. */
interface ClassColumn {
  method: Method;
  label: string;
  /** The class that colors the label as the method's. */
  className: string;
}

/** The classes that the station card and table show, and their columns. */
interface StationClasses {
  sites: SiteSet;
  /** The methods of the maps shown, from left to right. */
  maps: Method[];
  classes: Classes;
  /** The observed class of each station number. */
  observations: ReadonlyMap<string, number>;
  columns: ClassColumn[];
  messages: Messages;
}

/** Returns the columns of the maps shown and the classes to fill them from. */
function stationClasses(
  view: Readonly<PageView>,
  prediction: Prediction,
  panels: Panels,
  nameOf: (method: Method) => string,
  messages: Messages,
): StationClasses {
  // The columns follow the maps, from left to right.
  const columns = panels.maps.map((method): ClassColumn => {
    return {
      method,
      label: nameOf(method),
      className: methodClassName(method),
    };
  });
  return {
    sites: prediction.sites,
    maps: panels.maps,
    classes: comparedClasses(prediction, panels),
    observations: view.quake.observations,
    columns,
    messages,
  };
}

/** Returns whether two sets of classes fill the same table. */
function sameClasses(previous: StationClasses, next: StationClasses): boolean {
  return (
    previous.sites === next.sites &&
    previous.observations === next.observations &&
    previous.messages === next.messages &&
    previous.maps.length === next.maps.length &&
    previous.maps.every(
      (method, index) =>
        method === next.maps[index] &&
        // The arrays, since the objects around them may be new at each draw.
        (method === 'observed' ||
          previous.classes.get(method)?.intensityClass ===
            next.classes.get(method)?.intensityClass),
    )
  );
}

/** Returns whether two lists have the same methods, in any order. */
function sameMethods(a: readonly Method[], b: readonly Method[]): boolean {
  return a.length === b.length && a.every(method => b.includes(method));
}

/** Returns how far a control is below the top of the table's scrolling box. */
function topInBox(control: HTMLElement): number {
  const box = control.closest<HTMLElement>('.stations');
  return box === null
    ? 0
    : control.getBoundingClientRect().top - box.getBoundingClientRect().top;
}

/**
 * Returns a prediction for a hypocenter at sites with the columns of no model.
 * The equation is computed only down to its depth limit.
 */
function withoutModels(hypocenter: Hypocenter, sites: SiteSet): KeptPrediction {
  return {
    sites,
    models: new Map(),
    equation: equationComputed(hypocenter.depth)
      ? attenuation(hypocenter, sites)
      : null,
  };
}

/** The page once its data has loaded. */
class Page {
  private readonly phone = matchMedia(PHONE_QUERY);
  private data: Data;
  /** A model read that waits for an ARV table, or null. */
  private waiting: Model | null = null;
  /** The lines that tell how the files read last went. */
  private fileLines: FileLine[] = [];
  /** Settles once the data changes queued before have ended. */
  private reads = Promise.resolve();
  private stationsByNumber: ReadonlyMap<string, Station>;
  /**
   * The predictions of each past quake as recorded. A quake read from a file
   * can have the ID of the one it replaces, so the ID cannot be the key.
   */
  private readonly predictions = new Map<Quake, KeptPrediction>();
  /** The prediction for the last hypocenter entered by hand. */
  private entered: {
    hypocenter: Hypocenter;
    prediction: KeptPrediction;
  } | null = null;
  /** The stations a scenario predicts at, chosen the first time. */
  private scenarioSiteSet: SiteSet | null = null;
  /** The offset of the predictions kept above. */
  private keptOffset = 0;
  /** Whether the runs are being timed. */
  private timing = false;
  /** The timing result of each model timed, for the settings dialog. */
  private readonly timings = new Map<Model, Timing>();
  private readonly state: PageState;
  /** The last edit of the layout, and the layout it asked for. */
  private asked: {edit: LayoutEdit; layout: readonly Method[]} | null = null;
  /** The layout from before a model was read from a file, or null. */
  private publicLayout: readonly Method[] | null = null;
  private readonly source = sourceForm();
  private extent: Extent = 'near';
  /** The view drawn last, or null before the first draw. */
  private drawnView: Readonly<PageView> | null = null;
  /** Whether the data has changed since the last draw. */
  private dataChanged = false;
  /** The classes the table of stations was last filled with. */
  private tabled: StationClasses | null = null;
  /** The station whose ring the maps showed last, or null. */
  private ringed: string | null = null;
  /** The count of the breakdown whose stations are shown, and those. */
  private chosenPart: {
    choice: BreakdownChoice;
    stations: ReadonlySet<string>;
  } | null = null;

  /**
   * @param publicData The data served with the page, which the page can go
   *     back to.
   * @param store The served models, which the page loads as it shows them.
   * @param layout The layout the page opens with.
   * @param maps The maps, one for each slot of index.html.
   */
  constructor(
    private readonly publicData: Data,
    private readonly store: ModelStore<Model>,
    layout: readonly Method[],
    private readonly maps: readonly MapLibreMap[],
    private readonly group: MapGroup,
    private readonly mapsReady: Promise<void>,
    private readonly i18n: I18n,
  ) {
    this.data = publicData;
    this.stationsByNumber = byNumber(publicData.stations);
    this.state = new PageState(
      initialQuake(publicData.quakes),
      i18n.language,
      layout,
      view => this.ready(view),
      view => {
        this.draw(view);
      },
      error => {
        this.fail(error);
      },
    );
    this.watch();
    this.showText();
  }

  /** The messages of the page's language. */
  private get messages(): Messages {
    return this.i18n.messages;
  }

  /** The language of the page. */
  private get language(): Language {
    return this.i18n.language;
  }

  /**
   * Returns the view drawn last, or null before the first draw and while new
   * data waits to be drawn.
   */
  private shownView(): Readonly<PageView> | null {
    return this.dataChanged ? null : this.drawnView;
  }

  /**
   * Returns the models on the maps drawn, from left to right, or none while new
   * data waits to be drawn.
   */
  private shownModels(): ShownModel[] {
    const view = this.shownView();
    if (view === null) {
      return [];
    }
    return this.panelsOf(view).rows.flatMap(method =>
      method === 'equation' ? [] : [{method, model: this.modelOf(method)}],
    );
  }

  private modelOf(method: ModelMethod): Model {
    if (method === LOCAL_MODEL && this.data.local !== null) {
      return this.data.local.model;
    }
    // A model's method always has an id.
    return this.store.get(modelId(method) as string);
  }

  /** Returns the methods that a view can show. */
  private choicesOf(view: Readonly<PageView>): Method[] {
    const {models, local} = this.data;
    return choicesFor(
      allMethods(models, /* hasLocal= */ local !== null),
      view.mode,
      view.hypocenter.depth,
    );
  }

  private panelsOf(view: Readonly<PageView>): Panels {
    return panelsFor(view.mode, mapsOf(view.layout, this.choicesOf(view)));
  }

  /** Returns the name of a method in the page's language. */
  private nameOf(method: Method): string {
    return methodName(method, this.data.models, this.messages, this.language);
  }

  /**
   * Waits until the maps and the served models that a view shows are loaded,
   * and says which ones load once there is a page to look at.
   */
  private async ready(view: Readonly<PageView>): Promise<void> {
    const entries = servedModels(this.data.models, this.panelsOf(view).maps);
    const missing = entries.filter(({id}) => !this.store.has(id));
    if (this.drawnView !== null && missing.length > 0) {
      showProgress(messages =>
        missing.map(({id}) =>
          messages.modelLoading(this.nameOf(modelMethod(id))),
        ),
      );
    }
    await Promise.all([this.mapsReady, this.store.load(entries)]);
  }

  /** Shows why a view could not be drawn. */
  private fail(error: unknown): void {
    showProgress(messages =>
      error instanceof ModelLoadError
        ? error.failed.map(({entry, reason}) =>
            messages.modelLoadFailed(
              this.nameOf(modelMethod(entry.id)),
              reason,
            ),
          )
        : [messages.drawFailed(errorMessage(error))],
    );
  }

  /**
   * Redraws everything in the new language once the page has switched, and
   * keeps the quake, the station, the maps, and their view.
   */
  changeLanguage(): Promise<void> {
    this.showText();
    if (element('quake-chooser', HTMLDialogElement).open) {
      this.showQuakeList();
    }
    if (this.source.dialog.open) {
      checkSourceForm(this.source, this.messages);
    }
    return this.state.setLanguage(this.language);
  }

  /** Writes the text that the state does not decide in the language. */
  private showText(): void {
    this.showSources();
    this.showData();
  }

  /**
   * Shows the data in use and how the files read went in the settings
   * dialog, and the stations that a scenario predicts at.
   */
  private showData(): void {
    const messages = this.messages;
    const {local, arvTable, stations, stationListDate} = this.data;
    this.showModels();
    element('settings-arv', HTMLElement).textContent =
      local?.usesArv && arvTable !== null
        ? messages.settingsArvTable(formatCount(arvTable.size, this.language))
        : messages.settingsArvUniform;
    const date =
      stationListDate === null
        ? null
        : formatListDate(stationListDate, this.language);
    element('settings-stations', HTMLElement).textContent =
      date === null
        ? messages.settingsStationsFile(
            formatCount(stations.length, this.language),
          )
        : messages.settingsStations(date);
    element('source-help', HTMLElement).textContent =
      date === null
        ? messages.sourceHelpScenarioFile
        : messages.sourceHelpScenario(date);
    const waiting = element('settings-waiting', HTMLElement);
    waiting.hidden = this.waiting === null;
    waiting.textContent =
      this.waiting === null
        ? ''
        : messages.settingsWaiting(this.waiting.modelId);
    element('file-status', HTMLElement).replaceChildren(
      ...this.fileLines.map(line =>
        create('p', line.text(messages), line.failed ? 'error' : ''),
      ),
    );
    element('restore-data', HTMLButtonElement).hidden =
      this.data === this.publicData && this.waiting === null;
  }

  /**
   * Lists the loaded models in the settings dialog, with the notes and timing
   * results of the models on the maps. Disables the CSV and timing buttons when
   * no model is on a map. Also shows or hides the note on station terms below
   * the results.
   */
  private showModels(): void {
    const messages = this.messages;
    const {models, local} = this.data;
    const loaded = models
      .filter(({id}) => this.store.has(id))
      .map(({id}) => modelMethod(id));
    if (local !== null) {
      loaded.push(LOCAL_MODEL);
    }
    element('settings-models', HTMLElement).replaceChildren(
      ...loaded.map(method =>
        create(
          'p',
          messages.settingsModel(
            this.nameOf(method),
            this.modelOf(method).modelId,
          ),
        ),
      ),
    );
    const shown = this.shownModels();
    const usesStationTerm = shown.some(({model}) => model.usesStationTerm);
    element('settings-station-term', HTMLElement).hidden = !usesStationTerm;
    element('station-term-note', HTMLElement).hidden = !usesStationTerm;
    element('settings-sites', HTMLElement).hidden = shown.length === 0;
    element('save-csv', HTMLButtonElement).disabled = shown.length === 0;
    element('time-runs', HTMLButtonElement).disabled =
      shown.length === 0 || this.timing;
    this.showTimings(shown);
  }

  /**
   * Shows the timing results of the models on the maps, and a progress line
   * while models are being timed. Keeps the earlier results while new data waits
   * to be drawn.
   */
  private showTimings(shown: readonly ShownModel[]): void {
    const messages = this.messages;
    if (this.shownView() !== null) {
      dropTimings(
        this.timings,
        shown.map(({model}) => model),
      );
    } else if (this.timings.size > 0) {
      return;
    }
    const lines = timingLines(
      this.timings,
      shown.map(({method, model}) => ({model, name: this.nameOf(method)})),
      messages,
      this.language,
    );
    showLines(
      element('timing', HTMLElement),
      this.timing ? [...lines, messages.settingsTiming] : lines,
    );
  }

  /** Draws the page for the first time once it is ready. */
  start(): Promise<void> {
    return this.state.render();
  }

  /** Fits the visible map to the chosen extent; the others follow. */
  fitExtent(): void {
    const view = this.shownView();
    if (view === null) {
      return;
    }
    for (const extent of ['near', 'all'] as const) {
      element(`view-${extent}`, HTMLButtonElement).setAttribute(
        'aria-pressed',
        String(extent === this.extent),
      );
    }
    const map = this.group.visibleMap();
    if (map !== null) {
      fitView(map, this.extentBounds(view), PADDING[this.extent]);
    }
  }

  /** Wires the buttons, the dialogs, and the maps' controls. */
  private watch(): void {
    const step = (direction: -1 | 1) => {
      const next = neighbor(
        this.data.quakes,
        this.state.currentView().quake,
        direction,
      );
      if (next !== null) {
        void this.state.select(next);
      }
    };
    element('quake-prev', HTMLButtonElement).addEventListener('click', () => {
      step(-1);
    });
    element('quake-next', HTMLButtonElement).addEventListener('click', () => {
      step(1);
    });
    const methods = element('methods', HTMLDialogElement);
    element('methods-toggle', HTMLButtonElement).addEventListener(
      'click',
      () => {
        methods.showModal();
      },
    );
    methods
      .querySelector<HTMLElement>('.exit')
      ?.addEventListener('click', () => {
        methods.close();
      });
    this.watchSettings();
    this.watchChooser();
    this.watchSourceForm();
    this.watchMaps();
    this.watchStations();
  }

  /**
   * Wires the settings dialog: the offset, the CSV of the models'
   * predictions, and the timing of the runs.
   */
  private watchSettings(): void {
    const dialog = element('settings', HTMLDialogElement);
    const toggle = element('settings-toggle', HTMLButtonElement);
    toggle.addEventListener('click', () => {
      // A model that loaded after the last draw is not listed yet.
      this.showModels();
      dialog.showModal();
    });
    // The button stays hidden until there is data to show and set.
    toggle.hidden = false;
    dialog
      .querySelector<HTMLElement>('.exit')
      ?.addEventListener('click', () => {
        dialog.close();
      });
    for (const input of offsetInputs()) {
      input.addEventListener('change', () => {
        const offset = Number(input.value);
        if (!Number.isFinite(offset)) {
          throw new Error(`the offset ${input.value} is not a number`);
        }
        void this.state.setOffset(offset);
      });
    }
    element('save-csv', HTMLButtonElement).addEventListener('click', () => {
      this.saveCsv();
    });
    element('time-runs', HTMLButtonElement).addEventListener('click', () => {
      this.timeRuns();
    });
    const files = element('data-files', HTMLInputElement);
    files.addEventListener('change', () => {
      this.readFiles(Array.from(files.files ?? []));
      // Choosing the same file again reads it again.
      files.value = '';
    });
    // Files dropped anywhere on the page are read, with the dialog open to
    // tell how that went.
    document.body.addEventListener('dragover', event => {
      event.preventDefault();
    });
    document.body.addEventListener('drop', event => {
      event.preventDefault();
      const dropped = Array.from(event.dataTransfer?.files ?? []);
      if (dropped.length === 0) {
        return;
      }
      if (!dialog.open) {
        dialog.showModal();
      }
      element('local-data', HTMLDetailsElement).open = true;
      this.readFiles(dropped);
    });
    element('restore-data', HTMLButtonElement).addEventListener('click', () => {
      this.queueRead(() => this.restoreData());
    });
  }

  /** Reads files and puts them to use, after the files read before. */
  private readFiles(files: File[]): void {
    if (files.length > 0) {
      this.queueRead(() => this.joinFiles(files));
    }
  }

  /**
   * Runs a change of the data once the changes before have ended, so that
   * none of them uses a model that another has freed.
   */
  private queueRead(change: () => Promise<void>): void {
    this.reads = this.reads.then(change).catch((error: unknown) => {
      showProgress(messages => [messages.loadFailed(errorMessage(error))]);
    });
  }

  /**
   * Reads files one after another and joins them to the data. A file that is
   * not read leaves the data as it was; the first quake read is shown.
   */
  private async joinFiles(files: File[]): Promise<void> {
    this.fileLines = [{text: messages => messages.fileReading, failed: false}];
    this.showData();
    const placements = await placementsOf(files);
    const lines: FileLine[] = [];
    let {data, waiting} = this;
    const dropped: Model[] = [];
    let chosen: Quake | null = null;
    for (const [index, file] of files.entries()) {
      const placement = placements[index];
      const name = file.name;
      if (placement === null) {
        lines.push({
          text: messages => messages.fileUnknown(name),
          failed: true,
        });
        continue;
      }
      let loaded: LoadedData<Model>;
      try {
        if (typeof placement === 'object') {
          throw new Error(placement.unread);
        }
        loaded = await readLoaded(file, placement);
      } catch (error) {
        const reason = errorMessage(error);
        lines.push({
          text: messages => messages.fileFailed(name, reason),
          failed: true,
        });
        continue;
      }
      const joined = joinLoaded(data, waiting, loaded);
      ({data, waiting} = joined);
      dropped.push(...joined.dropped);
      if (loaded.field === 'quake') {
        chosen ??= loaded.quake;
      }
      lines.push({text: messages => messages.fileRead(name), failed: false});
    }
    this.fileLines = lines;
    // A later file with the same ID replaces the quake chosen.
    const shown =
      chosen === null
        ? null
        : (data.quakes.find(quake => quake.id === chosen.id) ?? null);
    await this.setData(data, waiting, shown);
    for (const model of dropped) {
      model.free();
    }
  }

  /** Goes back to the public data and frees the models read from files. */
  private restoreData(): Promise<void> {
    const models = [this.data.local?.model, this.waiting];
    this.fileLines = [];
    const restored = this.setData(
      this.publicData,
      /* waiting= */ null,
      /* chosen= */ null,
    );
    for (const model of models) {
      model?.free();
    }
    return restored;
  }

  /**
   * Puts data to use and, if it changed, predicts again. The page shows the
   * quake chosen, or else the quake shown if the data still has it, or else
   * the initial quake. A model read from a file goes on a map; without one any
   * more, the layout from before it comes back.
   * @param waiting The model that waits for an ARV table, or null.
   */
  private setData(
    data: Data,
    waiting: Model | null,
    chosen: Quake | null,
  ): Promise<void> {
    const last = this.data;
    this.data = data;
    this.waiting = waiting;
    this.dataChanged ||= data !== last;
    this.showText();
    if (data === last) {
      return Promise.resolve();
    }
    this.state.reopen();
    // The headings on screen are of the old data until the next draw.
    element('map-headings', HTMLElement).inert = true;
    this.stationsByNumber = byNumber(data.stations);
    this.predictions.clear();
    this.entered = null;
    this.scenarioSiteSet = null;
    this.chosenPart = null;
    if (element('quake-chooser', HTMLDialogElement).open) {
      this.showQuakeList();
    }
    const {quake, layout} = this.state.currentView();
    if (data.local !== last.local) {
      if (data.local === null) {
        void this.state.setLayout(this.publicLayout ?? layout);
        this.publicLayout = null;
      } else {
        // As an edit does, it starts from the layout drawn, so an edit that
        // still waits for a model gives way to it.
        const drawn = this.drawnView?.layout ?? layout;
        this.publicLayout ??= drawn;
        void this.state.setLayout(withLocalModel(drawn));
      }
    }
    const shown =
      chosen ??
      (data.quakes.includes(quake) ? null : initialQuake(data.quakes));
    return shown === null ? this.state.render() : this.state.select(shown);
  }

  /** Saves the station inputs and predictions of the models shown as CSV. */
  private saveCsv(): void {
    const view = this.shownView();
    const shown = this.shownModels();
    if (view === null || shown.length === 0) {
      return;
    }
    const {sites, models} = this.predictionFor(view);
    const csv = predictionCsv(
      sites,
      shown.map(({method, model}): ModelPrediction => {
        return {
          // A model's method always has an id.
          id: modelId(method) as string,
          modelId: model.modelId,
          stationTerm: stationTerms(model, sites),
          // predictionFor has the columns of every model on the maps.
          columns: models.get(method) as PredictionColumns,
        };
      }),
    );
    const url = URL.createObjectURL(new Blob([csv], {type: 'text/csv'}));
    const link = document.createElement('a');
    link.href = url;
    link.download = csvName(
      view.mode === 'past' ? view.quake.id : null,
      view.offset,
    );
    link.click();
    setTimeout(() => {
      URL.revokeObjectURL(url);
    });
  }

  /** Times the prediction of each model on the maps, one after another. */
  private timeRuns(): void {
    const models = this.shownModels().map(({model}) => model);
    if (!this.timing && models.length > 0) {
      void this.timeModels(models);
    }
  }

  /**
   * Times models one by one. Pauses before each so that the browser can draw
   * the progress line and the earlier times before the runs block the page.
   */
  private async timeModels(models: readonly Model[]): Promise<void> {
    this.timing = true;
    this.timings.clear();
    this.showModels();
    try {
      for (const model of models) {
        await pause();
        this.timeModel(model);
        this.showModels();
      }
    } finally {
      this.timing = false;
      this.showModels();
    }
  }

  /**
   * Times a model if it is still on a map of the view drawn. The page may have
   * changed during the pause, and a model read from a file may have been freed.
   */
  private timeModel(model: Model): void {
    const view = this.shownView();
    if (
      view === null ||
      !this.shownModels().some(shown => shown.model === model)
    ) {
      return;
    }
    try {
      const {sites} = this.predictionFor(view);
      const milliseconds = timeRuns(() => {
        predictColumns(model, view.hypocenter, sites, view.offset);
      });
      this.timings.set(model, {milliseconds, sites: sites.stations.length});
    } catch (error) {
      this.timings.set(model, {reason: errorMessage(error)});
    }
  }

  /**
   * Wires the choice of a station: its points on the maps, the button that
   * closes its card, the controls that open the details, the search of the
   * table, and the counts of the breakdown that choose its stations.
   */
  private watchStations(): void {
    for (const map of this.maps) {
      onPointClick(map, number => {
        void this.state.selectStation(number);
      });
    }
    element('station-close', HTMLButtonElement).addEventListener(
      'click',
      () => {
        void this.state.selectStation(null);
      },
    );
    const details = element('details', HTMLElement);
    element('details-toggle', HTMLButtonElement).addEventListener(
      'click',
      () => {
        this.showDetails(details.hidden !== false, null);
      },
    );
    for (const tab of element(
      'detail-tabs',
      HTMLElement,
    ).querySelectorAll<HTMLButtonElement>('button[data-part]')) {
      tab.addEventListener('click', () => {
        const part = tab.dataset.part ?? 'breakdown';
        const shown = !details.hidden && details.dataset.part === part;
        this.showDetails(!shown, part);
      });
    }
    element('station-search', HTMLInputElement).addEventListener(
      'input',
      () => {
        this.filterStations();
      },
    );
    element('breakdown', HTMLElement).addEventListener('click', event => {
      const button =
        event.target instanceof Element
          ? event.target.closest<HTMLElement>('button[data-part]')
          : null;
      const part = BREAKDOWN_PARTS.find(
        known => known === button?.dataset.part,
      );
      const view = this.shownView();
      const method =
        view === null
          ? undefined
          : this.panelsOf(view).rows.find(
              row => row === button?.dataset.method,
            );
      if (part === undefined || method === undefined) {
        return;
      }
      this.choosePart({method, part});
      // A phone turns to the table, which hides the button pressed.
      if (button?.checkVisibility() === false) {
        element('station-filter-clear', HTMLButtonElement).focus();
      }
    });
    element('station-filter-clear', HTMLButtonElement).addEventListener(
      'click',
      () => {
        this.choosePart(null);
        // The button hides with its line.
        element('station-search', HTMLInputElement).focus();
      },
    );
  }

  /**
   * Shows only the stations of a count of the breakdown, in the table and on
   * the maps, or every station for null or the count already chosen. A phone
   * turns to the table to show them.
   */
  private choosePart(choice: BreakdownChoice | null): void {
    const view = this.shownView();
    if (view === null) {
      return;
    }
    const last = this.chosenPart?.choice;
    if (
      choice === null ||
      (last?.method === choice.method && last.part === choice.part)
    ) {
      this.chosenPart = null;
    } else {
      const stations = this.partStations(
        view,
        this.predictionFor(view),
        this.panelsOf(view),
        choice,
      );
      this.chosenPart = {choice, stations};
      this.showAllWhenOutside(stations);
    }
    const chosen = this.chosenPart?.choice;
    for (const button of element(
      'breakdown',
      HTMLElement,
    ).querySelectorAll<HTMLElement>('button[data-part]')) {
      button.setAttribute(
        'aria-pressed',
        String(
          chosen?.method === button.dataset.method &&
            chosen?.part === button.dataset.part,
        ),
      );
    }
    this.showChosenPart(this.panelsOf(view));
    if (chosen !== undefined) {
      this.showDetails(true, 'stations');
    }
  }

  /** Returns the stations that a count of the breakdown counts for a view. */
  private partStations(
    view: Readonly<PageView>,
    prediction: Prediction,
    panels: Panels,
    choice: BreakdownChoice,
  ): Set<string> {
    return breakdownStations(
      view.quake,
      prediction.sites,
      comparedClasses(prediction, panels),
      choice.method,
      choice.part,
    );
  }

  /**
   * Turns the maps to the view of all points when some of the stations lie
   * outside the view, as the near view of a quake may leave out far ones and
   * the maps may have moved from either view.
   */
  private showAllWhenOutside(numbers: ReadonlySet<string>): void {
    const map = this.group.visibleMap();
    const positions = [...numbers].flatMap(number => {
      const station = this.stationsByNumber.get(number);
      return station === undefined ? [] : [station];
    });
    if (map !== null && !allInView(map, positions)) {
      this.extent = 'all';
      this.fitExtent();
    }
  }

  /**
   * Shows the line of the chosen count above the table, fades the points of
   * the other stations, and leaves only the chosen stations' rows in the
   * table.
   */
  private showChosenPart(panels: Panels): void {
    const chosen = this.chosenPart;
    element('station-filter', HTMLElement).hidden = chosen === null;
    if (chosen !== null) {
      element('station-filter-text', HTMLElement).textContent = chosenPartText(
        chosen.choice,
        method => this.nameOf(method),
        this.messages,
      );
    }
    for (const map of this.mapsFor(panels.maps)) {
      fadeOtherPoints(map, chosen?.stations ?? null);
    }
    this.filterStations();
  }

  /**
   * Opens or closes the details. A computer shows both parts; a phone shows
   * only the chosen one.
   * @param part The part a phone shows, or null to keep the last one.
   */
  private showDetails(open: boolean, part: string | null): void {
    const details = element('details', HTMLElement);
    details.hidden = !open;
    if (part !== null) {
      details.dataset.part = part;
    }
    this.markDetailControls();
    const view = this.shownView();
    if (open && view !== null) {
      this.showStationTable(
        view,
        stationClasses(
          view,
          this.predictionFor(view),
          this.panelsOf(view),
          method => this.nameOf(method),
          this.messages,
        ),
      );
    }
  }

  /**
   * Shows the breakdown and its tab only for a past quake as recorded, and
   * names the button after the parts it opens.
   */
  private showDetailParts(hasBreakdown: boolean, messages: Messages): void {
    element('details-label', HTMLElement).textContent = hasBreakdown
      ? messages.detailsBreakdown
      : messages.detailsStations;
    element('breakdown-part', HTMLElement).hidden = !hasBreakdown;
    element('breakdown-tab', HTMLButtonElement).hidden = !hasBreakdown;
    const details = element('details', HTMLElement);
    if (!hasBreakdown && details.dataset.part === 'breakdown') {
      details.dataset.part = 'stations';
    }
    this.markDetailControls();
  }

  /** Marks the button and the tabs that open the details as open or not. */
  private markDetailControls(): void {
    const details = element('details', HTMLElement);
    element('details-toggle', HTMLButtonElement).setAttribute(
      'aria-expanded',
      String(!details.hidden),
    );
    for (const tab of element(
      'detail-tabs',
      HTMLElement,
    ).querySelectorAll<HTMLButtonElement>('button[data-part]')) {
      tab.setAttribute(
        'aria-expanded',
        String(!details.hidden && tab.dataset.part === details.dataset.part),
      );
    }
  }

  /**
   * Wires the controls of the maps: the headings, which are drawn anew with
   * the page, the extent buttons, and the width of the window.
   */
  private watchMaps(): void {
    const caption = element('map-headings', HTMLElement);
    caption.addEventListener('click', event => {
      const place = controlAt(caption, event.target);
      const edit = place === null ? null : editOf(place);
      if (edit !== null) {
        this.editLayout(edit);
      } else if (place?.control === 'tab') {
        const view = this.shownView();
        if (view !== null) {
          const {maps} = this.panelsOf(view);
          void this.state.showMap(maps[place.position]);
        }
      }
    });
    caption.addEventListener('change', event => {
      const place = controlAt(caption, event.target);
      const select = event.target;
      const view = this.shownView();
      if (
        place !== null &&
        select instanceof HTMLSelectElement &&
        view !== null
      ) {
        const {maps} = this.panelsOf(view);
        this.editLayout({
          kind: 'replace',
          position: place.position,
          // renderHeadings gives each option a method as its value.
          method: select.value as Method,
        });
        // The map keeps its method while the model chosen loads, and so does
        // its heading.
        select.value = maps[place.position];
      }
    });
    for (const extent of ['near', 'all'] as const) {
      element(`view-${extent}`, HTMLButtonElement).addEventListener(
        'click',
        () => {
          this.extent = extent;
          this.fitExtent();
        },
      );
    }
    this.phone.addEventListener('change', () => {
      void this.state.render();
    });
  }

  /** Edits the layout of the view drawn, whose headings are on screen. */
  private editLayout(edit: LayoutEdit): void {
    const view = this.shownView();
    if (view === null) {
      return;
    }
    void this.state.editLayout(edit, this.choicesOf(view));
    this.asked = {edit, layout: this.state.currentView().layout};
  }

  /** Wires the dialog that lists the quakes and searches them. */
  private watchChooser(): void {
    const chooser = element('quake-chooser', HTMLDialogElement);
    const filter = element('quake-filter', HTMLInputElement);
    const list = element('quake-list', HTMLElement);
    element('quake-pick', HTMLButtonElement).addEventListener('click', () => {
      filter.value = '';
      this.showQuakeList();
      chooser.showModal();
      list
        .querySelector<HTMLElement>('[aria-current="true"]')
        ?.scrollIntoView({block: 'nearest'});
      if (!this.phone.matches) {
        filter.focus();
      }
    });
    filter.addEventListener('input', () => {
      this.showQuakeList();
    });
    filter.addEventListener('keydown', event => {
      if (event.key === 'Enter' && !event.isComposing) {
        list.querySelector<HTMLButtonElement>('.event')?.click();
      }
    });
    chooser
      .querySelector<HTMLElement>('.exit')
      ?.addEventListener('click', () => {
        chooser.close();
      });
  }

  /**
   * Wires the form that enters a hypocenter by hand. It opens on the
   * hypocenter shown, the fields are checked once typing pauses, and the page
   * predicts only when the form is sent.
   */
  private watchSourceForm(): void {
    const source = this.source;
    const check = () => checkSourceForm(source, this.messages);
    const checkAfterTyping = debounce(check, TYPING_PAUSE_MS);
    element('custom-source', HTMLButtonElement).addEventListener(
      'click',
      () => {
        const {hypocenter} = this.state.currentView();
        for (const field of SOURCE_FIELDS) {
          source.inputs[field].value = String(hypocenter[field]);
        }
        check();
        source.dialog.showModal();
      },
    );
    source.form.addEventListener('input', () => {
      checkAfterTyping();
    });
    source.form.addEventListener('submit', event => {
      event.preventDefault();
      checkAfterTyping.cancel();
      const entry = check();
      if ('invalid' in entry) {
        source.inputs[entry.invalid].focus();
        return;
      }
      source.dialog.close();
      void this.state.enterScenario(entry.hypocenter);
    });
    for (const exit of source.dialog.querySelectorAll<HTMLElement>('.exit')) {
      exit.addEventListener('click', () => {
        source.dialog.close();
      });
    }
    source.dialog.addEventListener('close', () => {
      checkAfterTyping.cancel();
    });
  }

  /** Lists the quakes that match the search, in groups. */
  private showQuakeList(): void {
    const messages = this.messages;
    const query = element('quake-filter', HTMLInputElement).value;
    const current = this.state.currentView().quake;
    const groups = groupQuakes(this.data.quakes);
    const sections: HTMLElement[] = [];
    let found = 0;
    for (const [title, quakes] of [
      [messages.chooserAfter, groups.after],
      [messages.chooserDuring, groups.during],
    ] as const) {
      const rows = quakes
        .filter(quake => matchesQuery(quake, query))
        .map(quake => this.quakeRow(quake, quake.id === current.id));
      found += rows.length;
      if (rows.length > 0) {
        const section = create('section', '', 'group');
        section.append(create('h3', title), ...rows);
        sections.push(section);
      }
    }
    const list = element('quake-list', HTMLElement);
    list.replaceChildren(
      ...(found === 0 ? [create('p', messages.chooserNone, 'none')] : sections),
    );
    list.scrollTop = 0;
    element('quake-found', HTMLElement).textContent = messages.chooserFound(
      String(found),
    );
  }

  /** Returns the chooser's button for a quake, which selects it. */
  private quakeRow(quake: Quake, isCurrent: boolean): HTMLElement {
    const row = create('button', '', 'event');
    row.setAttribute('aria-current', String(isCurrent));
    row.append(
      create('span', epicenterName(quake, this.language), 'event-name'),
      create('span', formatShortTime(quake.originTime), 'event-time'),
      create(
        'span',
        magnitudeText(quake.hypocenter.magnitude),
        'event-magnitude',
      ),
      create('span', `${quake.hypocenter.depth} km`, 'event-depth'),
      create('span', peakText(quake, this.messages), 'event-peak'),
    );
    row.addEventListener('click', () => {
      element('quake-chooser', HTMLDialogElement).close();
      void this.state.select(quake);
    });
    return row;
  }

  /**
   * Lists the quakes in the dialog of the full sources, under the date their
   * data were retrieved, or under their source when it is in another form.
   * Each quake from the database links to its page there.
   */
  private showSources(): void {
    const quakes = groupQuakes(this.data.quakes);
    const groups = groupBySource([...quakes.after, ...quakes.during]);
    element('quake-sources', HTMLElement).replaceChildren(
      ...groups.map(group => {
        const item = create(
          'li',
          group.retrieved === null
            ? group.source
            : this.messages.sourcesRetrieved(
                formatListDate(group.retrieved, this.language),
              ),
        );
        const list = create('ul');
        list.append(...group.quakes.map(quake => this.sourceQuake(quake)));
        item.append(list);
        return item;
      }),
    );
  }

  /** Returns a quake in the list of sources, linked to its page if any. */
  private sourceQuake(quake: Quake): HTMLElement {
    const time = formatOriginTime(quake.originTime, this.language);
    const text = `${time} ${epicenterName(quake, this.language)}`;
    const href = quakeLink(quake);
    const item = create('li');
    if (href === null) {
      item.textContent = text;
      return item;
    }
    const link = create('a', text);
    link.setAttribute('href', href);
    link.setAttribute('target', '_blank');
    link.setAttribute('rel', 'noopener');
    item.append(link);
    return item;
  }

  /**
   * Returns the predictions of the methods shown for the hypocenter of a view:
   * at the stations operating at the chosen quake, or for a scenario at the
   * stations of the station list in operation. A quake as recorded keeps its
   * predictions; a scenario keeps only the last ones. A new offset drops them
   * all.
   */
  private predictionFor(view: Readonly<PageView>): Prediction {
    const prediction = this.keptPredictionFor(view);
    for (const method of this.panelsOf(view).rows) {
      if (method !== 'equation' && !prediction.models.has(method)) {
        prediction.models.set(
          method,
          predictColumns(
            this.modelOf(method),
            view.hypocenter,
            prediction.sites,
            view.offset,
          ),
        );
      }
    }
    return prediction;
  }

  /**
   * Returns the prediction kept for the hypocenter of a view, or a new one that
   * has no model's columns yet.
   */
  private keptPredictionFor(view: Readonly<PageView>): KeptPrediction {
    const {quake, hypocenter} = view;
    if (view.offset !== this.keptOffset) {
      this.predictions.clear();
      this.entered = null;
      this.keptOffset = view.offset;
    }
    if (view.mode === 'past') {
      let prediction = this.predictions.get(quake);
      if (prediction === undefined) {
        const sites = quakeSites(this.data.stations, siteArv(this.data), quake);
        prediction = withoutModels(hypocenter, sites);
        this.predictions.set(quake, prediction);
      }
      return prediction;
    }
    if (this.entered?.hypocenter === hypocenter) {
      return this.entered.prediction;
    }
    const prediction = withoutModels(hypocenter, this.scenarioSites());
    this.entered = {hypocenter, prediction};
    return prediction;
  }

  /**
   * Returns the stations a scenario predicts at, choosing them once for the
   * data in use.
   */
  private scenarioSites(): SiteSet {
    this.scenarioSiteSet ??= scenarioSites(
      this.data.stations,
      siteArv(this.data),
    );
    return this.scenarioSiteSet;
  }

  /**
   * Draws the whole page from its state. What can fail is worked out before
   * the page changes, so a failed draw leaves the last one in place.
   */
  private draw(view: Readonly<PageView>): void {
    const {hypocenter} = view;
    const messages = this.messages;
    const nameOf = (method: Method) => this.nameOf(method);
    const prediction = this.predictionFor(view);
    const panels = this.panelsOf(view);
    const results = pageResults(view, prediction, panels);
    for (const [slot, map] of this.mapsFor(panels.maps).entries()) {
      const method = panels.maps[slot];
      showPoints(
        map,
        method === 'observed'
          ? this.observedPointsOf(view)
          : methodPoints(prediction, method),
      );
      showEpicenter(map, hypocenter, messages.epicenter);
      map
        .getContainer()
        .setAttribute('aria-label', messages.mapLabel(nameOf(method)));
    }
    this.showHeadings(view, panels);
    showMaps(this.maps, this.group, panels, view.shownMap, this.phone.matches);
    const classes = stationClasses(view, prediction, panels, nameOf, messages);
    if (this.isNewSource(view)) {
      // A new quake, mode, or hypocenter starts with every station in the
      // table and on the maps.
      element('station-search', HTMLInputElement).value = '';
      this.chosenPart = null;
    } else if (this.chosenPart !== null) {
      // A method without a map has no counts, and a new offset changes the
      // models'. Which stations are compared depends on the maps shown.
      const {choice} = this.chosenPart;
      this.chosenPart =
        panels.rows.includes(choice.method) &&
        view.offset === this.drawnView?.offset
          ? {
              choice,
              stations: this.partStations(view, prediction, panels, choice),
            }
          : null;
    }
    this.showChosenPart(panels);
    this.showChosenStation(view, classes);
    element('settings-sites', HTMLElement).textContent = messages.settingsSites(
      formatCount(prediction.sites.stations.length, this.language),
    );
    const {withoutArv} = prediction.sites;
    const withoutArvLine = element('settings-without-arv', HTMLElement);
    withoutArvLine.hidden = withoutArv === 0;
    withoutArvLine.textContent =
      withoutArv === 0
        ? ''
        : messages.settingsWithoutArv(formatCount(withoutArv, this.language));
    if (!element('details', HTMLElement).hidden) {
      this.showStationTable(view, classes);
    }
    renderSummary(
      element('summary', HTMLElement),
      panels,
      results.comparison,
      results.counts,
      nameOf,
      messages,
      view.language,
    );
    renderBreakdown(
      element('breakdown', HTMLElement),
      panels,
      results.comparison,
      results.counts,
      this.chosenPart?.choice ?? null,
      nameOf,
      messages,
      view.language,
    );
    // Without a row there is no score for the note and the breakdown.
    const comparison = panels.rows.length > 0 ? results.comparison : null;
    const comparedLine = element('compared-note', HTMLElement);
    comparedLine.hidden = comparison === null;
    comparedLine.textContent =
      comparison === null ? '' : comparedNote(comparison, messages);
    this.showDetailParts(comparison !== null, messages);
    this.showEquation(view, results.equationRange);
    this.showQuake(view);
    this.updateExtent(view, panels);
    this.showModels();
    for (const input of offsetInputs()) {
      input.checked = Number(input.value) === view.offset;
    }
    element('progress', HTMLElement).hidden = true;
    element('results', HTMLElement).hidden = false;
    if (this.asked?.layout === view.layout) {
      if (this.data.local === null) {
        storeLayout(browserStorage(), view.layout);
      }
      this.asked = null;
    }
  }

  /** Returns the maps in the slots that methods from left to right take. */
  private mapsFor(methods: readonly Method[]): MapLibreMap[] {
    return this.maps.slice(0, methods.length);
  }

  /**
   * Draws the headings anew. The focus follows an edit when this draws it, and
   * otherwise stays on its control; the focus elsewhere on the page is left.
   */
  private showHeadings(view: Readonly<PageView>, panels: Panels): void {
    const caption = element('map-headings', HTMLElement);
    const focused = controlAt(caption, document.activeElement);
    const {headings, addable} = headingsOf(view.layout, this.choicesOf(view));
    renderHeadings(
      caption,
      headings,
      addable,
      tabbedMap(panels, view.shownMap),
      method => this.nameOf(method),
      this.messages,
    );
    caption.inert = false;
    if (focused !== null) {
      focusControl(
        caption,
        this.asked?.layout === view.layout
          ? focusAfter(this.asked.edit, headings)
          : focused,
      );
    }
  }

  /** Returns whether the view has another quake, mode, or hypocenter. */
  private isNewSource(view: Readonly<PageView>): boolean {
    const drawn = this.drawnView;
    return (
      drawn === null ||
      drawn.quake !== view.quake ||
      drawn.mode !== view.mode ||
      drawn.hypocenter !== view.hypocenter
    );
  }

  /**
   * Chooses the extent for a new quake, mode, or hypocenter and fits the maps
   * to it, or fits them again when the points they take in change or the maps
   * get narrower.
   */
  private updateExtent(view: Readonly<PageView>, panels: Panels): void {
    const {quake, hypocenter} = view;
    const newSource = this.isNewSource(view);
    const last = this.drawnView === null ? null : this.panelsOf(this.drawnView);
    // The view of all points takes in the points of every prediction shown,
    // which new data and a new offset change. Each map more leaves less room
    // for the others, but not on a phone.
    const refit =
      this.dataChanged ||
      last === null ||
      view.offset !== this.drawnView?.offset ||
      !sameMethods(last.rows, panels.rows) ||
      (!this.phone.matches && panels.maps.length > last.maps.length);
    this.drawnView = view;
    this.dataChanged = false;
    if (newSource) {
      // A scenario opens on all points, as it may reach far from the near
      // view of the quake it started from.
      this.extent =
        view.mode !== 'past' || opensOnAll(hypocenter, quake.id)
          ? 'all'
          : 'near';
      this.fitExtent();
    } else if (this.extent === 'all' && refit) {
      this.fitExtent();
    }
  }

  /**
   * Shows why the equation of the layout has no map, the note on the ARV, and
   * the range line of the methods.
   */
  private showEquation(
    view: Readonly<PageView>,
    equationRange: Results['equationRange'],
  ): void {
    const messages = this.messages;
    const note = element('equation-note', HTMLElement);
    note.textContent =
      equationNote(
        view.layout,
        equationComputed(view.hypocenter.depth),
        messages,
      ) ?? '';
    note.hidden = note.textContent === '';
    element('arv-note', HTMLElement).textContent = this.data.local?.usesArv
      ? messages.arvTable
      : messages.arvFixed;
    element('methods-range', HTMLElement).textContent =
      equationRange === null
        ? messages.methodsRangeSkipped
        : messages.methodsRangeCount(
            formatCount(equationRange.stations, this.language),
            formatCount(equationRange.withinRange, this.language),
          );
  }

  /**
   * Shows the title and the quake or the scenario with its hypocenter, peak,
   * and training note, and disables the step buttons at either end.
   */
  private showQuake(view: Readonly<PageView>): void {
    const messages = this.messages;
    const {quake, mode, hypocenter} = view;
    const scenario = mode === 'scenario';
    element('page-title', HTMLElement).textContent = scenario
      ? messages.scenarioTitle
      : messages.pageTitle;
    element('quake-name', HTMLElement).textContent = scenario
      ? messages.quakeChoose
      : epicenterName(quake, this.language);
    element('custom-source', HTMLButtonElement).setAttribute(
      'aria-pressed',
      String(scenario),
    );
    element('quake-date', HTMLElement).textContent = scenario
      ? `${hypocenter.latitude}°, ${hypocenter.longitude}°`
      : formatOriginTime(quake.originTime, this.language);
    element('quake-magnitude', HTMLElement).replaceChildren(
      create('b', magnitudeText(hypocenter.magnitude)),
    );
    element('quake-depth', HTMLElement).replaceChildren(
      messages.quakeDepth,
      create('b', String(hypocenter.depth)),
      ' km',
    );
    const peak = element('quake-peak', HTMLElement);
    peak.hidden = scenario;
    peak.textContent = scenario ? '' : peakText(quake, messages);
    const quakes = this.data.quakes;
    element('quake-prev', HTMLButtonElement).disabled =
      neighbor(quakes, quake, -1) === null;
    element('quake-next', HTMLButtonElement).disabled =
      neighbor(quakes, quake, 1) === null;
    const note = element('training-note', HTMLElement);
    note.hidden = scenario || !duringTraining(quake);
    note.textContent = note.hidden ? '' : messages.trainingNotice;
  }

  /** Rings the chosen station on every map and shows its card. */
  private showChosenStation(
    view: Readonly<PageView>,
    classes: StationClasses,
  ): void {
    const station =
      view.station === null
        ? undefined
        : this.stationsByNumber.get(view.station);
    const chosenAnew = view.station !== this.ringed;
    this.ringed = view.station;
    for (const map of this.mapsFor(classes.maps)) {
      showChosenStation(map, station ?? null);
    }
    const card = element('station-card', HTMLElement);
    card.hidden = station === undefined;
    if (station === undefined) {
      return;
    }
    const row = stationRow(
      station,
      classes.sites,
      classes.maps,
      classes.classes,
      classes.observations,
    );
    element('station-name', HTMLElement).textContent = row.name;
    element('station-classes', HTMLElement).replaceChildren(
      ...classes.columns.map(column => {
        const item = create('span', '', 'station-class');
        item.append(
          create('span', column.label, column.className),
          create(
            'b',
            classText(row.classes.get(column.method) ?? -1, classes.messages),
          ),
        );
        return item;
      }),
    );
    const map = this.group.visibleMap();
    if (chosenAnew && map !== null) {
      // A station chosen in the table may lie outside the maps, and its card
      // covers the bottom of them.
      const container = map.getContainer();
      const across = container.clientWidth * STATION_ROOM;
      const down = container.clientHeight * STATION_ROOM;
      const below =
        container.getBoundingClientRect().bottom -
        card.getBoundingClientRect().top;
      panToShow(map, station, {
        top: down,
        right: across,
        bottom: Math.max(below + CARD_ROOM, down),
        left: across,
      });
    }
  }

  /**
   * Fills the table of stations, or only marks the chosen station when the
   * classes are the ones already in it. Filled again, the table keeps the
   * focus on the station that had it, at the same height in its box. The page
   * does not scroll, since the reader may have moved on while a model loaded.
   */
  private showStationTable(
    view: Readonly<PageView>,
    classes: StationClasses,
  ): void {
    const list = element('station-list', HTMLElement);
    if (this.tabled === null || !sameClasses(this.tabled, classes)) {
      const active = document.activeElement;
      const focused =
        active instanceof HTMLElement && list.contains(active) ? active : null;
      const top = focused === null ? 0 : topInBox(focused);
      list.replaceChildren(...this.stationTable(classes));
      this.tabled = classes;
      this.filterStations();
      if (focused !== null) {
        const again = list.querySelector<HTMLElement>(
          `[data-number="${focused.dataset.number}"]`,
        );
        if (again?.checkVisibility()) {
          again.focus({preventScroll: true});
          again
            .closest<HTMLElement>('.stations')
            ?.scrollBy(0, topInBox(again) - top);
        }
      }
    }
    for (const button of list.querySelectorAll<HTMLElement>(
      'button[data-number]',
    )) {
      const chosen = button.dataset.number === view.station;
      button.setAttribute('aria-pressed', String(chosen));
      button.closest('tr')?.classList.toggle('chosen', chosen);
    }
  }

  /**
   * Returns the help line, the table of stations, a line for when no name
   * matches the search, and the legend; or a line saying no station is listed.
   */
  private stationTable(classes: StationClasses): HTMLElement[] {
    const {messages} = classes;
    const rows = stationRows(
      classes.sites,
      classes.maps,
      classes.classes,
      classes.observations,
    );
    if (rows.length === 0) {
      return [create('p', messages.stationsNone, 'stations-note')];
    }
    const table = document.createElement('table');
    table.setAttribute('aria-label', messages.detailsStations);
    const head = document.createElement('tr');
    head.append(create('th', messages.stationsName));
    for (const column of classes.columns) {
      head.append(create('th', column.label, column.className));
    }
    table.createTHead().append(head);
    const body = table.createTBody();
    body.append(...rows.map(row => this.stationTableRow(row, classes)));
    const scroll = create('div', '', 'stations');
    scroll.append(table);
    const noMatch = create(
      'p',
      messages.stationsNoMatch,
      'stations-note stations-no-match',
    );
    noMatch.hidden = true;
    return [
      create('p', messages.stationsHelp, 'stations-note'),
      scroll,
      noMatch,
      create(
        'p',
        classes.maps.includes('observed')
          ? messages.stationsLegend
          : messages.stationsLegendScenario,
        'stations-note stations-legend',
      ),
    ];
  }

  /**
   * Shows only the rows of the table whose station names match the search,
   * among the stations of the chosen count, puts the number shown beside the
   * heading, and shows the no-match line when none is shown. Hides the search
   * when there is no table.
   */
  private filterStations(): void {
    const list = element('station-list', HTMLElement);
    const search = element('station-search', HTMLInputElement);
    const chosen = this.chosenPart?.stations ?? null;
    const rows = [...list.querySelectorAll<HTMLTableRowElement>('tbody tr')];
    let shown = 0;
    for (const row of rows) {
      const name = row.querySelector<HTMLElement>('button[data-number]');
      row.hidden =
        !matchesStationName(name?.textContent ?? '', search.value) ||
        (chosen !== null && !chosen.has(name?.dataset.number ?? ''));
      shown += row.hidden ? 0 : 1;
    }
    search.hidden = rows.length === 0;
    element('stations-count', HTMLElement).textContent =
      rows.length === 0
        ? ''
        : this.messages.summaryStations(formatCount(shown, this.language));
    const noMatch = list.querySelector<HTMLElement>('.stations-no-match');
    if (noMatch !== null) {
      noMatch.hidden = shown > 0;
    }
  }

  /**
   * Returns a table row that chooses the station or clears it. The name's
   * button serves the keyboard; its clicks reach the row's listener. A click
   * that ends a selection of text in the row chooses nothing.
   */
  private stationTableRow(
    row: StationRow,
    classes: StationClasses,
  ): HTMLTableRowElement {
    const tableRow = document.createElement('tr');
    const name = create('button', row.name, 'plain');
    name.dataset.number = row.number;
    tableRow.addEventListener('click', event => {
      const selection = getSelection();
      if (
        event.target !== name &&
        selection !== null &&
        !selection.isCollapsed &&
        selection.containsNode(tableRow, true)
      ) {
        return;
      }
      const chosen = this.state.currentView().station === row.number;
      void this.state.selectStation(chosen ? null : row.number);
    });
    const nameCell = document.createElement('th');
    nameCell.scope = 'row';
    nameCell.append(name);
    tableRow.append(nameCell);
    for (const column of classes.columns) {
      tableRow.append(
        create(
          'td',
          classText(row.classes.get(column.method) ?? -1, classes.messages),
        ),
      );
    }
    return tableRow;
  }

  /** Returns the view's observed classes, or none for a scenario. */
  private observedPointsOf(view: Readonly<PageView>): Points {
    return view.mode === 'scenario'
      ? {type: 'FeatureCollection', features: []}
      : observedPoints(view.quake, this.stationsByNumber);
  }

  /** Returns the box of the chosen extent around the hypocenter of a view. */
  private extentBounds(view: Readonly<PageView>): Bounds {
    const {hypocenter} = view;
    if (this.extent === 'near') {
      // The fixed near views belong to the quakes as recorded.
      return nearView(hypocenter, view.mode === 'past' ? view.quake.id : null);
    }
    const prediction = this.predictionFor(view);
    // The observed points count without a map too, so that closing it does
    // not move the others.
    const features = [
      ...this.observedPointsOf(view).features,
      ...this.panelsOf(view).rows.flatMap(
        method => methodPoints(prediction, method).features,
      ),
    ];
    return allView(
      features.map(feature => {
        const [longitude, latitude] = feature.geometry.coordinates;
        return [longitude, latitude];
      }),
      [hypocenter.longitude, hypocenter.latitude],
    );
  }
}

const i18n = new I18n({
  document,
  location,
  history,
  storage: browserStorage(),
});

/** The lines last shown for what loads or failed, or null for none yet. */
let progress: ((messages: Messages) => string[]) | null = null;

/** Shows lines on what loads or failed, in place of the loading line. */
function showProgress(lines: (messages: Messages) => string[]): void {
  progress = lines;
  showProgressText();
  element('progress', HTMLElement).hidden = false;
}

/** Writes the lines last shown, if any, in the page's language. */
function showProgressText(): void {
  if (progress !== null) {
    element('progress', HTMLElement).replaceChildren(
      ...progress(i18n.messages).map(line => create('p', line)),
    );
  }
}

/** Shows the name of the language that the toggle switches to. */
function showLanguageToggle(language: Language): void {
  const other = otherLanguage(language);
  const name = element('lang-name', HTMLElement);
  name.lang = other;
  name.textContent = MESSAGES[other].languageName;
}

/** Writes the text of the page that does not depend on the data. */
function showStaticText(i18n: I18n): void {
  applyMessages(document, i18n.messages);
  showLanguageToggle(i18n.language);
  showLegend(element('legend', HTMLElement), CLASS_LABELS[i18n.language]);
}

/** Opens the dialog of the full sources. */
function openSources(): void {
  element('sources', HTMLDialogElement).showModal();
}

/**
 * Lets the footer open the dialog of the full sources, and its button close
 * it. The maps' attributions open it too (createMaps), so it works before any
 * data loads.
 */
function watchSources(): void {
  element('sources-open', HTMLButtonElement).addEventListener(
    'click',
    openSources,
  );
  const sources = element('sources', HTMLDialogElement);
  sources.querySelector<HTMLElement>('.exit')?.addEventListener('click', () => {
    sources.close();
  });
}

/** Shows the page around the maps before its data loads. */
function showFrame(): void {
  showStaticText(i18n);
  document.documentElement.classList.remove('loading');
  // The dialog opens in the same task that shows the page, so the page is
  // never drawn without it, and after the page is visible, so that its button
  // can take the focus.
  watchAbout({
    dialog: element('about', HTMLDialogElement),
    opener: element('about-open', HTMLButtonElement),
    storage: browserStorage(),
  });
  watchSources();
  // The HTML says which dialogs a click outside closes. Wiring them here,
  // before any data loads, covers them even when the data fails.
  const supported = supportsClosedBy();
  for (const dialog of document.querySelectorAll<HTMLDialogElement>(
    'dialog[closedby="any"]',
  )) {
    closeOnOutsideClick(dialog, supported);
  }
  const sticky = element('sticky-disclaimer', HTMLElement);
  watchDisclaimer(element('footer-disclaimer', HTMLElement), sticky);
  reserveSpace(sticky, space => {
    document.documentElement.style.setProperty('--sticky-space', `${space}px`);
  });
}

/** The maps of the slots of index.html, synced as one group. */
interface Maps {
  maps: MapLibreMap[];
  group: MapGroup;
  /** Redraws the attribution of each map in the page's language. */
  attributions: Array<() => void>;
  /** Settles once every map has loaded its style. */
  ready: Promise<void>;
}

function createMaps(): Maps {
  const maps = [
    ...document.querySelectorAll<HTMLElement>('#plots .plot[data-slot] .map'),
  ].map(container => createMap(container));
  return {
    maps,
    group: syncMaps(maps),
    attributions: maps.map(map =>
      addAttribution(map, () => i18n.messages.baseMapAttribution, openSources),
    ),
    ready: Promise.all(maps.map(map => whenLoaded(map))).then(() => {}),
  };
}

/**
 * Shows the empty maps of a layout and its headings while the data loads.
 * @param models The served models, or null until they are known; the name of a
 *     model is empty until then.
 */
function showLoadingMaps(
  maps: readonly MapLibreMap[],
  group: MapGroup,
  layout: readonly Method[],
  models: readonly ModelEntry[] | null,
  phone: boolean,
): void {
  const {messages, language} = i18n;
  const panels = panelsFor('past', layout);
  const shown = tabbedMap(panels, LOCAL_MODEL);
  showMaps(maps, group, panels, shown, phone);
  const {headings, addable} = headingsOf(
    layout,
    // A method on no map keeps the room of the button that adds one.
    models === null
      ? [...layout, LOCAL_MODEL]
      : allMethods(models, /* hasLocal= */ false),
  );
  renderHeadings(
    element('map-headings', HTMLElement),
    headings,
    addable,
    shown,
    method =>
      models === null && modelId(method) !== null
        ? ''
        : methodName(method, models ?? [], messages, language),
    messages,
  );
}

async function main(): Promise<void> {
  showFrame();
  const {maps, group, attributions, ready} = createMaps();
  let page: Page | null = null;
  const storage = browserStorage();
  let layout = readLoadingLayout(storage) ?? LOADING_LAYOUT;
  let models: ModelEntry[] | null = null;
  const phone = matchMedia(PHONE_QUERY);
  const showLoading = () => {
    // The first draw shows the results.
    if (element('results', HTMLElement).hidden) {
      showLoadingMaps(maps, group, layout, models, phone.matches);
    }
  };
  showLoading();
  phone.addEventListener('change', showLoading);
  i18n.onChange(() => {
    showStaticText(i18n);
    showProgressText();
    showLoading();
    for (const draw of attributions) {
      draw();
    }
    void page?.changeLanguage();
  });
  element('lang-toggle', HTMLButtonElement).addEventListener('click', () => {
    i18n.set(otherLanguage(i18n.language));
  });
  window.addEventListener('popstate', () => {
    i18n.followUrl();
  });
  addZoomButtons(
    {
      zoomIn: element('zoom-in', HTMLButtonElement),
      zoomOut: element('zoom-out', HTMLButtonElement),
      reset: element('zoom-reset', HTMLButtonElement),
    },
    group,
    () => {
      page?.fitExtent();
    },
  );
  await init();
  const index = await loadDataIndex(indexFetcher);
  if (index === null) {
    showProgress(messages => [messages.noData]);
    return;
  }
  models = index.models;
  layout =
    readLayout(storage, allMethods(models, /* hasLocal= */ false)) ??
    defaultLayout(models);
  showLoading();
  const store = new ModelStore(entry => openModel(entry));
  // The models load beside the data. The page waits for them, and tells why
  // when one fails again.
  store.load(servedModels(models, layout)).catch(() => {});
  const data = await loadData(index);
  page = new Page(data, store, layout, maps, group, ready, i18n);
  await page.start();
}

main().catch((error: unknown) => {
  // The page is still hidden when the failure comes before the messages.
  document.documentElement.classList.remove('loading');
  showProgress(messages => [messages.loadFailed(errorMessage(error))]);
});
