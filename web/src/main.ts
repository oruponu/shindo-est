// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Wires the page: reads the chosen files, predicts with the
 * model in WebAssembly, and shows the predicted and observed classes.
 */

import 'maplibre-gl/dist/maplibre-gl.css';

import {Map as MapLibreMap, Popup} from 'maplibre-gl';

import {parseArvTable} from './arv';
import {summarize} from './compare';
import {debounce} from './debounce';
import {PredictionColumns, predictionCsv} from './export';
import {
  Field,
  LoadedFile,
  ReadFile,
  errorMessage,
  statusItem,
  watchDrops,
  watchFileInput,
} from './files';
import {
  AutoLoad,
  DataIndex,
  dataFetcher,
  fetchDataFile,
  indexFetcher,
  loadDataIndex,
} from './hosted';
import {COLORS, LABELS, STATUS_OK} from './intensity';
import {count, percent, predictionText, quantity, summaryLines} from './lines';
import {modelUsesArv} from './manifest';
import {
  PointProperties,
  createMap,
  fitPositions,
  onPointClick,
  showEpicenter,
  showPoints,
  syncMaps,
  whenLoaded,
} from './map';
import {
  Hypocenter,
  LATITUDE_LIMIT,
  LONGITUDE_LIMIT,
  Quake,
  isEdited,
  parseQuake,
} from './quake';
import {SiteSet, quakeSites, scenarioSites, uniformArv} from './sites';
import {Station, parseStationList} from './stations';
import init, {Model} from './wasm/shindo_est';

type Points = GeoJSON.FeatureCollection<GeoJSON.Point, PointProperties>;

/**
 * What the page predicts for: a past quake, compared with its observation,
 * or a hypocenter entered for the stations in operation now.
 */
type Mode = 'past' | 'scenario';

/** A prediction for the hypocenter and offset on the page. */
interface Result {
  /** The quake predicted for, or null for a scenario. */
  quake: Quake | null;
  hypocenter: Hypocenter;
  offset: number;
  edited: boolean;
  /** Whether the model takes the ARV, so that the sites' ARV matters. */
  usesArv: boolean;
  sites: SiteSet;
  columns: PredictionColumns;
}

const WARM_UP_RUNS = 3;
const TIMED_RUNS = 20;
// The pause in typing a hypocenter value after which the page predicts. A
// prediction for all the stations in operation takes about a third of a
// second, so predicting at each keystroke would hold the typing.
const TYPING_PAUSE_MS = 200;
const LOWEST_DRAWN_CLASS = 1;
const EDITED_NOTICE =
  'Hypocenter edited: not a comparison with the observation.';
const STATUS_NAMES = ['ok', 'out of scope', 'invalid input'];
const EMPTY: Points = {type: 'FeatureCollection', features: []};
const FIELDS: Field[] = ['model', 'arv', 'station', 'quake'];
const MODEL_LOADING = 'Loading the model (about 16 MB)...';

/** Returns the element of a type that the page marks with a data-ref. */
function element<T extends HTMLElement>(ref: string, type: new () => T): T {
  const found = document.querySelector(`[data-ref="${ref}"]`);
  if (!(found instanceof type)) {
    throw new Error(`the page has no ${type.name} marked ${ref}`);
  }
  return found;
}

/** The state of the page and its controls. */
class Page {
  private model: Model | null = null;
  // Whether the model needs an ARV table. A model that does not takes 1.0 at
  // every station instead.
  private usesArv = true;
  private arv: Map<string, number> | null = null;
  private stations: Station[] | null = null;
  private uniformTable: Map<string, number> | null = null;
  private stationsByNumber = new Map<string, Station>();
  private readonly quakes: Quake[] = [];
  private quake: Quake | null = null;
  private result: Result | null = null;
  private readonly updateAfterTyping = debounce(() => {
    this.update();
  }, TYPING_PAUSE_MS);
  // Counts the requests to time the runs and the changes that make a waiting
  // request stale; a request runs only while nothing has followed it.
  private timingRequests = 0;
  private fitPending = false;
  private popup: Popup | null = null;
  private mode: Mode = 'past';
  // The hypocenter fields of the mode not shown, in the order of
  // hypocenterInputs. A scenario starts with empty fields.
  private otherFields = ['', '', '', ''];
  private readonly autoLoad = new AutoLoad();
  private readonly readers: Record<Field, ReadFile> = {
    model: file => this.readModel(file),
    arv: file => this.readArv(file),
    station: file => this.readStations(file),
    quake: file => this.readQuake(file),
  };

  private readonly hypocenterInputs = {
    latitude: element('latitude', HTMLInputElement),
    longitude: element('longitude', HTMLInputElement),
    depth: element('depth', HTMLInputElement),
    magnitude: element('magnitude', HTMLInputElement),
  };
  private readonly fileStatus: Record<Field, HTMLElement> = {
    model: element('model-status', HTMLElement),
    arv: element('arv-status', HTMLElement),
    station: element('station-status', HTMLElement),
    quake: element('quake-status', HTMLElement),
  };
  private readonly dataStatus = element('data-status', HTMLElement);
  private readonly arvNote = element('arv-note', HTMLElement);
  private readonly arvSource = element('arv-source', HTMLElement);
  private readonly modelId = element('model-id', HTMLElement);
  // The lines that give the date of the station list served with the page.
  private readonly stationDateNotes = [
    element('station-date', HTMLElement),
    element('scenario-stations', HTMLElement),
  ];
  private readonly offset = element('offset', HTMLSelectElement);
  private readonly quakeList = element('quake-list', HTMLElement);
  private readonly predictionStatus = element('prediction-status', HTMLElement);
  private readonly predictionError = element('prediction-error', HTMLElement);
  private readonly timing = element('timing', HTMLElement);
  private readonly timeRunsButton = element('time-runs', HTMLButtonElement);
  private readonly downloadButton = element('download-csv', HTMLButtonElement);
  private readonly summary = element('summary', HTMLElement);
  private readonly editedNotice = element('edited-notice', HTMLElement);
  private readonly quakeSource = element('quake-source', HTMLElement);

  constructor(
    private readonly predictedMap: MapLibreMap,
    private readonly observedMap: MapLibreMap,
  ) {
    this.watchFiles();
    this.watchControls();
    for (const map of [predictedMap, observedMap]) {
      onPointClick(map, (number, longitude, latitude) => {
        this.showStation(map, number, longitude, latitude);
      });
    }
  }

  /**
   * Reads the files chosen in each field or dropped on the page. A choice in
   * a field keeps out the file the page loads on its own there.
   */
  private watchFiles(): void {
    const fileInputs: Record<Field, HTMLInputElement> = {
      model: element('model-file', HTMLInputElement),
      arv: element('arv-file', HTMLInputElement),
      station: element('station-file', HTMLInputElement),
      quake: element('quake-file', HTMLInputElement),
    };
    for (const field of FIELDS) {
      const input = fileInputs[field];
      watchFileInput(input, this.fileStatus[field], this.readers[field], () => {
        this.autoLoad.markManual(field);
      });
      // Files chosen while the page was starting sent no change it could see.
      if (input.files !== null && input.files.length > 0) {
        input.dispatchEvent(new Event('change'));
      }
    }
    watchDrops(document.body, fileInputs, element('drop-status', HTMLElement));
  }

  /** Watches the mode, the hypocenter, the offset, and the buttons. */
  private watchControls(): void {
    const modeInputs: Record<Mode, HTMLInputElement> = {
      past: element('mode-past', HTMLInputElement),
      scenario: element('mode-scenario', HTMLInputElement),
    };
    for (const [mode, input] of Object.entries(modeInputs)) {
      input.addEventListener('change', () => {
        // modeInputs has exactly the modes as keys.
        this.setMode(mode as Mode);
      });
    }
    // A browser may keep the choice of a reloaded page, but the page starts
    // with a past quake.
    modeInputs.past.checked = true;
    for (const input of Object.values(this.hypocenterInputs)) {
      input.addEventListener('input', () => {
        // The result on the page is no longer for the values in the fields.
        this.timingRequests += 1;
        this.timeRunsButton.disabled = true;
        this.downloadButton.disabled = true;
        this.updateAfterTyping();
      });
    }
    this.offset.addEventListener('change', () => {
      this.update();
    });
    this.timeRunsButton.addEventListener('click', () => {
      this.timeRuns();
    });
    this.downloadButton.addEventListener('click', () => {
      this.download();
    });
  }

  /**
   * Loads the data served with the page, if there is an index of it. A page
   * served without one waits for files chosen by hand.
   */
  async loadHosted(): Promise<void> {
    let index: DataIndex | null;
    try {
      index = await loadDataIndex(indexFetcher);
    } catch (error) {
      this.dataStatus.replaceChildren(
        statusItem(
          `Could not load the data index: ${errorMessage(error)}`,
          'error',
        ),
      );
      return;
    }
    if (index !== null) {
      await this.loadBundled(index);
    }
  }

  /**
   * Loads the model, the station list, and the quakes of a data index, the
   * first quake first. A file that cannot be loaded leaves the others.
   */
  private async loadBundled(index: DataIndex): Promise<void> {
    const loadStations = async () => {
      if (await this.loadBundledFile('station', index.stations)) {
        for (const note of this.stationDateNotes) {
          note.textContent =
            `Stations in operation on ${index.stationListDate} ` +
            'according to the JMA station list';
          note.hidden = false;
        }
      }
    };
    const loadQuakes = async () => {
      for (const name of index.quakes) {
        await this.loadBundledFile('quake', name);
      }
    };
    await Promise.all([
      this.loadBundledFile('model', index.model, MODEL_LOADING),
      loadStations(),
      loadQuakes(),
    ]);
  }

  /**
   * Loads a file of the data directory into a field and lists the outcome
   * beside it, unless a file was chosen there by hand, before or while it is
   * loaded. Quakes join the list, so they are loaded even then.
   * @param pending The line to show while the file is loaded.
   * @return Whether the file was put to use.
   */
  private async loadBundledFile(
    field: Field,
    name: string,
    pending?: string,
  ): Promise<boolean> {
    const adds = field === 'quake';
    const wanted = () => adds || this.autoLoad.shouldApply(field);
    const status = this.fileStatus[field];
    const show = (line: Element) => {
      if (adds) {
        status.append(line);
      } else {
        status.replaceChildren(line);
      }
    };
    if (!wanted()) {
      return false;
    }
    if (pending !== undefined) {
      show(statusItem(pending, 'pending'));
    }
    let loaded: LoadedFile;
    try {
      const file = await fetchDataFile(dataFetcher, name);
      loaded = await this.readers[field](file);
    } catch (error) {
      if (wanted()) {
        show(
          statusItem(`Could not load ${name}: ${errorMessage(error)}`, 'error'),
        );
      }
      return false;
    }
    if (!wanted()) {
      loaded.discard?.();
      return false;
    }
    loaded.apply();
    show(statusItem(`${name}: ${loaded.description}`));
    return true;
  }

  /** Opens a model file, which replaces the model read before. */
  private async readModel(file: File): Promise<LoadedFile> {
    const model = Model.fromBytes(new Uint8Array(await file.arrayBuffer()));
    const modelId = model.modelId;
    const usesArv = modelUsesArv(model.manifest);
    return {
      description: `model ${modelId}`,
      apply: () => {
        this.model?.free();
        this.model = model;
        this.usesArv = usesArv;
        this.arvNote.hidden = usesArv;
        this.arvSource.hidden = !usesArv;
        this.modelId.textContent = `Model: ${modelId}.`;
        this.modelId.hidden = false;
        this.update();
      },
      discard: () => {
        model.free();
      },
    };
  }

  /** Reads an ARV table. */
  private async readArv(file: File): Promise<LoadedFile> {
    const arv = parseArvTable(await file.text());
    return {
      description: `${quantity(arv.size, 'station')} with an ARV`,
      apply: () => {
        this.arv = arv;
        this.update();
      },
    };
  }

  /**
   * Reads a station list. Putting it to use hides the date of the list
   * served with the page, which is shown again only for that list.
   */
  private async readStations(file: File): Promise<LoadedFile> {
    const stations = parseStationList(await file.text());
    const operating = stations.filter(station => station.inOperation).length;
    return {
      description:
        `${quantity(stations.length, 'station')}, ` +
        `${count(operating)} in operation now`,
      apply: () => {
        for (const note of this.stationDateNotes) {
          note.hidden = true;
        }
        this.stations = stations;
        this.uniformTable = uniformArv(stations);
        this.stationsByNumber = new Map(
          stations.map(station => [station.number, station]),
        );
        this.update();
      },
    };
  }

  /**
   * Reads a quake file, which joins the list or replaces a quake with the
   * same ID. The first quake read is chosen.
   */
  private async readQuake(file: File): Promise<LoadedFile> {
    const quake = parseQuake(await file.text());
    return {
      description: `quake ${quake.id}`,
      apply: () => {
        this.addQuake(quake);
      },
    };
  }

  /** Adds a quake to the list, replacing a quake with the same ID. */
  private addQuake(quake: Quake): void {
    const index = this.quakes.findIndex(other => other.id === quake.id);
    if (index === -1) {
      this.quakes.push(quake);
    } else {
      this.quakes[index] = quake;
    }
    if (this.quake === null || this.quake.id === quake.id) {
      this.selectQuake(quake);
    } else {
      this.renderQuakeList();
    }
  }

  /**
   * Shows the parts of the page for a mode and the hypocenter fields kept
   * for it.
   */
  private setMode(mode: Mode): void {
    if (mode === this.mode) {
      return;
    }
    this.mode = mode;
    document.body.classList.toggle('scenario-mode', mode === 'scenario');
    const inputs = Object.values(this.hypocenterInputs);
    const shown = this.otherFields;
    this.otherFields = inputs.map(input => input.value);
    inputs.forEach((input, index) => {
      input.value = shown[index];
    });
    this.update();
  }

  /**
   * Chooses a quake and puts its hypocenter in the fields of the past quake,
   * which are kept aside while a scenario is shown.
   */
  private selectQuake(quake: Quake): void {
    this.quake = quake;
    const values = Object.keys(this.hypocenterInputs).map(field =>
      // hypocenterInputs has exactly the fields of Hypocenter.
      String(quake.hypocenter[field as keyof Hypocenter]),
    );
    if (this.mode === 'past') {
      Object.values(this.hypocenterInputs).forEach((input, index) => {
        input.value = values[index];
      });
    } else {
      this.otherFields = values;
    }
    this.fitPending = true;
    this.renderQuakeList();
    this.update();
  }

  /** Lists the quakes read, with the chosen one checked. */
  private renderQuakeList(): void {
    if (this.quakes.length === 0) {
      return;
    }
    const items = this.quakes.map(quake => {
      const input = document.createElement('input');
      input.type = 'radio';
      input.name = 'quake';
      input.checked = quake === this.quake;
      input.addEventListener('change', () => {
        this.selectQuake(quake);
      });
      const text = document.createElement('span');
      text.textContent = quakeTitle(quake);
      const label = document.createElement('label');
      label.append(input, text);
      const item = document.createElement('li');
      item.append(label);
      return item;
    });
    this.quakeList.replaceChildren(...items);
  }

  /**
   * Returns the hypocenter in the fields, or null if one is not a number or
   * the epicenter is not on the globe.
   */
  private readHypocenter(): Hypocenter | null {
    const inputs = this.hypocenterInputs;
    const hypocenter: Hypocenter = {
      latitude: inputs.latitude.valueAsNumber,
      longitude: inputs.longitude.valueAsNumber,
      depth: inputs.depth.valueAsNumber,
      magnitude: inputs.magnitude.valueAsNumber,
    };
    const valid =
      Object.values(hypocenter).every(value => Number.isFinite(value)) &&
      Math.abs(hypocenter.latitude) <= LATITUDE_LIMIT &&
      Math.abs(hypocenter.longitude) <= LONGITUDE_LIMIT;
    return valid ? hypocenter : null;
  }

  /** Predicts again from the files and fields, and redraws the page. */
  private update(): void {
    this.updateAfterTyping.cancel();
    this.timingRequests += 1;
    this.result = null;
    this.predictionError.hidden = true;
    const quake = this.shownQuake();
    const hypocenter = this.readHypocenter();
    const usesArv = this.usesArv;
    const arv = usesArv ? this.arv : this.uniformTable;
    if (this.model === null || arv === null || this.stations === null) {
      this.predictionStatus.textContent = missingFilesText(this.mode, usesArv);
    } else if (this.mode === 'past' && quake === null) {
      this.predictionStatus.textContent = 'Read a quake file.';
    } else if (hypocenter === null) {
      this.predictionStatus.textContent =
        'Enter the four hypocenter values, with a latitude from ' +
        `-${LATITUDE_LIMIT} to ${LATITUDE_LIMIT} and a longitude from ` +
        `-${LONGITUDE_LIMIT} to ${LONGITUDE_LIMIT}.`;
    } else {
      const sites =
        quake === null
          ? scenarioSites(this.stations, arv)
          : quakeSites(this.stations, arv, quake);
      this.predict(this.model, quake, hypocenter, usesArv, sites);
    }
    this.timing.textContent = '';
    this.draw(hypocenter);
  }

  /** Returns the chosen quake, or null while a scenario is shown. */
  private shownQuake(): Quake | null {
    return this.mode === 'past' ? this.quake : null;
  }

  /**
   * Predicts at the sites and keeps the result, or shows why it failed.
   * @param quake The quake predicted for, or null for a scenario.
   */
  private predict(
    model: Model,
    quake: Quake | null,
    hypocenter: Hypocenter,
    usesArv: boolean,
    sites: SiteSet,
  ): void {
    const offset = Number(this.offset.value);
    if (!Number.isFinite(offset)) {
      this.showFailure(`the offset ${this.offset.value} is not a number`);
      return;
    }
    let columns: PredictionColumns;
    const start = performance.now();
    try {
      columns = predictColumns(model, hypocenter, sites, offset);
    } catch (error) {
      this.showFailure(errorMessage(error));
      return;
    }
    const elapsed = performance.now() - start;
    const edited = quake !== null && isEdited(quake, hypocenter);
    this.result = {quake, hypocenter, offset, edited, usesArv, sites, columns};
    this.predictionStatus.textContent = predictionText(
      sites,
      columns.status,
      elapsed,
    );
  }

  /** Shows why there is no prediction. */
  private showFailure(reason: string): void {
    this.predictionStatus.textContent = 'No prediction.';
    this.predictionError.textContent = `Prediction failed: ${reason}`;
    this.predictionError.hidden = false;
  }

  /** Draws the points, the epicenter, the summary, and the source. */
  draw(hypocenter: Hypocenter | null = this.readHypocenter()): void {
    this.popup?.remove();
    const quake = this.shownQuake();
    const result = this.result;
    const observed = quake === null ? EMPTY : this.observedPoints(quake);
    showPoints(this.observedMap, observed);
    showPoints(
      this.predictedMap,
      result === null ? EMPTY : predictedPoints(result),
    );
    for (const map of [this.predictedMap, this.observedMap]) {
      showEpicenter(map, hypocenter);
    }
    if (quake !== null) {
      this.fitFirstView(quake, observed, hypocenter);
    }
    // An edited hypocenter, even one that cannot be predicted, is not the
    // hypocenter of the observed quake.
    const edited =
      quake !== null && (hypocenter === null || isEdited(quake, hypocenter));
    this.editedNotice.hidden = !edited;
    this.timeRunsButton.disabled = result === null;
    this.downloadButton.disabled = result === null;
    this.showSummary(edited, result);
    this.quakeSource.hidden = quake === null;
    this.quakeSource.textContent = quake === null ? '' : quake.source;
  }

  /**
   * Fits the view to the observations and the epicenter once after a quake
   * is chosen. The first view waits for the station list, which places the
   * observations.
   */
  private fitFirstView(
    quake: Quake,
    observed: Points,
    hypocenter: Hypocenter | null,
  ): void {
    if (!this.fitPending || this.stations === null) {
      return;
    }
    const positions = observed.features.map((feature): [number, number] => {
      const [longitude, latitude] = feature.geometry.coordinates;
      return [longitude, latitude];
    });
    const epicenter = hypocenter ?? quake.hypocenter;
    positions.push([epicenter.longitude, epicenter.latitude]);
    fitPositions(this.predictedMap, positions);
    this.fitPending = false;
  }

  /** Shows the comparison, or why there is none. */
  private showSummary(edited: boolean, result: Result | null): void {
    if (edited) {
      this.showSummaryLines([EDITED_NOTICE]);
    } else if (result === null || result.quake === null) {
      this.showSummaryLines(['No comparison yet.']);
    } else {
      const summary = summarize(
        result.quake,
        result.sites,
        result.columns.status,
        result.columns.intensityClass,
      );
      this.showSummaryLines(summaryLines(summary, result.usesArv));
    }
  }

  /** Returns the observed classes at stations with a position. */
  private observedPoints(quake: Quake): Points {
    const features: Points['features'] = [];
    for (const [number, observedClass] of quake.observations) {
      const station = this.stationsByNumber.get(number);
      if (station !== undefined) {
        features.push(
          point(station.longitude, station.latitude, number, observedClass),
        );
      }
    }
    return {type: 'FeatureCollection', features};
  }

  /** Shows one paragraph per line in the summary. */
  private showSummaryLines(lines: string[]): void {
    this.summary.replaceChildren(
      ...lines.map(line => {
        const paragraph = document.createElement('p');
        paragraph.textContent = line;
        return paragraph;
      }),
    );
  }

  /** Shows what is known about a station in a popup on a map. */
  private showStation(
    map: MapLibreMap,
    number: string,
    longitude: number,
    latitude: number,
  ): void {
    const name = this.stationsByNumber.get(number)?.name ?? number;
    this.popup?.remove();
    this.popup = new Popup({maxWidth: '280px'})
      .setLngLat([longitude, latitude])
      .setDOMContent(popupContent(name, this.stationRows(number)))
      .addTo(map);
  }

  /** Returns the terms and values that the popup of a station lists. */
  private stationRows(number: string): Array<[string, string]> {
    const rows: Array<[string, string]> = [['Number', number]];
    const result = this.result;
    const index = result?.sites.stations.findIndex(
      station => station.number === number,
    );
    if (result !== null && index !== undefined && index !== -1) {
      const columns = result.columns;
      if (result.usesArv) {
        rows.push(['ARV', String(result.sites.arv[index])]);
      }
      if (columns.status[index] === STATUS_OK) {
        rows.push(
          ['Probability felt', percent(columns.probability[index])],
          ['Predicted intensity', columns.instrumental[index].toFixed(2)],
          ['Predicted class', LABELS[columns.intensityClass[index]]],
        );
      } else {
        rows.push(['Prediction', STATUS_NAMES[columns.status[index]]]);
      }
    } else {
      rows.push(['Prediction', 'none']);
    }
    const quake = this.shownQuake();
    if (quake !== null) {
      const observed = quake.observations.get(number);
      rows.push([
        'Observed class',
        observed === undefined ? 'not listed' : LABELS[observed],
      ]);
    }
    return rows;
  }

  /**
   * Shows that the runs have started and starts them once the line is drawn,
   * since the runs hold the page until they end.
   */
  private timeRuns(): void {
    this.timingRequests += 1;
    const request = this.timingRequests;
    this.timing.textContent = `Timing ${TIMED_RUNS} runs...`;
    this.timeRunsButton.disabled = true;
    requestAnimationFrame(() => {
      setTimeout(() => {
        if (request !== this.timingRequests) {
          return;
        }
        this.runTimed();
        this.timeRunsButton.disabled = this.result === null;
      });
    });
  }

  /**
   * Predicts the current result again, three times to warm up and then 20
   * times, and shows the median time.
   */
  private runTimed(): void {
    const result = this.result;
    const model = this.model;
    if (result === null || model === null) {
      return;
    }
    const run = () => {
      predictColumns(model, result.hypocenter, result.sites, result.offset);
    };
    const times: number[] = [];
    try {
      for (let i = 0; i < WARM_UP_RUNS; i++) {
        run();
      }
      for (let i = 0; i < TIMED_RUNS; i++) {
        const start = performance.now();
        run();
        times.push(performance.now() - start);
      }
    } catch (error) {
      this.timing.textContent = `Timing failed: ${errorMessage(error)}`;
      return;
    }
    this.timing.textContent =
      `Median of ${TIMED_RUNS} runs: ${median(times).toFixed(2)} ms ` +
      `for ${quantity(result.sites.stations.length, 'site')}.`;
  }

  /** Saves the current prediction as a CSV file. */
  private download(): void {
    const result = this.result;
    if (result === null) {
      return;
    }
    const parts = ['predictions', result.quake?.id ?? 'scenario'];
    if (result.edited) {
      parts.push('edited');
    }
    if (result.offset !== 0) {
      parts.push(`offset-${result.offset}`);
    }
    const csv = predictionCsv(result.sites, result.columns);
    const url = URL.createObjectURL(new Blob([csv], {type: 'text/csv'}));
    const link = document.createElement('a');
    link.href = url;
    link.download = `${parts.join('-')}.csv`;
    link.click();
    setTimeout(() => {
      URL.revokeObjectURL(url);
    });
  }
}

/**
 * Returns the line that asks for the files still missing for a prediction.
 * @param usesArv Whether the model read needs an ARV table; true before a
 *     model is read.
 */
function missingFilesText(mode: Mode, usesArv: boolean): string {
  if (mode === 'past') {
    return usesArv
      ? 'Read the four files and choose a quake.'
      : 'Read the model, the station list, and a quake file.';
  }
  return usesArv
    ? 'Read the model, the ARV table, and the station list.'
    : 'Read the model and the station list.';
}

/** Predicts at the sites and copies the columns out of the prediction. */
function predictColumns(
  model: Model,
  hypocenter: Hypocenter,
  sites: SiteSet,
  offset: number,
): PredictionColumns {
  const prediction = model.predict(
    hypocenter.latitude,
    hypocenter.longitude,
    hypocenter.depth,
    hypocenter.magnitude,
    sites.latitude,
    sites.longitude,
    sites.arv,
    offset,
  );
  try {
    return {
      status: prediction.status,
      intensityClass: prediction.intensityClass,
      instrumental: prediction.instrumental,
      probability: prediction.probability,
      regression: prediction.regression,
    };
  } finally {
    prediction.free();
  }
}

/** Returns the predicted classes of 1 or more as points. */
function predictedPoints(result: Result): Points {
  const {sites, columns} = result;
  const features: Points['features'] = [];
  sites.stations.forEach((station, index) => {
    const predictedClass = columns.intensityClass[index];
    if (
      columns.status[index] === STATUS_OK &&
      predictedClass >= LOWEST_DRAWN_CLASS
    ) {
      features.push(
        point(
          station.longitude,
          station.latitude,
          station.number,
          predictedClass,
        ),
      );
    }
  });
  return {type: 'FeatureCollection', features};
}

/** Returns a point feature for a station and class. */
function point(
  longitude: number,
  latitude: number,
  number: string,
  intensityClass: number,
): Points['features'][number] {
  return {
    type: 'Feature',
    geometry: {type: 'Point', coordinates: [longitude, latitude]},
    properties: {number, class: intensityClass},
  };
}

/** Returns the content of a popup: a name and a list of terms and values. */
function popupContent(
  name: string,
  rows: Array<[string, string]>,
): HTMLElement {
  const content = document.createElement('div');
  content.className = 'popup';
  const title = document.createElement('strong');
  title.textContent = name;
  const list = document.createElement('dl');
  for (const [term, value] of rows) {
    const termElement = document.createElement('dt');
    termElement.textContent = term;
    const valueElement = document.createElement('dd');
    valueElement.textContent = value;
    list.append(termElement, valueElement);
  }
  content.append(title, list);
  return content;
}

/** Returns the line that names a quake in the list. */
function quakeTitle(quake: Quake): string {
  const time = quake.originTime.slice(0, 19).replace('T', ' ');
  return `${time} JST ${quake.epicenterName} M${quake.hypocenter.magnitude}`;
}

/** Returns the median of numbers. */
function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0
    ? (sorted[middle - 1] + sorted[middle]) / 2
    : sorted[middle];
}

/** Shows the classes the maps draw, below the maps. */
function showLegend(legend: HTMLElement): void {
  const title = document.createElement('span');
  title.textContent = 'Intensity class';
  const items = LABELS.slice(LOWEST_DRAWN_CLASS).map((label, offset) => {
    const swatch = document.createElement('i');
    swatch.style.background = COLORS[LOWEST_DRAWN_CLASS + offset];
    const item = document.createElement('span');
    item.append(swatch, label);
    return item;
  });
  legend.replaceChildren(title, ...items);
}

/** Starts the page once the WebAssembly module is ready. */
async function main(): Promise<void> {
  showLegend(element('legend', HTMLElement));
  const predictedMap = createMap(element('predicted-map', HTMLElement));
  const observedMap = createMap(element('observed-map', HTMLElement));
  syncMaps(predictedMap, observedMap);
  await init();
  const page = new Page(predictedMap, observedMap);
  const hosted = page.loadHosted();
  await Promise.all([whenLoaded(predictedMap), whenLoaded(observedMap)]);
  page.draw();
  await hosted;
}

main().catch(error => {
  const message = element('prediction-error', HTMLElement);
  message.textContent = `The page could not start: ${errorMessage(error)}`;
  message.hidden = false;
});
