// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Starts the page: loads the data served with it, predicts with
 * the model in WebAssembly, and wires the page's state to the elements.
 */

import 'maplibre-gl/dist/maplibre-gl.css';
import './fonts';

import {Map as MapLibreMap} from 'maplibre-gl';

import {MethodClasses} from './compare';
import {reserveSpace, watchDisclaimer} from './disclaimer';
import {attenuation, toMethodClasses} from './equation';
import {errorMessage} from './files';
import {
  DataIndex,
  dataFetcher,
  fetchDataFile,
  indexFetcher,
  loadDataIndex,
} from './hosted';
import {
  CLASS_LABELS,
  applyMessages,
  currentLanguage,
  formatCount,
  formatOriginTime,
  formatShortTime,
} from './i18n';
import {COLORS, STATUS_OK} from './intensity';
import {ja} from './locales/ja';
import {modelUsesArv} from './manifest';
import {
  MapGroup,
  PointProperties,
  addAttribution,
  addZoomButtons,
  createMap,
  fitView,
  revealMaps,
  showEpicenter,
  showPoints,
  syncMaps,
  whenLoaded,
} from './map';
import {Messages} from './messages';
import {
  PageState,
  PageView,
  Prediction,
  Results,
  equationNote,
  initialQuake,
  pageResults,
} from './page';
import {Method, Panels, equationComputed, panelsFor} from './panels';
import {duringTraining, groupQuakes, matchesQuery, neighbor} from './picker';
import {Hypocenter, Quake, parseQuake} from './quake';
import {SiteSet, quakeSites, uniformArv} from './sites';
import {Station, parseStationList} from './stations';
import {renderSummary} from './summary';
import {Bounds, allView, nearView, opensOnAll} from './view';
import init, {Model} from './wasm/shindo_est';

type Points = GeoJSON.FeatureCollection<GeoJSON.Point, PointProperties>;
type Extent = 'near' | 'all';

/** The lowest class the maps draw: intensity 1. */
const LOWEST_DRAWN_CLASS = 1;
/** The padding, in pixels, around each extent. */
const PADDING: Record<Extent, number> = {near: 7, all: 29};
/** The widths at which the page shows one map at a time. */
const PHONE_QUERY = '(max-width: 820px)';
/** The magnitude offset the model predicts with. */
const OFFSET = 0;
/**
 * The controls that later stages of the page wire, hidden until then so that
 * none of them does nothing when pressed.
 */
const UNWIRED = [
  'custom-source',
  'edit-source',
  'settings-toggle',
  'details-toggle',
];

/** Returns the element of a type that the page marks with a data-ref. */
function element<T extends HTMLElement>(ref: string, type: new () => T): T {
  const found = document.querySelector(`[data-ref="${ref}"]`);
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

/** Returns the tab buttons of the maps. */
function mapTabs(): HTMLButtonElement[] {
  return [
    ...element('map-tabs', HTMLElement).querySelectorAll<HTMLButtonElement>(
      'button[data-method]',
    ),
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

/** The data served with the page, read and ready to predict with. */
interface Data {
  model: Model;
  stations: Station[];
  quakes: Quake[];
}

/**
 * Loads the model, the station list, and the quakes of a data index.
 * @throws {Error} A file could not be loaded or read, or the model takes an
 *     ARV table, which the data served with the page does not have.
 */
async function loadData(index: DataIndex): Promise<Data> {
  const text = async (name: string) =>
    (await fetchDataFile(dataFetcher, name)).text();
  const [modelFile, stations, quakes] = await Promise.all([
    fetchDataFile(dataFetcher, index.model),
    text(index.stations).then(parseStationList),
    Promise.all(index.quakes.map(name => text(name).then(parseQuake))),
  ]);
  const model = Model.fromBytes(new Uint8Array(await modelFile.arrayBuffer()));
  if (modelUsesArv(model.manifest)) {
    model.free();
    throw new Error('the model takes an ARV table, which the data lacks');
  }
  return {model, stations, quakes};
}

/** Predicts the classes at the sites for a hypocenter. */
function predict(
  model: Model,
  hypocenter: Hypocenter,
  sites: SiteSet,
): MethodClasses {
  const prediction = model.predict(
    hypocenter.latitude,
    hypocenter.longitude,
    hypocenter.depth,
    hypocenter.magnitude,
    sites.latitude,
    sites.longitude,
    sites.arv,
    OFFSET,
  );
  try {
    return {
      status: prediction.status,
      intensityClass: prediction.intensityClass,
    };
  } finally {
    prediction.free();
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

/** Returns the equation's classes of intensity 1 or more as points. */
function equationPoints(prediction: Prediction): Points {
  return prediction.equation === null
    ? {type: 'FeatureCollection', features: []}
    : predictedPoints(prediction.sites, toMethodClasses(prediction.equation));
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

/** Returns a magnitude as the page writes it, with one decimal place. */
function magnitudeText(magnitude: number): string {
  return `M${magnitude.toFixed(1)}`;
}

/** Returns the label of a quake's highest observed class. */
function peakText(quake: Quake, messages: Messages): string {
  const classes = [...quake.observations.values()];
  return classes.length === 0
    ? messages.quakeNoRecord
    : messages.quakeObservedMax + messages.classLabels[Math.max(...classes)];
}

/** The page once its data has loaded. */
class Page {
  private readonly messages = ja;
  private readonly language = currentLanguage();
  private readonly phone = matchMedia(PHONE_QUERY);
  private readonly stationsByNumber: ReadonlyMap<string, Station>;
  private readonly predictions = new Map<string, Prediction>();
  private readonly state: PageState;
  private extent: Extent = 'near';
  private drawnQuake: Quake | null = null;
  /** Whether the equation's map was shown in the last draw. */
  private drawnEquation = false;

  constructor(
    private readonly data: Data,
    private readonly maps: Record<Method, MapLibreMap>,
    private readonly group: MapGroup,
    mapsReady: Promise<void>,
  ) {
    this.stationsByNumber = new Map(
      data.stations.map(station => [station.number, station]),
    );
    this.state = new PageState(
      initialQuake(data.quakes),
      this.language,
      mapsReady,
      view => {
        this.draw(view);
      },
      error => {
        showFailure(this.messages.drawFailed(errorMessage(error)));
      },
    );
    this.watch();
    this.showSources();
  }

  /** Draws the page for the first time once the maps have loaded. */
  start(): Promise<void> {
    return this.state.render();
  }

  /** Fits the visible map to the chosen extent; the others follow. */
  fitExtent(): void {
    for (const extent of ['near', 'all'] as const) {
      element(`view-${extent}`, HTMLButtonElement).setAttribute(
        'aria-pressed',
        String(extent === this.extent),
      );
    }
    const map = this.group.visibleMap();
    if (map !== null) {
      fitView(map, this.extentBounds(), PADDING[this.extent]);
    }
  }

  /** Wires the buttons, the chooser, and the width of the window. */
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
    const showEquation = element('show-equation', HTMLInputElement);
    showEquation.addEventListener('change', () => {
      void this.state.setShowEquation(showEquation.checked);
    });
    const methods = element('methods', HTMLDialogElement);
    element('methods-toggle', HTMLButtonElement).addEventListener(
      'click',
      () => {
        methods.showModal();
      },
    );
    methods.querySelector('.exit')?.addEventListener('click', () => {
      methods.close();
    });
    this.watchChooser();
    for (const button of mapTabs()) {
      button.addEventListener('click', () => {
        // Each tab's data-method in index.html names a method.
        void this.state.showMap(button.dataset.method as Method);
      });
    }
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
        .querySelector('[aria-current="true"]')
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
    chooser.querySelector('.exit')?.addEventListener('click', () => {
      chooser.close();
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
      create('span', quake.epicenterName, 'event-name'),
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

  /** Lists the source of each quake at the bottom of the page. */
  private showSources(): void {
    const groups = groupQuakes(this.data.quakes);
    element('quake-sources', HTMLElement).replaceChildren(
      ...[...groups.after, ...groups.during].map(quake => {
        const time = formatOriginTime(quake.originTime, this.language);
        const item = create('li', `${time} ${quake.epicenterName}`);
        item.append(create('small', quake.source));
        return item;
      }),
    );
  }

  /**
   * Returns the predictions of both methods for a quake, predicting them the
   * first time. The equation is computed only down to its depth limit.
   */
  private predictionFor(quake: Quake): Prediction {
    let prediction = this.predictions.get(quake.id);
    if (prediction === undefined) {
      const {hypocenter} = quake;
      const sites = quakeSites(
        this.data.stations,
        uniformArv(this.data.stations),
        quake,
      );
      prediction = {
        sites,
        model: predict(this.data.model, hypocenter, sites),
        equation: equationComputed(hypocenter.depth)
          ? attenuation(hypocenter, sites)
          : null,
      };
      this.predictions.set(quake.id, prediction);
    }
    return prediction;
  }

  /**
   * Draws the whole page from its state. What can fail is worked out before
   * the page changes, so a failed draw leaves the last one in place.
   */
  private draw(view: Readonly<PageView>): void {
    const {quake} = view;
    const messages = this.messages;
    const prediction = this.predictionFor(quake);
    const results = pageResults(view, prediction);
    const {panels} = results;
    showPoints(
      this.maps.model,
      predictedPoints(prediction.sites, prediction.model),
    );
    showPoints(this.maps.equation, equationPoints(prediction));
    showPoints(
      this.maps.observed,
      observedPoints(quake, this.stationsByNumber),
    );
    for (const map of Object.values(this.maps)) {
      showEpicenter(map, quake.hypocenter, messages.epicenter);
    }
    this.showMaps(panels, view.shownMap);
    renderSummary(
      element('summary', HTMLElement),
      panels,
      results.comparison,
      results.counts,
      messages,
      view.language,
    );
    this.showEquation(results);
    this.showQuake(quake);
    const equationShown = panels.maps.includes('equation');
    if (quake !== this.drawnQuake) {
      this.extent = opensOnAll(quake.hypocenter, quake.id) ? 'all' : 'near';
      this.fitExtent();
    } else if (equationShown !== this.drawnEquation && this.extent === 'all') {
      // The view of all points takes in the equation's points while shown.
      this.fitExtent();
    }
    this.drawnQuake = quake;
    this.drawnEquation = equationShown;
    element('progress', HTMLElement).hidden = true;
    element('results', HTMLElement).hidden = false;
  }

  /**
   * Shows the maps of the panels, or on a phone the one map chosen with the
   * tabs. The tabs come first, since the number of columns follows them.
   */
  private showMaps(panels: Panels, shownMap: Method): void {
    const phone = this.phone.matches;
    const tabbed = panels.maps.includes(shownMap) ? shownMap : panels.maps[0];
    for (const button of mapTabs()) {
      // Each tab's data-method in index.html names a method.
      const method = button.dataset.method as Method;
      button.hidden = !panels.maps.includes(method);
      button.setAttribute('aria-pressed', String(method === tabbed));
    }
    const figures = [
      ...document.querySelectorAll<HTMLElement>('#plots .plot[data-method]'),
    ];
    revealMaps(
      this.group,
      figures.map(figure => {
        // Each figure's data-method in index.html names a method.
        const method = figure.dataset.method as Method;
        return {
          map: this.maps[method],
          visible:
            panels.maps.includes(method) && (!phone || method === tabbed),
          hide: (hidden: boolean) => {
            figure.hidden = hidden;
          },
        };
      }),
    );
  }

  /**
   * Shows the equation's check box, the reason it is off, the note on the ARV,
   * and the range line of the methods.
   */
  private showEquation(results: Results): void {
    const messages = this.messages;
    const {panels, equationRange} = results;
    const check = element('show-equation', HTMLInputElement);
    check.checked = panels.equationToggle === 'on';
    check.disabled = panels.equationToggle === 'disabled';
    const note = element('equation-note', HTMLElement);
    note.textContent = equationNote(panels, messages) ?? '';
    note.hidden = note.textContent === '';
    element('arv-note', HTMLElement).textContent = panels.rows.includes(
      'equation',
    )
      ? messages.arvFixedBoth
      : messages.arvFixedModel;
    element('methods-range', HTMLElement).textContent =
      equationRange === null
        ? messages.methodsRangeSkipped
        : messages.methodsRangeCount(
            formatCount(equationRange.stations, this.language),
            formatCount(equationRange.withinRange, this.language),
          );
  }

  /** Shows the quake's details and notes, and enables the step buttons. */
  private showQuake(quake: Quake): void {
    const messages = this.messages;
    const {hypocenter} = quake;
    element('quake-name', HTMLElement).textContent = quake.epicenterName;
    element('quake-date', HTMLElement).textContent = formatOriginTime(
      quake.originTime,
      this.language,
    );
    element('quake-magnitude', HTMLElement).replaceChildren(
      create('b', magnitudeText(hypocenter.magnitude)),
    );
    element('quake-depth', HTMLElement).replaceChildren(
      messages.quakeDepth,
      create('b', String(hypocenter.depth)),
      ' km',
    );
    element('quake-peak', HTMLElement).textContent = peakText(quake, messages);
    const quakes = this.data.quakes;
    element('quake-prev', HTMLButtonElement).disabled =
      neighbor(quakes, quake, -1) === null;
    element('quake-next', HTMLButtonElement).disabled =
      neighbor(quakes, quake, 1) === null;
    const note = element('training-note', HTMLElement);
    note.hidden = !duringTraining(quake);
    note.textContent = note.hidden ? '' : messages.trainingNotice;
  }

  /** Returns the box of the chosen extent around the current quake. */
  private extentBounds(): Bounds {
    const view = this.state.currentView();
    const {quake} = view;
    if (this.extent === 'near') {
      return nearView(quake.hypocenter, quake.id);
    }
    const prediction = this.predictionFor(quake);
    const features = [
      ...predictedPoints(prediction.sites, prediction.model).features,
      ...observedPoints(quake, this.stationsByNumber).features,
    ];
    const {maps} = panelsFor(
      view.mode,
      quake.hypocenter.depth,
      view.showEquation,
    );
    if (maps.includes('equation')) {
      features.push(...equationPoints(prediction).features);
    }
    return allView(
      features.map(feature => {
        const [longitude, latitude] = feature.geometry.coordinates;
        return [longitude, latitude];
      }),
      [quake.hypocenter.longitude, quake.hypocenter.latitude],
    );
  }
}

/** Shows why the page has no data, in place of the loading line. */
function showFailure(text: string): void {
  const progress = element('progress', HTMLElement);
  progress.replaceChildren(text);
  progress.hidden = false;
}

async function main(): Promise<void> {
  applyMessages(document, ja);
  document.documentElement.classList.remove('loading');
  for (const ref of UNWIRED) {
    element(ref, HTMLElement).hidden = true;
  }
  const sticky = element('sticky-disclaimer', HTMLElement);
  watchDisclaimer(element('footer-disclaimer', HTMLElement), sticky);
  reserveSpace(sticky, space => {
    document.documentElement.style.setProperty('--sticky-space', `${space}px`);
  });
  showLegend(element('legend', HTMLElement), CLASS_LABELS[currentLanguage()]);
  const equationCheck = element('show-equation', HTMLInputElement).closest(
    'label',
  );
  if (equationCheck !== null) {
    equationCheck.hidden = false;
  }
  const maps: Record<Method, MapLibreMap> = {
    model: createMap(element('map-model', HTMLElement)),
    equation: createMap(element('map-equation', HTMLElement)),
    observed: createMap(element('map-observed', HTMLElement)),
  };
  const group = syncMaps(Object.values(maps));
  for (const map of Object.values(maps)) {
    addAttribution(map, () => ja.baseMapAttribution, '#sources');
  }
  const mapsReady = Promise.all(
    Object.values(maps).map(map => whenLoaded(map)),
  ).then(() => {});
  let page: Page | null = null;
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
    showFailure(ja.noData);
    return;
  }
  page = new Page(await loadData(index), maps, group, mapsReady);
  await page.start();
}

main().catch((error: unknown) => {
  // The page is still hidden when the failure comes before the messages.
  document.documentElement.classList.remove('loading');
  showFailure(ja.loadFailed(errorMessage(error)));
});
