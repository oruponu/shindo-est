// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview The state the page is drawn from. Each change redraws the page
 * from this state once the maps have loaded.
 */

import {
  Classes,
  Comparison,
  MethodClasses,
  ScenarioCount,
  compareMethods,
  scenarioCount,
} from './compare';
import {EquationResult, toMethodClasses} from './equation';
import {PredictionColumns} from './export';
import {Language} from './i18n';
import {STATUS_OK} from './intensity';
import type {Method, ModelMethod, PredictedMethod} from './layout';
import {Messages} from './messages';
import {Mode, Panels} from './panels';
import {Hypocenter, Quake} from './quake';
import {SiteSet} from './sites';

/** The quake the page opens on when the data has it. */
export const INITIAL_QUAKE_ID = '20260728162715';

/** Returns the quake the page opens on: the initial one, or else the first. */
export function initialQuake(quakes: readonly Quake[]): Quake {
  const quake =
    quakes.find(candidate => candidate.id === INITIAL_QUAKE_ID) ?? quakes[0];
  if (quake === undefined) {
    throw new Error('there is no quake to show');
  }
  return quake;
}

/** The state that the page is drawn from. */
export interface PageView {
  /**
   * The past quake chosen last, which a scenario keeps for the step buttons.
   */
  quake: Quake;
  mode: Mode;
  /** The hypocenter predicted for: the quake's own, or a scenario's. */
  hypocenter: Hypocenter;
  /** The map a phone shows, one at a time. */
  shownMap: Method;
  /** The number of the chosen station, or null. */
  station: string | null;
  language: Language;
  /** Whether the equation's map and row are shown where it was computed. */
  showEquation: boolean;
  /** The magnitude offset the model predicts with; the equation takes none. */
  offset: number;
}

/** Keeps what the page shows and redraws it when that changes. */
export class PageState {
  private view: PageView;
  /** The state last drawn in full, or null before the first draw. */
  private drawn: PageView | null = null;
  private generation = 0;

  /**
   * @param shownMap The map a phone shows first.
   * @param mapsReady Resolves when the maps can be drawn on.
   * @param draw Draws the whole page from the state.
   * @param fail Shows why a draw failed. The state then goes back to the last
   *     state drawn, which the page still shows.
   */
  constructor(
    quake: Quake,
    language: Language,
    shownMap: Method,
    private readonly mapsReady: Promise<void>,
    private readonly draw: (view: Readonly<PageView>) => void,
    private readonly fail: (error: unknown) => void,
  ) {
    this.view = {
      quake,
      mode: 'past',
      hypocenter: quake.hypocenter,
      shownMap,
      station: null,
      language,
      showEquation: true,
      offset: 0,
    };
  }

  /** Returns the state the page is drawn from. */
  currentView(): Readonly<PageView> {
    return this.view;
  }

  /** Chooses a past quake as recorded, without a chosen station. */
  select(quake: Quake): Promise<void> {
    this.view = {
      ...this.view,
      quake,
      mode: 'past',
      hypocenter: quake.hypocenter,
      station: null,
    };
    return this.render();
  }

  /** Predicts a hypocenter entered by hand, without a chosen station. */
  enterScenario(hypocenter: Hypocenter): Promise<void> {
    this.view = {...this.view, mode: 'scenario', hypocenter, station: null};
    return this.render();
  }

  /** Shows one map on a phone. */
  showMap(method: Method): Promise<void> {
    this.view = {...this.view, shownMap: method};
    return this.render();
  }

  /** Shows or hides the equation's map, tab, and row. */
  setShowEquation(show: boolean): Promise<void> {
    this.view = {...this.view, showEquation: show};
    return this.render();
  }

  /**
   * Shows the page in a language. The rest of the state stays, so the maps
   * keep their view.
   */
  setLanguage(language: Language): Promise<void> {
    this.view = {...this.view, language};
    return this.render();
  }

  /** Sets the magnitude offset the model predicts with. */
  setOffset(offset: number): Promise<void> {
    this.view = {...this.view, offset};
    return this.render();
  }

  /** Chooses a station, or none for null. */
  selectStation(station: string | null): Promise<void> {
    this.view = {...this.view, station};
    return this.render();
  }

  /**
   * Draws the page from the state once the maps have loaded. When the state
   * changes again before then, only the last state is drawn. A draw that
   * fails is passed to fail, so the returned promise does not reject.
   */
  async render(): Promise<void> {
    this.generation += 1;
    const generation = this.generation;
    await this.mapsReady;
    if (generation !== this.generation) {
      return;
    }
    try {
      this.draw(this.view);
      this.drawn = this.view;
    } catch (error) {
      // The language stays, since the rest of the page has switched already.
      if (this.drawn !== null) {
        this.view = {...this.drawn, language: this.view.language};
      }
      this.fail(error);
    }
  }
}

/** What each method predicts at the stations predicted for. */
export interface Prediction {
  sites: SiteSet;
  models: ReadonlyMap<ModelMethod, PredictionColumns>;
  /** The equation's result, or null where it was not computed. */
  equation: EquationResult | null;
}

/** The shown models' classes, and the equation's whenever it was computed. */
export function comparedClasses(
  prediction: Prediction,
  panels: Panels,
): Classes {
  const classes = new Map<PredictedMethod, MethodClasses>();
  for (const method of panels.rows) {
    if (method === 'equation') {
      continue;
    }
    const columns = prediction.models.get(method);
    if (columns !== undefined) {
      classes.set(method, columns);
    }
  }
  if (prediction.equation !== null) {
    classes.set('equation', toMethodClasses(prediction.equation));
  }
  return classes;
}

/** What the page shows below the maps for a state. */
export interface Results {
  /** The comparison with the record, or null unless the mode compares. */
  comparison: Comparison | null;
  /** The counts of each method computed. */
  counts: ReadonlyMap<PredictedMethod, ScenarioCount>;
  /**
   * The stations the equation is scored or counted on, and how many of them
   * are within the data it was fitted to, or null where it was not computed.
   */
  equationRange: {stations: number; withinRange: number} | null;
}

/**
 * Returns what the page shows for a state. The equation enters the
 * comparison whenever it was computed, so that hiding it changes neither the
 * compared stations nor the models' scores.
 */
export function pageResults(
  view: Readonly<PageView>,
  prediction: Prediction,
  panels: Panels,
): Results {
  const classes = comparedClasses(prediction, panels);
  return {
    comparison:
      panels.scoring === 'comparison'
        ? compareMethods(view.quake, prediction.sites, classes)
        : null,
    counts: new Map(
      Array.from(classes, ([method, each]) => [method, scenarioCount(each)]),
    ),
    equationRange: equationRange(view, prediction, classes),
  };
}

/**
 * Counts the stations within the equation's range: of the compared stations
 * for a past quake as recorded, else of every station it was computed for.
 */
function equationRange(
  view: Readonly<PageView>,
  prediction: Prediction,
  classes: Classes,
): Results['equationRange'] {
  const {sites, equation} = prediction;
  if (equation === null) {
    return null;
  }
  const observations = view.quake.observations;
  let stations = 0;
  let withinRange = 0;
  sites.stations.forEach((station, index) => {
    const counted =
      equation.intensityClass[index] >= 0 &&
      (view.mode !== 'past' ||
        (observations.has(station.number) &&
          [...classes.values()].every(
            each =>
              each.status[index] === STATUS_OK &&
              each.intensityClass[index] >= 0,
          )));
    if (counted) {
      stations += 1;
      withinRange += equation.withinRange[index];
    }
  });
  return {stations, withinRange};
}

/**
 * Returns why the equation is missing from the maps, when the layout has it
 * but it was not computed, or else null.
 */
export function equationNote(
  layout: readonly Method[],
  computed: boolean,
  messages: Messages,
): string | null {
  return layout.includes('equation') && !computed
    ? messages.equationSkippedDeep
    : null;
}
