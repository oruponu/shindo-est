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
import {
  LayoutEdit,
  Method,
  ModelMethod,
  PredictedMethod,
  applyEdit,
  choicesFor,
  modelId,
  modelMethod,
} from './layout';
import {Messages} from './messages';
import {ModelLoadError} from './models';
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
  /** The methods chosen for the maps, those that cannot be shown included. */
  layout: readonly Method[];
  /** The offset of the models' instrumental intensity, not of the equation. */
  offset: number;
}

/** Keeps what the page shows and redraws it when that changes. */
export class PageState {
  private view: PageView;
  /** The state last drawn in full from the data in use, or null for none. */
  private drawn: PageView | null = null;
  /** The models that failed before a first draw, told of after it. */
  private untold: ModelLoadError | null = null;
  private generation = 0;

  /**
   * @param layout The maps the page opens with. A phone opens on the first
   *     model of them, or else on the first map.
   * @param ready Resolves when a state can be drawn: the maps and the models
   *     that it shows are loaded.
   * @param draw Draws the whole page from the state.
   * @param fail Shows why a state could not be drawn. The state has then gone
   *     back to the last one drawn from the data in use, if any.
   */
  constructor(
    quake: Quake,
    language: Language,
    layout: readonly Method[],
    private readonly ready: (view: Readonly<PageView>) => Promise<void>,
    private readonly draw: (view: Readonly<PageView>) => void,
    private readonly fail: (error: unknown) => void,
  ) {
    this.view = {
      quake,
      mode: 'past',
      hypocenter: quake.hypocenter,
      shownMap: layout.find(method => modelId(method) !== null) ?? layout[0],
      station: null,
      language,
      layout,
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

  /**
   * Edits the layout that was drawn last, whose maps the positions count. So
   * an edit that still waits for a model gives way to the next one.
   * @param choices The methods that the view drawn can show.
   */
  editLayout(edit: LayoutEdit, choices: readonly Method[]): Promise<void> {
    const {layout, shown} = applyEdit(
      (this.drawn ?? this.view).layout,
      edit,
      choices,
    );
    this.view = {...this.view, layout, shownMap: shown};
    return this.render();
  }

  /**
   * Lets the page open anew with the next state, since its data has changed. A
   * state drawn from the old data is none to go back to.
   */
  reopen(): void {
    this.drawn = null;
  }

  setLayout(layout: readonly Method[]): Promise<void> {
    this.view = {...this.view, layout};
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

  /** Sets the offset added to the instrumental intensity of every model. */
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
   * Draws the page from the state once it is ready. When the state changes
   * again before then, only the last state is drawn, and an earlier one that
   * fails is not told of. A failure is passed to fail, so the returned promise
   * does not reject.
   */
  async render(): Promise<void> {
    this.generation += 1;
    const generation = this.generation;
    try {
      await this.ready(this.view);
    } catch (error) {
      if (generation === this.generation) {
        await this.recover(error);
      }
      return;
    }
    if (generation !== this.generation) {
      return;
    }
    try {
      this.draw(this.view);
      this.drawn = this.view;
    } catch (error) {
      this.goBack();
      this.fail(error);
      return;
    }
    if (this.untold !== null) {
      const failure = this.untold;
      this.untold = null;
      this.fail(failure);
    }
  }

  /**
   * Goes on after a state was not ready: from the last state drawn, or before
   * a first draw without the models that failed.
   */
  private async recover(error: unknown): Promise<void> {
    if (this.drawn === null) {
      if (error instanceof ModelLoadError) {
        await this.openWithout(error);
      } else {
        this.fail(error);
      }
      return;
    }
    this.goBack();
    try {
      // The page may have changed since: its language, or an offset button
      // that shows what was asked for.
      this.draw(this.view);
      this.drawn = this.view;
    } catch {
      // The failure that led here is the one to tell of.
    }
    this.fail(error);
  }

  private goBack(): void {
    // The language stays, since the rest of the page has switched already.
    if (this.drawn !== null) {
      this.view = {...this.drawn, language: this.view.language};
    }
  }

  /**
   * Opens the page without the models that failed. When nothing left can be
   * shown, or when the model that failed stood in for a layout without one, it
   * opens on the record of the quake, which needs no model.
   */
  private openWithout(error: ModelLoadError): Promise<void> {
    this.untold = new ModelLoadError([
      ...(this.untold?.failed ?? []),
      ...error.failed,
    ]);
    const {quake, mode, hypocenter, layout} = this.view;
    const failed: Method[] = error.failed.map(({entry}) =>
      modelMethod(entry.id),
    );
    const left = layout.filter(method => !failed.includes(method));
    this.view =
      left.length < layout.length &&
      choicesFor(left, mode, hypocenter.depth).length > 0
        ? {...this.view, layout: left}
        : {
            ...this.view,
            mode: 'past',
            hypocenter: quake.hypocenter,
            layout: ['observed'],
          };
    return this.render();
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
