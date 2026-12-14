// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview What the page shows: the chosen quake, the mode, the map shown
 * on a phone, the chosen station, and the language. Each change redraws the
 * page from this state once the maps have loaded.
 */

import {Language} from './i18n';
import {Method, Mode} from './panels';
import {Quake} from './quake';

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
  quake: Quake;
  mode: Mode;
  /** The map a phone shows, one at a time. */
  shownMap: Method;
  /** The number of the chosen station, or null. */
  station: string | null;
  language: Language;
}

/** Keeps what the page shows and redraws it when that changes. */
export class PageState {
  private view: PageView;
  /** The state last drawn in full, or null before the first draw. */
  private drawn: PageView | null = null;
  private generation = 0;

  /**
   * @param mapsReady Resolves when the maps can be drawn on.
   * @param draw Draws the whole page from the state.
   * @param fail Shows why a draw failed. The state then goes back to the last
   *     state drawn, which the page still shows.
   */
  constructor(
    quake: Quake,
    language: Language,
    private readonly mapsReady: Promise<void>,
    private readonly draw: (view: Readonly<PageView>) => void,
    private readonly fail: (error: unknown) => void,
  ) {
    this.view = {
      quake,
      mode: 'past',
      shownMap: 'model',
      station: null,
      language,
    };
  }

  /** Returns the state the page is drawn from. */
  currentView(): Readonly<PageView> {
    return this.view;
  }

  /** Chooses a past quake as recorded, without a chosen station. */
  select(quake: Quake): Promise<void> {
    this.view = {...this.view, quake, mode: 'past', station: null};
    return this.render();
  }

  /** Shows one map on a phone. */
  showMap(method: Method): Promise<void> {
    this.view = {...this.view, shownMap: method};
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
      if (this.drawn !== null) {
        this.view = this.drawn;
      }
      this.fail(error);
    }
  }
}
