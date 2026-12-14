// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {EquationResult} from './equation';
import {STATUS_OK} from './intensity';
import {ja} from './locales/ja';
import {
  INITIAL_QUAKE_ID,
  PageState,
  PageView,
  Prediction,
  equationNote,
  initialQuake,
  pageResults,
} from './page';
import {Quake} from './quake';

/** Returns a quake with an ID, a depth, and observed classes. */
function quake(
  id: string,
  depth = 10,
  observed: Record<string, number> = {},
): Quake {
  return {
    id,
    originTime: '2026-01-01T12:00:00.0+09:00',
    epicenterName: id,
    hypocenter: {latitude: 35, longitude: 140, depth, magnitude: 6},
    source: 'Test',
    operating: Object.keys(observed),
    observations: new Map(Object.entries(observed)),
    unmatchedStations: 0,
    unknownClasses: 0,
  };
}

/**
 * Returns a prediction at three stations, 7654301 to 7654303: the model's
 * classes, and the equation's classes and range flags, or no equation.
 */
function prediction(
  model: number[],
  equation: {classes: number[]; withinRange: number[]} | null,
): Prediction {
  const numbers = ['7654301', '7654302', '7654303'];
  const result: EquationResult | null =
    equation === null
      ? null
      : {
          intensityClass: Int32Array.from(equation.classes),
          instrumental: Float64Array.from(equation.classes),
          withinRange: Uint8Array.from(equation.withinRange),
        };
  return {
    sites: {
      stations: numbers.map(number => ({
        number,
        name: number,
        latitude: 35,
        longitude: 140,
        inOperation: true,
      })),
      latitude: new Float64Array(3).fill(35),
      longitude: new Float64Array(3).fill(140),
      arv: new Float64Array(3).fill(1),
      withoutArv: 0,
      withoutPosition: 0,
    },
    model: {
      status: new Int32Array(3).fill(STATUS_OK),
      intensityClass: Int32Array.from(model),
    },
    equation: result,
  };
}

/** Returns a state that records each view it draws. */
function recordingState(first: Quake, drawn: PageView[]): PageState {
  return new PageState(
    first,
    'ja',
    Promise.resolve(),
    view => {
      drawn.push(view);
    },
    unexpected,
  );
}

describe('initialQuake', () => {
  it('chooses the initial quake', () => {
    const quakes = [quake('20260420165258'), quake(INITIAL_QUAKE_ID)];
    expect(initialQuake(quakes).id).toBe(INITIAL_QUAKE_ID);
  });

  it('chooses the first quake when the initial one is missing', () => {
    const quakes = [quake('20260420165258'), quake('20250101000000')];
    expect(initialQuake(quakes).id).toBe('20260420165258');
  });
});

/** Fails a test on a draw that was expected to succeed. */
function unexpected(error: unknown): never {
  throw error;
}

describe('PageState', () => {
  it('selecting before maps load draws the last choice', async () => {
    let mapsLoaded = () => {};
    const mapsReady = new Promise<void>(resolve => {
      mapsLoaded = resolve;
    });
    const drawn: PageView[] = [];
    const state = new PageState(
      quake('a'),
      'ja',
      mapsReady,
      view => {
        drawn.push(view);
      },
      unexpected,
    );
    const first = state.select(quake('b'));
    const second = state.select(quake('c'));
    mapsLoaded();
    await Promise.all([first, second]);
    expect(drawn.map(view => view.quake.id)).toEqual(['c']);
  });

  it('starts a new selection as a past quake with no station', async () => {
    const drawn: PageView[] = [];
    const state = new PageState(
      quake('a'),
      'ja',
      Promise.resolve(),
      view => {
        drawn.push(view);
      },
      unexpected,
    );
    await state.selectStation('1000000');
    await state.select(quake('b'));
    expect(drawn.at(-1)).toEqual({
      quake: quake('b'),
      mode: 'past',
      shownMap: 'model',
      station: null,
      language: 'ja',
      showEquation: true,
    });
  });

  it('keeps the shown map across selections', async () => {
    const drawn: PageView[] = [];
    const state = new PageState(
      quake('a'),
      'ja',
      Promise.resolve(),
      view => {
        drawn.push(view);
      },
      unexpected,
    );
    await state.showMap('observed');
    await state.select(quake('b'));
    expect(drawn.at(-1)?.shownMap).toBe('observed');
  });

  it('goes back to the last quake drawn when a draw fails', async () => {
    const errors: unknown[] = [];
    const state = new PageState(
      quake('a'),
      'ja',
      Promise.resolve(),
      view => {
        if (view.quake.id === 'b') {
          throw new Error('no prediction');
        }
      },
      error => {
        errors.push(error);
      },
    );
    await state.render();
    await state.select(quake('b'));
    expect(errors).toEqual([new Error('no prediction')]);
    expect(state.currentView().quake.id).toBe('a');
  });

  it('reports a failed first draw', async () => {
    const errors: unknown[] = [];
    const state = new PageState(
      quake('a'),
      'ja',
      Promise.resolve(),
      () => {
        throw new Error('no maps');
      },
      error => {
        errors.push(error);
      },
    );
    await state.render();
    expect(errors).toEqual([new Error('no maps')]);
    expect(state.currentView().quake.id).toBe('a');
  });
});

describe('pageResults', () => {
  it('leaves out the equation for a quake deeper than 150 km', async () => {
    const drawn: PageView[] = [];
    const state = recordingState(quake('a'), drawn);
    await state.select(quake('deep', 363, {'7654301': 1}));
    const results = pageResults(drawn[0], prediction([1, 0, 0], null));
    expect(results.panels.maps).toEqual(['model', 'observed']);
    expect(results.panels.equationToggle).toBe('disabled');
    expect(equationNote(results.panels, ja)).toBe(ja.equationSkippedDeep);
    expect(results.comparison.equation).toBeNull();
    expect(results.counts.equation).toBeNull();
    expect(results.equationRange).toBeNull();
  });

  it('shows three maps and no note for a shallow quake', async () => {
    const drawn: PageView[] = [];
    const state = recordingState(quake('a'), drawn);
    await state.render();
    const results = pageResults(
      drawn[0],
      prediction([1, 1, 1], {classes: [1, 1, 1], withinRange: [1, 1, 1]}),
    );
    expect(results.panels.maps).toEqual(['model', 'equation', 'observed']);
    expect(results.panels.equationToggle).toBe('on');
    expect(equationNote(results.panels, ja)).toBeNull();
  });

  it('keeps the stations and the model score when the equation is hidden', async () => {
    const drawn: PageView[] = [];
    const observed = {'7654301': 2, '7654302': 1, '7654303': 3};
    const state = recordingState(quake('a', /* depth= */ 40, observed), drawn);
    const equation = {classes: [2, -1, 3], withinRange: [1, 0, 0]};
    await state.render();
    await state.setShowEquation(false);
    const [shown, hidden] = drawn.map(view =>
      pageResults(view, prediction([2, 0, 1], equation)),
    );
    expect(hidden.panels.maps).toEqual(['model', 'observed']);
    expect(hidden.panels.rows).toEqual(['model']);
    expect(hidden.panels.equationToggle).toBe('off');
    expect(shown.panels.rows).toEqual(['model', 'equation']);
    expect(hidden.comparison.compared).toBe(2);
    expect(shown.comparison.compared).toBe(2);
    expect(hidden.comparison.model).toEqual(shown.comparison.model);
    expect(hidden.comparison.model.sameClass).toBe(0.5);
  });

  it('counts the compared stations within the range of the equation', async () => {
    const drawn: PageView[] = [];
    const observed = {'7654301': 2, '7654302': 1};
    const state = recordingState(quake('a', /* depth= */ 40, observed), drawn);
    await state.render();
    const results = pageResults(
      drawn[0],
      prediction([2, 1, 1], {classes: [2, 1, 1], withinRange: [1, 0, 1]}),
    );
    expect(results.equationRange).toEqual({stations: 2, withinRange: 1});
  });

  it('keeps the equation check across selections', async () => {
    const drawn: PageView[] = [];
    const state = recordingState(quake('a'), drawn);
    await state.setShowEquation(false);
    await state.select(quake('b'));
    expect(drawn.at(-1)?.showEquation).toBe(false);
  });
});
