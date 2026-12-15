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
import {Hypocenter, Quake} from './quake';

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
    epicenterNameEn: null,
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
      hypocenter: quake('b').hypocenter,
      shownMap: 'model',
      station: null,
      language: 'ja',
      showEquation: true,
      offset: 0,
    });
  });

  it('keeps the offset across selections and scenarios', async () => {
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
    await state.setOffset(0.2);
    expect(drawn.at(-1)?.offset).toBe(0.2);
    expect(drawn.at(-1)?.quake.id).toBe('a');
    await state.select(quake('b'));
    expect(drawn.at(-1)?.offset).toBe(0.2);
    await state.enterScenario(quake('a').hypocenter);
    expect(drawn.at(-1)?.offset).toBe(0.2);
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

  it('keeps the new language when a draw in it fails', async () => {
    const languages: string[] = [];
    let failing = false;
    const state = new PageState(
      quake('a'),
      'ja',
      Promise.resolve(),
      view => {
        if (failing) {
          throw new Error('no maps');
        }
        languages.push(view.language);
      },
      () => {},
    );
    await state.render();
    failing = true;
    await state.setLanguage('en');
    failing = false;
    await state.select(quake('b'));
    expect(languages).toEqual(['ja', 'en']);
    expect(state.currentView().language).toBe('en');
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
    await state.select(quake('deep', /* depth= */ 363, {'7654301': 1}));
    const results = pageResults(drawn[0], prediction([1, 0, 0], null));
    expect(results.panels.maps).toEqual(['observed', 'model']);
    expect(results.panels.equationToggle).toBe('disabled');
    expect(equationNote(results.panels, ja)).toBe(ja.equationSkippedDeep);
    expect(results.comparison).not.toBeNull();
    expect(results.comparison?.equation).toBeNull();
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
    expect(results.panels.maps).toEqual(['observed', 'model', 'equation']);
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
    expect(hidden.panels.maps).toEqual(['observed', 'model']);
    expect(hidden.panels.rows).toEqual(['model']);
    expect(hidden.panels.equationToggle).toBe('off');
    expect(shown.panels.rows).toEqual(['model', 'equation']);
    expect(hidden.comparison?.compared).toBe(2);
    expect(shown.comparison?.compared).toBe(2);
    expect(hidden.comparison?.model).toEqual(shown.comparison?.model);
    expect(hidden.comparison?.model.sameClass).toBe(0.5);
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

describe('changing the language', () => {
  it('rerender keeps the selection', async () => {
    const drawn: PageView[] = [];
    const state = recordingState(quake('a'), drawn);
    await state.select(quake('b', /* depth= */ 40));
    await state.selectStation('7654301');
    await state.showMap('equation');
    const before = drawn.at(-1);
    await state.setLanguage('en');
    const after = drawn.at(-1);
    expect(after?.language).toBe('en');
    expect(after).toEqual({...before, language: 'en'});
    // The page fits the maps again only for another quake, mode, or
    // hypocenter, so the same objects keep the camera where it is.
    expect(after?.quake).toBe(before?.quake);
    expect(after?.hypocenter).toBe(before?.hypocenter);
  });

  it('keeps an entered hypocenter', async () => {
    const drawn: PageView[] = [];
    const state = recordingState(quake('a'), drawn);
    await state.enterScenario({
      latitude: 35,
      longitude: 139.5,
      depth: 30,
      magnitude: 7,
    });
    const before = drawn.at(-1);
    await state.setLanguage('en');
    expect(drawn.at(-1)?.mode).toBe('scenario');
    expect(drawn.at(-1)?.hypocenter).toBe(before?.hypocenter);
  });
});

describe('entering a hypocenter', () => {
  const observed = {'7654301': 2, '7654302': 1, '7654303': 3};
  /** The hypocenter of the scenario in the prototype. */
  const entered: Hypocenter = {
    latitude: 35,
    longitude: 139.5,
    depth: 30,
    magnitude: 7,
  };

  it('predicts a hypocenter entered by hand without comparing', async () => {
    const drawn: PageView[] = [];
    const state = recordingState(quake('a', /* depth= */ 16, observed), drawn);
    await state.enterScenario(entered);
    const [view] = drawn;
    expect(view.mode).toBe('scenario');
    expect(view.hypocenter).toEqual(entered);
    const results = pageResults(
      view,
      prediction([2, 1, 3], {classes: [2, 1, 2], withinRange: [1, 1, 1]}),
    );
    expect(results.panels.maps).toEqual(['model', 'equation']);
    expect(results.panels.scoring).toBe('count');
    expect(results.comparison).toBeNull();
    expect(results.counts.model).toEqual({
      predicted: 3,
      felt: 3,
      strong: 0,
      maxClass: 3,
    });
    expect(results.counts.equation?.felt).toBe(3);
  });

  it('computes the equation for a scenario down to 150 km', async () => {
    const drawn: PageView[] = [];
    const past = quake('a', /* depth= */ 16, observed);
    const state = recordingState(past, drawn);
    await state.enterScenario({...past.hypocenter, depth: 150});
    await state.enterScenario({...past.hypocenter, depth: 151});
    const [at150, at151] = drawn.map(
      view =>
        pageResults(view, {
          ...prediction([2, 1, 3], null),
        }).panels,
    );
    expect(at150.maps).toEqual(['model', 'equation']);
    expect(at150.equationToggle).toBe('on');
    expect(at151.maps).toEqual(['model']);
    expect(at151.tabs).toBe(false);
    expect(at151.equationToggle).toBe('disabled');
  });

  it('starts a selection after a scenario as the quake recorded', async () => {
    const drawn: PageView[] = [];
    const state = recordingState(quake('a'), drawn);
    await state.enterScenario(entered);
    await state.select(quake('b', /* depth= */ 40));
    expect(drawn.at(-1)?.mode).toBe('past');
    expect(drawn.at(-1)?.hypocenter).toEqual(
      quake('b', /* depth= */ 40).hypocenter,
    );
  });
});
