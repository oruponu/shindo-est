// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {EquationResult} from './equation';
import {PredictionColumns} from './export';
import {STATUS_OK, STATUS_OUT_OF_SCOPE} from './intensity';
import {Method, choicesFor, mapsOf} from './layout';
import {ja} from './locales/ja';
import {
  INITIAL_QUAKE_ID,
  PageState,
  PageView,
  Prediction,
  comparedClasses,
  equationNote,
  initialQuake,
  pageResults,
} from './page';
import {Panels, panelsFor} from './panels';
import {Hypocenter, Quake} from './quake';

const LAYOUT: readonly Method[] = ['observed', 'model:a', 'equation'];

/**
 * Returns what the page shows of a layout for a view, by default with the
 * equation as the view's check box has it.
 */
function shownPanels(
  view: Readonly<PageView>,
  layout = LAYOUT.filter(method => method !== 'equation' || view.showEquation),
): Panels {
  const choices = choicesFor(layout, view.mode, view.hypocenter.depth);
  return panelsFor(view.mode, mapsOf(layout, choices));
}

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

function columns(intensityClass: number[]): PredictionColumns {
  const count = intensityClass.length;
  return {
    status: new Int32Array(count).fill(STATUS_OK),
    intensityClass: Int32Array.from(intensityClass),
    instrumental: new Float64Array(count),
    probability: new Float64Array(count),
    regression: new Float64Array(count),
  };
}

/**
 * Returns a prediction at three stations, 7654301 to 7654303: the classes of
 * the model a, and the equation's classes and range flags, or no equation.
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
    models: new Map([['model:a', columns(model)]]),
    equation: result,
  };
}

/** Returns a state that records each view it draws. */
function recordingState(first: Quake, drawn: PageView[]): PageState {
  return new PageState(
    first,
    'ja',
    'model:a',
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
  it('opens on the map given', () => {
    const state = new PageState(
      quake('a'),
      'ja',
      'model:b',
      Promise.resolve(),
      () => {},
      unexpected,
    );
    expect(state.currentView().shownMap).toBe('model:b');
  });

  it('selecting before maps load draws the last choice', async () => {
    let mapsLoaded = () => {};
    const mapsReady = new Promise<void>(resolve => {
      mapsLoaded = resolve;
    });
    const drawn: PageView[] = [];
    const state = new PageState(
      quake('a'),
      'ja',
      'model:a',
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
    const state = recordingState(quake('a'), drawn);
    await state.selectStation('1000000');
    await state.select(quake('b'));
    expect(drawn.at(-1)).toEqual({
      quake: quake('b'),
      mode: 'past',
      hypocenter: quake('b').hypocenter,
      shownMap: 'model:a',
      station: null,
      language: 'ja',
      showEquation: true,
      offset: 0,
    });
  });

  it('keeps the offset across selections and scenarios', async () => {
    const drawn: PageView[] = [];
    const state = recordingState(quake('a'), drawn);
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
    const state = recordingState(quake('a'), drawn);
    await state.showMap('observed');
    await state.select(quake('b'));
    expect(drawn.at(-1)?.shownMap).toBe('observed');
  });

  it('goes back to the last quake drawn when a draw fails', async () => {
    const errors: unknown[] = [];
    const state = new PageState(
      quake('a'),
      'ja',
      'model:a',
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
      'model:a',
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
      'model:a',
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

describe('comparedClasses', () => {
  const three: Prediction = {
    ...prediction([1, 1, 1], {classes: [2, -1, 2], withinRange: [1, 0, 1]}),
    models: new Map([
      ['model:a', columns([1, 1, 1])],
      ['model:b', columns([3, 3, 3])],
      ['model:c', columns([4, 4, 4])],
    ]),
  };

  it('takes the shown models in the order of the rows', () => {
    const panels = panelsFor('past', ['observed', 'model:b', 'model:a']);
    const classes = comparedClasses(three, panels);
    expect([...classes.keys()]).toEqual(['model:b', 'model:a', 'equation']);
    expect([...classes.get('model:b')!.intensityClass]).toEqual([3, 3, 3]);
  });

  it('takes a computed equation whether or not it is shown', () => {
    const hidden = comparedClasses(three, panelsFor('past', ['observed']));
    expect([...hidden.keys()]).toEqual(['equation']);
    const shown = comparedClasses(
      three,
      panelsFor('past', ['equation', 'model:a']),
    );
    expect([...shown.keys()]).toEqual(['model:a', 'equation']);
  });

  it('has no equation where it was not computed', () => {
    const deep = prediction([1, 1, 1], null);
    const panels = panelsFor('past', ['observed', 'model:a']);
    expect([...comparedClasses(deep, panels).keys()]).toEqual(['model:a']);
  });
});

describe('pageResults', () => {
  it('leaves out the equation for a quake deeper than 150 km', async () => {
    const drawn: PageView[] = [];
    const state = recordingState(quake('a'), drawn);
    await state.select(quake('deep', /* depth= */ 363, {'7654301': 1}));
    const panels = shownPanels(drawn[0]);
    const results = pageResults(drawn[0], prediction([1, 0, 0], null), panels);
    expect(panels.maps).toEqual(['observed', 'model:a']);
    expect(equationNote(LAYOUT, /* computed= */ false, ja)).toBe(
      ja.equationSkippedDeep,
    );
    expect(results.comparison).not.toBeNull();
    expect(results.comparison?.scores.has('equation')).toBe(false);
    expect(results.counts.has('equation')).toBe(false);
    expect(results.equationRange).toBeNull();
  });

  it('shows three maps and no note for a shallow quake', async () => {
    const drawn: PageView[] = [];
    const state = recordingState(quake('a'), drawn);
    await state.render();
    expect(shownPanels(drawn[0]).maps).toEqual([
      'observed',
      'model:a',
      'equation',
    ]);
    expect(equationNote(LAYOUT, /* computed= */ true, ja)).toBeNull();
  });

  it('keeps the stations and the model score when the equation is hidden', async () => {
    const drawn: PageView[] = [];
    const observed = {'7654301': 2, '7654302': 1, '7654303': 3};
    const state = recordingState(quake('a', /* depth= */ 40, observed), drawn);
    const equation = {classes: [2, -1, 3], withinRange: [1, 0, 0]};
    await state.render();
    await state.setShowEquation(false);
    const panels = drawn.map(view => shownPanels(view));
    const [shown, hidden] = drawn.map(
      (view, index) =>
        pageResults(view, prediction([2, 0, 1], equation), panels[index])
          .comparison,
    );
    expect(panels[1].maps).toEqual(['observed', 'model:a']);
    expect(panels[1].rows).toEqual(['model:a']);
    expect(panels[0].rows).toEqual(['model:a', 'equation']);
    expect(hidden?.compared).toBe(2);
    expect(shown?.compared).toBe(2);
    expect(hidden?.scores.get('model:a')).toEqual(shown?.scores.get('model:a'));
    expect(hidden?.scores.get('model:a')?.sameClass).toBe(0.5);
  });

  it('scores the hidden equation alone when only the record is shown', async () => {
    const drawn: PageView[] = [];
    const observed = {'7654301': 2, '7654302': 1, '7654303': 3};
    const state = recordingState(quake('a', /* depth= */ 40, observed), drawn);
    await state.render();
    const panels = shownPanels(drawn[0], ['observed']);
    const results = pageResults(
      drawn[0],
      prediction([2, 0, 1], {classes: [2, -1, 3], withinRange: [1, 0, 0]}),
      panels,
    );
    expect(panels.rows).toEqual([]);
    expect(results.comparison?.compared).toBe(2);
    expect([...results.comparison!.scores.keys()]).toEqual(['equation']);
    expect([...results.counts.keys()]).toEqual(['equation']);
    expect(results.equationRange).toEqual({stations: 2, withinRange: 1});
  });

  it('counts the compared stations within the range of the equation', async () => {
    const drawn: PageView[] = [];
    const observed = {'7654301': 2, '7654302': 1};
    const state = recordingState(quake('a', /* depth= */ 40, observed), drawn);
    await state.render();
    const results = pageResults(
      drawn[0],
      prediction([2, 1, 1], {classes: [2, 1, 1], withinRange: [1, 0, 1]}),
      shownPanels(drawn[0]),
    );
    expect(results.equationRange).toEqual({stations: 2, withinRange: 1});
  });

  it('counts every computed station of an entered hypocenter', async () => {
    const drawn: PageView[] = [];
    // The record lacks 7654303, and the model has no class at 7654302.
    const observed = {'7654301': 2, '7654302': 1};
    const past = quake('a', /* depth= */ 40, observed);
    const state = recordingState(past, drawn);
    await state.enterScenario(past.hypocenter);
    const model = columns([2, -1, 1]);
    model.status[1] = STATUS_OUT_OF_SCOPE;
    const predicted: Prediction = {
      ...prediction([2, 1, 1], {classes: [2, 1, 1], withinRange: [1, 1, 0]}),
      models: new Map([['model:a', model]]),
    };
    const results = pageResults(drawn[0], predicted, shownPanels(drawn[0]));
    expect(results.equationRange).toEqual({stations: 3, withinRange: 2});
  });

  it('counts within the range only where every shown model has a class', async () => {
    const drawn: PageView[] = [];
    const observed = {'7654301': 2, '7654302': 1, '7654303': 3};
    const state = recordingState(quake('a', /* depth= */ 40, observed), drawn);
    await state.render();
    const other = columns([1, -1, 1]);
    other.status[1] = STATUS_OUT_OF_SCOPE;
    const predicted: Prediction = {
      ...prediction([2, 1, 1], {classes: [2, 1, -1], withinRange: [1, 1, 0]}),
      models: new Map([
        ['model:a', columns([2, 1, 1])],
        ['model:b', other],
      ]),
    };
    const range = (maps: Method[]) =>
      pageResults(drawn[0], predicted, shownPanels(drawn[0], maps))
        .equationRange;
    expect(range(['observed', 'model:a', 'model:b'])).toEqual({
      stations: 1,
      withinRange: 1,
    });
    expect(range(['observed', 'model:a'])).toEqual({
      stations: 2,
      withinRange: 2,
    });
  });

  it('keeps the equation check across selections', async () => {
    const drawn: PageView[] = [];
    const state = recordingState(quake('a'), drawn);
    await state.setShowEquation(false);
    await state.select(quake('b'));
    expect(drawn.at(-1)?.showEquation).toBe(false);
  });
});

describe('equationNote', () => {
  it('says why the equation of the layout was not computed', () => {
    expect(equationNote(LAYOUT, /* computed= */ false, ja)).toBe(
      ja.equationSkippedDeep,
    );
  });

  it('says nothing when the equation was computed', () => {
    expect(equationNote(LAYOUT, /* computed= */ true, ja)).toBeNull();
  });

  it('says nothing when the layout lacks the equation', () => {
    expect(
      equationNote(['observed', 'model:a'], /* computed= */ false, ja),
    ).toBeNull();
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
    const panels = shownPanels(view);
    const results = pageResults(
      view,
      prediction([2, 1, 3], {classes: [2, 1, 2], withinRange: [1, 1, 1]}),
      panels,
    );
    expect(panels.maps).toEqual(['model:a', 'equation']);
    expect(panels.scoring).toBe('count');
    expect(results.comparison).toBeNull();
    expect(results.counts.get('model:a')).toEqual({
      predicted: 3,
      felt: 3,
      strong: 0,
      maxClass: 3,
    });
    expect(results.counts.get('equation')?.felt).toBe(3);
  });

  it('computes the equation for a scenario down to 150 km', async () => {
    const drawn: PageView[] = [];
    const past = quake('a', /* depth= */ 16, observed);
    const state = recordingState(past, drawn);
    await state.enterScenario({...past.hypocenter, depth: 150});
    await state.enterScenario({...past.hypocenter, depth: 151});
    const [at150, at151] = drawn.map(view => shownPanels(view));
    expect(at150.maps).toEqual(['model:a', 'equation']);
    expect(at151.maps).toEqual(['model:a']);
    expect(at151.tabs).toBe(false);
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
