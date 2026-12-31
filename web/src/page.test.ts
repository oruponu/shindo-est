// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {EquationResult} from './equation';
import {PredictionColumns} from './export';
import {STATUS_OK, STATUS_OUT_OF_SCOPE} from './intensity';
import {LayoutEdit, Method, applyEdit, choicesFor, mapsOf} from './layout';
import {ja} from './locales/ja';
import {ModelLoadError} from './models';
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
/** What a past quake down to 150 km can show. */
const CHOICES: readonly Method[] = [
  'observed',
  'model:a',
  'model:b',
  'equation',
];
const REMOVE_EQUATION: LayoutEdit = {kind: 'remove', position: 2};

function shownPanels(
  view: Readonly<PageView>,
  layout: readonly Method[] = view.layout,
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

/** Finds everything that a view needs loaded. */
async function loaded(): Promise<void> {}

/** Returns a state that records each view it draws. */
function recordingState(first: Quake, drawn: PageView[]): PageState {
  return new PageState(
    first,
    'ja',
    LAYOUT,
    loaded,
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
  it.each<{layout: Method[]; shown: Method}>([
    {layout: ['observed', 'equation', 'model:b', 'model:a'], shown: 'model:b'},
    {layout: ['equation', 'observed'], shown: 'equation'},
  ])('opens a phone on $shown of $layout', ({layout, shown}) => {
    const state = new PageState(
      quake('a'),
      'ja',
      layout,
      loaded,
      () => {},
      unexpected,
    );
    expect(state.currentView().shownMap).toBe(shown);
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
      LAYOUT,
      () => mapsReady,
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
      layout: LAYOUT,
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
      LAYOUT,
      loaded,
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
      LAYOUT,
      loaded,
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
      LAYOUT,
      loaded,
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

function loadFailure(...ids: string[]): ModelLoadError {
  return new ModelLoadError(
    ids.map(id => ({
      entry: {id, file: `${id}.bin`, name: {ja: id, en: id}, shown: true},
      reason: `no ${id}`,
    })),
  );
}

function summaryOf(view: Readonly<PageView>): string {
  const {layout, mode, language, offset} = view;
  return `${layout.join(' ')} (${mode}, ${language}, ${offset})`;
}

/**
 * Returns a state whose every ready waits for the test to settle it, and the
 * calls of ready, draw, and fail in their order.
 */
function heldState(first: Quake, layout: readonly Method[] = LAYOUT) {
  const calls: string[] = [];
  const waits: Array<{resolve: () => void; reject: (error: Error) => void}> =
    [];
  const state = new PageState(
    first,
    'ja',
    layout,
    view => {
      calls.push(`ready ${summaryOf(view)}`);
      return new Promise((resolve, reject) => {
        waits.push({resolve, reject});
      });
    },
    view => {
      calls.push(`draw ${summaryOf(view)}`);
    },
    error => {
      calls.push(`fail ${error instanceof Error ? error.message : ''}`);
    },
  );
  /** Settles a call of ready and lets what waits for it run. */
  const settle = async (index: number, error: Error | null = null) => {
    if (error === null) {
      waits[index].resolve();
    } else {
      waits[index].reject(error);
    }
    await new Promise(resolve => {
      setTimeout(resolve);
    });
  };
  return {state, calls, settle};
}

/** Returns a held state that has drawn its first view, and no calls yet. */
async function openedState(first: Quake, layout: readonly Method[] = LAYOUT) {
  const held = heldState(first, layout);
  const opened = held.state.render();
  await held.settle(0);
  await opened;
  held.calls.length = 0;
  return held;
}

const ADD: LayoutEdit = {kind: 'add'};

describe('editing the layout', () => {
  it('changes the layout and the shown map only', async () => {
    const drawn: PageView[] = [];
    const state = recordingState(quake('a'), drawn);
    await state.select(quake('b'));
    await state.setOffset(0.2);
    await state.selectStation('7654301');
    const before = drawn.at(-1)!;
    await state.editLayout(ADD, CHOICES);
    const edited = applyEdit(LAYOUT, ADD, CHOICES);
    expect(edited.shown).toBe('model:b');
    expect(drawn.at(-1)).toEqual({
      ...before,
      layout: edited.layout,
      shownMap: edited.shown,
    });
    expect(drawn.at(-1)?.quake).toBe(before.quake);
  });

  it('starts from the layout drawn and draws only the last edit', async () => {
    const {state, calls, settle} = await openedState(quake('a'));
    const first = state.editLayout(ADD, CHOICES);
    const second = state.editLayout(REMOVE_EQUATION, CHOICES);
    await settle(1);
    expect(calls).toEqual([
      'ready observed model:a equation model:b (past, ja, 0)',
      'ready observed model:a (past, ja, 0)',
    ]);
    await settle(2);
    await Promise.all([first, second]);
    expect(calls.slice(2)).toEqual(['draw observed model:a (past, ja, 0)']);
  });

  it('starts from the present layout before the first draw', async () => {
    const {state, calls, settle} = heldState(quake('a'));
    const first = state.editLayout(ADD, CHOICES);
    const second = state.editLayout(REMOVE_EQUATION, CHOICES);
    await settle(0);
    await settle(1);
    await Promise.all([first, second]);
    expect(calls.at(-1)).toBe('draw observed model:a model:b (past, ja, 0)');
  });

  it('sets a whole layout and keeps the rest', async () => {
    const drawn: PageView[] = [];
    const state = recordingState(quake('a'), drawn);
    await state.showMap('equation');
    const before = drawn.at(-1)!;
    await state.setLayout(['model:local', 'equation']);
    expect(drawn.at(-1)).toEqual({
      ...before,
      layout: ['model:local', 'equation'],
    });
  });
});

describe('a view that is not ready', () => {
  it('goes back to the whole view drawn last and can be asked again', async () => {
    const drawn = quake('a');
    const {state, calls, settle} = await openedState(drawn);
    const before = state.currentView();
    void state.enterScenario(quake('b').hypocenter);
    void state.setOffset(0.2);
    void state.selectStation('7654301');
    const failing = state.editLayout(ADD, CHOICES);
    calls.length = 0;
    await settle(4, loadFailure('b'));
    await failing;
    expect(calls).toEqual([
      'draw observed model:a equation (past, ja, 0)',
      'fail no b',
    ]);
    expect(state.currentView()).toEqual(before);
    expect(state.currentView().quake).toBe(drawn);
    expect(state.currentView().hypocenter).toBe(drawn.hypocenter);

    calls.length = 0;
    const again = state.editLayout(ADD, CHOICES);
    await settle(5);
    await again;
    expect(calls).toEqual([
      'ready observed model:a equation model:b (past, ja, 0)',
      'draw observed model:a equation model:b (past, ja, 0)',
    ]);
  });

  it('draws the last view again in the new language, then tells why', async () => {
    const {state, calls, settle} = await openedState(quake('a'));
    void state.editLayout(ADD, CHOICES);
    const failing = state.setLanguage('en');
    await settle(2, loadFailure('b'));
    await failing;
    expect(calls.slice(2)).toEqual([
      'draw observed model:a equation (past, en, 0)',
      'fail no b',
    ]);
  });

  it('tells why it was not ready when the last view fails to draw', async () => {
    const errors: unknown[] = [];
    let failing = false;
    const state = new PageState(
      quake('a'),
      'ja',
      LAYOUT,
      async () => {
        if (failing) {
          throw loadFailure('b');
        }
      },
      () => {
        if (failing) {
          throw new Error('no maps');
        }
      },
      error => {
        errors.push(error);
      },
    );
    await state.render();
    failing = true;
    await state.editLayout(ADD, CHOICES);
    expect(errors).toEqual([loadFailure('b')]);
    expect(state.currentView().layout).toBe(LAYOUT);
  });

  it('leaves a scenario that needs a model, and enters it when asked again', async () => {
    const {state, calls, settle} = await openedState(quake('a'), ['observed']);
    const {hypocenter} = quake('b');
    const failing = state.enterScenario(hypocenter);
    await settle(1, loadFailure('a'));
    await failing;
    expect(state.currentView().mode).toBe('past');
    expect(state.currentView().hypocenter).toBe(
      state.currentView().quake.hypocenter,
    );
    const again = state.enterScenario(hypocenter);
    await settle(2);
    await again;
    expect(calls).toEqual([
      'ready observed (scenario, ja, 0)',
      'draw observed (past, ja, 0)',
      'fail no a',
      'ready observed (scenario, ja, 0)',
      'draw observed (scenario, ja, 0)',
    ]);
  });

  it.each([
    {order: 'before', settled: [1, 2]},
    {order: 'after', settled: [2, 1]},
  ])(
    'is silent when it fails $order a newer one is drawn',
    async ({settled}) => {
      const {state, calls, settle} = await openedState(quake('a'));
      const old = state.editLayout(ADD, CHOICES);
      const last = state.editLayout(REMOVE_EQUATION, CHOICES);
      calls.length = 0;
      for (const index of settled) {
        await settle(index, index === 1 ? loadFailure('b') : null);
      }
      await Promise.all([old, last]);
      expect(calls).toEqual(['draw observed model:a (past, ja, 0)']);
      expect(state.currentView().layout).toEqual(['observed', 'model:a']);
    },
  );
});

describe('a first view that is not ready', () => {
  it('opens without the models that failed, then tells why', async () => {
    const {state, calls, settle} = heldState(quake('a'), [
      'model:b',
      'observed',
      'model:a',
    ]);
    const opening = state.render();
    await settle(0, loadFailure('b'));
    await settle(1);
    await opening;
    expect(calls).toEqual([
      'ready model:b observed model:a (past, ja, 0)',
      'ready observed model:a (past, ja, 0)',
      'draw observed model:a (past, ja, 0)',
      'fail no b',
    ]);
  });

  it('opens on the record when no other map is left', async () => {
    const {state, calls, settle} = heldState(quake('a'), [
      'model:a',
      'model:b',
    ]);
    const opening = state.render();
    await settle(0, loadFailure('a', 'b'));
    await settle(1);
    await opening;
    expect(calls).toEqual([
      'ready model:a model:b (past, ja, 0)',
      'ready observed (past, ja, 0)',
      'draw observed (past, ja, 0)',
      'fail no a; no b',
    ]);
  });

  it('opens on the record of the quake when a stand-in fails', async () => {
    const first = quake('a');
    const {state, calls, settle} = heldState(first, ['observed', 'equation']);
    const opening = state.enterScenario({...first.hypocenter, depth: 200});
    await settle(0, loadFailure('a'));
    await settle(1);
    await opening;
    expect(calls).toEqual([
      'ready observed equation (scenario, ja, 0)',
      'ready observed (past, ja, 0)',
      'draw observed (past, ja, 0)',
      'fail no a',
    ]);
    expect(state.currentView().hypocenter).toBe(first.hypocenter);
  });

  it('opens on the record when no map left can be shown', async () => {
    const {state, calls, settle} = heldState(quake('deep', /* depth= */ 363), [
      'equation',
      'model:a',
    ]);
    const opening = state.render();
    await settle(0, loadFailure('a'));
    await settle(1);
    await opening;
    expect(calls).toEqual([
      'ready equation model:a (past, ja, 0)',
      'ready observed (past, ja, 0)',
      'draw observed (past, ja, 0)',
      'fail no a',
    ]);
  });

  it('tells of every model that failed once a later request is drawn', async () => {
    const {state, calls, settle} = heldState(quake('a'), [
      'model:b',
      'model:a',
      'equation',
    ]);
    const opening = state.render();
    await settle(0, loadFailure('b'));
    await settle(1, loadFailure('a'));
    const language = state.setLanguage('en');
    await settle(2);
    await settle(3);
    await Promise.all([opening, language]);
    expect(calls).toEqual([
      'ready model:b model:a equation (past, ja, 0)',
      'ready model:a equation (past, ja, 0)',
      'ready equation (past, ja, 0)',
      'ready equation (past, en, 0)',
      'draw equation (past, en, 0)',
      'fail no b; no a',
    ]);
  });

  it('only tells why when anything but a model failed', async () => {
    const {state, calls, settle} = heldState(quake('a'));
    const opening = state.render();
    await settle(0, new Error('no maps'));
    await opening;
    expect(calls).toEqual([
      'ready observed model:a equation (past, ja, 0)',
      'fail no maps',
    ]);
    expect(state.currentView().layout).toBe(LAYOUT);
  });
});

describe('reopening the page on new data', () => {
  it('opens on the record of the new quake when a stand-in fails', async () => {
    const {state, calls, settle} = await openedState(quake('a'), ['equation']);
    const read = quake('b');
    state.reopen();
    const reading = state.select(read);
    await settle(1, loadFailure('a'));
    await settle(2);
    await reading;
    expect(calls).toEqual([
      'ready equation (past, ja, 0)',
      'ready observed (past, ja, 0)',
      'draw observed (past, ja, 0)',
      'fail no a',
    ]);
    expect(state.currentView().quake).toBe(read);
  });

  it('does not go back to the old data when the new fails to draw', async () => {
    const errors: unknown[] = [];
    const state = new PageState(
      quake('a'),
      'ja',
      LAYOUT,
      loaded,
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
    state.reopen();
    await state.select(quake('b'));
    expect(errors).toEqual([new Error('no prediction')]);
    expect(state.currentView().quake.id).toBe('b');
  });

  it('goes back to the view drawn from the new data after that', async () => {
    const {state, calls, settle} = await openedState(quake('a'));
    const read = quake('b');
    state.reopen();
    const reading = state.select(read);
    await settle(1);
    await reading;
    calls.length = 0;
    const failing = state.editLayout(ADD, CHOICES);
    await settle(2, loadFailure('b'));
    await failing;
    expect(calls).toEqual([
      'ready observed model:a equation model:b (past, ja, 0)',
      'draw observed model:a equation (past, ja, 0)',
      'fail no b',
    ]);
    expect(state.currentView().quake).toBe(read);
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
    await state.editLayout(REMOVE_EQUATION, CHOICES);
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

  it('keeps the layout across selections', async () => {
    const drawn: PageView[] = [];
    const state = recordingState(quake('a'), drawn);
    await state.render();
    await state.editLayout(REMOVE_EQUATION, CHOICES);
    await state.select(quake('b'));
    expect(drawn.at(-1)?.layout).toEqual(['observed', 'model:a']);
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
