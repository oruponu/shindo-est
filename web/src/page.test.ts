// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {INITIAL_QUAKE_ID, PageState, PageView, initialQuake} from './page';
import {Quake} from './quake';

/** Returns a quake with an ID. */
function quake(id: string): Quake {
  return {
    id,
    originTime: '2026-01-01T12:00:00.0+09:00',
    epicenterName: id,
    hypocenter: {latitude: 35, longitude: 140, depth: 10, magnitude: 6},
    source: 'Test',
    operating: [],
    observations: new Map(),
    unmatchedStations: 0,
    unknownClasses: 0,
  };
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
