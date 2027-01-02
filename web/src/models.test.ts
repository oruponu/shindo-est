// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it, vi} from 'vitest';

import {ModelEntry} from './hosted';
import {ModelLoadError, ModelStore} from './models';

function entry(id: string): ModelEntry {
  return {id, file: `${id}.bin`, name: {ja: id, en: id}, shown: true};
}

const FIRST = entry('first');
const SECOND = entry('second');

/** A model to be opened, which the test finishes or fails. */
interface Opening {
  resolve: (model: string) => void;
  reject: (error: Error) => void;
}

/** Returns a store, its open, and functions to finish or fail a load by id. */
function heldStore() {
  const openings = new Map<string, Opening>();
  const open = vi.fn(
    (model: ModelEntry) =>
      new Promise<string>((resolve, reject) => {
        openings.set(model.id, {resolve, reject});
      }),
  );
  const finish = (id: string) => {
    openings.get(id)?.resolve(`${id} model`);
  };
  const fail = (id: string) => {
    openings.get(id)?.reject(new Error(`no ${id}`));
  };
  return {store: new ModelStore(open), open, finish, fail};
}

async function loadError(load: Promise<void>): Promise<ModelLoadError> {
  const error: unknown = await load.then(
    () => null,
    (reason: unknown) => reason,
  );
  if (!(error instanceof ModelLoadError)) {
    throw new Error('the load did not fail with a ModelLoadError');
  }
  return error;
}

describe('ModelStore', () => {
  it('opens a model once when it is loaded again', async () => {
    const open = vi.fn(async (model: ModelEntry) => `${model.id} model`);
    const store = new ModelStore(open);
    await store.load([FIRST]);
    await store.load([FIRST]);
    expect(open).toHaveBeenCalledOnce();
    expect(store.get('first')).toBe('first model');
  });

  it('waits for a model that is still loading instead of reopening', async () => {
    const {store, open, finish} = heldStore();
    const loads = [store.load([FIRST]), store.load([FIRST])];
    let settled = 0;
    for (const load of loads) {
      void load.then(() => {
        settled += 1;
      });
    }
    // Long enough for a load that does not wait to end.
    await new Promise(resolve => {
      setTimeout(resolve);
    });
    expect(settled).toBe(0);
    finish('first');
    await Promise.all(loads);
    expect(open).toHaveBeenCalledOnce();
    expect(store.get('first')).toBe('first model');
  });

  it('fails every load that waits for a model that fails', async () => {
    const {store, fail} = heldStore();
    const errors = [
      loadError(store.load([FIRST])),
      loadError(store.load([FIRST])),
    ];
    fail('first');
    for (const error of await Promise.all(errors)) {
      expect(error.failed).toEqual([{entry: FIRST, reason: 'no first'}]);
    }
  });

  it('keeps the other models and reopens only the failed one', async () => {
    const {store, open, finish, fail} = heldStore();
    let settled = false;
    const failing = loadError(store.load([FIRST, SECOND])).then(error => {
      settled = true;
      return error;
    });
    fail('first');
    // Long enough for a load that does not wait for the other to fail.
    await new Promise(resolve => {
      setTimeout(resolve);
    });
    expect(settled).toBe(false);
    finish('second');
    expect((await failing).failed).toEqual([
      {entry: FIRST, reason: 'no first'},
    ]);
    expect(store.get('second')).toBe('second model');
    open.mockClear();
    const retry = store.load([FIRST, SECOND]);
    finish('first');
    await retry;
    expect(open.mock.calls).toEqual([[FIRST]]);
    expect(store.get('first')).toBe('first model');
  });

  it('lists the failures in the order of the entries given', async () => {
    const {store, fail} = heldStore();
    const failing = loadError(store.load([FIRST, SECOND]));
    fail('second');
    fail('first');
    const error = await failing;
    expect(error.name).toBe('ModelLoadError');
    expect(error.message).toBe('no first; no second');
    expect(error.failed.map(each => each.entry)).toEqual([FIRST, SECOND]);
  });

  it('counts an entry listed twice once', async () => {
    const {store, open, fail} = heldStore();
    const failing = loadError(store.load([FIRST, FIRST]));
    fail('first');
    expect((await failing).message).toBe('no first');
    expect(open).toHaveBeenCalledOnce();
  });

  it('loads nothing for no entries', async () => {
    const {store, open} = heldStore();
    await expect(store.load([])).resolves.toBeUndefined();
    expect(open).not.toHaveBeenCalled();
  });

  it('gives no model before it is loaded', () => {
    const {store} = heldStore();
    void store.load([FIRST]);
    expect(() => store.get('first')).toThrow('first');
  });

  it('has a model only once it is loaded', async () => {
    const {store, finish, fail} = heldStore();
    const loading = store.load([FIRST]);
    const failing = loadError(store.load([SECOND]));
    expect(store.has('first')).toBe(false);
    finish('first');
    fail('second');
    await Promise.all([loading, failing]);
    expect(store.has('first')).toBe(true);
    expect(store.has('second')).toBe(false);
  });
});
