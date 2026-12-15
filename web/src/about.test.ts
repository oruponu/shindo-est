// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it, vi} from 'vitest';

import {
  ABOUT_KEY,
  AboutParts,
  CONFIRM_VALUE,
  rememberAbout,
  shouldShowAbout,
  watchAbout,
} from './about';

/** Returns a storage held in a map. */
function memoryStorage(
  entries: Record<string, string> = {},
): Pick<Storage, 'getItem' | 'setItem'> {
  const items = new Map(Object.entries(entries));
  return {
    getItem: key => items.get(key) ?? null,
    setItem: (key, value) => {
      items.set(key, value);
    },
  };
}

/** A storage that refuses every read and write, as a blocked one does. */
const BLOCKED: Pick<Storage, 'getItem' | 'setItem'> = {
  getItem: () => {
    throw new Error('blocked');
  },
  setItem: () => {
    throw new Error('blocked');
  },
};

/**
 * An element whose listeners a test calls directly, so that what a listener
 * throws reaches the test, which dispatchEvent would not let it do.
 */
interface FakeTarget {
  addEventListener: (type: string, listener: (event: Event) => void) => void;
  fire: (type: string, event?: Event) => void;
}

function fakeTarget(): FakeTarget {
  const listeners = new Map<string, Array<(event: Event) => void>>();
  return {
    addEventListener: (type, listener) => {
      listeners.set(type, [...(listeners.get(type) ?? []), listener]);
    },
    fire: (type, event = new Event(type)) => {
      for (const listener of listeners.get(type) ?? []) {
        listener(event);
      }
    },
  };
}

/**
 * Returns a dialog that records how often it was opened, with the value it
 * was last closed with, as a browser keeps it.
 */
function fakeDialog() {
  return {...fakeTarget(), showModal: vi.fn(), returnValue: ''};
}

/** Closes a fake dialog with a value, as its form's button or Escape does. */
function closeWith(dialog: ReturnType<typeof fakeDialog>, value: string): void {
  dialog.returnValue = value;
  dialog.fire('close');
}

/** Wires a fake dialog to a storage and returns the fakes. */
function watched(storage: Pick<Storage, 'getItem' | 'setItem'> | null) {
  const parts = {
    dialog: fakeDialog(),
    opener: fakeTarget(),
    storage,
  };
  // The fakes have every member that watchAbout uses.
  watchAbout(parts as unknown as AboutParts);
  return parts;
}

describe('shouldShowAbout', () => {
  it('shows the dialog when there is no storage', () => {
    expect(shouldShowAbout(null)).toBe(true);
  });

  it('shows the dialog before it was closed', () => {
    expect(shouldShowAbout(memoryStorage())).toBe(true);
  });

  it('hides the dialog after it was closed', () => {
    expect(shouldShowAbout(memoryStorage({[ABOUT_KEY]: '1'}))).toBe(false);
  });

  it('shows the dialog when the storage cannot be read', () => {
    expect(shouldShowAbout(BLOCKED)).toBe(true);
  });
});

describe('rememberAbout', () => {
  it('stores that the dialog was closed', () => {
    const storage = memoryStorage();
    rememberAbout(storage);
    expect(storage.getItem('shindo-est-about-v1')).toBe('1');
  });

  it('ignores a storage that cannot be written', () => {
    expect(() => {
      rememberAbout(BLOCKED);
    }).not.toThrow();
    expect(() => {
      rememberAbout(null);
    }).not.toThrow();
  });
});

describe('watchAbout', () => {
  it('opens on the first visit', () => {
    const {dialog} = watched(memoryStorage());
    expect(dialog.showModal).toHaveBeenCalledTimes(1);
  });

  it('stays closed after a visit that closed it', () => {
    const {dialog} = watched(memoryStorage({[ABOUT_KEY]: '1'}));
    expect(dialog.showModal).not.toHaveBeenCalled();
  });

  it('remembers a close by its button', () => {
    const storage = memoryStorage();
    const {dialog} = watched(storage);
    closeWith(dialog, CONFIRM_VALUE);
    expect(storage.getItem(ABOUT_KEY)).toBe('1');
    expect(dialog.showModal).toHaveBeenCalledTimes(1);
  });

  it('stops Escape from closing it', () => {
    const {dialog} = watched(memoryStorage());
    const cancel = new Event('cancel', {cancelable: true});
    dialog.fire('cancel', cancel);
    expect(cancel.defaultPrevented).toBe(true);
  });

  it('opens again after a close by other means', () => {
    // A browser may close the dialog on Escape all the same, as Chrome does
    // before the page has had a click.
    const storage = memoryStorage();
    const {dialog} = watched(storage);
    closeWith(dialog, '');
    expect(storage.getItem(ABOUT_KEY)).toBeNull();
    expect(dialog.showModal).toHaveBeenCalledTimes(2);
  });

  it('opens from the opener', () => {
    const {dialog, opener} = watched(memoryStorage({[ABOUT_KEY]: '1'}));
    opener.fire('click');
    expect(dialog.showModal).toHaveBeenCalledTimes(1);
  });

  it('forgets the last close when it opens again', () => {
    // Escape leaves the value of the last close, which would otherwise pass
    // for a press of the button.
    const {dialog, opener} = watched(memoryStorage({[ABOUT_KEY]: '1'}));
    dialog.returnValue = CONFIRM_VALUE;
    opener.fire('click');
    expect(dialog.returnValue).toBe('');
  });

  it('opens and closes when the storage throws', () => {
    let parts: ReturnType<typeof watched> | undefined;
    expect(() => {
      parts = watched(BLOCKED);
    }).not.toThrow();
    // The callback above ran at once and set parts.
    const {dialog} = parts!;
    expect(dialog.showModal).toHaveBeenCalledTimes(1);
    expect(() => {
      closeWith(dialog, CONFIRM_VALUE);
    }).not.toThrow();
  });
});
