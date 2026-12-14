// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {afterEach, describe, expect, it, vi} from 'vitest';

import {reserveSpace, watchDisclaimer} from './disclaimer';

/** Returns an observer that reports the visibility it is told to. */
function fakeObserver(): {
  observe: (callback: (visible: boolean) => void) => void;
  report: (visible: boolean) => void;
} {
  let listener: ((visible: boolean) => void) | null = null;
  return {
    observe: callback => {
      listener = callback;
    },
    report: visible => {
      listener?.(visible);
    },
  };
}

// Neither the fake observer nor the stubbed IntersectionObserver reads the
// footer, so an empty object stands in for it.
const FOOTER = {} as Element;
// The same holds for the pinned line, which only the fakes would read.
const STICKY = {} as Element;

/**
 * Replaces IntersectionObserver with one whose entries a test reports, and
 * returns the function that reports an entry.
 */
function stubIntersectionObserver(): (
  entry: Pick<
    IntersectionObserverEntry,
    'isIntersecting' | 'intersectionRatio'
  >,
) => void {
  let report: IntersectionObserverCallback = () => {};
  vi.stubGlobal(
    'IntersectionObserver',
    class {
      constructor(callback: IntersectionObserverCallback) {
        report = callback;
      }

      observe(): void {}
    },
  );
  return entry => {
    // The disclaimer reads only these two fields, and never the observer.
    report([entry as IntersectionObserverEntry], {} as IntersectionObserver);
  };
}

describe('watchDisclaimer', () => {
  it('shows the pinned line while the footer is out of view', () => {
    const observer = fakeObserver();
    const sticky: Pick<HTMLElement, 'hidden'> = {hidden: true};
    watchDisclaimer(FOOTER, sticky, observer.observe);
    observer.report(false);
    expect(sticky.hidden).toBe(false);
  });

  it('hides the pinned line while the footer is in view', () => {
    const observer = fakeObserver();
    const sticky: Pick<HTMLElement, 'hidden'> = {hidden: false};
    watchDisclaimer(FOOTER, sticky, observer.observe);
    observer.report(true);
    expect(sticky.hidden).toBe(true);
  });

  describe('in a browser', () => {
    afterEach(() => {
      vi.unstubAllGlobals();
    });

    it('shows the pinned line while part of the footer is cut off', () => {
      const report = stubIntersectionObserver();
      const sticky: Pick<HTMLElement, 'hidden'> = {hidden: true};
      watchDisclaimer(FOOTER, sticky);
      report({isIntersecting: true, intersectionRatio: 0.02});
      expect(sticky.hidden).toBe(false);
    });

    it('hides the pinned line once the whole footer is in view', () => {
      const report = stubIntersectionObserver();
      const sticky: Pick<HTMLElement, 'hidden'> = {hidden: false};
      watchDisclaimer(FOOTER, sticky);
      report({isIntersecting: true, intersectionRatio: 1});
      expect(sticky.hidden).toBe(true);
    });
  });
});

/**
 * Replaces ResizeObserver with one whose entries a test reports, and returns
 * the function that reports an element's border box height.
 */
function stubResizeObserver(): (height: number) => void {
  let report: ResizeObserverCallback = () => {};
  vi.stubGlobal(
    'ResizeObserver',
    class {
      constructor(callback: ResizeObserverCallback) {
        report = callback;
      }

      observe(): void {}
    },
  );
  return height => {
    // The disclaimer reads only the border box, and never the observer.
    const entry = {borderBoxSize: [{blockSize: height, inlineSize: 0}]};
    report([entry as unknown as ResizeObserverEntry], {} as ResizeObserver);
  };
}

describe('reserveSpace', () => {
  it('passes on the height of the pinned line', () => {
    let reported: (height: number) => void = () => {};
    const spaces: number[] = [];
    reserveSpace(
      STICKY,
      space => {
        spaces.push(space);
      },
      callback => {
        reported = callback;
      },
    );
    reported(46);
    reported(0);
    expect(spaces).toEqual([46, 0]);
  });

  describe('in a browser', () => {
    afterEach(() => {
      vi.unstubAllGlobals();
    });

    it('reads the border box of the pinned line', () => {
      const report = stubResizeObserver();
      const spaces: number[] = [];
      reserveSpace(STICKY, space => {
        spaces.push(space);
      });
      report(28.5);
      expect(spaces).toEqual([28.5]);
    });
  });
});
