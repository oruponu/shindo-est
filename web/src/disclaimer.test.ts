// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {afterEach, describe, expect, it, vi} from 'vitest';

import {watchDisclaimer} from './disclaimer';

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
