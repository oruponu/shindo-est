// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {
  CLASS_LABELS,
  applyMessages,
  currentLanguage,
  formatCount,
  formatListDate,
  formatOriginTime,
  formatShortTime,
  formatPercent,
} from './i18n';
import {LABELS} from './intensity';
import {ja} from './locales/ja';
import {Messages} from './messages';

/** An element with only what applyMessages touches. */
class FakeElement {
  textContent = '';
  readonly attributes = new Map<string, string>();

  constructor(readonly dataset: Record<string, string>) {}

  setAttribute(name: string, value: string): void {
    this.attributes.set(name, value);
  }
}

/** A root whose querySelectorAll finds elements by their data keys. */
function fakeRoot(elements: FakeElement[]): ParentNode {
  return {
    querySelectorAll(selector: string) {
      if (selector === '[data-i18n]') {
        return elements.filter(e => e.dataset.i18n !== undefined);
      }
      if (selector === '[data-i18n-attr]') {
        return elements.filter(e => e.dataset.i18nAttr !== undefined);
      }
      throw new Error(`unexpected selector ${selector}`);
    },
    // applyMessages only calls querySelectorAll, so this partial fake is
    // enough.
  } as unknown as ParentNode;
}

describe('CLASS_LABELS', () => {
  it('uses the Japanese messages for Japanese', () => {
    expect(CLASS_LABELS.ja).toEqual(ja.classLabels);
    expect(CLASS_LABELS.ja).toHaveLength(10);
  });

  it('uses the ASCII labels for English', () => {
    expect(CLASS_LABELS.en).toEqual(LABELS);
  });
});

describe('formatters', () => {
  it('writes a percentage with one decimal place', () => {
    expect(formatPercent(0.4803, 'ja')).toBe('48.0%');
  });

  it('writes a dash for a missing fraction', () => {
    expect(formatPercent(null, 'ja')).toBe('—');
  });

  it('separates thousands', () => {
    expect(formatCount(1252, 'ja')).toBe('1,252');
  });

  it('writes the origin time in JST in English', () => {
    expect(formatOriginTime('2026-07-28T16:27:15.2+09:00', 'en')).toBe(
      'Jul 28, 2026, 16:27 JST',
    );
  });

  it('writes the origin time in JST in Japanese, year first', () => {
    const text = formatOriginTime('2026-07-28T07:27:15.2Z', 'ja');
    expect(text).toMatch(/^2026\D+7\D+28\D+16:27$/);
  });

  it('writes the date of the station list as a date in each language', () => {
    expect(formatListDate('2026-10-06', 'ja')).toMatch(/^2026\D+10\D+6\D+$/);
    expect(formatListDate('2026-10-06', 'en')).toBe('Oct 6, 2026');
  });

  it('writes the short origin time in JST with digits only', () => {
    expect(formatShortTime('2026-07-28T07:27:15.2Z')).toBe('2026/07/28 16:27');
  });
});

describe('applyMessages', () => {
  it('replaces the text and the attributes named by keys', () => {
    const text = new FakeElement({i18n: 'pageTitle'});
    const attribute = new FakeElement({i18nAttr: 'aria-label:pageTitle'});
    applyMessages(fakeRoot([text, attribute]), ja);
    expect(text.textContent).toBe(ja.pageTitle);
    expect(attribute.attributes.get('aria-label')).toBe(ja.pageTitle);
  });

  it('throws on an unknown key', () => {
    const element = new FakeElement({i18n: 'noSuchKey'});
    expect(() => applyMessages(fakeRoot([element]), ja)).toThrow(/noSuchKey/);
  });

  it('throws on a key whose message is not text', () => {
    const element = new FakeElement({i18n: 'classLabels'});
    const messages: Messages = ja;
    expect(() => applyMessages(fakeRoot([element]), messages)).toThrow(
      /classLabels/,
    );
  });
});

describe('currentLanguage', () => {
  it('is Japanese until English is added', () => {
    expect(currentLanguage()).toBe('ja');
  });
});
