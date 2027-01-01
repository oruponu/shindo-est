// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {
  CLASS_LABELS,
  I18n,
  I18nHost,
  applyMessages,
  chooseLanguage,
  formatCount,
  formatListDate,
  formatOriginTime,
  formatShortTime,
  formatPercent,
  readStoredLanguage,
} from './i18n';
import {LABELS} from './intensity';
import {en} from './locales/en';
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

  it('writes a percentage in English', () => {
    expect(formatPercent(0.4803, 'en')).toBe('48.0%');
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

describe('English messages', () => {
  it('writes one station in the singular', () => {
    expect(en.summaryStations('1')).toBe('1 station');
    expect(en.summaryStations('2')).toBe('2 stations');
    expect(en.summaryStations('1,252')).toBe('1,252 stations');
  });
});

describe.each([
  ['English', en],
  ['Japanese', ja],
])('%s messages about a model', (language, messages) => {
  it('starts the model entry with the name of the model', () => {
    const line = messages.settingsModel('Model A', 'jma-1');
    expect(line.startsWith('Model A')).toBe(true);
    expect(line).toContain('jma-1');
  });

  it('starts the timing result with the name of the model', () => {
    const line = messages.settingsTimed('Model A', '12.34', '1,252');
    expect(line.startsWith('Model A')).toBe(true);
    expect(line).toContain('12.34');
    expect(line).toContain('1,252');
  });

  it('starts the timing failure with the name of the model', () => {
    const line = messages.settingsTimingFailed('Model A', 'out of memory');
    expect(line.startsWith('Model A')).toBe(true);
    expect(line).toContain('out of memory');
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

describe('chooseLanguage', () => {
  it('takes the language of the URL first', () => {
    expect(chooseLanguage('?lang=en', 'ja')).toBe('en');
    expect(chooseLanguage('?lang=ja', 'en')).toBe('ja');
  });

  it('takes the stored language next', () => {
    expect(chooseLanguage('', 'en')).toBe('en');
  });

  it('starts in Japanese', () => {
    expect(chooseLanguage('', null)).toBe('ja');
  });

  it('ignores unknown values', () => {
    expect(chooseLanguage('?lang=fr', 'de')).toBe('ja');
    expect(chooseLanguage('?lang=fr', 'en')).toBe('en');
  });
});

describe('readStoredLanguage', () => {
  it('falls back to null when the storage fails or is missing', () => {
    const failing = {
      getItem(): string | null {
        throw new Error('storage is disabled');
      },
    };
    expect(readStoredLanguage(failing)).toBeNull();
    expect(readStoredLanguage(null)).toBeNull();
  });

  it('reads the stored language', () => {
    expect(readStoredLanguage({getItem: () => 'en'})).toBe('en');
  });
});

/** A page with only what I18n touches, which records the URLs it gets. */
function fakeHost(search: string, storage: I18nHost['storage']) {
  const urls: string[] = [];
  const host = {
    document: {documentElement: {lang: ''}, title: ''},
    location: {href: `https://example.test/${search}`},
    history: {
      replaceState(data: unknown, unused: string, url: string) {
        urls.push(url);
      },
    },
    storage,
  } satisfies I18nHost;
  return {host, urls};
}

describe('I18n', () => {
  it('starts on the chosen language without changing the URL', () => {
    const {host, urls} = fakeHost('?lang=en', null);
    const i18n = new I18n(host);
    expect(i18n.language).toBe('en');
    expect(i18n.messages).toBe(en);
    expect(host.document.documentElement.lang).toBe('en');
    expect(host.document.title).toBe(en.documentTitle);
    expect(urls).toEqual([]);
  });

  it('switches the page, stores the choice, and tells the listeners', () => {
    const stored = new Map<string, string>();
    const {host, urls} = fakeHost('?q=1', {
      getItem: key => stored.get(key) ?? null,
      setItem: (key, value) => {
        stored.set(key, value);
      },
    });
    const i18n = new I18n(host);
    let calls = 0;
    i18n.onChange(() => {
      calls += 1;
    });
    i18n.set('en');
    expect(i18n.messages).toBe(en);
    expect(host.document.documentElement.lang).toBe('en');
    expect(host.document.title).toBe(en.documentTitle);
    expect(stored.get('shindo-est-lang')).toBe('en');
    expect(urls).toEqual(['https://example.test/?q=1&lang=en']);
    expect(calls).toBe(1);
  });

  it('still switches when storing the choice fails', () => {
    const {host, urls} = fakeHost('', {
      getItem: () => null,
      setItem: () => {
        throw new Error('the storage is full');
      },
    });
    const i18n = new I18n(host);
    let calls = 0;
    i18n.onChange(() => {
      calls += 1;
    });
    i18n.set('en');
    expect(host.document.documentElement.lang).toBe('en');
    expect(host.document.title).toBe(en.documentTitle);
    expect(urls).toEqual(['https://example.test/?lang=en']);
    expect(calls).toBe(1);
  });

  it('still switches when the URL cannot change', () => {
    const {host} = fakeHost('', null);
    host.history.replaceState = () => {
      throw new Error('too many changes');
    };
    const i18n = new I18n(host);
    let calls = 0;
    i18n.onChange(() => {
      calls += 1;
    });
    i18n.set('en');
    expect(i18n.language).toBe('en');
    expect(calls).toBe(1);
  });

  it('follows the URL after the browser moves in its history', () => {
    const stored = new Map<string, string>();
    const {host, urls} = fakeHost('?lang=ja', {
      getItem: key => stored.get(key) ?? null,
      setItem: (key, value) => {
        stored.set(key, value);
      },
    });
    const i18n = new I18n(host);
    i18n.set('en');
    stored.clear();
    let calls = 0;
    i18n.onChange(() => {
      calls += 1;
    });
    host.location.href = 'https://example.test/?lang=ja';
    i18n.followUrl();
    expect(i18n.language).toBe('ja');
    expect(host.document.documentElement.lang).toBe('ja');
    expect(calls).toBe(1);
    expect(stored.size).toBe(0);
    expect(urls).toEqual(['https://example.test/?lang=en']);
  });

  it('keeps the language for a URL that names none', () => {
    const {host} = fakeHost('?lang=en', null);
    const i18n = new I18n(host);
    let calls = 0;
    i18n.onChange(() => {
      calls += 1;
    });
    host.location.href = 'https://example.test/#sources';
    i18n.followUrl();
    expect(i18n.language).toBe('en');
    expect(calls).toBe(0);
  });
});
