// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Chooses and remembers the language of the page, puts its text
 * on the page, and writes numbers and times the way that language does.
 */

import {LABELS} from './intensity';
import {en} from './locales/en';
import {ja} from './locales/ja';
import {Messages, TextKey} from './messages';

/** A language the page can show. */
export type Language = 'ja' | 'en';

/** The messages of each language. */
export const MESSAGES: Record<Language, Messages> = {ja, en};

/** The label of each intensity class, 0 to 9, in each language. */
export const CLASS_LABELS: Record<Language, readonly string[]> = {
  ja: ja.classLabels,
  en: LABELS,
};

const LOCALES: Record<Language, string> = {ja: 'ja-JP', en: 'en-US'};
const TIME_ZONE = 'Asia/Tokyo';
const EM_DASH = '—';
/** The key under which the chosen language is stored. */
const STORAGE_KEY = 'shindo-est-lang';
const QUERY_KEY = 'lang';

/** Returns whether text names a language the page can show. */
function isLanguage(text: string | null): text is Language {
  return text === 'ja' || text === 'en';
}

/**
 * Returns the language to show: the one the URL's query names, else the one
 * stored, else Japanese. Values that name no language are ignored.
 * @param search The query of the URL, as location.search gives it.
 */
export function chooseLanguage(
  search: string,
  stored: string | null,
): Language {
  const asked = new URLSearchParams(search).get(QUERY_KEY);
  if (isLanguage(asked)) {
    return asked;
  }
  return isLanguage(stored) ? stored : 'ja';
}

/**
 * Returns the stored language, or null when there is none or the storage
 * cannot be read, as when the browser blocks it.
 */
export function readStoredLanguage(
  storage: Pick<Storage, 'getItem'> | null,
): string | null {
  try {
    return storage?.getItem(STORAGE_KEY) ?? null;
  } catch {
    return null;
  }
}

/** The parts of the browser that the language of the page changes. */
export interface I18nHost {
  document: {documentElement: {lang: string}; title: string};
  location: {readonly href: string};
  history: {replaceState(data: unknown, unused: string, url: string): void};
  /** The storage of the choice, or null where the browser has none. */
  storage: Pick<Storage, 'getItem' | 'setItem'> | null;
}

/** Keeps the language of the page and tells the page when it changes. */
export class I18n {
  private current: Language;
  private readonly listeners: Array<() => void> = [];

  /** Starts on the language that the URL or the stored choice names. */
  constructor(private readonly host: I18nHost) {
    this.current = chooseLanguage(
      new URL(host.location.href).search,
      readStoredLanguage(host.storage),
    );
    this.showLanguage();
  }

  /** The language of the page. */
  get language(): Language {
    return this.current;
  }

  /** The messages of the language. */
  get messages(): Messages {
    return MESSAGES[this.current];
  }

  /**
   * Switches the page to a language: its lang attribute, the title, the
   * stored choice, and the URL, and then tells the listeners. A choice that
   * cannot be stored, or a URL that cannot change, does not stop the switch.
   */
  set(language: Language): void {
    this.current = language;
    this.showLanguage();
    try {
      this.host.storage?.setItem(STORAGE_KEY, language);
    } catch {
      // The choice still holds for this page.
    }
    try {
      const url = new URL(this.host.location.href);
      url.searchParams.set(QUERY_KEY, language);
      this.host.history.replaceState(null, '', url.href);
    } catch {
      // Browsers refuse URL changes that come too often.
    }
    this.notify();
  }

  /**
   * Shows the language the URL names after the browser moves in its history,
   * without storing it. A URL that names no language keeps the current one.
   */
  followUrl(): void {
    const language = chooseLanguage(
      new URL(this.host.location.href).search,
      this.current,
    );
    if (language === this.current) {
      return;
    }
    this.current = language;
    this.showLanguage();
    this.notify();
  }

  /** Calls a listener after each switch. */
  onChange(listener: () => void): void {
    this.listeners.push(listener);
  }

  private notify(): void {
    for (const listener of this.listeners) {
      listener();
    }
  }

  /** Puts the language on the document and its title. */
  private showLanguage(): void {
    this.host.document.documentElement.lang = this.current;
    this.host.document.title = this.messages.documentTitle;
  }
}

/** Returns a whole number with thousands separators. */
export function formatCount(value: number, language: Language): string {
  return value.toLocaleString(LOCALES[language]);
}

/**
 * Returns a fraction as a percentage with one decimal place, or a dash when
 * there is none, as when no station was compared.
 */
export function formatPercent(
  fraction: number | null,
  language: Language,
): string {
  if (fraction === null) {
    return EM_DASH;
  }
  return new Intl.NumberFormat(LOCALES[language], {
    style: 'percent',
    minimumFractionDigits: 1,
    maximumFractionDigits: 1,
  }).format(fraction);
}

/** Returns an origin time, as ISO 8601 text, as a date and time in JST. */
export function formatOriginTime(iso: string, language: Language): string {
  const date = new Date(iso);
  if (language === 'ja') {
    return new Intl.DateTimeFormat(LOCALES.ja, {
      timeZone: TIME_ZONE,
      year: 'numeric',
      month: 'long',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
      hourCycle: 'h23',
    }).format(date);
  }
  const text = new Intl.DateTimeFormat(LOCALES.en, {
    timeZone: TIME_ZONE,
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    hourCycle: 'h23',
  }).format(date);
  return `${text} JST`;
}

/** Returns a date in JST, as YYYY-MM-DD, written as a date. */
export function formatListDate(date: string, language: Language): string {
  return new Intl.DateTimeFormat(LOCALES[language], {
    timeZone: TIME_ZONE,
    year: 'numeric',
    month: language === 'ja' ? 'long' : 'short',
    day: 'numeric',
  }).format(new Date(`${date}T00:00:00+09:00`));
}

/**
 * Returns an origin time, as ISO 8601 text, as YYYY/MM/DD HH:MM in JST, which
 * reads the same in every language and fits the quake list.
 */
export function formatShortTime(iso: string): string {
  const parts = new Intl.DateTimeFormat(LOCALES.en, {
    timeZone: TIME_ZONE,
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    hourCycle: 'h23',
  }).formatToParts(new Date(iso));
  const part = (type: Intl.DateTimeFormatPartTypes) =>
    parts.find(candidate => candidate.type === type)?.value ?? '';
  return (
    `${part('year')}/${part('month')}/${part('day')} ` +
    `${part('hour')}:${part('minute')}`
  );
}

/** Returns the text message of a key, failing for a key that is not one. */
function textOf(messages: Messages, key: string): string {
  // The key may be any string: the typeof check below rejects anything that
  // is not a text message.
  const value: unknown = messages[key as TextKey];
  if (typeof value !== 'string') {
    throw new Error(`no text message ${key}`);
  }
  return value;
}

/**
 * Puts the messages on the elements under a root: the text of each element
 * with data-i18n="key", and each attribute of data-i18n-attr="name:key ...".
 * @throws {Error} A key names no text message, or a data-i18n-attr entry is
 *     not name:key.
 */
export function applyMessages(root: ParentNode, messages: Messages): void {
  for (const element of root.querySelectorAll<HTMLElement>('[data-i18n]')) {
    element.textContent = textOf(messages, element.dataset.i18n ?? '');
  }
  for (const element of root.querySelectorAll<HTMLElement>(
    '[data-i18n-attr]',
  )) {
    for (const pair of (element.dataset.i18nAttr ?? '').split(/\s+/)) {
      const colon = pair.indexOf(':');
      if (colon <= 0) {
        throw new Error(`not an attribute and a key: ${pair}`);
      }
      element.setAttribute(
        pair.slice(0, colon),
        textOf(messages, pair.slice(colon + 1)),
      );
    }
  }
}
