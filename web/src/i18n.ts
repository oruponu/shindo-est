// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Puts the text of the chosen language on the page and writes
 * numbers and times the way that language does.
 */

import {LABELS} from './intensity';
import {ja} from './locales/ja';
import {Messages, TextKey} from './messages';

/** A language the page can show. */
export type Language = 'ja' | 'en';

/** The label of each intensity class, 0 to 9, in each language. */
export const CLASS_LABELS: Record<Language, readonly string[]> = {
  ja: ja.classLabels,
  en: LABELS,
};

const LOCALES: Record<Language, string> = {ja: 'ja-JP', en: 'en-US'};
const TIME_ZONE = 'Asia/Tokyo';
const EM_DASH = '—';

/** Returns the language of the page. Japanese until English is added. */
export function currentLanguage(): Language {
  return 'ja';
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
