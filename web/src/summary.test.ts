// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {Comparison, ScenarioCount} from './compare';
import {Language} from './i18n';
import {ja} from './locales/ja';
import {Messages} from './messages';
import {Panels, panelsFor} from './panels';
import {renderSummary} from './summary';

type Counts = Record<'model' | 'equation', ScenarioCount | null>;

const EM_DASH = String.fromCharCode(0x2014);

/** The part of an element that renderSummary uses. */
class FakeElement {
  readonly children: FakeElement[] = [];
  readonly attributes = new Map<string, string>();
  className = '';
  textContent = '';

  constructor(
    readonly tagName: string,
    readonly ownerDocument: FakeDocument,
  ) {}

  append(...nodes: FakeElement[]): void {
    this.children.push(...nodes);
  }

  replaceChildren(...nodes: FakeElement[]): void {
    this.children.splice(0, this.children.length, ...nodes);
  }

  setAttribute(name: string, value: string): void {
    this.attributes.set(name, value);
  }

  /** Returns the elements of a tag under this one, in document order. */
  all(tagName: string): FakeElement[] {
    return this.children.flatMap(child => [
      ...(child.tagName === tagName ? [child] : []),
      ...child.all(tagName),
    ]);
  }
}

class FakeDocument {
  createElement(tagName: string): FakeElement {
    return new FakeElement(tagName, this);
  }
}

/** Renders a summary into a fake container and returns its rows as text. */
function rows(
  panels: Panels,
  comparison: Comparison | null,
  counts: Counts,
  messages: Messages,
  language: Language,
): string[][] {
  const container = new FakeDocument().createElement('div');
  // renderSummary uses only the members that FakeElement has.
  renderSummary(
    container as unknown as HTMLElement,
    panels,
    comparison,
    counts,
    messages,
    language,
  );
  return container
    .all('tr')
    .map(row => row.children.map(cell => cell.textContent));
}

const NO_COUNTS: Counts = {model: null, equation: null};

describe('renderSummary', () => {
  it('shows the scores of the compared stations', () => {
    const comparison: Comparison = {
      compared: 4,
      observedMax: 7,
      model: {sameClass: 0.5, withinOne: 0.75, maxClass: 6},
      equation: null,
      notListed: 0,
      observedWithoutPrediction: 0,
      unmatched: 0,
      unknownClasses: 0,
    };
    expect(
      rows(panelsFor('past', 200, false), comparison, NO_COUNTS, ja, 'ja'),
    ).toEqual([
      [
        ja.summaryCompared('4'),
        ja.summarySameClass,
        ja.summaryWithinOne,
        ja.summaryMaxObserved(ja.classLabels[7]),
      ],
      [ja.methodModel, '50.0%', '75.0%', ja.classLabels[6]],
    ]);
  });

  it('shows a dash for a score without a compared station', () => {
    const comparison: Comparison = {
      compared: 0,
      observedMax: null,
      model: {sameClass: null, withinOne: null, maxClass: null},
      equation: null,
      notListed: 0,
      observedWithoutPrediction: 3,
      unmatched: 0,
      unknownClasses: 0,
    };
    expect(
      rows(panelsFor('past', 200, false), comparison, NO_COUNTS, ja, 'ja'),
    ).toEqual([
      [
        ja.summaryCompared('0'),
        ja.summarySameClass,
        ja.summaryWithinOne,
        ja.summaryMax,
      ],
      [ja.methodModel, EM_DASH, EM_DASH, EM_DASH],
    ]);
  });

  it('counts the stations instead of scoring them', () => {
    const model: ScenarioCount = {
      predicted: 1200,
      felt: 30,
      strong: 4,
      maxClass: 6,
    };
    expect(
      rows(
        panelsFor('scenario', 200, false),
        null,
        {model, equation: null},
        ja,
        'ja',
      ),
    ).toEqual([
      [
        ja.summaryPredicted('1,200'),
        ja.summaryFelt,
        ja.summaryStrong,
        ja.summaryMax,
      ],
      [
        ja.methodModel,
        ja.summaryStations('30'),
        ja.summaryStations('4'),
        ja.classLabels[6],
      ],
    ]);
  });
});
