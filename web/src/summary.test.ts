// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {
  BreakdownChoice,
  Comparison,
  MethodScore,
  ScenarioCount,
} from './compare';
import {Language} from './i18n';
import {ja} from './locales/ja';
import {Messages} from './messages';
import {Panels, panelsFor} from './panels';
import {renderBreakdown, renderSummary} from './summary';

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
      model: {
        sameClass: 0.5,
        withinOne: 0.75,
        maxClass: 6,
        sameCount: 2,
        withinOneCount: 3,
        belowOne: 0,
        unrecordedFelt: 0,
      },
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
      model: {
        sameClass: null,
        withinOne: null,
        maxClass: null,
        sameCount: 0,
        withinOneCount: 0,
        belowOne: 0,
        unrecordedFelt: 0,
      },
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

describe('renderBreakdown', () => {
  /** Renders a breakdown into a fake container and returns the container. */
  function render(
    panels: Panels,
    comparison: Comparison | null,
    counts: Counts,
    chosen: BreakdownChoice | null = null,
  ): FakeElement {
    const container = new FakeDocument().createElement('div');
    // renderBreakdown uses only the members that FakeElement has.
    renderBreakdown(
      container as unknown as HTMLElement,
      panels,
      comparison,
      counts,
      chosen,
      ja,
      'ja',
    );
    return container;
  }

  function breakdownRows(
    panels: Panels,
    comparison: Comparison | null,
    counts: Counts,
  ): string[][] {
    return render(panels, comparison, counts)
      .all('tr')
      .map(row =>
        row.children.map(
          cell =>
            cell.textContent ||
            cell.children.map(child => child.textContent).join(''),
        ),
      );
  }

  /** Returns a score with the counts of the breakdown. */
  function score(
    counts: Pick<
      MethodScore,
      'sameCount' | 'withinOneCount' | 'belowOne' | 'unrecordedFelt'
    >,
  ): MethodScore {
    return {sameClass: 0.5, withinOne: 0.75, maxClass: 6, ...counts};
  }

  function count(felt: number, strong: number): ScenarioCount {
    return {predicted: 3000, felt, strong, maxClass: 7};
  }

  const comparison: Comparison = {
    compared: 2000,
    observedMax: 7,
    model: score({
      sameCount: 1281,
      withinOneCount: 1916,
      belowOne: 167,
      unrecordedFelt: 304,
    }),
    equation: score({
      sameCount: 867,
      withinOneCount: 1858,
      belowOne: 281,
      unrecordedFelt: 464,
    }),
    notListed: 0,
    observedWithoutPrediction: 0,
    unmatched: 0,
    unknownClasses: 0,
  };

  it('counts each row of both groups for each shown method', () => {
    expect(
      breakdownRows(panelsFor('past', 10, true), comparison, {
        model: count(2087, 55),
        equation: count(2133, 77),
      }),
    ).toEqual([
      [ja.breakdownCompared('2,000'), ja.methodModel, ja.methodEquation],
      [ja.breakdownSame, '1,281', '867'],
      [ja.breakdownWithinOne, '1,916', '1,858'],
      [ja.breakdownBelowOne, '167', '281'],
      [ja.breakdownPredicted, ja.methodModel, ja.methodEquation],
      [ja.breakdownFelt, '2,087', '2,133'],
      [ja.breakdownUnrecorded, '304', '464'],
      [ja.breakdownStrong, '55', '77'],
    ]);
  });

  it('puts each group in a table labeled by its heading', () => {
    const container = render(panelsFor('past', 10, true), comparison, {
      model: count(2087, 55),
      equation: count(2133, 77),
    });
    expect(
      container.all('table').map(table => table.attributes.get('aria-label')),
    ).toEqual([ja.breakdownCompared('2,000'), ja.breakdownPredicted]);
  });

  it('notes that within one class includes the same class', () => {
    const container = render(panelsFor('past', 10, true), comparison, {
      model: count(2087, 55),
      equation: count(2133, 77),
    });
    expect(container.all('small').map(note => note.textContent)).toEqual([
      ja.breakdownWithinOneNote,
    ]);
  });

  it('marks the stations without a record as part of the felt ones', () => {
    const container = render(panelsFor('past', 10, true), comparison, {
      model: count(2087, 55),
      equation: count(2133, 77),
    });
    const subRows = container
      .all('tr')
      .filter(row => row.className === 'sub')
      .map(row => row.children[0].textContent);
    expect(subRows).toEqual([ja.breakdownUnrecorded]);
  });

  it('leaves out the equation when it is hidden', () => {
    const shown = breakdownRows(panelsFor('past', 10, false), comparison, {
      model: count(2087, 55),
      equation: count(2133, 77),
    });
    expect(shown[0]).toEqual([ja.breakdownCompared('2,000'), ja.methodModel]);
    expect(shown[1]).toEqual([ja.breakdownSame, '1,281']);
  });

  it('lets each count above zero choose its stations', () => {
    const container = render(panelsFor('past', 10, false), comparison, {
      model: count(2087, 0),
      equation: null,
    });
    expect(
      container
        .all('button')
        .map(button => [
          button.attributes.get('data-method'),
          button.attributes.get('data-part'),
          button.textContent,
        ]),
    ).toEqual([
      ['model', 'same', '1,281'],
      ['model', 'withinOne', '1,916'],
      ['model', 'belowOne', '167'],
      ['model', 'felt', '2,087'],
      ['model', 'unrecorded', '304'],
    ]);
  });

  it('marks the chosen count as pressed', () => {
    const container = render(
      panelsFor('past', 10, true),
      comparison,
      {model: count(2087, 55), equation: count(2133, 77)},
      {method: 'equation', part: 'belowOne'},
    );
    const pressed = container
      .all('button')
      .filter(button => button.attributes.get('aria-pressed') === 'true')
      .map(button => button.textContent);
    expect(pressed).toEqual(['281']);
  });

  it('shows nothing without a comparison', () => {
    expect(
      breakdownRows(panelsFor('scenario', 10, true), null, {
        model: count(2087, 55),
        equation: count(2133, 77),
      }),
    ).toEqual([]);
  });
});
