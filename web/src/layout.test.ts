// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import type {ModelEntry} from './hosted';
import {
  Heading,
  LAYOUT_KEY,
  LOCAL_MODEL,
  LayoutEdit,
  MAX_MAPS,
  Method,
  ModelMethod,
  allMethods,
  applyEdit,
  choicesFor,
  defaultLayout,
  headingsOf,
  mapsOf,
  modelId,
  modelMethod,
  readLayout,
  readLoadingLayout,
  storeLayout,
  withLocalModel,
} from './layout';

const STATION_TERM: ModelMethod = 'model:station-term';
const NO_ARV: ModelMethod = 'model:no-arv';
const OBSERVED: Method = 'observed';
const EQUATION: Method = 'equation';

const PAST: Method[] = [OBSERVED, STATION_TERM, NO_ARV, EQUATION];
const SCENARIO: Method[] = [STATION_TERM, NO_ARV, EQUATION];
/** A past quake deeper than 150 km. */
const DEEP: Method[] = [OBSERVED, STATION_TERM, NO_ARV];

function model(id: string, shown: boolean): ModelEntry {
  return {id, file: `${id}.lgbm`, name: {en: id, ja: id}, shown};
}

function storageOf(text: string | null): Pick<Storage, 'getItem'> {
  return {getItem: key => (key === LAYOUT_KEY ? text : null)};
}

interface EditCase {
  edit: LayoutEdit;
  /** Whether the headings offer the edit. */
  offered: boolean;
}

/** Returns every edit of the maps, with the methods given to put in. */
function editsOf(
  headings: Heading[],
  addable: Method | null,
  methods: Method[],
): EditCase[] {
  return [
    {edit: {kind: 'add'}, offered: addable !== null},
    ...headings.flatMap((heading, position): EditCase[] => [
      {edit: {kind: 'move', position, step: -1}, offered: heading.canMoveLeft},
      {edit: {kind: 'move', position, step: 1}, offered: heading.canMoveRight},
      {edit: {kind: 'remove', position}, offered: heading.canRemove},
      ...methods.map((method): EditCase => ({
        edit: {kind: 'replace', position, method},
        offered: method !== heading.method && heading.options.includes(method),
      })),
    ]),
  ];
}

describe('modelMethod and modelId', () => {
  it('turn the id of a model into its method and back', () => {
    expect(modelMethod('no-arv')).toBe(NO_ARV);
    expect(modelId(NO_ARV)).toBe('no-arv');
    expect(modelId(LOCAL_MODEL)).toBe('local');
  });

  it('give no id to the other methods', () => {
    expect(modelId(OBSERVED)).toBeNull();
    expect(modelId(EQUATION)).toBeNull();
  });
});

describe('allMethods', () => {
  const models = [
    model('station-term', /* shown= */ true),
    model('no-arv', /* shown= */ false),
  ];

  it('lists the models between the observed classes and the equation', () => {
    expect(allMethods(models, /* hasLocal= */ true)).toEqual([
      OBSERVED,
      STATION_TERM,
      NO_ARV,
      LOCAL_MODEL,
      EQUATION,
    ]);
  });

  it('leaves out the model from a file when none was read', () => {
    expect(allMethods(models, /* hasLocal= */ false)).toEqual([
      OBSERVED,
      STATION_TERM,
      NO_ARV,
      EQUATION,
    ]);
  });
});

describe('choicesFor', () => {
  it.each([
    {
      mode: 'past',
      depth: 150,
      expected: [OBSERVED, STATION_TERM, NO_ARV, EQUATION],
    },
    {mode: 'past', depth: 150.1, expected: [OBSERVED, STATION_TERM, NO_ARV]},
    {mode: 'scenario', depth: 10, expected: [STATION_TERM, NO_ARV, EQUATION]},
    {mode: 'scenario', depth: 363, expected: [STATION_TERM, NO_ARV]},
  ] as const)(
    'offers $expected for a $mode view at $depth km',
    ({mode, depth, expected}) => {
      expect(choicesFor(PAST, mode, depth)).toEqual(expected);
    },
  );
});

describe('defaultLayout', () => {
  it('puts the shown model between the observed classes and equation', () => {
    const models = [
      model('station-term', /* shown= */ true),
      model('no-arv', /* shown= */ false),
    ];
    expect(defaultLayout(models)).toEqual([OBSERVED, STATION_TERM, EQUATION]);
  });

  it('keeps the first two of the shown models', () => {
    const models = [
      model('station-term', /* shown= */ true),
      model('no-arv', /* shown= */ true),
      model('third', /* shown= */ true),
    ];
    expect(defaultLayout(models)).toEqual([
      OBSERVED,
      STATION_TERM,
      NO_ARV,
      EQUATION,
    ]);
  });
});

describe('mapsOf', () => {
  it.each([
    {
      layout: [OBSERVED, STATION_TERM, EQUATION],
      choices: SCENARIO,
      expected: [STATION_TERM, EQUATION],
    },
    {layout: [OBSERVED], choices: SCENARIO, expected: [STATION_TERM]},
    {layout: [OBSERVED], choices: PAST, expected: [OBSERVED]},
    {
      layout: [OBSERVED, EQUATION, STATION_TERM],
      choices: DEEP,
      expected: [OBSERVED, STATION_TERM],
    },
    {layout: [EQUATION], choices: DEEP, expected: [STATION_TERM]},
  ])(
    'shows $expected for $layout among $choices',
    ({layout, choices, expected}) => {
      expect(mapsOf(layout, choices)).toEqual(expected);
    },
  );
});

describe('headingsOf', () => {
  it('offers its own method and those not in the layout', () => {
    const {headings, addable} = headingsOf(
      [OBSERVED, STATION_TERM, EQUATION],
      PAST,
    );
    expect(headings).toEqual([
      {
        method: OBSERVED,
        options: [OBSERVED, NO_ARV],
        canMoveLeft: false,
        canMoveRight: true,
        canRemove: true,
      },
      {
        method: STATION_TERM,
        options: [STATION_TERM, NO_ARV],
        canMoveLeft: true,
        canMoveRight: true,
        canRemove: true,
      },
      {
        method: EQUATION,
        options: [NO_ARV, EQUATION],
        canMoveLeft: true,
        canMoveRight: false,
        canRemove: true,
      },
    ] satisfies Heading[]);
    expect(addable).toBe(NO_ARV);
  });

  it('keeps the only map', () => {
    expect(headingsOf([OBSERVED], PAST).headings[0].canRemove).toBe(false);
  });

  it('offers no fifth map', () => {
    expect(
      headingsOf(
        [OBSERVED, STATION_TERM, NO_ARV, EQUATION],
        [...PAST, LOCAL_MODEL],
      ).addable,
    ).toBeNull();
  });

  it('counts the hidden methods against the cap', () => {
    const layout = [OBSERVED, STATION_TERM, NO_ARV, EQUATION];
    expect(
      headingsOf(layout, [STATION_TERM, NO_ARV, LOCAL_MODEL]).addable,
    ).toBeNull();
  });

  it('offers no observed map for a scenario', () => {
    const {headings, addable} = headingsOf([STATION_TERM], SCENARIO);
    expect(headings[0].options).toEqual([STATION_TERM, NO_ARV, EQUATION]);
    expect(addable).toBe(NO_ARV);
  });

  it('offers no equation deeper than 150 km', () => {
    const {headings, addable} = headingsOf([STATION_TERM], DEEP);
    expect(headings[0].options).toEqual([OBSERVED, STATION_TERM, NO_ARV]);
    expect(addable).toBe(OBSERVED);
  });
});

describe('applyEdit', () => {
  it.each<{
    layout: Method[];
    edit: LayoutEdit;
    choices: Method[];
    expected: Method[];
    shown: Method;
  }>([
    {
      layout: [OBSERVED, STATION_TERM, EQUATION],
      edit: {kind: 'replace', position: 1, method: NO_ARV},
      choices: PAST,
      expected: [OBSERVED, NO_ARV, EQUATION],
      shown: NO_ARV,
    },
    {
      layout: [OBSERVED, STATION_TERM, EQUATION],
      edit: {kind: 'replace', position: 0, method: NO_ARV},
      choices: SCENARIO,
      expected: [OBSERVED, NO_ARV, EQUATION],
      shown: NO_ARV,
    },
    {
      layout: [OBSERVED, STATION_TERM, EQUATION],
      edit: {kind: 'move', position: 1, step: 1},
      choices: PAST,
      expected: [OBSERVED, EQUATION, STATION_TERM],
      shown: STATION_TERM,
    },
    {
      layout: [STATION_TERM, OBSERVED, EQUATION],
      edit: {kind: 'move', position: 0, step: 1},
      choices: SCENARIO,
      expected: [EQUATION, OBSERVED, STATION_TERM],
      shown: STATION_TERM,
    },
    {
      layout: [OBSERVED, EQUATION, STATION_TERM],
      edit: {kind: 'move', position: 0, step: 1},
      choices: DEEP,
      expected: [STATION_TERM, EQUATION, OBSERVED],
      shown: OBSERVED,
    },
    {
      layout: [OBSERVED, STATION_TERM, EQUATION],
      edit: {kind: 'add'},
      choices: DEEP,
      expected: [OBSERVED, STATION_TERM, EQUATION, NO_ARV],
      shown: NO_ARV,
    },
    {
      layout: [OBSERVED, STATION_TERM, EQUATION],
      edit: {kind: 'remove', position: 2},
      choices: PAST,
      expected: [OBSERVED, STATION_TERM],
      shown: STATION_TERM,
    },
    {
      layout: [OBSERVED, STATION_TERM, EQUATION],
      edit: {kind: 'remove', position: 0},
      choices: PAST,
      expected: [STATION_TERM, EQUATION],
      shown: STATION_TERM,
    },
    {
      layout: [OBSERVED, STATION_TERM],
      edit: {kind: 'add'},
      choices: PAST,
      expected: [OBSERVED, STATION_TERM, NO_ARV],
      shown: NO_ARV,
    },
    {
      layout: [STATION_TERM, EQUATION],
      edit: {kind: 'add'},
      choices: PAST,
      expected: [STATION_TERM, EQUATION, OBSERVED],
      shown: OBSERVED,
    },
    {
      layout: [OBSERVED],
      edit: {kind: 'replace', position: 0, method: EQUATION},
      choices: SCENARIO,
      expected: [OBSERVED, EQUATION],
      shown: EQUATION,
    },
    {
      layout: [OBSERVED],
      edit: {kind: 'add'},
      choices: SCENARIO,
      expected: [OBSERVED, STATION_TERM, NO_ARV],
      shown: NO_ARV,
    },
  ])(
    'makes $expected from $layout by $edit',
    ({layout, edit, choices, expected, shown}) => {
      expect(applyEdit(layout, edit, choices)).toEqual({
        layout: expected,
        shown,
      });
    },
  );

  it.each<{
    layout: Method[];
    edit: LayoutEdit;
    choices: Method[];
    shown: Method;
  }>([
    {
      layout: [OBSERVED, STATION_TERM, EQUATION],
      edit: {kind: 'move', position: 0, step: -1},
      choices: PAST,
      shown: OBSERVED,
    },
    {
      layout: [OBSERVED, STATION_TERM, EQUATION],
      edit: {kind: 'move', position: 2, step: 1},
      choices: PAST,
      shown: EQUATION,
    },
    {
      layout: [OBSERVED],
      edit: {kind: 'remove', position: 0},
      choices: PAST,
      shown: OBSERVED,
    },
    {
      layout: [OBSERVED],
      edit: {kind: 'remove', position: 0},
      choices: SCENARIO,
      shown: STATION_TERM,
    },
    {
      layout: [OBSERVED, STATION_TERM, EQUATION],
      edit: {kind: 'replace', position: 1, method: STATION_TERM},
      choices: PAST,
      shown: STATION_TERM,
    },
    {
      layout: [OBSERVED, STATION_TERM, EQUATION],
      edit: {kind: 'replace', position: 1, method: EQUATION},
      choices: PAST,
      shown: STATION_TERM,
    },
    {
      layout: [OBSERVED, STATION_TERM, EQUATION],
      edit: {kind: 'replace', position: 3, method: NO_ARV},
      choices: PAST,
      shown: OBSERVED,
    },
    {
      layout: [OBSERVED, STATION_TERM, NO_ARV, EQUATION],
      edit: {kind: 'add'},
      choices: [STATION_TERM, NO_ARV, LOCAL_MODEL],
      shown: STATION_TERM,
    },
    {
      layout: [OBSERVED, STATION_TERM, EQUATION],
      edit: {kind: 'remove', position: -1},
      choices: PAST,
      shown: OBSERVED,
    },
    {
      layout: [OBSERVED, STATION_TERM, EQUATION],
      edit: {kind: 'move', position: 0.5, step: 1},
      choices: PAST,
      shown: OBSERVED,
    },
  ])('leaves $layout as it was for $edit', ({layout, edit, choices, shown}) => {
    expect(applyEdit(layout, edit, choices)).toEqual({layout, shown});
  });

  it('changes a layout for exactly the edits that the headings offer', () => {
    const layouts: Method[][] = [
      [OBSERVED],
      [EQUATION],
      [STATION_TERM],
      [OBSERVED, STATION_TERM, EQUATION],
      [OBSERVED, EQUATION, STATION_TERM],
      [EQUATION, NO_ARV],
      [OBSERVED, STATION_TERM, NO_ARV, EQUATION],
    ];
    const methods: Method[] = [...PAST, LOCAL_MODEL];
    for (const layout of layouts) {
      for (const choices of [methods, PAST, SCENARIO, DEEP]) {
        const {headings, addable} = headingsOf(layout, choices);
        const edits = editsOf(headings, addable, methods);
        for (const {edit, offered} of edits) {
          const {layout: result, shown} = applyEdit(layout, edit, choices);
          const context = JSON.stringify({layout, choices, edit});
          if (offered) {
            expect(result, context).not.toEqual(layout);
            expect(result.length, context).toBeLessThanOrEqual(MAX_MAPS);
            expect(new Set(result).size, context).toBe(result.length);
            if (edit.kind === 'add') {
              expect(result, context).toContain(addable);
              expect(shown, context).toBe(addable);
            } else if (edit.kind === 'replace') {
              expect(result, context).toContain(edit.method);
              expect(shown, context).toBe(edit.method);
              const replaced = headings[edit.position].method;
              expect(result, context).not.toContain(replaced);
            }
          } else {
            expect(result, context).toEqual(layout);
          }
        }
      }
    }
  });
});

describe('withLocalModel', () => {
  it.each([
    {
      layout: [OBSERVED, STATION_TERM, EQUATION],
      expected: [OBSERVED, LOCAL_MODEL, EQUATION],
    },
    {
      layout: [OBSERVED, STATION_TERM, NO_ARV, EQUATION],
      expected: [OBSERVED, LOCAL_MODEL, NO_ARV, EQUATION],
    },
    {
      layout: [OBSERVED, STATION_TERM, LOCAL_MODEL],
      expected: [OBSERVED, STATION_TERM, LOCAL_MODEL],
    },
    {layout: [OBSERVED, EQUATION], expected: [OBSERVED, EQUATION, LOCAL_MODEL]},
  ])('makes $expected from $layout', ({layout, expected}) => {
    expect(withLocalModel(layout)).toEqual(expected);
  });
});

describe('readLayout', () => {
  const methods: Method[] = [
    OBSERVED,
    STATION_TERM,
    NO_ARV,
    LOCAL_MODEL,
    EQUATION,
  ];

  it.each([
    {
      stored: ['observed', 'model:old', 'equation'],
      expected: [OBSERVED, EQUATION],
    },
    {
      stored: [STATION_TERM, STATION_TERM, OBSERVED, STATION_TERM],
      expected: [STATION_TERM, OBSERVED],
    },
    {
      stored: [EQUATION, EQUATION, NO_ARV, STATION_TERM, OBSERVED, LOCAL_MODEL],
      expected: [EQUATION, NO_ARV, STATION_TERM, OBSERVED],
    },
    {stored: [1, null, {}, [OBSERVED], STATION_TERM], expected: [STATION_TERM]},
  ])('reads $stored as $expected', ({stored, expected}) => {
    const storage = storageOf(JSON.stringify(stored));
    expect(readLayout(storage, methods)).toEqual(expected);
  });

  it.each([
    null,
    'not JSON',
    'null',
    '"observed"',
    '{"0":"observed"}',
    '[]',
    '["model:old",2]',
  ])('reads no layout from %j', text => {
    expect(readLayout(storageOf(text), methods)).toBeNull();
  });

  it('reads no layout from a storage that throws', () => {
    const storage: Pick<Storage, 'getItem'> = {
      getItem: () => {
        throw new Error('denied');
      },
    };
    expect(readLayout(storage, methods)).toBeNull();
  });

  it('reads no layout without a storage', () => {
    expect(readLayout(null, methods)).toBeNull();
  });
});

describe('readLoadingLayout', () => {
  it.each<{stored: unknown[]; expected: Method[]}>([
    {
      stored: [EQUATION, 'model:old', OBSERVED],
      expected: [EQUATION, 'model:old', OBSERVED],
    },
    {
      stored: [OBSERVED, OBSERVED, NO_ARV, EQUATION, STATION_TERM, 'model:old'],
      expected: [OBSERVED, NO_ARV, EQUATION, STATION_TERM],
    },
    {
      stored: [1, null, [OBSERVED], 'other', LOCAL_MODEL, STATION_TERM],
      expected: [STATION_TERM],
    },
  ])('reads $stored as $expected', ({stored, expected}) => {
    expect(readLoadingLayout(storageOf(JSON.stringify(stored)))).toEqual(
      expected,
    );
  });

  it.each([null, 'not JSON', '{"0":"observed"}', '[]', '["model:local"]'])(
    'reads no layout from %j',
    text => {
      expect(readLoadingLayout(storageOf(text))).toBeNull();
    },
  );

  it('reads no layout without a storage', () => {
    expect(readLoadingLayout(null)).toBeNull();
  });
});

describe('storeLayout', () => {
  it('stores a layout that readLayout reads back', () => {
    const items = new Map<string, string>();
    const storage: Pick<Storage, 'getItem' | 'setItem'> = {
      getItem: key => items.get(key) ?? null,
      setItem: (key, value) => {
        items.set(key, value);
      },
    };
    storeLayout(storage, [EQUATION, STATION_TERM, OBSERVED]);
    expect(readLayout(storage, [OBSERVED, STATION_TERM, EQUATION])).toEqual([
      EQUATION,
      STATION_TERM,
      OBSERVED,
    ]);
  });

  it('keeps the exception of a full storage to itself', () => {
    const storage: Pick<Storage, 'setItem'> = {
      setItem: () => {
        throw new Error('full');
      },
    };
    expect(() => storeLayout(storage, [OBSERVED])).not.toThrow();
  });

  it('does nothing without a storage', () => {
    expect(() => storeLayout(null, [OBSERVED])).not.toThrow();
  });
});
