// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {describe, expect, it} from 'vitest';

import {
  Control,
  editOf,
  focusAfter,
  focusControl,
  renderHeadings,
} from './headings';
import {LayoutEdit, Method, applyEdit, headingsOf} from './layout';
import {en} from './locales/en';

const CHOICES: readonly Method[] = [
  'observed',
  'model:a',
  'model:b',
  'equation',
];
const LAYOUT: readonly Method[] = ['observed', 'model:a', 'equation'];

function nameOf(method: Method): string {
  switch (method) {
    case 'observed':
      return 'Record';
    case 'equation':
      return 'Equation';
    case 'model:b':
      return 'Model B';
    default:
      return 'Model A';
  }
}

/** The part of an element that renderHeadings uses. */
class FakeElement {
  readonly children: FakeElement[] = [];
  readonly attributes = new Map<string, string>();
  className = '';
  textContent = '';
  value = '';
  selected = false;
  disabled = false;
  hidden = false;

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

  /** Returns the elements under this one that pass, in document order. */
  all(passes: (element: FakeElement) => boolean): FakeElement[] {
    return this.children.flatMap(child => [
      ...(passes(child) ? [child] : []),
      ...child.all(passes),
    ]);
  }

  controls(control: string): FakeElement[] {
    return this.all(
      element => element.attributes.get('data-control') === control,
    );
  }
}

class FakeDocument {
  createElement(tagName: string): FakeElement {
    return new FakeElement(tagName, this);
  }

  createElementNS(namespace: string, tagName: string): FakeElement {
    return new FakeElement(tagName, this);
  }
}

/** Renders the headings of a layout into a fake caption and returns it. */
function caption(
  layout: readonly Method[] = LAYOUT,
  shown: Method = layout[0],
): FakeElement {
  const root = new FakeDocument().createElement('div');
  root.append(new FakeDocument().createElement('p'));
  const {headings, addable} = headingsOf(layout, CHOICES);
  renderHeadings(
    // renderHeadings uses only the members that FakeElement has.
    root as unknown as HTMLElement,
    headings,
    addable,
    shown,
    nameOf,
    en,
  );
  return root;
}

function attributesOf(elements: FakeElement[], name: string): string[] {
  return elements.map(element => element.attributes.get(name) ?? '');
}

describe('focusAfter', () => {
  it.each<{
    title: string;
    layout: Method[];
    edit: LayoutEdit;
    position: number;
    control: Control;
  }>([
    {
      title: 'follows a map moved to the left',
      layout: ['observed', 'model:a', 'equation'],
      edit: {kind: 'move', position: 2, step: -1},
      position: 1,
      control: 'left',
    },
    {
      title: 'follows a map moved to the right',
      layout: ['observed', 'model:a', 'equation'],
      edit: {kind: 'move', position: 0, step: 1},
      position: 1,
      control: 'right',
    },
    {
      title: 'turns to the select at the left end',
      layout: ['observed', 'model:a', 'equation'],
      edit: {kind: 'move', position: 1, step: -1},
      position: 0,
      control: 'select',
    },
    {
      title: 'turns to the select at the right end',
      layout: ['observed', 'model:a', 'equation'],
      edit: {kind: 'move', position: 1, step: 1},
      position: 2,
      control: 'select',
    },
    {
      title: 'stays in the place of a map removed',
      layout: ['observed', 'model:a', 'equation'],
      edit: {kind: 'remove', position: 0},
      position: 0,
      control: 'select',
    },
    {
      title: 'turns to the last map when the last one is removed',
      layout: ['observed', 'model:a', 'equation'],
      edit: {kind: 'remove', position: 2},
      position: 1,
      control: 'select',
    },
    {
      title: 'turns to a map added',
      layout: ['observed', 'model:a', 'equation'],
      edit: {kind: 'add'},
      position: 3,
      control: 'select',
    },
    {
      title: 'stays on a map replaced',
      layout: ['observed', 'model:a', 'equation'],
      edit: {kind: 'replace', position: 1, method: 'model:b'},
      position: 1,
      control: 'select',
    },
  ])('$title', ({layout, edit, position, control}) => {
    const edited = applyEdit(layout, edit, CHOICES).layout;
    const {headings} = headingsOf(edited, CHOICES);
    expect(focusAfter(edit, headings)).toEqual({position, control});
  });
});

describe('editOf', () => {
  it('returns the edit of each button', () => {
    expect(editOf({position: 2, control: 'left'})).toEqual({
      kind: 'move',
      position: 2,
      step: -1,
    });
    expect(editOf({position: 1, control: 'right'})).toEqual({
      kind: 'move',
      position: 1,
      step: 1,
    });
    expect(editOf({position: 1, control: 'remove'})).toEqual({
      kind: 'remove',
      position: 1,
    });
    expect(editOf({position: 2, control: 'add'})).toEqual({kind: 'add'});
  });

  it('returns no edit for a tab or a select', () => {
    expect(editOf({position: 1, control: 'tab'})).toBeNull();
    expect(editOf({position: 1, control: 'select'})).toBeNull();
  });
});

describe('focusControl', () => {
  it('leaves the page where the reader scrolled it', () => {
    const calls: Array<FocusOptions | undefined> = [];
    const select = {
      disabled: false,
      checkVisibility: () => true,
      focus: (options?: FocusOptions) => {
        calls.push(options);
      },
    };
    const root = {querySelectorAll: () => [select]};
    focusControl(
      // focusControl uses only the members that these two have.
      root as unknown as HTMLElement,
      {position: 0, control: 'select'},
    );
    expect(calls).toEqual([{preventScroll: true}]);
  });
});

describe('renderHeadings', () => {
  it('offers the own method of each map and those on no map', () => {
    const selects = caption().controls('select');
    const options = selects.map(select =>
      select.all(element => element.tagName === 'option'),
    );
    expect(
      options.map(each =>
        each.map(option => [option.value, option.textContent]),
      ),
    ).toEqual([
      [
        ['observed', 'Record'],
        ['model:b', 'Model B'],
      ],
      [
        ['model:a', 'Model A'],
        ['model:b', 'Model B'],
      ],
      [
        ['model:b', 'Model B'],
        ['equation', 'Equation'],
      ],
    ]);
    expect(
      options.map(each =>
        each.filter(option => option.selected).map(option => option.value),
      ),
    ).toEqual([['observed'], ['model:a'], ['equation']]);
    expect(attributesOf(selects, 'aria-label')).toEqual([
      en.mapSelect(1),
      en.mapSelect(2),
      en.mapSelect(3),
    ]);
    expect(attributesOf(selects, 'data-position')).toEqual(['0', '1', '2']);
  });

  it('disables the moves at either end', () => {
    const root = caption();
    const disabled = (control: string) =>
      root.controls(control).map(button => button.disabled);
    expect(disabled('left')).toEqual([true, false, false]);
    expect(disabled('right')).toEqual([false, false, true]);
    expect(disabled('remove')).toEqual([false, false, false]);
  });

  it('disables every button but the one that adds on a single map', () => {
    const root = caption(['observed']);
    for (const control of ['left', 'right', 'remove']) {
      expect(root.controls(control).map(button => button.disabled)).toEqual([
        true,
      ]);
    }
    expect(root.controls('add').map(button => button.disabled)).toEqual([
      false,
      false,
    ]);
  });

  it.each([
    {control: 'left', label: en.mapMoveLeft},
    {control: 'right', label: en.mapMoveRight},
    {control: 'remove', label: en.mapRemove},
  ])('names the map in the label of $control', ({control, label}) => {
    const buttons = caption().controls(control);
    const labels = ['Record', 'Model A', 'Equation'].map(name => label(name));
    expect(attributesOf(buttons, 'aria-label')).toEqual(labels);
    expect(attributesOf(buttons, 'title')).toEqual(labels);
    expect(attributesOf(buttons, 'data-position')).toEqual(['0', '1', '2']);
  });

  it('ends the tabs and the last heading with a button that adds', () => {
    const [tabs, headings] = caption().children;
    const label = en.mapAdd('Model B');
    for (const part of [tabs, headings.children[2]]) {
      const [button, ...others] = part.controls('add');
      expect(others).toEqual([]);
      expect(button.attributes.get('aria-label')).toBe(label);
      expect(button.attributes.get('title')).toBe(label);
      expect(button.hidden).toBe(false);
    }
    expect(headings.controls('add')).toHaveLength(1);
  });

  it('hides the buttons that add when no map can be added', () => {
    const root = caption(['observed', 'model:a', 'model:b', 'equation']);
    expect(root.controls('add').map(button => button.hidden)).toEqual([
      true,
      true,
    ]);
  });

  it('has a tab for each map and marks the one shown', () => {
    const root = caption(['equation', 'model:a', 'observed'], 'model:a');
    const tabs = root.controls('tab');
    expect(tabs.map(tab => tab.textContent)).toEqual([
      'Equation',
      'Model A',
      'Record',
    ]);
    expect(attributesOf(tabs, 'aria-pressed')).toEqual([
      'false',
      'true',
      'false',
    ]);
    expect(attributesOf(tabs, 'data-position')).toEqual(['0', '1', '2']);
    expect(tabs.map(tab => tab.className)).toEqual([
      'key relation',
      'key learned',
      'key measured',
    ]);
    const headings = root.children[1].children;
    expect(headings.map(heading => heading.className)).toEqual([
      'heading',
      'heading shown',
      'heading',
    ]);
  });
});
