// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview The headings of the maps, whose controls choose what each map
 * shows, move, close, and add maps. A phone has a tab for each map instead and
 * the heading of the one it shows.
 */

import {methodClassName} from './labels';
import type {Heading, LayoutEdit, Method} from './layout';
import {Messages} from './messages';

/** A control of a heading that can have the focus after an edit. */
export type Control = 'select' | 'left' | 'right' | 'remove';

/** A control over the maps, and the position of the map it is for. */
interface ControlPlace {
  position: number;
  control: Control | 'add' | 'tab';
}

const SVG = 'http://www.w3.org/2000/svg';

/**
 * Returns where the focus goes after an edit, so that the keyboard keeps its
 * place.
 */
export function focusAfter(
  edit: LayoutEdit,
  headings: readonly Heading[],
): {position: number; control: Control} {
  const last = headings.length - 1;
  switch (edit.kind) {
    case 'move': {
      const position = edit.position + edit.step;
      const heading = headings[position];
      if (edit.step === -1) {
        return {position, control: heading?.canMoveLeft ? 'left' : 'select'};
      }
      return {position, control: heading?.canMoveRight ? 'right' : 'select'};
    }
    case 'remove':
      return {position: Math.min(edit.position, last), control: 'select'};
    case 'replace':
      return {position: edit.position, control: 'select'};
    case 'add':
      return {position: last, control: 'select'};
    default: {
      const unknown: never = edit;
      throw new Error(`no edit for ${JSON.stringify(unknown)}`);
    }
  }
}

/** Returns the edit of a button, or null for a tab or a select. */
export function editOf({position, control}: ControlPlace): LayoutEdit | null {
  switch (control) {
    case 'left':
      return {kind: 'move', position, step: -1};
    case 'right':
      return {kind: 'move', position, step: 1};
    case 'remove':
      return {kind: 'remove', position};
    case 'add':
      return {kind: 'add'};
    default:
      return null;
  }
}

/** Returns the control that a node of the headings belongs to, or null. */
export function controlAt(
  root: HTMLElement,
  node: EventTarget | null,
): ControlPlace | null {
  const element =
    node instanceof Element && root.contains(node)
      ? node.closest<HTMLElement>('[data-control]')
      : null;
  if (element === null) {
    return null;
  }
  return {
    // renderHeadings writes both: a number, and the name of a control.
    position: Number(element.dataset.position),
    control: element.dataset.control as ControlPlace['control'],
  };
}

/**
 * Moves the focus to a control, or to the select of its heading when that
 * control is disabled or not on screen. The page does not scroll to it, since
 * the reader may have moved on while a model loaded.
 */
export function focusControl(root: HTMLElement, place: ControlPlace): void {
  const usable = (control: ControlPlace['control']) =>
    [
      ...root.querySelectorAll<HTMLButtonElement | HTMLSelectElement>(
        `[data-position="${place.position}"][data-control="${control}"]`,
      ),
    ].find(element => !element.disabled && element.checkVisibility());
  (usable(place.control) ?? usable('select'))?.focus({preventScroll: true});
}

/**
 * Replaces the content of the caption over the maps with the tabs and the
 * headings. Both end with a button that adds a map, of which the page shows
 * one at a time.
 * @param addable The method that a new map would show, or null for none.
 * @param shown The map that a phone shows.
 */
export function renderHeadings(
  root: HTMLElement,
  headings: readonly Heading[],
  addable: Method | null,
  shown: Method,
  nameOf: (method: Method) => string,
  messages: Messages,
): void {
  const document = root.ownerDocument;
  const addButton = () => {
    const button = iconButton(
      document,
      {position: headings.length - 1, control: 'add'},
      'i-plus',
      addable === null ? '' : messages.mapAdd(nameOf(addable)),
    );
    button.hidden = addable === null;
    return button;
  };

  const tabs = box(document, 'map-tabs');
  tabs.append(
    ...headings.map(({method}, position) => {
      const tab = document.createElement('button');
      tab.className = `key ${methodClassName(method)}`;
      tab.textContent = nameOf(method);
      tab.setAttribute('type', 'button');
      tab.setAttribute('aria-pressed', String(method === shown));
      markControl(tab, {position, control: 'tab'});
      return tab;
    }),
    addButton(),
  );

  // Each heading takes the room of the widest name, so that either all of
  // them or none break before their buttons.
  const names = headings.map(({method}) => nameOf(method)).join('\n');
  const row = box(document, 'headings');
  row.append(
    ...headings.map((heading, position) => {
      const name = box(
        document,
        `heading-name ${methodClassName(heading.method)}`,
      );
      name.setAttribute('data-names', names);
      const choice = box(document, 'heading-choice');
      choice.append(
        methodSelect(document, heading, position, nameOf, messages),
        icon(document, 'i-down'),
      );
      name.append(choice);
      const buttons = box(document, 'heading-buttons');
      buttons.append(
        ...headingButtons(
          document,
          heading,
          position,
          nameOf(heading.method),
          messages,
        ),
      );
      if (position === headings.length - 1) {
        buttons.append(addButton());
      }
      const element = box(
        document,
        heading.method === shown ? 'heading shown' : 'heading',
      );
      element.append(name, buttons);
      return element;
    }),
  );
  root.replaceChildren(tabs, row);
}

function methodSelect(
  document: Document,
  heading: Heading,
  position: number,
  nameOf: (method: Method) => string,
  messages: Messages,
): HTMLSelectElement {
  const select = document.createElement('select');
  const label = messages.mapSelect(position + 1);
  select.setAttribute('title', label);
  select.setAttribute('aria-label', label);
  markControl(select, {position, control: 'select'});
  select.append(
    ...heading.options.map(method => {
      const option = document.createElement('option');
      option.value = method;
      option.textContent = nameOf(method);
      option.selected = method === heading.method;
      return option;
    }),
  );
  return select;
}

/** Returns the buttons that move and close a map. */
function headingButtons(
  document: Document,
  heading: Heading,
  position: number,
  name: string,
  messages: Messages,
): HTMLButtonElement[] {
  const left = iconButton(
    document,
    {position, control: 'left'},
    'i-down',
    messages.mapMoveLeft(name),
  );
  left.disabled = !heading.canMoveLeft;
  const right = iconButton(
    document,
    {position, control: 'right'},
    'i-down',
    messages.mapMoveRight(name),
  );
  right.disabled = !heading.canMoveRight;
  const remove = iconButton(
    document,
    {position, control: 'remove'},
    'i-close',
    messages.mapRemove(name),
  );
  remove.disabled = !heading.canRemove;
  return [left, right, remove];
}

function iconButton(
  document: Document,
  place: ControlPlace,
  iconId: string,
  label: string,
): HTMLButtonElement {
  const button = document.createElement('button');
  button.setAttribute('type', 'button');
  button.setAttribute('title', label);
  button.setAttribute('aria-label', label);
  markControl(button, place);
  button.append(icon(document, iconId));
  return button;
}

/** Marks an element as a control, for controlAt and focusControl to find. */
function markControl(element: HTMLElement, place: ControlPlace): void {
  element.setAttribute('data-position', String(place.position));
  element.setAttribute('data-control', place.control);
}

/** Returns an icon of the sprite in index.html. */
function icon(document: Document, id: string): SVGElement {
  const use = document.createElementNS(SVG, 'use');
  use.setAttribute('href', `#${id}`);
  const created = document.createElementNS(SVG, 'svg');
  created.setAttribute('class', 'icon');
  created.append(use);
  return created;
}

function box(document: Document, className: string): HTMLElement {
  const created = document.createElement('div');
  created.className = className;
  return created;
}
