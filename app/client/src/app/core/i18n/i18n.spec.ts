// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { Component } from '@angular/core';
import { TestBed } from '@angular/core/testing';
import { Router, Routes, TitleStrategy, provideRouter } from '@angular/router';

import { routes } from '../../app.routes';
import { normalizeThrownError } from '../services/http-api';
import { formatAppDateTime } from '../utils/date-formatting';
import { language, resolveInitialLanguage, setLanguage } from './i18n';
import { MESSAGES_EN, MessageKey } from './messages.en';
import { MESSAGES_IT } from './messages.it';
import { TranslatePipe } from './translate.pipe';
import { TranslatedTitleStrategy } from './translated-title.strategy';

const STORAGE_KEY = 'diligent.language';
const placeholders = (message: string) => [...message.matchAll(/\{\w+\}/g)].map(String).sort();

@Component({ imports: [TranslatePipe], template: `{{ 'nav.settings' | t }}` })
class HostComponent {}

describe('i18n', () => {
  afterEach(() => {
    setLanguage('en');
    localStorage.removeItem(STORAGE_KEY);
    vi.restoreAllMocks();
  });

  it('starts from the stored choice, then the system language, then English', () => {
    const system = vi.spyOn(navigator, 'language', 'get');
    localStorage.removeItem(STORAGE_KEY);
    system.mockReturnValue('de-DE');
    expect(resolveInitialLanguage()).toBe('en');
    system.mockReturnValue('it-CH');
    expect(resolveInitialLanguage()).toBe('it');
    localStorage.setItem(STORAGE_KEY, 'en');
    expect(resolveInitialLanguage()).toBe('en');
    localStorage.setItem(STORAGE_KEY, 'xx');
    expect(resolveInitialLanguage()).toBe('it');
  });

  it('updates rendered text and dates and remembers the choice', async () => {
    const fixture = TestBed.createComponent(HostComponent);
    await fixture.whenStable();
    expect(fixture.nativeElement.textContent).toContain('Settings');
    expect(formatAppDateTime('2026-08-05T10:00:00')).toContain('Aug');

    setLanguage('it');
    await fixture.whenStable();
    expect(language()).toBe('it');
    expect(fixture.nativeElement.textContent).toContain('Impostazioni');
    expect(formatAppDateTime('2026-08-05T10:00:00')).toContain('ago');
    expect(localStorage.getItem(STORAGE_KEY)).toBe('it');
  });

  it('keeps the page title and document language in step', async () => {
    TestBed.configureTestingModule({
      providers: [
        provideRouter([{ path: 'x', component: HostComponent, title: 'title.agents' }]),
        { provide: TitleStrategy, useExisting: TranslatedTitleStrategy },
      ],
    });
    await TestBed.inject(Router).navigateByUrl('/x');
    TestBed.tick();
    expect(document.title).toBe('Agents | DILIGENT');

    setLanguage('it');
    TestBed.tick();
    expect(document.title).toBe('Agenti | DILIGENT');
    expect(document.documentElement.lang).toBe('it');
  });

  it('uses catalog keys for every route title', () => {
    const titles = (items: Routes): unknown[] => items.flatMap((route) => [route.title, ...titles(route.children ?? [])]);
    for (const title of titles(routes)) {
      if (title) expect(MESSAGES_EN).toHaveProperty([title as string]);
    }
  });

  it('keeps the same placeholders in both languages', () => {
    for (const key of Object.keys(MESSAGES_EN) as MessageKey[]) {
      expect(placeholders(MESSAGES_IT[key]), key).toEqual(placeholders(MESSAGES_EN[key]));
    }
  });

  it('keeps request errors displayable by the HTTP safety filter in both languages', () => {
    for (const key of Object.keys(MESSAGES_EN) as MessageKey[]) {
      if (!MESSAGES_EN[key].startsWith('[ERROR]')) continue;
      for (const message of [MESSAGES_EN[key], MESSAGES_IT[key]]) {
        expect(normalizeThrownError(new Error(message), 'hidden')).toBe(message);
      }
    }
  });
});
