// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { registerLocaleData } from '@angular/common';
import localeEnGb from '@angular/common/locales/en-GB';
import localeIt from '@angular/common/locales/it';
import { computed, signal } from '@angular/core';

import { MESSAGES_EN, MessageKey } from './messages.en';
import { MESSAGES_IT } from './messages.it';

export type { MessageKey } from './messages.en';
export type Language = 'en' | 'it';
export type MessageParams = Record<string, string | number | null | undefined>;

registerLocaleData(localeEnGb);
registerLocaleData(localeIt, 'it-IT');

const LANGUAGE_STORAGE_KEY = 'diligent.language';
const LOCALES: Record<Language, string> = { en: 'en-GB', it: 'it-IT' };
const CATALOGS: Record<Language, Record<MessageKey, string>> = { en: MESSAGES_EN, it: MESSAGES_IT };

function readStoredLanguage(): Language | null {
  try {
    const value = globalThis.localStorage?.getItem(LANGUAGE_STORAGE_KEY);
    return value === 'en' || value === 'it' ? value : null;
  } catch {
    return null;
  }
}

/** The stored choice, then the system language, then English. */
export function resolveInitialLanguage(): Language {
  return readStoredLanguage() ?? (/^it\b/i.test(globalThis.navigator?.language ?? '') ? 'it' : 'en');
}

const current = signal<Language>(resolveInitialLanguage());

export const language = current.asReadonly();
/** BCP 47 locale for dates and numbers in the current language. */
export const locale = computed(() => LOCALES[current()]);

export function setLanguage(next: Language): void {
  current.set(next);
  try {
    globalThis.localStorage?.setItem(LANGUAGE_STORAGE_KEY, next);
  } catch {
    // Storage may be unavailable; the choice then lasts for this session only.
  }
}

/**
 * Translates a message in the current language. It reads a signal, so templates and
 * computed values update on a language change; never store the result in a constant.
 */
export function t(key: MessageKey, params?: MessageParams): string {
  const message = CATALOGS[current()][key];
  return params
    ? message.replace(/\{(\w+)\}/g, (placeholder, name: string) => (name in params ? `${params[name] ?? ''}` : placeholder))
    : message;
}
