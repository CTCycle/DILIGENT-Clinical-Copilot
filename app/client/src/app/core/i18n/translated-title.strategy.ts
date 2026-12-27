// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { Injectable, effect, inject, signal } from '@angular/core';
import { Title } from '@angular/platform-browser';
import { RouterStateSnapshot, TitleStrategy } from '@angular/router';

import { MessageKey, language, t } from './i18n';

/** Route titles are message keys; the document title and language follow the current language. */
@Injectable({ providedIn: 'root' })
export class TranslatedTitleStrategy extends TitleStrategy {
  private readonly title = inject(Title);
  private readonly titleKey = signal<MessageKey | null>(null);

  constructor() {
    super();
    effect(() => {
      document.documentElement.lang = language() === 'it' ? 'it' : 'en-GB';
      const key = this.titleKey();
      if (key) this.title.setTitle(`${t(key)} | DILIGENT`);
    });
  }

  override updateTitle(snapshot: RouterStateSnapshot): void {
    this.titleKey.set((this.buildTitle(snapshot) as MessageKey | undefined) ?? null);
  }
}
