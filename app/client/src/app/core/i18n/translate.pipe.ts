// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { Pipe, PipeTransform } from '@angular/core';

import { MessageKey, MessageParams, t } from './i18n';

/** Impure so that a language change is picked up although the key stays the same. */
@Pipe({ name: 't', pure: false })
export class TranslatePipe implements PipeTransform {
  transform(key: MessageKey, params?: MessageParams): string {
    return t(key, params);
  }
}
