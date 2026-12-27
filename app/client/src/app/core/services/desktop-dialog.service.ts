// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { Injectable } from '@angular/core';
import { isTauri } from '@tauri-apps/api/core';
import { open } from '@tauri-apps/plugin-dialog';
import { t } from '../i18n/i18n';

@Injectable({ providedIn: 'root' })
export class DesktopDialogService {
  isTauriSurface(): boolean {
    return isTauri();
  }

  async openDirectory(title = t('core.selectFolder')): Promise<string | null> {
    if (!this.isTauriSurface()) {
      return null;
    }

    const selection = await open({
      directory: true,
      multiple: false,
      title,
    });
    return Array.isArray(selection) ? selection[0] ?? null : selection;
  }
}
