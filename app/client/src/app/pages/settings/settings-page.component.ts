// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { Component } from '@angular/core';
import { RouterLink, RouterLinkActive, RouterOutlet } from '@angular/router';
import { TranslatePipe } from '../../core/i18n/translate.pipe';

@Component({
  selector: 'app-settings-page',
  standalone: true,
  imports: [RouterLink, RouterLinkActive, RouterOutlet, TranslatePipe],
  templateUrl: './settings-page.component.html',
  styleUrl: './settings-page.component.scss',
})
export class SettingsPageComponent {
  readonly navItems = [
    { path: '/settings/general', label: 'settings.general' },
    { path: '/settings/data', label: 'settings.dataProcessing' },
    { path: '/settings/integrations', label: 'settings.integrations' },
    { path: '/settings/providers', label: 'settings.providersModels' },
    { path: '/settings/matching', label: 'settings.drugMatching' },
    { path: '/settings/advanced', label: 'settings.advanced' },
    { path: '/settings/database', label: 'settings.database' },
  ] as const;
}
