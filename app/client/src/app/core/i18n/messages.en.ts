// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

/** English interface text. `{name}` marks a value filled in by `t()`. */
export const MESSAGES_EN = {
  'nav.mainNavigation': 'Main navigation',
  'nav.mainNavigationTabs': 'Main navigation tabs',
  'nav.openHelpAndTips': 'Open Help and Tips',
  'nav.diliAgent': 'DILI Agent',
  'nav.clinicalSessions': 'Clinical Sessions',
  'nav.agents': 'Agents',
  'nav.knowledge': 'Knowledge',
  'nav.settings': 'Settings',
  'nav.switchToLightTheme': 'Switch to light theme',
  'nav.switchToDarkTheme': 'Switch to dark theme',
  'nav.switchLanguage': 'Language: English. Switch to Italian',

  'title.diliAgent': 'DILI Agent',
  'title.diliReport': 'DILI Report',
  'title.clinicalSessions': 'Clinical Sessions',
  'title.agents': 'Agents',
  'title.agentEditor': 'Agent Editor',
  'title.knowledge': 'Knowledge',
  'title.patientTimeline': 'Patient Timeline',
  'title.generalSettings': 'General Settings',
  'title.dataProcessingSettings': 'Data Processing Settings',
  'title.integrationSettings': 'Integration Settings',
  'title.providersModelsSettings': 'Providers & Models Settings',
  'title.drugMatchingSettings': 'Drug Matching Settings',
  'title.advancedSettings': 'Advanced Settings',
  'title.databaseSettings': 'Database Settings',
} as const;

export type MessageKey = keyof typeof MESSAGES_EN;
