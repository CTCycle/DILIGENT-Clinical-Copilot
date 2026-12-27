// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { GuidedTourDefinition, TipDefinition } from './guidance.types';

export const GUIDANCE_CONTENT_VERSION = 1;
const DILI_ASSESSMENT_TOUR_VERSION = 3;

export const DILI_ASSESSMENT_TOUR: GuidedTourDefinition = {
  id: 'dili-assessment-tour',
  version: DILI_ASSESSMENT_TOUR_VERSION,
  title: 'core.runADiliAssessment',
  description: 'core.aShortTourOfTheControls',
  route: '/',
  steps: [
    {
      target: '[data-guidance-target="dili-clinical-input"]',
      title: 'core.startWithTheClinicalInput',
      body: 'core.keepAnamnesisTherapyAndLaboratoryHistory',
      preferredPlacement: 'right',
    },
    {
      target: '[data-guidance-target="dili-patient-details"]',
      title: 'core.setThePatientDetails',
      body: 'core.enterThePatientNameAndVisit',
      preferredPlacement: 'left',
    },
    {
      target: '[data-guidance-target="dili-review-run"]',
      title: 'core.reviewThenRun',
      body: 'core.runOpensAShortSetupPre',
      preferredPlacement: 'top',
    },
  ],
};

export const GUIDANCE_DEFINITIONS = {
  diliFirstAssessment: {
    id: 'dili-first-assessment',
    version: GUIDANCE_CONTENT_VERSION,
    title: 'core.getStartedWithDiliAgent',
    description: 'core.structureTheClinicalInputPickAn',
  },
} as const;

export const TIPS_AND_TRICKS: readonly TipDefinition[] = [
  {
    id: 'first-assessment',
    title: 'core.runAFirstAssessment',
    body: 'core.structureTheInputPickAnAssessment',
    actionLabel: 'core.showMe',
    action: 'tour',
  },
  {
    id: 'model-roles',
    title: 'core.chooseAgentModels',
    body: 'core.eachDiliAgentPicksItsOwn',
    actionLabel: 'core.openAgents',
    action: 'agents',
  },
  {
    id: 'rag-boundary',
    title: 'core.evidenceFollowsTheAgent',
    body: 'core.eachAgentDefinesItsEvidenceSources',
  },
  {
    id: 'session-review',
    title: 'core.knowTheSessionSections',
    body: 'core.previewTheSavedReportEditIts',
    actionLabel: 'core.openClinicalSessions',
    action: 'sessions',
  },
  {
    id: 'timeline-review',
    title: 'core.reviewTimelineEvidenceAndConfidence',
    body: 'core.filterByEvidenceOrTimingThen',
    actionLabel: 'core.openClinicalSessions',
    action: 'sessions',
  },
  {
    id: 'data-maintenance',
    title: 'core.refreshLocalEvidenceOnlyWhenNeeded',
    body: 'core.knowledgeExposesExplicitCatalogAndIndex',
    actionLabel: 'core.openKnowledge',
    action: 'data',
  },
];
