import React from 'react';
import ReactDOM from 'react-dom/client';
import { QueryClientProvider } from '@tanstack/react-query';
import { createStudioQueryClient } from '@/api/queryClient';
import { StudioRegionBoundary } from '@/components/activity/StudioRegion';
import App from './App';
import './index.css';
import '@xyflow/react/dist/style.css';
import { showScrollbarsWhileScrolling } from '@/components/ui/scrollbars';
import { watchShownErrors } from '@/api/shownErrors';
import { declareCapture } from '@/features/interfaceNotes/capture';

showScrollbarsWhileScrolling();
watchShownErrors(document.body);
declareCapture();
const queryClient = createStudioQueryClient();
const query = new URLSearchParams(window.location.search);

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <StudioRegionBoundary name="studio" recoveryLabel="reload">
      <QueryClientProvider client={queryClient}>
        <App projectId={query.get('project')} activity={query.get('activity') === '1'} />
      </QueryClientProvider>
    </StudioRegionBoundary>
  </React.StrictMode>
);
