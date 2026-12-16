import { lazy, Suspense, useEffect, useLayoutEffect } from 'react';
import { usePrefetchQuery, useQuery } from '@tanstack/react-query';
import { openProjectFolder } from '@/api/projectFolders';
import { answerKind } from '@/api/request';
import { shownError } from '@/api/shownErrors';
import { StudioJobsProvider } from '@/hooks/useStudioJobs';
import { StudioActivityPane } from '@/components/activity/StudioActivity';
import { Button } from '@/components/ui/Button';
import { lastSeenQuery } from '@/features/projectFolder/lastSeen';
import { ProjectlessWindow, ProjectWindowPage } from '@/features/projectWindow/ProjectWindow';
import { representedDocumentMoved } from '@/features/projectWindow/studioTitleBar';
import { StartPage } from '@/features/projectWindow/StartPage';
import { StudioName } from '@/help/StudioName';

const StudioProjectWorkspace = lazy(() => import('@/features/projectFolder/SavedTrainWorkspace'));

function ProjectEntry({ requestedId }: { requestedId: string }) {
  usePrefetchQuery(lastSeenQuery(requestedId));
  const project = useQuery({
    queryKey: ['studio-entry-project', requestedId],
    queryFn: ({ signal }) => openProjectFolder(requestedId, signal),
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
    staleTime: Infinity,
  });
  const id = project.data?.snapshot.project_id;
  useLayoutEffect(() => {
    if (!id || id === requestedId) return;
    const url = new URL(window.location.href);
    url.searchParams.set('project', id);
    window.history.replaceState(window.history.state, '', url);
  }, [id, requestedId]);
  const readable = project.data ? true : answerKind(project.error) === 'refused' ? false : undefined;
  useEffect(() => {
    if (readable !== undefined) representedDocumentMoved();
  }, [readable]);

  if (project.data) return (
    <StudioJobsProvider key={id} projectId={project.data.snapshot.project_id}>
      <Suspense fallback={<ProjectlessWindow pending />}>
        <StudioProjectWorkspace document={project.data} />
      </Suspense>
    </StudioJobsProvider>
  );
  if (project.isError && !project.isFetching) return (
    <main className="p-4">
      <p role="alert">{shownError(project.error)}</p>
      <Button onClick={() => void project.refetch()}><StudioName id="retry" /></Button>
    </main>
  );
  return <ProjectlessWindow pending />;
}

export default function App({ projectId, activity }: { projectId: string | null; activity?: boolean }) {
  if (activity) return (
    <StudioJobsProvider projectId={null}>
      <main className="h-screen overflow-auto bg-shell-surface p-3 text-shell-foreground">
        <h1 className="mb-2 font-medium"><StudioName id="activity" /></h1>
        <StudioActivityPane standalone projectNames={new Map()} onOpenRun={async () => false} onClose={() => {}} />
      </main>
    </StudioJobsProvider>
  );
  if (projectId === null) return (
    <StudioJobsProvider projectId={null}>
      <ProjectWindowPage><StartPage /></ProjectWindowPage>
    </StudioJobsProvider>
  );
  return <ProjectWindowPage><ProjectEntry requestedId={projectId} /></ProjectWindowPage>;
}
