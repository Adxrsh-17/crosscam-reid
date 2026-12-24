import { useCallback, useState } from "react";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { Shell } from "./components/layout/Shell";
import { useHealth } from "./hooks/useHealth";
import { useSessionGallery } from "./hooks/useSessionGallery";
import { ErrorAnalysisPage } from "./pages/ErrorAnalysis/ErrorAnalysisPage";
import { EvaluationPage } from "./pages/Evaluation/EvaluationPage";
import { GalleryPage } from "./pages/Gallery/GalleryPage";
import { IdentificationPage } from "./pages/Identification/IdentificationPage";
import { OverviewPage } from "./pages/Overview/OverviewPage";
import { PerformancePage } from "./pages/Performance/PerformancePage";
import { ScenarioTestingPage } from "./pages/ScenarioTesting/ScenarioTestingPage";

export function App() {
  const { health, error, refresh } = useHealth();
  const { records, addRecord, clearSessionLog } = useSessionGallery();
  const [sessionResetCount, setSessionResetCount] = useState(0);

  const handleResetSession = useCallback(() => {
    clearSessionLog();
    setSessionResetCount((c) => c + 1);
  }, [clearSessionLog]);

  return (
    <BrowserRouter>
      <Shell
        health={health}
        healthError={error}
        sessionCount={records.length}
        onRefreshHealth={() => void refresh()}
        onResetSession={handleResetSession}
      >
        <Routes>
          <Route path="/" element={<OverviewPage health={health} />} />
          <Route path="/identify" element={<IdentificationPage resetKey={sessionResetCount} />} />
          <Route
            path="/gallery"
            element={
              <GalleryPage
                sessionRecords={records}
                onEnrolled={(item) => {
                  addRecord(item);
                  void refresh();
                }}
              />
            }
          />
          <Route path="/scenarios" element={<ScenarioTestingPage />} />
          <Route path="/evaluation" element={<EvaluationPage />} />
          <Route path="/errors" element={<ErrorAnalysisPage />} />
          <Route path="/performance" element={<PerformancePage />} />
        </Routes>
      </Shell>
    </BrowserRouter>
  );
}

export default App;
