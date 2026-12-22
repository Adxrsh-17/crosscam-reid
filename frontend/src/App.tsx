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

  return (
    <BrowserRouter>
      <Shell
        health={health}
        healthError={error}
        onRefreshHealth={() => void refresh()}
        onResetSession={clearSessionLog}
      >
        <Routes>
          <Route path="/" element={<OverviewPage health={health} />} />
          <Route path="/identify" element={<IdentificationPage />} />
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
