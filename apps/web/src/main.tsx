import { StrictMode, Suspense, lazy } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import AdminLayout from "./components/AdminLayout";
import { AuthProvider } from "./lib/auth";
import { applyStoredTheme } from "./lib/theme";
import "./styles/global.css";

import Landing from "./pages/public/Landing";
import Apply from "./pages/public/Apply";
import Status from "./pages/public/Status";
import Login from "./pages/admin/Login";

const Overview = lazy(() => import("./pages/admin/Overview"));
const Applications = lazy(() => import("./pages/admin/Applications"));
const ApplicationDetail = lazy(() => import("./pages/admin/ApplicationDetail"));
const Lab = lazy(() => import("./pages/admin/Lab"));
const Models = lazy(() => import("./pages/admin/Models"));
const ModelReport = lazy(() => import("./pages/admin/ModelReport"));
const GraphExplorer = lazy(() => import("./pages/admin/GraphExplorer"));
const Monitoring = lazy(() => import("./pages/admin/Monitoring"));
const Fairness = lazy(() => import("./pages/admin/Fairness"));
const Audit = lazy(() => import("./pages/admin/Audit"));
const SystemPage = lazy(() => import("./pages/admin/System"));

applyStoredTheme();

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <BrowserRouter>
      <AuthProvider>
        <Suspense fallback={<div className="empty">Loading…</div>}>
          <Routes>
            <Route path="/" element={<Landing />} />
            <Route path="/apply" element={<Apply />} />
            <Route path="/status/:ref" element={<Status />} />
            <Route path="/admin/login" element={<Login />} />
            <Route path="/admin" element={<AdminLayout />}>
              <Route index element={<Overview />} />
              <Route path="applications" element={<Applications />} />
              <Route path="applications/:id" element={<ApplicationDetail />} />
              <Route path="lab" element={<Lab />} />
              <Route path="models" element={<Models />} />
              <Route path="models/:runId" element={<ModelReport />} />
              <Route path="graph" element={<GraphExplorer />} />
              <Route path="monitoring" element={<Monitoring />} />
              <Route path="fairness" element={<Fairness />} />
              <Route path="audit" element={<Audit />} />
              <Route path="system" element={<SystemPage />} />
            </Route>
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Suspense>
      </AuthProvider>
    </BrowserRouter>
  </StrictMode>,
);
