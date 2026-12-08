import { useEffect } from "react";
import { BrowserRouter, Route, Routes, useLocation } from "react-router-dom";
import { Layout } from "./components/Layout";
import { ThemeProvider } from "./components/Theme";
import { HomePage } from "./pages/HomePage";
import { MethodPage } from "./pages/MethodPage";
import { NotFound } from "./pages/NotFound";
import { TaskPage } from "./pages/TaskPage";

function ScrollToTop() {
  const { pathname } = useLocation();
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [pathname]);
  return null;
}

export function App() {
  return (
    <BrowserRouter>
      <ThemeProvider>
        <ScrollToTop />
        <Routes>
          <Route element={<Layout />}>
            <Route index element={<HomePage />} />
            <Route path="tasks/:taskId" element={<TaskPage />} />
            <Route path="methods/:methodId" element={<MethodPage />} />
            <Route path="*" element={<NotFound />} />
          </Route>
        </Routes>
      </ThemeProvider>
    </BrowserRouter>
  );
}
