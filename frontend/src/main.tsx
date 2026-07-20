import React from "react";
import ReactDOM from "react-dom/client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import App from "./App";
import "./i18n";
import "./styles.css";

async function connectSidecar() {
  try {
    const { invoke, isTauri } = await import("@tauri-apps/api/core");
    if (isTauri()) {
      const value = await invoke<{ baseUrl: string; token: string }>("start_backend");
      window.__ROS_TOOLS_RUNTIME__ = value;
    }
  } catch (error) {
    console.info("Using development API runtime", error);
  }
}

const queryClient = new QueryClient({
  defaultOptions: { queries: { retry: 1, staleTime: 1000, refetchOnWindowFocus: false } },
});

void connectSidecar().finally(() => {
  ReactDOM.createRoot(document.getElementById("root")!).render(
    <React.StrictMode><QueryClientProvider client={queryClient}><App /></QueryClientProvider></React.StrictMode>,
  );
});
