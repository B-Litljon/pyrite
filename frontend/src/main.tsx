/**
 * Application entry point for the Pyrite Strategy Falsification Workbench UI.
 *
 * Plain English:
 * Boots the React single-page workbench inside the browser so researchers can
 * inspect blinded In-Sample price vaults, stack indicators, author rules, and
 * run statistical kill-gate audits.
 *
 * Mechanism:
 * Loads global dark-mode workbench styles (`styles.css`), attaches a React 18
 * concurrent root to the `#root` DOM container served by Vite (in dev) or the
 * embedded Rust Axum static file router (in production), and renders `<App />`
 * inside `<React.StrictMode>` to catch impure renders and effect leaks early.
 */
import React from "react";
import ReactDOM from "react-dom/client";
import { App } from "./App";
import "./styles.css";

// Mount the top-level workbench controller into the `#root` element in index.html.
ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
