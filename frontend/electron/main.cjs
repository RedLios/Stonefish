"use strict";

const { app, BrowserWindow } = require("electron");
const { spawn } = require("child_process");
const fs = require("fs");
const http = require("http");
const path = require("path");

const API_HOST = "127.0.0.1";
const API_PORT = Number(process.env.STONEFISH_API_PORT || 8765);
const DEV_SERVER_URL = process.env.VITE_DEV_SERVER_URL || "http://localhost:5173";

let apiProcess = null;

function resolvePythonExecutable(repoRoot) {
  const winVenv = path.join(repoRoot, ".venv", "Scripts", "python.exe");
  const unixVenv = path.join(repoRoot, ".venv", "bin", "python");
  if (fs.existsSync(winVenv)) return winVenv;
  if (fs.existsSync(unixVenv)) return unixVenv;
  return process.platform === "win32" ? "python" : "python3";
}

function checkUrl(url) {
  return new Promise((resolve) => {
    const req = http.get(url, (res) => {
      res.resume();
      resolve(res.statusCode >= 200 && res.statusCode < 500);
    });
    req.on("error", () => resolve(false));
    req.setTimeout(1200, () => {
      req.destroy();
      resolve(false);
    });
  });
}

async function ensurePythonApi(repoRoot) {
  const healthUrl = `http://${API_HOST}:${API_PORT}/api/health`;
  if (await checkUrl(healthUrl)) return;

  const py = resolvePythonExecutable(repoRoot);
  apiProcess = spawn(
    py,
    ["-m", "src.main", "api", "--host", API_HOST, "--port", String(API_PORT)],
    {
      cwd: repoRoot,
      stdio: "inherit",
      windowsHide: true,
    }
  );

  for (let i = 0; i < 40; i += 1) {
    if (await checkUrl(healthUrl)) return;
    await new Promise((r) => setTimeout(r, 300));
  }
}

async function createMainWindow() {
  const repoRoot = path.resolve(__dirname, "..", "..");
  await ensurePythonApi(repoRoot);

  const iconPath = path.join(repoRoot, "icon", "StonefishIcon.png");
  const win = new BrowserWindow({
    width: 1420,
    height: 880,
    minWidth: 1080,
    minHeight: 700,
    icon: fs.existsSync(iconPath) ? iconPath : undefined,
    backgroundColor: "#070709",
    titleBarStyle: "hidden",
    titleBarOverlay: {
      color: "#0b0b0f",
      symbolColor: "#facc15",
      height: 38,
    },
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  const distIndex = path.join(__dirname, "..", "dist", "index.html");
  if (!app.isPackaged && (await checkUrl(DEV_SERVER_URL))) {
    await win.loadURL(DEV_SERVER_URL);
  } else if (fs.existsSync(distIndex)) {
    await win.loadFile(distIndex);
  } else {
    await win.loadURL(DEV_SERVER_URL);
  }
}

app.whenReady().then(createMainWindow);

app.on("window-all-closed", () => {
  if (apiProcess) {
    apiProcess.kill();
    apiProcess = null;
  }
  if (process.platform !== "darwin") {
    app.quit();
  }
});
