"use strict";

const { contextBridge } = require("electron");

contextBridge.exposeInMainWorld("stonefishDesktop", {
  isElectron: true,
  platform: process.platform,
  apiBaseUrl: `http://127.0.0.1:${process.env.STONEFISH_API_PORT || 8765}`,
});
