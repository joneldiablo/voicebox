/**
 * Web platform implementation
 *
 * Voicebox's primary target is the Tauri desktop app; the web build
 * (app/ served as a static SPA by the Python backend) had no platform
 * implementation after the Tauri refactor, which crashed the UI with
 * "usePlatform must be used within PlatformProvider".
 *
 * This implementation provides browser-safe no-ops for the desktop-only
 * features (updater, system audio capture, server lifecycle) and a
 * download-based saveFile so audio export keeps working in the browser.
 */

import type {
  AppFolder,
  AudioDevice,
  FileDropEvent,
  FileFilter,
  Platform,
  PlatformAudio,
  PlatformFilesystem,
  PlatformLifecycle,
  PlatformMetadata,
  PlatformUpdater,
  ServerLogEntry,
  UpdateStatus,
} from './types';

const noop = () => {};

const EMPTY_UPDATE_STATUS: UpdateStatus = {
  checking: false,
  available: false,
  downloading: false,
  installing: false,
  readyToInstall: false,
};

const webFilesystem: PlatformFilesystem = {
  async saveFile(
    filename: string,
    contents: Blob | (() => Promise<Blob | Response>),
    _filters?: FileFilter[],
  ) {
    // Browser download via object URL — file filters are a desktop concept
    const data = typeof contents === 'function' ? await contents() : contents;
    const blob = data instanceof Response ? await data.blob() : data;
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = filename;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    setTimeout(() => URL.revokeObjectURL(url), 10_000);
    return filename;
  },

  async openAppFolder(_folder: AppFolder) {
    // No filesystem access in browser
  },

  async pickDirectory(_title: string) {
    // Browsers can't return a persistent directory path
    return null;
  },

  async pickFile(_title: string, _filters?: FileFilter[]) {
    return null;
  },

  async pickSavePath(_defaultName: string, _filters?: FileFilter[]) {
    return null;
  },

  subscribeToFileDrops(_callback: (event: FileDropEvent) => void) {
    // DOM drop events are handled directly by the browser UI
    return () => {};
  },
};

const webUpdater: PlatformUpdater = {
  async checkForUpdates() {},
  async downloadAndInstall() {},
  async restartAndInstall() {},
  getStatus: () => ({ ...EMPTY_UPDATE_STATUS }),
  subscribe: () => noop,
};

const webAudio: PlatformAudio = {
  async isSystemAudioSupported() {
    return false;
  },
  async startSystemAudioCapture(_maxDurationSecs: number) {
    throw new Error('System audio capture is only available in the desktop app.');
  },
  async stopSystemAudioCapture() {
    throw new Error('System audio capture is only available in the desktop app.');
  },
  async listOutputDevices(): Promise<AudioDevice[]> {
    return [];
  },
  async playToDevices(_audioData: Uint8Array, _deviceIds: string[]) {
    // Web playback uses the default <audio> element path
  },
  stopPlayback() {},
};

const webLifecycle: PlatformLifecycle = {
  async startServer() {
    throw new Error('Not running in Tauri environment');
  },
  async stopServer() {},
  async restartServer() {
    throw new Error('Not running in Tauri environment');
  },
  async setKeepServerRunning(_keep: boolean) {},
  async setBackendOverride(_backend?: string | null) {},
  async setupWindowCloseHandler() {},
  subscribeToServerLogs(_callback: (entry: ServerLogEntry) => void) {
    return noop;
  },
};

const webMetadata: PlatformMetadata = {
  async getVersion() {
    return 'web';
  },
  isTauri: false,
};

export const webPlatform: Platform = {
  filesystem: webFilesystem,
  updater: webUpdater,
  audio: webAudio,
  lifecycle: webLifecycle,
  metadata: webMetadata,
};
