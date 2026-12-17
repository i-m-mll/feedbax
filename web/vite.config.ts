/// <reference types="vitest/config" />

import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import path from 'path';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { Agent } from 'node:http';
import type { Plugin, ProxyOptions } from 'vite';
import { buildSync } from 'esbuild';
import { appearanceBootEntry } from './entries';
import { mandibleInterfaceNotes } from './mandible-notes';
import { sourceStamps } from './source-stamps';
import { studioWindow } from './studio-window';

const isE2E = process.env.VITE_FEEDBAX_E2E === '1';
const isDesktop = process.env.VITE_FEEDBAX_DESKTOP === '1';
/** The desktop app, which installs carry, leaves out what only a development build offers, libavoid among it. */
const buildConstants = { __STUDIO_DEVELOPMENT__: JSON.stringify(!isDesktop) };
/**
 * A build or server for the owner's walkthrough, chosen by its launcher: each element says where it is written, and
 * pages load Mandible's notes toolbar. Every other build and server, the tests' included, has neither.
 */
const isWalkthrough = process.env.FEEDBAX_WALKTHROUGH === '1';
const apiPort = process.env.VITE_FEEDBAX_API_PORT ?? '8000';
const apiAddress = `127.0.0.1:${apiPort}`;
/** The Studio Service's control socket, which `scripts/dev.sh` names, and the window it asks for. */
const studioControl = process.env.FEEDBAX_STUDIO_CONTROL;

/**
 * Vite in front of a Studio backend's port. The page's origin is Vite's, and the backend accepts a page's requests and
 * its ticket exchange only from its own origin, which the proxy therefore presents.
 */
const backend: ProxyOptions = {
  target: `http://${apiAddress}`,
  changeOrigin: true,
  // Reuse backend connections; without an agent every proxied request closes both legs.
  agent: new Agent({ keepAlive: true }),
  configure(proxy) {
    proxy.on('proxyReq', (request) => {
      if (request.getHeader('origin') !== undefined) request.setHeader('origin', `http://${apiAddress}`);
    });
    // A stopped backend answers nothing; the page must see that, not the proxy's 500.
    proxy.on('error', (_error, request) => { request.socket.destroy(); });
    proxy.on('proxyRes', (upstream, _request, downstream) => {
      if (!upstream.headers['content-type']?.startsWith('text/event-stream')) return;
      upstream.once('close', () => {
        if (!upstream.complete && !downstream.writableEnded) downstream.destroy();
      });
    });
  },
};

const plotlyPackage = 'plotly.js-dist-min';
const desktopPlotlyAsset = 'vendor/plotly.mjs';

function desktopResources(): Plugin {
  return {
    name: 'desktop-resources',
    enforce: 'pre',
    resolveId(source) {
      if (source === plotlyPackage) {
        return { id: `/${desktopPlotlyAsset}`, external: true };
      }
    },
    generateBundle(_options, bundle) {
      const packages = new Map<string, { license?: string; source?: string; notices: string[] }>();
      const visited = new Set<string>();
      function recordPackage(directory: string) {
        if (visited.has(directory)) return;
        visited.add(directory);
        const { name, version, license, repository } = JSON.parse(readFileSync(path.join(directory, 'package.json'), 'utf8'));
        if (!name || !version) return;
        const notices = readdirSync(directory, { withFileTypes: true })
          .filter((entry) => entry.isFile() && /^(licen[cs]e|notice|copying)([-._]|$)/i.test(entry.name))
          .sort((a, b) => a.name.localeCompare(b.name))
          .map((entry) => readFileSync(path.join(directory, entry.name), 'utf8'));
        const source = typeof repository === 'string' ? repository : repository?.url;
        packages.set(`${name}@${version}`, { license, source, notices });
      }
      const plotly = path.join(__dirname, 'node_modules', plotlyPackage);
      recordPackage(plotly);
      // The map's layout worker is emitted as a file, not a module, so no chunk below names it.
      recordPackage(path.join(__dirname, 'node_modules', 'elkjs'));
      this.emitFile({
        type: 'asset',
        fileName: desktopPlotlyAsset,
        source: Buffer.concat([
          Buffer.from('const module = { exports: {} };\n'),
          readFileSync(path.join(plotly, 'plotly.min.js')),
          Buffer.from('\nexport const { newPlot, purge, restyle } = module.exports;\n'),
        ]),
      });
      for (const output of Object.values(bundle)) {
        if (output.type !== 'chunk') continue;
        for (const [id, rendered] of Object.entries(output.modules)) {
          if (rendered.renderedLength === 0 || !id.includes('/node_modules/')) continue;
          let directory = path.dirname(id);
          while (directory.includes('/node_modules/') && !existsSync(path.join(directory, 'package.json'))) {
            directory = path.dirname(directory);
          }
          if (directory.includes('/node_modules/')) recordPackage(directory);
        }
      }
      this.emitFile({
        type: 'asset',
        fileName: 'third-party-notices.json',
        source: JSON.stringify(Object.fromEntries(Array.from(packages.entries()).sort()), null, 2) + '\n',
      });
    },
  };
}

// The theme and density must be on the root before the first paint, so the boot script is inlined into the page.
function appearanceBoot(): Plugin {
  return {
    name: 'appearance-boot',
    transformIndexHtml() {
      const { outputFiles } = buildSync({
        entryPoints: [path.join(__dirname, appearanceBootEntry)],
        bundle: true, write: false, minify: true, format: 'iife', target: 'es2020', define: buildConstants,
      });
      return [{ tag: 'script', children: outputFiles[0].text, injectTo: 'head' }];
    },
  };
}

export default defineConfig({
  cacheDir: process.env.FEEDBAX_VITE_CACHE_DIR,
  // The standalone folder controller can load before a shell imports it. libavoid finds its wasm beside its own module,
  // which pre-bundling would move.
  optimizeDeps: { include: ['immer'], exclude: ['libavoid-js'] },
  define: buildConstants,
  test: {
    // Transform Zod's ESM re-exports in Vitest instead of loading them through Bun's SSR interop.
    server: { deps: { inline: ['zod'] } },
    globals: true,
    environment: 'node',
    setupFiles: ['./src/test/setup.ts'],
    exclude: ['**/node_modules/**', '**/dist/**', '**/e2e/**'],
  },
  plugins: [
    appearanceBoot(),
    react(isWalkthrough ? { babel: { plugins: [sourceStamps] } } : {}),
    isWalkthrough ? mandibleInterfaceNotes() : [],
    isDesktop ? desktopResources() : [],
    studioControl ? studioWindow(studioControl, JSON.parse(process.env.FEEDBAX_STUDIO_WINDOW ?? '{}'), apiPort) : [],
  ],
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
  build: {
    rollupOptions: {
      input: isDesktop
        ? path.resolve(__dirname, 'index.html')
        : { main: path.resolve(__dirname, 'index.html'), gallery: path.resolve(__dirname, 'gallery.html') },
      output: {
        manualChunks(id) {
          if (id.includes('/node_modules/@xyflow/')) {
            return 'xyflow';
          }
          if (id.includes('/node_modules/lucide-react/')) {
            return 'icons';
          }
          return undefined;
        },
      },
    },
  },
  server: {
    port: 3008,
    proxy: isE2E ? undefined : { '/api': backend, '/_desktop': backend },
  },
});
