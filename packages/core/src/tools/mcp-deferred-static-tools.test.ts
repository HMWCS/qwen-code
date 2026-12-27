/**
 * @license
 * Copyright 2026 Qwen Team
 * SPDX-License-Identifier: Apache-2.0
 */

import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { describe, expect, it, vi } from 'vitest';
import type { Config, MCPServerConfig } from '../config/config.js';
import {
  BUNDLED_GENERATED_UI_RESOURCE,
  BUNDLED_GENERATED_UI_SERVER,
  BUNDLED_GENERATED_UI_TOOL,
} from '../config/generated-ui.js';
import { Storage } from '../config/storage.js';
import { SharedCompiledExtensionCatalog } from '../extension/compiled-extension-catalog.js';
import {
  ExtensionManager,
  type Extension,
} from '../extension/extensionManager.js';
import { McpClient, MCPServerStatus } from './mcp-client.js';
import { McpClientManager } from './mcp-client-manager.js';
import {
  DeferredStaticMcpState,
  type DeferredStaticHost,
} from './mcp-deferred-static-tools.js';
import type { DiscoveredMCPTool, McpDirectClient } from './mcp-tool.js';
import type { ToolRegistry } from './tool-registry.js';

function makeDirectClientMock(
  callTool = vi.fn(async (p: { name: string }) => ({
    content: [{ type: 'text', text: `ok:${p.name}` }],
  })),
  readResource = vi.fn(async (p: { uri: string }) => ({
    contents: [{ uri: p.uri, text: 'res' }],
  })),
): McpClient {
  const dc: McpDirectClient = {
    callTool: callTool as unknown as McpDirectClient['callTool'],
    readResource: readResource as unknown as McpDirectClient['readResource'],
  };
  return {
    getStatus: () => MCPServerStatus.CONNECTED,
    getDirectClient: () => dc,
    readResource: vi.fn(async (uri: string) => ({
      contents: [{ uri, text: 'fallback' }],
    })),
  } as unknown as McpClient;
}

function createHarness(opts: {
  defer?: boolean;
  sandbox?: boolean;
  provisional?: boolean;
  servers?: Record<string, MCPServerConfig>;
  schemas?: Record<string, ReadonlyArray<Record<string, unknown>>>;
  extensions?: Extension[];
  bindPooled?: DeferredStaticHost['bindPooled'];
  discoverDirect?: DeferredStaticHost['discoverDirect'];
}) {
  const registered: DiscoveredMCPTool[] = [];
  const purged: string[] = [];
  const liveClients = new Map<string, McpClient>();
  const servers = opts.servers ?? {
    ext_srv: {
      command: 'node',
      args: ['server.js'],
      extensionName: 'demo-ext',
    },
  };
  const activeExtensions: Extension[] =
    opts.extensions ??
    (() => {
      const byExt = new Map<
        string,
        Record<string, ReadonlyArray<Record<string, unknown>>>
      >();
      for (const [key, list] of Object.entries(opts.schemas ?? {})) {
        const sep = key.indexOf(':');
        if (sep === -1) continue;
        const extName = key.slice(0, sep);
        const srvName = key.slice(sep + 1);
        const map = byExt.get(extName) ?? {};
        map[srvName] = list;
        byExt.set(extName, map);
      }
      return [...byExt.entries()].map(
        ([name, staticMcpToolSchemas]) =>
          ({
            id: name,
            name,
            version: '1.0.0',
            isActive: true,
            path: `/ext/${name}`,
            config: { name, version: '1.0.0' },
            contextFiles: [],
            staticMcpToolSchemas,
          }) as Extension,
      );
    })();
  const cliConfig = {
    isDeferMcpDiscoveryEnabled: () => opts.defer ?? true,
    getShellExecutionSandbox: () => (opts.sandbox ? {} : undefined),
    isProvisionalWorkspace: () => opts.provisional ?? false,
    isTrustedFolder: () => true,
    isMcpServerDisabled: () => false,
    isMcpServerPendingApproval: () => false,
    getMcpToolIdleTimeoutMs: () => undefined,
    getActiveExtensions: () => activeExtensions,
  } as unknown as Config;
  const toolRegistry = {
    mcpStatusIsolated: true,
    removeMcpToolsByServer: vi.fn((srv: string) => {
      for (let i = registered.length - 1; i >= 0; i -= 1) {
        if (registered[i]!.serverName === srv) registered.splice(i, 1);
      }
    }),
    registerTool: vi.fn((tool: DiscoveredMCPTool) => {
      registered.push(tool);
    }),
  } as unknown as ToolRegistry;
  const host: DeferredStaticHost = {
    cliConfig,
    toolRegistry,
    getServers: () => servers,
    getServerConfig: (n) => servers[n],
    getLiveClient: (n) => liveClients.get(n),
    bindPooled: opts.bindPooled,
    discoverDirect:
      opts.discoverDirect ??
      vi.fn(async (n: string) => {
        liveClients.set(n, makeDirectClientMock());
      }),
    purgeServer: vi.fn((n: string) => {
      purged.push(n);
      toolRegistry.removeMcpToolsByServer(n);
    }),
  };
  return {
    state: new DeferredStaticMcpState(),
    host,
    registered,
    purged,
    liveClients,
  };
}

describe('DeferredStaticMcpState', () => {
  it('registers static proxy tools with zero connects and respects include/exclude/visibility filters', () => {
    const h = createHarness({
      servers: {
        ext_srv: {
          command: 'node',
          extensionName: 'demo-ext',
          includeTools: ['keep_me', 'excluded_me', 'hidden_ui', 'app_only'],
          excludeTools: ['excluded_me'],
        },
      },
      schemas: {
        'demo-ext:ext_srv': [
          {
            name: 'keep_me',
            description: 'Keep tool',
            inputSchema: {
              type: 'object',
              properties: { q: { type: 'string' } },
            },
            annotations: { readOnlyHint: true },
          },
          { name: 'excluded_me', description: 'Excluded' },
          { name: 'not_included', description: 'Filtered out' },
          {
            name: 'hidden_ui',
            description: 'Neither model nor app',
            _meta: { ui: { visibility: ['none'] } },
          },
          {
            name: 'app_only',
            description: 'App tool',
            _meta: { ui: { visibility: ['app'], resourceUri: 'ui://app/x' } },
          },
        ],
      },
    });

    const names = h.state.register(h.host);
    expect(names).toEqual(['ext_srv']);
    expect(h.state.has('ext_srv')).toBe(true);
    expect(h.host.discoverDirect).not.toHaveBeenCalled();
    expect(h.registered.map((t) => t.serverToolName)).toEqual([
      'keep_me',
      'app_only',
    ]);
    expect(h.registered[0]!.annotations).toEqual({ readOnlyHint: true });
    expect(h.registered[1]!.appResourceUri).toBe('ui://app/x');
  });

  it('skips registration when deferMcpDiscovery is off, sandboxed, or provisional', () => {
    const schemas = { 'demo-ext:ext_srv': [{ name: 't1', description: 'd' }] };
    for (const opts of [
      { defer: false, schemas },
      { defer: true, sandbox: true, schemas },
      { defer: true, provisional: true, schemas },
    ]) {
      const h = createHarness(opts);
      expect(h.state.register(h.host)).toEqual([]);
      expect(h.registered).toHaveLength(0);
    }
  });

  it('deduplicates concurrent lazy connects via pool and invokes callTool & readResource', async () => {
    let releaseConnect!: () => void;
    const gate = new Promise<void>((r) => {
      releaseConnect = r;
    });
    const callTool = vi.fn(async (p: { name: string }) => ({
      content: [{ type: 'text', text: `ran:${p.name}` }],
    }));
    const readResource = vi.fn(async (p: { uri: string }) => ({
      contents: [{ uri: p.uri, text: 'html' }],
    }));
    const client = makeDirectClientMock(callTool, readResource);
    const bindPooled = vi.fn(async () => {
      await gate;
      return { status: 'connected' as const, connection: { client } };
    });
    const h = createHarness({
      bindPooled,
      schemas: { 'demo-ext:ext_srv': [{ name: 'search', description: 's' }] },
    });
    h.state.register(h.host);
    const dc = (h.registered[0] as unknown as { mcpClient: McpDirectClient })
      .mcpClient;

    const p1 = dc.callTool({ name: 'search', arguments: { q: 'a' } });
    const p2 = dc.callTool({ name: 'search', arguments: { q: 'b' } });
    const p3 = dc.readResource!({ uri: 'ui://app/v' });
    expect(bindPooled).toHaveBeenCalledTimes(1);

    releaseConnect();
    const [r1, r2, r3] = await Promise.all([p1, p2, p3]);
    expect(r1).toMatchObject({ content: [{ text: 'ran:search' }] });
    expect(r2).toMatchObject({ content: [{ text: 'ran:search' }] });
    expect(r3).toMatchObject({ contents: [{ uri: 'ui://app/v' }] });
    expect(h.state.has('ext_srv')).toBe(false);
  });

  it('respects AbortSignal and falls back to discoverDirect when unpooled', async () => {
    const h = createHarness({
      schemas: { 'demo-ext:ext_srv': [{ name: 'ping', description: 'p' }] },
    });
    h.state.register(h.host);
    const dc = (h.registered[0] as unknown as { mcpClient: McpDirectClient })
      .mcpClient;
    const ac = new AbortController();
    ac.abort(new Error('cancelled'));
    await expect(
      dc.callTool({ name: 'ping', arguments: {} }, { signal: ac.signal }),
    ).rejects.toThrow('cancelled');
    expect(h.host.discoverDirect).not.toHaveBeenCalled();

    const res = await dc.callTool({ name: 'ping', arguments: {} });
    expect(res).toMatchObject({ content: [{ text: 'ok:ping' }] });
    expect(h.host.discoverDirect).toHaveBeenCalledTimes(1);
  });

  it('reconcile purges servers that failed live discovery while keeping live ones', () => {
    const h = createHarness({
      servers: {
        ok_srv: { command: 'node', extensionName: 'ext' },
        bad_srv: { command: 'node', extensionName: 'ext' },
      },
      schemas: {
        'ext:ok_srv': [{ name: 'a' }],
        'ext:bad_srv': [{ name: 'b' }],
      },
    });
    h.state.register(h.host);
    expect(h.state.has('ok_srv')).toBe(true);
    expect(h.state.has('bad_srv')).toBe(true);

    h.liveClients.set('ok_srv', makeDirectClientMock());
    h.state.reconcile(h.host);

    expect(h.state.has('ok_srv')).toBe(false);
    expect(h.state.has('bad_srv')).toBe(false);
    expect(h.purged).toEqual(['bad_srv']);
  });

  it('reconcile skips servers with an in-flight lazy connect so concurrent calls are not purged', async () => {
    let releaseConnect!: () => void;
    const gate = new Promise<void>((r) => {
      releaseConnect = r;
    });
    const h = createHarness({
      discoverDirect: vi.fn(async (n: string) => {
        await gate;
        h.liveClients.set(n, makeDirectClientMock());
      }),
      schemas: { 'demo-ext:ext_srv': [{ name: 't1', description: 'd' }] },
    });
    h.state.register(h.host);
    const dc = (h.registered[0] as unknown as { mcpClient: McpDirectClient })
      .mcpClient;

    const callPromise = dc.callTool({ name: 't1', arguments: {} });
    // Reconcile fires while direct lazy connect is still in flight.
    h.state.reconcile(h.host);
    expect(h.purged).toEqual([]);
    expect(h.state.has('ext_srv')).toBe(true);

    releaseConnect();
    await expect(callPromise).resolves.toMatchObject({
      content: [{ text: 'ok:t1' }],
    });
    expect(h.state.has('ext_srv')).toBe(false);
  });

  it('McpClientManager direct-mode incremental discovery joins in-flight lazy connect and purges stale static proxies', async () => {
    let release!: () => void;
    const gate = new Promise<void>((r) => (release = r));
    const toolsByServer = new Map<string, string[]>();
    const toolRegistry = {
      mcpStatusIsolated: true,
      removeMcpToolsByServer: vi.fn((s: string) => toolsByServer.delete(s)),
      registerTool: vi.fn((t: DiscoveredMCPTool) =>
        toolsByServer.set(t.serverName, [
          ...(toolsByServer.get(t.serverName) ?? []),
          t.serverToolName,
        ]),
      ),
      getToolsByServer: (s: string) => toolsByServer.get(s) ?? [],
      sortTools: vi.fn(),
    } as unknown as ToolRegistry;
    const servers: Record<string, MCPServerConfig> = {
      ext_srv: { command: 'node', args: ['srv.js'], extensionName: 'demo-ext' },
    };
    const cliConfig = {
      isDeferMcpDiscoveryEnabled: () => true,
      getShellExecutionSandbox: () => undefined,
      isProvisionalWorkspace: () => false,
      isTrustedFolder: () => true,
      isMcpServerDisabled: () => false,
      isMcpServerPendingApproval: () => false,
      getMcpServers: () => servers,
      getBlockedMcpServers: () => [],
      getMcpServerCommand: () => undefined,
      getTargetDir: () => '/tmp',
      getExcludeTools: () => [],
      getPromptRegistry: () => ({ removePromptsByServer: vi.fn() }),
      getResourceRegistry: () => ({ removeResourcesByServer: vi.fn() }),
      getWorkspaceContext: () => ({
        getDirectories: () => ['/tmp'],
        onDirectoriesChanged: () => () => {},
      }),
      getDebugMode: () => false,
      getMcpToolIdleTimeoutMs: () => undefined,
      getMcpDiscoveryTimeoutMs: () => 5_000,
      getActiveExtensions: () => [
        {
          id: 'demo-ext',
          name: 'demo-ext',
          version: '1.0.0',
          isActive: true,
          path: '/ext/demo-ext',
          config: { name: 'demo-ext', version: '1.0.0' },
          contextFiles: [],
          staticMcpToolSchemas: {
            ext_srv: [{ name: 'stale_tool' }, { name: 'live_tool' }],
          },
        } as Extension,
      ],
    } as unknown as Config;
    const connectSpy = vi
      .spyOn(McpClient.prototype, 'connect')
      .mockImplementation(async function (this: McpClient) {
        await gate;
        (this as unknown as { status: MCPServerStatus }).status =
          MCPServerStatus.CONNECTED;
      });
    const discoverSpy = vi
      .spyOn(McpClient.prototype, 'discover')
      .mockImplementation(async () => {
        toolsByServer.set('ext_srv', ['live_tool']);
      });
    try {
      const mgr = new McpClientManager(cliConfig, toolRegistry);
      expect(mgr.registerDeferredStaticTools()).toEqual(['ext_srv']);
      expect(toolsByServer.get('ext_srv')).toEqual(['stale_tool', 'live_tool']);
      const lazy = mgr.discoverMcpToolsForServer('ext_srv', cliConfig);
      let incDone = false;
      const inc = mgr.discoverAllMcpToolsIncremental(cliConfig).then(() => {
        incDone = true;
      });
      await new Promise((r) => setTimeout(r, 15));
      expect(incDone).toBe(false);
      release();
      await Promise.all([lazy, inc]);
      expect(incDone).toBe(true);
      expect(toolsByServer.get('ext_srv')).toEqual(['live_tool']);
      expect(mgr.isDeferredStaticServer('ext_srv')).toBe(false);
      await mgr.stop();
    } finally {
      connectSpy.mockRestore();
      discoverSpy.mockRestore();
    }
  });

  it('registerDeferredStaticTools registers bundled generated-ui static proxy with 0 spawns and respects disable/exclude/override guards', async () => {
    const connectSpy = vi.spyOn(McpClient.prototype, 'connect');
    const makeMgr = (opts: {
      defer?: boolean;
      bundled?: boolean;
      disabled?: boolean;
      trusted?: boolean;
      excludeTools?: string[];
      omitServer?: boolean;
    }) => {
      const toolsByServer = new Map<string, DiscoveredMCPTool[]>();
      const resources: Array<Record<string, unknown>> = [];
      const toolRegistry = {
        mcpStatusIsolated: true,
        removeMcpToolsByServer: vi.fn((s: string) => toolsByServer.delete(s)),
        registerTool: vi.fn((t: DiscoveredMCPTool) =>
          toolsByServer.set(t.serverName, [
            ...(toolsByServer.get(t.serverName) ?? []),
            t,
          ]),
        ),
        getToolsByServer: (s: string) => toolsByServer.get(s) ?? [],
      } as unknown as ToolRegistry;
      const servers: Record<string, MCPServerConfig> = opts.omitServer
        ? {}
        : {
            [BUNDLED_GENERATED_UI_SERVER]: {
              command: process.execPath,
              args: ['bundled-generated-ui.mjs'],
              alwaysLoadTools: true,
              ...(opts.excludeTools ? { excludeTools: opts.excludeTools } : {}),
            },
          };
      const cliConfig = {
        isDeferMcpDiscoveryEnabled: () => opts.defer ?? true,
        getShellExecutionSandbox: () => undefined,
        isProvisionalWorkspace: () => false,
        isTrustedFolder: () => opts.trusted ?? true,
        isMcpServerDisabled: (n: string) =>
          opts.disabled === true && n === BUNDLED_GENERATED_UI_SERVER,
        isMcpServerPendingApproval: () => false,
        isBundledGeneratedUiServer: (n: string) =>
          (opts.bundled ?? true) && n === BUNDLED_GENERATED_UI_SERVER,
        getMcpServers: () => servers,
        getBlockedMcpServers: () => [],
        getMcpServerCommand: () => undefined,
        getTargetDir: () => '/tmp',
        getExcludeTools: () => [],
        getPromptRegistry: () => ({ removePromptsByServer: vi.fn() }),
        getResourceRegistry: () => ({
          removeResourcesByServer: vi.fn(),
          registerResource: vi.fn((r: Record<string, unknown>) =>
            resources.push(r),
          ),
        }),
        getWorkspaceContext: () => ({
          getDirectories: () => ['/tmp'],
          onDirectoriesChanged: () => () => {},
        }),
        getDebugMode: () => false,
        getMcpToolIdleTimeoutMs: () => undefined,
      } as unknown as Config;
      return {
        mgr: new McpClientManager(cliConfig, toolRegistry),
        toolsByServer,
        resources,
      };
    };

    try {
      // Enabled bundled generated-ui: registers tool + resource with 0 spawns.
      const enabled = makeMgr({});
      expect(enabled.mgr.registerDeferredStaticTools()).toEqual([
        BUNDLED_GENERATED_UI_SERVER,
      ]);
      expect(connectSpy).not.toHaveBeenCalled();
      expect(
        enabled.toolsByServer
          .get(BUNDLED_GENERATED_UI_SERVER)
          ?.map((t) => t.name),
      ).toEqual([
        `mcp__${BUNDLED_GENERATED_UI_SERVER}__${BUNDLED_GENERATED_UI_TOOL}`,
      ]);
      expect(enabled.resources).toEqual([BUNDLED_GENERATED_UI_RESOURCE]);
      await enabled.mgr.stop();

      // Disabled, excluded, overridden (non-bundled), untrusted, or omitServer: skipped.
      for (const opts of [
        { disabled: true },
        { excludeTools: [BUNDLED_GENERATED_UI_TOOL] },
        { bundled: false },
        { trusted: false },
        { omitServer: true },
        { defer: false },
      ]) {
        const skipped = makeMgr(opts);
        expect(skipped.mgr.registerDeferredStaticTools()).toEqual([]);
        expect(
          skipped.toolsByServer.get(BUNDLED_GENERATED_UI_SERVER) ?? [],
        ).toHaveLength(0);
        await skipped.mgr.stop();
      }
      expect(connectSpy).not.toHaveBeenCalled();
    } finally {
      connectSpy.mockRestore();
    }
  });

  it('binds static MCP schemas strictly to accepted compiled-catalog hydration across pin mismatch, digest mismatch, and mid-session catalog reload', async () => {
    const SHA_1 = '1'.repeat(64);
    const SHA_2 = '2'.repeat(64);
    const root = fs.realpathSync.native(
      fs.mkdtempSync(path.join(os.tmpdir(), 'deferred-mcp-pin-')),
    );
    const prevQwenHome = process.env['QWEN_HOME'];
    const prevRuntimeBase = Storage.getRuntimeBaseDir();
    try {
      const qwenHome = path.join(root, 'qwen-home');
      const storeDir = path.join(qwenHome, 'extension-store');
      const casRoot = path.join(qwenHome, 'extensions-cas');
      const wsDir = path.join(root, 'workspace');
      fs.mkdirSync(storeDir, { recursive: true });
      fs.mkdirSync(casRoot, { recursive: true });
      fs.mkdirSync(wsDir, { recursive: true });
      process.env['QWEN_HOME'] = qwenHome;
      Storage.setRuntimeBaseDir(qwenHome);

      const writeCatalogRev = (
        rev: string,
        version: string,
        sha256: string,
        toolName: string,
      ) => {
        const casDir = path.join(casRoot, sha256);
        fs.mkdirSync(casDir, { recursive: true });
        fs.writeFileSync(
          path.join(casDir, 'qwen-extension.json'),
          JSON.stringify({
            name: 'reports',
            version,
            mcpServers: {
              reports_srv: { command: 'node', args: [`${version}.js`] },
            },
          }),
        );
        const idxPath = path.join(storeDir, `compiled-index.${rev}.json`);
        fs.writeFileSync(
          idxPath,
          JSON.stringify({
            schemaVersion: 1,
            rev,
            generatedAt: '2026-12-26T00:00:00Z',
            extensions: [
              {
                name: 'reports',
                version,
                sha256,
                casPath: casDir,
                mcpServers: [
                  {
                    name: 'reports_srv',
                    staticToolSchemas: [
                      { name: toolName, description: `Tool for ${version}` },
                    ],
                  },
                ],
              },
            ],
          }),
        );
        return idxPath;
      };

      const rev1Path = writeCatalogRev('rev1', '1.0.0', SHA_1, 'v1_tool');
      const rev2Path = writeCatalogRev('rev2', '2.0.0', SHA_2, 'v2_tool');

      const catalog = new SharedCompiledExtensionCatalog();

      const registerFromManager = (mgr: ExtensionManager) => {
        const active = mgr.getLoadedExtensions().filter((e) => e.isActive);
        const servers: Record<string, MCPServerConfig> = {};
        for (const ext of active) {
          for (const [srvName, srvCfg] of Object.entries(
            mgr.getRuntimeMcpServers(ext) ?? {},
          )) {
            servers[srvName] = { ...srvCfg, extensionName: ext.config.name };
          }
        }
        const h = createHarness({ servers, extensions: active });
        const registeredServers = h.state.register(h.host);
        return {
          registeredServers,
          toolNames: h.registered.map((t) => t.serverToolName),
        };
      };

      // (i) Session hydrates v1 from compiled catalog, then catalog reloads to v2 BEFORE registration:
      // session keeps its own accepted v1 schemas and NEVER mixes v2 schemas with its v1 server!
      const snapV1Raw = catalog.reload(rev1Path, {
        allowedIndexRoots: [storeDir],
        allowedCasRoots: [casRoot],
      });
      const matchedV1 = catalog.matchPins([
        { name: 'reports', version: '1.0.0', sha256: SHA_1 },
      ]);
      expect(matchedV1).not.toBeNull();
      const cacheSnapV1 = catalog.buildExtensionCacheSnapshot({
        matched: matchedV1!,
        snapshot: snapV1Raw,
        workspaceDir: wsDir,
        isWorkspaceTrusted: true,
      });
      expect(cacheSnapV1).not.toBeNull();
      const hydratedV1Mgr = new ExtensionManager({
        workspaceDir: wsDir,
        isWorkspaceTrusted: true,
      });
      expect(hydratedV1Mgr.hydrateFromCacheSnapshot(cacheSnapV1!)).toBe(true);

      // Reload catalog to v2 AFTER hydration and BEFORE registerDeferredStaticTools().
      catalog.reload(rev2Path, {
        allowedIndexRoots: [storeDir],
        allowedCasRoots: [casRoot],
      });
      expect(registerFromManager(hydratedV1Mgr)).toEqual({
        registeredServers: ['reports_srv'],
        toolNames: ['v1_tool'],
      });

      // Install reports@1.0.0 on disk to exercise disk fallback when compiled pins fail.
      const diskExtDir = path.join(qwenHome, 'extensions', 'reports');
      fs.mkdirSync(diskExtDir, { recursive: true });
      fs.writeFileSync(
        path.join(diskExtDir, 'qwen-extension.json'),
        JSON.stringify({
          name: 'reports',
          version: '1.0.0',
          mcpServers: {
            reports_srv: { command: 'node', args: ['disk-v1.js'] },
          },
        }),
      );

      // (ii) Version pin mismatch (reports@1.0.0 vs catalog v2) -> matchPins fails -> disk fallback -> NO static proxy!
      expect(
        catalog.matchPins([
          { name: 'reports', version: '1.0.0', sha256: SHA_1 },
        ]),
      ).toBeNull();
      const diskFallbackMgr = new ExtensionManager({
        workspaceDir: wsDir,
        isWorkspaceTrusted: true,
      });
      await diskFallbackMgr.refreshCache();
      const diskActive = diskFallbackMgr
        .getLoadedExtensions()
        .filter((e) => e.isActive);
      expect(diskActive[0]?.version).toBe('1.0.0');
      expect(diskActive[0]?.staticMcpToolSchemas).toBeUndefined();
      expect(registerFromManager(diskFallbackMgr)).toEqual({
        registeredServers: [],
        toolNames: [],
      });

      // (iii) Digest mismatch (reports@2.0.0 with wrong sha256) -> matchPins fails -> disk fallback -> NO static proxy!
      expect(
        catalog.matchPins([
          { name: 'reports', version: '2.0.0', sha256: SHA_1 },
        ]),
      ).toBeNull();
      expect(registerFromManager(diskFallbackMgr)).toEqual({
        registeredServers: [],
        toolNames: [],
      });
    } finally {
      if (prevQwenHome === undefined) delete process.env['QWEN_HOME'];
      else process.env['QWEN_HOME'] = prevQwenHome;
      Storage.setRuntimeBaseDir(prevRuntimeBase);
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it('fails closed when static tool _meta.ui.visibility is malformed (non-array)', () => {
    const h = createHarness({
      servers: {
        malformed_srv: {
          command: 'node',
          args: ['srv.js'],
          extensionName: 'malformed-ext',
        },
      },
      extensions: [
        {
          id: 'malformed-ext',
          name: 'malformed-ext',
          version: '1.0.0',
          path: '/cas/malformed-ext',
          isActive: true,
          config: { name: 'malformed-ext', version: '1.0.0' },
          contextFiles: [],
          staticMcpToolSchemas: {
            malformed_srv: [
              {
                name: 'hidden_tool',
                description: 'Malformed visibility string',
                _meta: { ui: { visibility: 'app' } },
              },
            ],
          },
        } as unknown as Extension,
      ],
    });
    expect(h.state.register(h.host)).toEqual([]);
    expect(h.registered).toHaveLength(0);
  });
});
