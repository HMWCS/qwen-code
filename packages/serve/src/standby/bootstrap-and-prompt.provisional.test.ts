/**
 * @license
 * Copyright 2026 Qwen Team
 * SPDX-License-Identifier: Apache-2.0
 */

import * as fs from 'node:fs';
import * as path from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { SessionNotFoundError } from '@qwen-code/acp-bridge/bridgeErrors';
import type { BridgeSpawnRequest } from '../acp-session-bridge.js';
import {
  authed,
  createTempDirTracker,
  deferred,
  makeStandbyRuntime,
  makeStandbyServeApp,
} from '../routes/__tests__/standby-control-fixture.js';
import type { WorkspaceRuntime } from '../workspace-registry.js';

const { canonicalizeHook } = vi.hoisted(() => ({
  canonicalizeHook: {
    fn: undefined as ((p: string) => Promise<string>) | undefined,
  },
}));

vi.mock('@qwen-code/acp-bridge/workspacePaths', async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import('@qwen-code/acp-bridge/workspacePaths')
    >();
  return {
    ...actual,
    canonicalizeWorkspaceAsync: (p: string) =>
      canonicalizeHook.fn
        ? canonicalizeHook.fn(p)
        : actual.canonicalizeWorkspaceAsync(p),
  };
});

const DIGEST_A = 'a'.repeat(64);
const SESSION_1 = '11111111-1111-4111-8111-111111111111';
const SESSION_2 = '22222222-2222-4222-8222-222222222222';
const SESSION_3 = '33333333-3333-4333-8333-333333333333';
const ATTEMPT_1 = 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa';
const ATTEMPT_2 = 'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb';
const ATTEMPT_3 = 'cccccccc-cccc-4ccc-8ccc-cccccccccccc';

const dirs = createTempDirTracker();

afterEach(() => {
  canonicalizeHook.fn = undefined;
  dirs.cleanup();
});

function attachMinimalMockBridge(runtime: WorkspaceRuntime) {
  const sessions = new Set<string>();
  const spawnCalls: BridgeSpawnRequest[] = [];
  const bridge = runtime.bridge as unknown as Record<string, unknown>;
  bridge['spawnOrAttach'] = vi.fn(async (req: BridgeSpawnRequest) => {
    spawnCalls.push(req);
    const id = req.sessionId ?? SESSION_1;
    sessions.add(id);
    return {
      sessionId: id,
      workspaceCwd: req.workspaceCwd,
      ...(req.initialCwd ? { currentCwd: req.initialCwd.path } : {}),
      attached: false,
      clientId: req.clientId ?? 'client-daemon-1',
      createdAt: new Date().toISOString(),
      sourceType: req.sourceType ?? 'default',
      sourcePersisted: true,
      modelApplied: true,
    };
  });
  bridge['getSessionSummary'] = vi.fn((sessionId: string) => {
    if (!sessions.has(sessionId)) throw new SessionNotFoundError(sessionId);
    return { sessionId, workspaceCwd: runtime.workspaceCwd, clientCount: 1 };
  });
  bridge['getSessionLastEventId'] = vi.fn((sessionId: string) => {
    if (!sessions.has(sessionId)) throw new SessionNotFoundError(sessionId);
    return 0;
  });
  bridge['getSessionEventEpoch'] = vi.fn((sessionId: string) => {
    if (!sessions.has(sessionId)) throw new SessionNotFoundError(sessionId);
    return 'epoch-prov-1';
  });
  bridge['isFreshZeroTurnSession'] = vi.fn(() => true);
  bridge['sendPrompt'] = vi.fn(
    (
      _sessionId: string,
      _req: { prompt: unknown[] },
      _signal?: AbortSignal,
      context?: { onPromptAdmitted?: () => void },
    ) => {
      context?.onPromptAdmitted?.();
      return new Promise(() => {});
    },
  );
  bridge['waitForPromptLlmDispatch'] = vi.fn(async () => Date.now() + 5);
  bridge['killSession'] = vi.fn(async (id: string) => sessions.delete(id));
  bridge['deleteSessionAttachments'] = vi.fn(async () => {});
  bridge['markSessionCatalogChanged'] = vi.fn();
  bridge['getSessionTurnStatus'] = vi.fn(async () => undefined);
  bridge['listSessions'] = vi.fn(() => []);
  return { spawnCalls };
}

function makeBody(workingDir: string, overrides: Record<string, unknown> = {}) {
  return {
    sessionId: SESSION_1,
    promptAttemptId: ATTEMPT_1,
    workingDir,
    expectedConfigDigest: DIGEST_A,
    bootstrapWaitMs: 100,
    model: 'qwen3-coder-plus',
    mode: 'yolo',
    deferMcpDiscovery: true,
    prompt: { text: 'hello world', attachments: [] },
    ...overrides,
  };
}

function postBootstrap(
  app: Parameters<typeof authed>[0],
  workspaceCwd: string,
  body: Record<string, unknown>,
) {
  return authed(
    app,
    'post',
    `/workspaces/${encodeURIComponent(workspaceCwd)}/bootstrap-and-prompt`,
  ).send(body);
}

describe('bootstrap-and-prompt provisional claim & awaitBootstrap-first ordering', () => {
  it('allows a workspace registering concurrently during awaitBootstrap to succeed', async () => {
    const primaryDir = dirs.makeDir('bp-late-primary-');
    const lateWsDir = dirs.makeDir('bp-late-ws-');
    let registeredDuringBootstrap = false;
    const lateRuntime = makeStandbyRuntime(lateWsDir, {
      primary: false,
      trusted: true,
    });
    attachMinimalMockBridge(lateRuntime);

    const { app, registry, primary } = makeStandbyServeApp(primaryDir, {
      awaitBootstrap: async ({ workspaceCwd }) => {
        expect(workspaceCwd).toBe(lateWsDir);
        expect(registry.getByWorkspaceCwd(lateWsDir)).toBeUndefined();
        registeredDuringBootstrap = true;
        registry.add(lateRuntime);
        return { ok: true, bootstrapHit: true };
      },
    });
    attachMinimalMockBridge(primary);

    const postRes = await postBootstrap(app, lateWsDir, makeBody(lateWsDir));
    expect(registeredDuringBootstrap).toBe(true);
    expect(postRes.status).toBe(202);

    const recRes = await authed(
      app,
      'get',
      `/session/${SESSION_1}/turns/${ATTEMPT_1}`,
    );
    expect(recRes.status).toBe(200);
    expect(recRes.body).toEqual(postRes.body);
  });

  it('holds provisional claim across paused async alias canonicalization and rolls back cleanly on resolution failure', async () => {
    const primaryDir = dirs.makeDir('bp-alias-primary-');
    const realWsDir = dirs.makeDir('bp-alias-real-');
    const unregRealDir = dirs.makeDir('bp-alias-unreg-');
    const aliasBase = dirs.makeDir('bp-alias-links-');
    const aliasWsDir = path.join(aliasBase, 'ws-link');
    const badAliasDir = path.join(aliasBase, 'unreg-link');
    fs.symlinkSync(realWsDir, aliasWsDir);
    fs.symlinkSync(unregRealDir, badAliasDir);

    const { app, registry, primary } = makeStandbyServeApp(primaryDir, {
      fusedAttemptTurnLookupWaitMs: 50,
      awaitBootstrap: async () => ({ ok: true, bootstrapHit: true }),
    });
    attachMinimalMockBridge(primary);
    const realRuntime = makeStandbyRuntime(realWsDir, {
      primary: false,
      trusted: true,
    });
    const realMock = attachMinimalMockBridge(realRuntime);
    registry.add(realRuntime);

    const canonEntered = deferred();
    const canonGate = deferred();
    canonicalizeHook.fn = async (p) => {
      if (p === aliasWsDir) {
        canonEntered.resolve();
        await canonGate.promise;
      }
      return fs.promises.realpath(p);
    };

    try {
      const aliasPost = postBootstrap(
        app,
        aliasWsDir,
        makeBody(aliasWsDir, {
          sessionId: SESSION_2,
          promptAttemptId: ATTEMPT_2,
        }),
      ).then((r) => r);
      await canonEntered.promise;

      // Duplicate POST while canonicalization is paused -> immediate 409 ATTEMPT_IN_FLIGHT.
      const dupAlias = await postBootstrap(
        app,
        aliasWsDir,
        makeBody(aliasWsDir, {
          sessionId: SESSION_2,
          promptAttemptId: ATTEMPT_2,
        }),
      );
      expect(dupAlias.status).toBe(409);
      expect(dupAlias.body.code).toBe('ATTEMPT_IN_FLIGHT');

      // Recovery GET while canonicalization is paused -> bounded 409 ATTEMPT_IN_FLIGHT (NEVER 404!).
      const pausedGet = await authed(
        app,
        'get',
        `/session/${SESSION_2}/turns/${ATTEMPT_2}`,
      );
      expect(pausedGet.status).toBe(409);
      expect(pausedGet.body.code).toBe('ATTEMPT_IN_FLIGHT');

      // Recovery GET awaiting across canonicalization release -> 200 receipt!
      const waitingGet = authed(
        app,
        'get',
        `/session/${SESSION_2}/turns/${ATTEMPT_2}`,
      ).then((r) => r);
      await new Promise((r) => setTimeout(r, 10));
      canonGate.resolve();

      const [postRes, getRes] = await Promise.all([aliasPost, waitingGet]);
      expect(postRes.status).toBe(202);
      expect(getRes.status).toBe(200);
      expect(getRes.body).toEqual(postRes.body);
      expect(realMock.spawnCalls).toHaveLength(1);

      // Canonical workspaceCwd bound by claim.bindWorkspaceCwd is enforced on subsequent recovery GET.
      (realRuntime as { trusted: boolean }).trusted = false;
      const untrustedGet = await authed(
        app,
        'get',
        `/session/${SESSION_2}/turns/${ATTEMPT_2}`,
      );
      expect(untrustedGet.status).toBe(403);
    } finally {
      canonicalizeHook.fn = undefined;
    }

    // Failed alias resolution rolls back provisional claim cleanly -> GET returns 404, retry allowed.
    const badRes = await postBootstrap(
      app,
      badAliasDir,
      makeBody(badAliasDir, {
        sessionId: SESSION_3,
        promptAttemptId: ATTEMPT_3,
      }),
    );
    expect(badRes.status).toBe(400);
    const afterRollback = await authed(
      app,
      'get',
      `/session/${SESSION_3}/turns/${ATTEMPT_3}`,
    );
    expect(afterRollback.status).toBe(404);
  });
});
