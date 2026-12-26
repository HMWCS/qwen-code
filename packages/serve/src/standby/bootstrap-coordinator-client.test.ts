/**
 * @license
 * Copyright 2026 Qwen Team
 * SPDX-License-Identifier: Apache-2.0
 */

import * as fs from 'node:fs';
import * as http from 'node:http';
import * as path from 'node:path';
import type { AddressInfo } from 'node:net';
import { afterEach, describe, expect, it } from 'vitest';
import {
  createTempDirTracker,
  makeStandbyRuntime,
  makeStandbyServeApp,
} from '../routes/__tests__/standby-control-fixture.js';
import { awaitBootstrapCoordinator } from './bootstrap-coordinator-client.js';

const DIGEST_A = 'a'.repeat(64);

describe('awaitBootstrapCoordinator non-2xx socket cleanup', () => {
  const dirs = createTempDirTracker();
  const servers: http.Server[] = [];

  afterEach(async () => {
    await Promise.all(
      servers
        .splice(0)
        .map(
          (srv) => new Promise<void>((resolve) => srv.close(() => resolve())),
        ),
    );
    dirs.cleanup();
  });

  it('destroys request and response sockets promptly on non-2xx coordinator status without waiting for an endless body', async () => {
    const primaryDir = dirs.makeDir('bcc-p-');
    const wsDir = dirs.makeDir('bcc-w-');
    fs.mkdirSync(path.join(wsDir, '.qwen'));
    fs.writeFileSync(
      path.join(wsDir, '.qwen', 'configuration-receipt.json'),
      JSON.stringify({ configurationDigest: DIGEST_A }),
    );
    const { registry } = makeStandbyServeApp(primaryDir);
    registry.add(makeStandbyRuntime(wsDir, { primary: false, trusted: true }));

    let resolveSocketClosed!: () => void;
    const socketClosed = new Promise<void>((resolve) => {
      resolveSocketClosed = resolve;
    });
    const openResponses: http.ServerResponse[] = [];
    const server = http.createServer((req, res) => {
      openResponses.push(res);
      req.socket.once('close', resolveSocketClosed);
      res.writeHead(503, { 'Content-Type': 'text/plain' });
      res.flushHeaders();
      // Intentionally never call res.end() to verify the client actively closes the socket.
    });
    await new Promise<void>((resolve) =>
      server.listen(0, '127.0.0.1', resolve),
    );
    servers.push(server);
    const { port } = server.address() as AddressInfo;

    try {
      const started = Date.now();
      const result = await awaitBootstrapCoordinator({
        workspaceCwd: wsDir,
        expectedConfigDigest: DIGEST_A,
        bootstrapWaitMs: 250,
        workspaceRegistry: registry,
        env: { QWEN_BOOTSTRAP_COORDINATOR_PORT: String(port) },
      });
      expect(result).toEqual({ ok: true, bootstrapHit: false });
      await Promise.race([
        socketClosed,
        new Promise<never>((_, reject) =>
          setTimeout(
            () => reject(new Error('non-2xx coordinator socket remained open')),
            500,
          ),
        ),
      ]);
      expect(Date.now() - started).toBeLessThan(400);
    } finally {
      for (const r of openResponses) r.destroy();
    }
  });
});
