/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import * as fs from 'node:fs/promises';
import * as os from 'node:os';
import * as path from 'node:path';
import { simpleGit } from 'simple-git';
import { GitService } from './gitService.js';

// Uses real git: gitService.test.ts mocks simple-git, so it cannot notice when
// simple-git refuses the environment the shadow repository depends on.
describe('GitService with real git', () => {
  let root: string;
  let project: string;

  beforeEach(async () => {
    root = await fs.mkdtemp(path.join(os.tmpdir(), 'git-service-real-'));
    project = path.join(root, 'project');
    await fs.mkdir(project);
    await fs.writeFile(
      path.join(root, '.gitconfig'),
      '[user]\n  name = Test\n  email = test@example.com\n',
    );
    vi.stubEnv('HOME', root);
    vi.stubEnv('USERPROFILE', root);
    await simpleGit(project).init();
  });

  afterEach(async () => {
    vi.unstubAllEnvs();
    await fs.rm(root, { recursive: true, force: true });
  });

  it('snapshots and restores project files', async () => {
    const file = path.join(project, 'a.txt');
    const service = new GitService(project);
    await service.initialize();

    await fs.writeFile(file, 'before');
    const snapshot = await service.createFileSnapshot('snapshot');
    expect(snapshot).not.toBe('');

    await fs.writeFile(file, 'after');
    await fs.writeFile(path.join(project, 'new.txt'), 'untracked');
    await service.restoreProjectFromSnapshot(snapshot);

    expect(await fs.readFile(file, 'utf8')).toBe('before');
    await expect(fs.access(path.join(project, 'new.txt'))).rejects.toThrow();
  });
});
