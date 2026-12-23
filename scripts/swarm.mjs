#!/usr/bin/env node
// Runs several gaffer tasks as one parallel wave: node scripts/swarm.mjs <task-id> [<task-id> ...]
// gaffer compares whole-repo snapshots, so in a parallel wave each task also sees its siblings' edits and reports
// them as "outside the allowed list". Those edits are accepted here only if a task that ran at the same time, in this
// wave or another one, owns the file.
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const GAFFER = process.env.GAFFER ?? 'G:/gaffer/plugins/gaffer/scripts/gaffer.mjs';
const { parseTask, globToRegex, globsOverlap } = await import(pathToFileURL(GAFFER).href);

const load = id => {
  const file = path.join('.gaffer', 'tasks', `${id}.md`);
  return { file, ...parseTask(fs.readFileSync(file, 'utf8'), file) };
};
const tasks = process.argv.slice(2).map(id => load(id));
if (!tasks.length) { console.log('usage: node scripts/swarm.mjs <task-id> [...]'); process.exit(2); }
for (const [i, a] of tasks.entries())
  for (const b of tasks.slice(i + 1))
    if (globsOverlap(a.files, b.files)) { console.log(`ERROR: ${a.id} and ${b.id} may edit the same files`); process.exit(2); }

const started = Date.now();
// A running task keeps writing its log, so a log touched since this wave began marks a concurrent task.
const concurrent = () => fs.readdirSync(path.join('.gaffer', 'logs'))
  .filter(f => /^[\w.-]+\.log$/.test(f) && fs.statSync(path.join('.gaffer', 'logs', f)).mtimeMs >= started)
  .map(f => f.slice(0, -4)).filter(id => fs.existsSync(path.join('.gaffer', 'tasks', `${id}.md`))).map(load);

const OUTSIDE = 'problem: changed files outside the allowed list: ';

function judge(task, output) {
  const problems = output.split(/\r?\n/).filter(l => l.startsWith('problem: '));
  if (/^STATUS: PASS/m.test(output)) return 'PASS';
  if (!/^STATUS: FAIL/m.test(output) || problems.some(p => !p.startsWith(OUTSIDE))) return 'FAIL';
  const siblings = concurrent().filter(t => t.id !== task.id).flatMap(t => t.files.map(globToRegex));
  const strays = problems.flatMap(p => p.slice(OUTSIDE.length).split(', ')).filter(f => !siblings.some(r => r.test(f)));
  return strays.length ? `FAIL (edited files nobody owns: ${strays.join(', ')})` : 'PASS (outside edits all belong to concurrent tasks)';
}

const run = (task, delay) => new Promise(resolve => setTimeout(() => {
  const child = spawn(process.execPath, [GAFFER, 'run', task.file]);
  let output = '';
  child.stdout.on('data', d => { output += d; });
  child.stderr.on('data', d => { output += d; });
  child.on('close', () => {
    const verdict = judge(task, output);
    console.log(`\n=== ${task.id}: ${verdict}\n${output.trim()}`);
    resolve(verdict.startsWith('PASS'));
  });
}, delay));

// The stagger keeps gaffer's lock files from racing each other.
const results = await Promise.all(tasks.map((t, i) => run(t, i * 1500)));
console.log(`\nwave: ${results.filter(Boolean).length}/${results.length} passed`);
process.exitCode = results.every(Boolean) ? 0 : 1;
