#!/usr/bin/env node
import { fork } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdir, readdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const repoRoot = fileURLToPath(new URL('../..', import.meta.url));
const help = `Usage: node scripts/wpt/run-validation.mjs [FILTER] [options]
Execute upstream WebNN validation tests with WPT testharness.js.
Names: cpu::argMinMax::[argMin] Test with default options.

  --wpt-dir PATH       WPT checkout (default: WPT_DIR or .cache/wpt)
  --file NAME          File basename, with or without .https.any.js
  --filter TEXT        Substring of the full test name (or positional FILTER)
  --exact              Match FILTER against the entire test name
  --skip TEXT          Exclude matching names; repeatable
  --list               List matching subtests without executing them
  --device cpu|gpu|npu Variant (default: cpu)
  --timeout-ms N       Timeout per file, including startup (default: 120000)
  --report-json PATH   Write every result and file/harness error (or WPT_REPORT_JSON)
  --exit-zero          Exit successfully despite test/harness failures
  --help              Show this help

Exit codes: 0 success, 1 test/harness failures, 2 configuration errors.
Build first with npm run build; fetch WPT with npm run test:wpt:fetch.`;

function parseArgs(args) {
  const opts = {
    wptDir: process.env.WPT_DIR ?? path.join(repoRoot, '.cache/wpt'),
    device: 'cpu', filter: '', skip: [], timeoutMs: 120000,
    reportJson: process.env.WPT_REPORT_JSON ?? null
  };
  const values = { '--wpt-dir': 'wptDir', '--file': 'file', '--filter': 'filter',
    '--device': 'device', '--timeout-ms': 'timeoutMs', '--report-json': 'reportJson' };
  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if (arg === '--help' || arg === '-h') { console.log(help); process.exit(0); }
    if (values[arg] || arg === '--skip') {
      const value = args[++i];
      if (!value || value.startsWith('--')) throw new Error(`Missing value for ${arg}`);
      if (arg === '--skip') opts.skip.push(value);
      else opts[values[arg]] = value;
    } else if (arg === '--exact') opts.exact = true;
    else if (arg === '--list') opts.list = true;
    else if (arg === '--exit-zero') opts.exitZero = true;
    else if (!arg.startsWith('-') && !opts.filter) opts.filter = arg;
    else throw new Error(`Unknown argument: ${arg}`);
  }
  opts.timeoutMs = Number(opts.timeoutMs);
  if (!Number.isSafeInteger(opts.timeoutMs) || opts.timeoutMs <= 0) {
    throw new Error('--timeout-ms must be a positive integer');
  }
  if (!['cpu', 'gpu', 'npu'].includes(opts.device)) throw new Error('Invalid --device');
  opts.wptDir = path.resolve(opts.wptDir);
  return opts;
}

function runFile(opts, file) {
  return new Promise((resolve) => {
    const prefix = `${opts.device}::${path.basename(file, '.https.any.js')}::`;
    const result = { file: path.basename(file), cases: [], listed: [], filtered: 0, harness: null };
    const started = Date.now();
    const child = fork(new URL('./run-validation-file.mjs', import.meta.url),
      [JSON.stringify({ ...opts, file, prefix })], { silent: true });
    let diagnostics = '';
    const capture = (chunk) => { diagnostics = (diagnostics + chunk).slice(-16000); };
    child.stdout.on('data', capture);
    child.stderr.on('data', capture);
    const timer = setTimeout(() => {
      result.harness = { status: 'TIMEOUT', message: `File exceeded ${opts.timeoutMs}ms` };
      child.kill('SIGKILL');
    }, opts.timeoutMs);
    child.on('message', (message) => {
      if (message.type === 'result') {
        const { type, ...test } = message;
        result.cases.push(test);
        console.log(`test ${test.name} ... ${test.status === 'PASS' ? 'ok' : test.status}`);
      } else if (message.type === 'listed') {
        result.listed.push(message.name);
        console.log(`${message.name}: test`);
      } else if (message.type === 'complete') {
        result.harness = message.harness;
        result.filtered = message.filtered;
      }
    });
    child.on('error', (error) => {
      result.harness = { status: 'ERROR', message: error.message };
    });
    child.on('close', (code, signal) => {
      clearTimeout(timer);
      if (!result.harness || code !== 0 || signal) {
        result.harness = result.harness?.status !== 'OK' && result.harness
          ? result.harness
          : { status: 'ERROR', message: `Worker exited without completion (code ${code}, signal ${signal})` };
      }
      result.durationMs = Date.now() - started;
      result.diagnostics = diagnostics;
      if (result.harness.status !== 'OK') {
        console.log(`test ${prefix}[harness] ... ${result.harness.status}: ${result.harness.message}`);
      }
      resolve(result);
    });
  });
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  const base = path.join(opts.wptDir, 'webnn/validation_tests');
  if (!existsSync(base) || !existsSync(path.join(opts.wptDir, 'resources/testharness.js'))) {
    throw new Error(`WPT validation tests or resources/testharness.js missing in ${opts.wptDir}. Run npm run test:wpt:fetch, or set --wpt-dir.`);
  }
  let files = (await readdir(base)).filter((name) => name.endsWith('.https.any.js')).sort();
  if (opts.file) files = files.filter((name) => name === opts.file || name === `${opts.file}.https.any.js`);
  if (!files.length) throw new Error('No matching validation files');
  const report = { meta: { runner: 'webnnjs-validation', startedAt: new Date().toISOString(), options: opts }, files: [] };
  for (const file of files) report.files.push(await runFile(opts, path.join(base, file)));
  const cases = report.files.flatMap((file) => file.cases);
  const summary = {
    passed: cases.filter((test) => test.status === 'PASS').length,
    failed: cases.filter((test) => test.status !== 'PASS').length,
    harnessErrors: report.files.filter((file) => file.harness.status !== 'OK').length,
    filtered: report.files.reduce((sum, file) => sum + file.filtered, 0),
    listed: report.files.reduce((sum, file) => sum + file.listed.length, 0)
  };
  report.summary = summary;
  report.meta.endedAt = new Date().toISOString();
  for (const file of report.files) {
    for (const test of file.cases.filter((test) => test.status !== 'PASS')) {
      console.log(`\n---- ${test.name} ----\n${test.message}${test.stack ? `\n${test.stack}` : ''}`);
    }
    if (file.harness.status !== 'OK') {
      console.log(`\n---- ${file.file} [harness] ----\n${file.harness.message}\n${file.harness.stack ?? ''}\n${file.diagnostics}`);
    }
  }
  console.log(`\ntest result: ${summary.failed || summary.harnessErrors ? 'FAILED' : 'ok'}. ${summary.passed} passed; ${summary.failed} failed; ${summary.harnessErrors} harness errors; ${summary.filtered} filtered out${opts.list ? `; ${summary.listed} listed` : ''}.`);
  if (opts.reportJson) {
    const target = path.resolve(opts.reportJson);
    await mkdir(path.dirname(target), { recursive: true });
    await writeFile(target, JSON.stringify(report, null, 2) + '\n');
    console.log(`Wrote report: ${target}`);
  }
  if (!opts.exitZero && (summary.failed || summary.harnessErrors)) process.exitCode = 1;
}
main().catch((error) => { console.error(error.message); process.exitCode = 2; });
