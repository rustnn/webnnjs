// Internal worker: one fresh global scope and native addon instance per WPT file.
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { runInThisContext } from 'node:vm';

const opts = JSON.parse(process.argv[2]);
const send = (message) => process.send(message);
const load = (file) => runInThisContext(readFileSync(file, 'utf8'), { filename: file });
let filtered = 0;
let unnamed = 0;
let finished = false;
// An unresolved promise alone does not keep Node alive. Let the parent enforce
// the deadline even when a test leaves no active event-loop handles.
const keepAlive = setInterval(() => {}, 1000);
function finish(harness) {
  if (finished) return;
  finished = true;
  clearInterval(keepAlive);
  send({ type: 'complete', harness, filtered });
  process.disconnect();
  // Test files can retain timers or native resources after harness completion.
  process.exit(0);
}

try {
  if (!opts.list) {
    const api = await import('@webnnjs/webnn-node');
    api.installWebNNPolyfill();
    for (const name of ['MLGraphBuilder', 'MLContext', 'MLGraph', 'MLOperand', 'MLTensor']) {
      globalThis[name] = api[name];
    }
  }
  Object.assign(globalThis, {
    self: globalThis,
    location: { search: `?${opts.device}` },
    isSecureContext: true
  });
  load(path.join(opts.wptDir, 'resources', 'testharness.js'));
  // Set window after loading so testharness uses its shell environment.
  globalThis.window = globalThis;
  setup({ explicit_done: true });
  add_result_callback((t) => send({
    type: 'result',
    name: `${opts.prefix}${t.name}`,
    status: ['PASS', 'FAIL', 'TIMEOUT', 'NOTRUN', 'PRECONDITION_FAILED'][t.status] ?? 'ERROR',
    message: t.message ?? '',
    stack: t.stack ?? ''
  }));
  add_completion_callback((tests, status) => finish({
    status: ['OK', 'ERROR', 'TIMEOUT', 'PRECONDITION_FAILED'][status.status] ?? 'ERROR',
    message: status.message ?? '',
    stack: status.stack ?? ''
  }));

  // Filter at registration time so unselected test bodies never execute.
  for (const kind of ['test', 'promise_test', 'async_test']) {
    const register = globalThis[kind];
    globalThis[kind] = (fn, name, properties) => {
      name ??= `[unnamed-${++unnamed}]`;
      const fullName = `${opts.prefix}${name}`;
      if ((opts.filter && !(opts.exact ? fullName === opts.filter : fullName.includes(opts.filter))) ||
          opts.skip.some((skip) => fullName.includes(skip))) {
        filtered++;
        return;
      }
      if (opts.list) {
        send({ type: 'listed', name: fullName });
        return;
      }
      return register(fn, name, properties);
    };
  }
  if (opts.list) {
    globalThis.promise_setup = () => {};
    globalThis.setup = () => {};
  }
  const source = readFileSync(opts.file, 'utf8');
  for (const match of source.matchAll(/^\/\/\s*META:\s*script=(.+)$/gm)) {
    const resource = match[1].trim();
    load(resource.startsWith('/')
      ? path.join(opts.wptDir, resource)
      : path.resolve(path.dirname(opts.file), resource));
  }
  load(opts.file);
  if (opts.list) finish({ status: 'OK', message: '' });
  else done();
} catch (error) {
  finish({ status: 'ERROR', message: error.message, stack: error.stack });
}
