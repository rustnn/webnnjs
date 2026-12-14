import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { wrapNativeErrors } from '../native/error-bridge.js';
import native from '@webnnjs/webnn-node-native';
import { ml, MLGraphBuilder } from '../dist/index.js';

function validationError() {
  return Object.assign(new Error('invalid operand'), { code: 'InvalidArg' });
}

function isMappedFrom(original) {
  return (error) => {
    assert.equal(error.constructor, TypeError);
    assert.equal(error.name, 'TypeError');
    assert.equal(error.message, original.message);
    assert.equal(error.code, original.code);
    assert.equal(error.cause, original);
    return true;
  };
}

test('bridge maps synchronous validation errors to real TypeError objects', () => {
  const original = validationError();
  const bridge = wrapNativeErrors({ invoke() { throw original; } });
  assert.throws(() => bridge.invoke(), isMappedFrom(original));
});

test('bridge maps asynchronous validation rejections to real TypeError objects', async () => {
  const original = validationError();
  const bridge = wrapNativeErrors({ async build() { throw original; } });
  await assert.rejects(bridge.build(), isMappedFrom(original));
});

test('bridge preserves other failures and already typed errors', async () => {
  for (const original of [
    Object.assign(new Error('backend failure'), { code: 'GenericFailure' }),
    Object.assign(new TypeError('already typed'), { code: 'InvalidArg' }),
    new RangeError('allocation failed'),
    'non-error rejection'
  ]) {
    const bridge = wrapNativeErrors({
      invoke() { throw original; },
      async build() { throw original; }
    });
    assert.throws(() => bridge.invoke(), (error) => error === original);
    await assert.rejects(bridge.build(), (error) => error === original);
  }
});

test('bridge preserves successful results, arguments, receivers, and non-functions', async () => {
  const output = {};
  const binding = {
    version: 1,
    invoke(value) { assert.equal(this, binding); assert.equal(value, output); return value; },
    async build(value) { assert.equal(this, binding); return value; }
  };
  const bridge = wrapNativeErrors(binding);
  assert.equal(bridge.version, 1);
  assert.equal(bridge.invoke(output), output);
  assert.equal(await bridge.build(output), output);
});

test('real native argument failures are typed for calls and promises', async () => {
  assert.throws(() => native.createContext('{'), { constructor: TypeError, code: 'InvalidArg' });
  await assert.rejects(native.builderBuild(0, 0, '{'), { constructor: TypeError, code: 'InvalidArg' });
});

test('real native model loading failures remain generic errors', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'webnn-bridge-errors-'));
  try {
    const file = path.join(dir, 'invalid.json');
    await writeFile(file, 'invalid graph JSON');
    await assert.rejects(native.loadWebnnModel(0, file), {
      constructor: Error,
      code: 'GenericFailure'
    });
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('webnnjs exposes TypeError for native operator and build validation', {
  skip: !process.env.ORT_DYLIB_PATH && 'Set ORT_DYLIB_PATH to run live builder checks'
}, async () => {
  const context = await ml.createContext();
  try {
    const builder = new MLGraphBuilder(context);
    const input = builder.input('input', { dataType: 'float32', shape: [2] });
    assert.throws(() => builder.argMin(input, 3), { constructor: TypeError, code: 'InvalidArg' });
    assert.throws(() => builder.split(input, 0), { constructor: TypeError, code: 'InvalidArg' });
    assert.throws(() => builder.constant(
      { dataType: 'float32', shape: [2] }, new Float32Array([1])
    ), { constructor: TypeError, code: 'InvalidArg' });
    await assert.rejects(builder.build({}), { constructor: TypeError, code: 'InvalidArg' });
  } finally {
    context.destroy();
  }
});
