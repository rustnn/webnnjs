import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { createOpSupportLimits } from '../dist/op-support-limits.js';

const specTypes = [
  'float32', 'float16', 'int32', 'uint32', 'int64', 'uint64', 'int8', 'uint8',
  'bfloat16', 'float8e4m3'
];

test('covers every support dictionary and operand declared in the vendored IDL', () => {
  const idl = readFileSync(new URL('../idl/webnn.idl', import.meta.url), 'utf8');
  const dictionaries = new Map([...idl.matchAll(/(?:partial )?dictionary (\w+)\s*\{([^}]+)\}/g)]
    .filter(([declaration]) => !declaration.startsWith('partial '))
    .map(([, name, body]) => [name, [...body.matchAll(/MLTensorLimits (\w+);/g)].map(([, key]) => key)]));
  const limits = createOpSupportLimits();
  const expectedOps = [];
  for (const [, body] of idl.matchAll(/partial dictionary MLOpSupportLimits\s*\{([^}]+)\}/g)) {
    for (const [, dictionary, op] of body.matchAll(/(\w+)\s+(\w+);/g)) {
      expectedOps.push(op);
      assert.deepEqual(Object.keys(limits[op]).sort(), dictionaries.get(dictionary).sort(), op);
    }
  }
  const globals = ['preferredInputLayout', 'maxTensorByteLength', 'input', 'constant', 'output'];
  assert.deepEqual(Object.keys(limits).sort(), [...globals, ...expectedOps].sort());
});

test('advertises optional spec types as well as mandatory types', () => {
  const limits = createOpSupportLimits();
  for (const name of ['input', 'constant', 'output']) {
    assert.deepEqual(limits[name].dataTypes, specTypes);
    assert.deepEqual(limits[name].rankRange, { min: 0, max: 8 });
  }
  assert.deepEqual(limits.argMin.output.dataTypes, ['int32', 'int64']);
  assert.deepEqual(limits.gather.indices.dataTypes, ['int32', 'uint32', 'int64']);
  assert.ok(limits.conv2d.input.dataTypes.includes('bfloat16'));
  assert.ok(limits.quantizeLinear.output.dataTypes.includes('float8e4m3'));
  assert.ok(limits.dequantizeLinear.input.dataTypes.includes('uint32'));
  assert.ok(limits.cast.output.dataTypes.includes('uint64'));
});

test('preserves operand type restrictions', () => {
  const limits = createOpSupportLimits();
  for (const name of ['logicalAnd', 'logicalOr', 'logicalXor', 'logicalNot']) {
    for (const operand of Object.values(limits[name])) assert.deepEqual(operand.dataTypes, ['uint8']);
  }
  assert.deepEqual(limits.equal.output.dataTypes, ['uint8']);
  assert.deepEqual(limits.where.condition.dataTypes, ['uint8']);
  assert.ok(!limits.abs.input.dataTypes.includes('uint32'));
  assert.ok(!limits.conv2d.input.dataTypes.includes('int32'));
  assert.ok(!limits.reduceMean.input.dataTypes.includes('int64'));
  assert.ok(!limits.isNaN.a.dataTypes.includes('int32'));
});

test('uses allowed rank ranges, fixed ranks, and distinct recurrent outputs', () => {
  const limits = createOpSupportLimits();
  assert.deepEqual(limits.batchNormalization.input.rankRange, { min: 1, max: 8 });
  assert.deepEqual(limits.argMin.input.rankRange, { min: 1, max: 8 });
  assert.deepEqual(limits.argMin.output.rankRange, { min: 0, max: 8 });
  assert.deepEqual(limits.conv2d.filter.rankRange, { min: 4, max: 4 });
  assert.deepEqual(limits.conv2d.bias.rankRange, { min: 1, max: 1 });
  assert.deepEqual(limits.gemm.c.rankRange, { min: 0, max: 2 });
  assert.deepEqual(limits.matmul.a.rankRange, { min: 2, max: 8 });
  assert.deepEqual(limits.gru.output0.rankRange, { min: 3, max: 3 });
  assert.deepEqual(limits.gru.output1.rankRange, { min: 4, max: 4 });
  assert.deepEqual(limits.lstm.output2.rankRange, { min: 4, max: 4 });
  assert.deepEqual(limits.lstmCell.output1.rankRange, { min: 2, max: 2 });
});

test('returns independent mutable dictionaries, arrays, and rank ranges', () => {
  const first = createOpSupportLimits();
  const second = createOpSupportLimits();
  const references = new Set();
  function visit(value) {
    if (!value || typeof value !== 'object') return;
    assert.ok(!references.has(value), 'shared object in support limits');
    references.add(value);
    for (const child of Object.values(value)) visit(child);
  }
  visit(first);
  visit(second);
  first.add.a.dataTypes.length = 0;
  first.add.a.rankRange.max = 1;
  assert.deepEqual(second.add.a.dataTypes, specTypes);
  assert.equal(first.add.b.rankRange.max, 8);
  assert.ok(first.add.output.dataTypes.length > 0);
});
