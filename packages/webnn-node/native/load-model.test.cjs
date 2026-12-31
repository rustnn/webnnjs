const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const test = require('node:test');
const native = require('./index.js');

test('loadWebnnModel discovers only .webnn files', async (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'webnn-model-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const context = native.createContext('{"accelerated":false}');
  t.after(() => native.destroyContext(context));
  const load = async (file) => {
    const result = await native.loadWebnnModel(context, file);
    native.destroyGraph(context, result.graphHandle);
    return JSON.parse(result.metaJson).graphPath;
  };

  fs.writeFileSync(path.join(dir, 'manifest.json'), '{}');
  await assert.rejects(load(dir), /\.webnn/);
  const json = path.join(dir, 'model.json');
  fs.writeFileSync(json, '{"operations":[],"operands":[]}');
  await assert.rejects(load(json), /\.webnn/);
  await assert.rejects(load(dir), /\.webnn/);

  const graph = 'webnn_graph "relu" v1 { inputs { x: f32[1]; } nodes { y = relu(x); } outputs { y; } }';
  const nested = path.join(dir, 'nested');
  fs.mkdirSync(nested);
  const first = path.join(nested, 'a.webnn');
  fs.writeFileSync(first, graph);
  fs.writeFileSync(path.join(nested, 'b.webnn'), graph);
  assert.equal(await load(first), first);
  assert.equal(await load(dir), first);
  const preferred = path.join(dir, 'model.webnn');
  fs.writeFileSync(preferred, graph);
  assert.equal(await load(dir), preferred);
  fs.copyFileSync(json, preferred);
  await assert.rejects(load(preferred), /failed to load WebNN graph/);
});

test('loadWebnnModel reports I/O descriptors and preserves output order', async (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'webnn-bindings-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const file = path.join(dir, 'pair.webnn');
  fs.writeFileSync(file, `webnn_graph "pair" v1 {
    inputs { x: f32[2]; }
    nodes { positive = relu(x); negative = neg(x); }
    outputs { positive; negative; }
  }`);
  const context = native.createContext('{"accelerated":false}');
  try {
    const { graphHandle, metaJson } = await native.loadWebnnModel(context, file);
    native.destroyGraph(context, graphHandle);
    const meta = JSON.parse(metaJson);
    const descriptor = { dataType: 'float32', shape: [2] };
    assert.deepEqual(meta.inputNames, ['x']);
    assert.deepEqual(meta.outputNames, ['positive', 'negative']);
    assert.deepEqual(meta.inputs, { x: descriptor });
    assert.deepEqual(meta.outputs, { positive: descriptor, negative: descriptor });
  } finally {
    native.destroyContext(context);
  }
});
