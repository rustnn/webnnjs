import type { MLOperandDataType } from './index.js';

export interface MLRankRange {
  min: number;
  max: number;
}

export interface MLTensorLimits {
  dataTypes: MLOperandDataType[];
  rankRange: MLRankRange;
}

// Temporary JS polyfill until RustNN provides opSupportLimits() through the
// native bridge. Replace this static table with RustNN's implementation then.
// Allowed data types and ranks, rather than only the required minimums:
// https://www.w3.org/TR/2026/CRD-webnn-20261120/#api-mlcontext-opsupportlimits
// These advertise the spec surface, independently of native/backend support.
// Open-ended ranks and tensor sizes use rustnn's limits (src/limits/mod.rs).
const MAX_RANK = 8;
const MAX_TENSOR_BYTE_LENGTH = 0xffff_ffff;

const ALL: readonly MLOperandDataType[] = [
  'float32',
  'float16',
  'int32',
  'uint32',
  'int64',
  'uint64',
  'int8',
  'uint8',
  'bfloat16',
  'float8e4m3',
];
const FLOAT: readonly MLOperandDataType[] = ['float32', 'float16', 'bfloat16'];
const BOOL: readonly MLOperandDataType[] = ['uint8'];
const ARG_INDEX: readonly MLOperandDataType[] = ['int32', 'int64'];
const INDEX: readonly MLOperandDataType[] = ['int32', 'uint32', 'int64'];
const SIGNED: readonly MLOperandDataType[] = [
  'float32',
  'float16',
  'bfloat16',
  'int64',
  'int32',
  'int8',
];
const NUMBER: readonly MLOperandDataType[] = [
  'float32',
  'float16',
  'bfloat16',
  'int32',
  'uint32',
  'int64',
  'uint64',
];
const FLOAT_WITH_8: readonly MLOperandDataType[] = ['float32', 'float16', 'bfloat16', 'float8e4m3'];
const QUANTIZED: readonly MLOperandDataType[] = ['uint8', 'int8', 'uint32', 'int32', 'float8e4m3'];
const RESAMPLE: readonly MLOperandDataType[] = ['float32', 'float16', 'bfloat16', 'uint8', 'int8'];

function tensor(
  dataTypes: readonly MLOperandDataType[],
  min = 0,
  max = MAX_RANK
): MLTensorLimits {
  return { dataTypes: [...dataTypes], rankRange: { min, max } };
}

function unary(dataTypes: readonly MLOperandDataType[], min = 0, max = MAX_RANK) {
  return { input: tensor(dataTypes, min, max), output: tensor(dataTypes, min, max) };
}

function binary(dataTypes: readonly MLOperandDataType[]) {
  return { a: tensor(dataTypes), b: tensor(dataTypes), output: tensor(dataTypes) };
}

/** A fresh dictionary on every call, including independent nested arrays/ranges. */
export function createOpSupportLimits() {
  return {
    preferredInputLayout: 'nchw' as const,
    maxTensorByteLength: MAX_TENSOR_BYTE_LENGTH,
    input: tensor(ALL),
    constant: tensor(ALL),
    output: tensor(ALL),
    argMin: {
      input: tensor(ALL, 1),
      output: tensor(ARG_INDEX),
    },
    argMax: {
      input: tensor(ALL, 1),
      output: tensor(ARG_INDEX),
    },
    batchNormalization: {
      input: tensor(FLOAT, 1),
      mean: tensor(FLOAT, 1, 1),
      variance: tensor(FLOAT, 1, 1),
      scale: tensor(FLOAT, 1, 1),
      bias: tensor(FLOAT, 1, 1),
      output: tensor(FLOAT, 1),
    },
    cast: unary(ALL),
    clamp: unary(ALL),
    concat: {
      inputs: tensor(ALL, 1),
      output: tensor(ALL, 1),
    },
    conv2d: {
      input: tensor(FLOAT, 4, 4),
      filter: tensor(FLOAT, 4, 4),
      bias: tensor(FLOAT, 1, 1),
      output: tensor(FLOAT, 4, 4),
    },
    convTranspose2d: {
      input: tensor(FLOAT, 4, 4),
      filter: tensor(FLOAT, 4, 4),
      bias: tensor(FLOAT, 1, 1),
      output: tensor(FLOAT, 4, 4),
    },
    cumulativeSum: unary(NUMBER, 1),
    add: binary(ALL),
    sub: binary(ALL),
    mul: binary(ALL),
    div: binary(ALL),
    max: binary(ALL),
    min: binary(ALL),
    pow: binary(ALL),
    equal: {
      a: tensor(ALL),
      b: tensor(ALL),
      output: tensor(BOOL),
    },
    notEqual: {
      a: tensor(ALL),
      b: tensor(ALL),
      output: tensor(BOOL),
    },
    greater: {
      a: tensor(ALL),
      b: tensor(ALL),
      output: tensor(BOOL),
    },
    greaterOrEqual: {
      a: tensor(ALL),
      b: tensor(ALL),
      output: tensor(BOOL),
    },
    lesser: {
      a: tensor(ALL),
      b: tensor(ALL),
      output: tensor(BOOL),
    },
    lesserOrEqual: {
      a: tensor(ALL),
      b: tensor(ALL),
      output: tensor(BOOL),
    },
    logicalNot: {
      a: tensor(BOOL),
      output: tensor(BOOL),
    },
    logicalAnd: binary(BOOL),
    logicalOr: binary(BOOL),
    logicalXor: binary(BOOL),
    isNaN: {
      a: tensor(FLOAT_WITH_8),
      output: tensor(BOOL),
    },
    isInfinite: {
      a: tensor(FLOAT_WITH_8),
      output: tensor(BOOL),
    },
    abs: unary(SIGNED),
    ceil: unary(FLOAT),
    cos: unary(FLOAT),
    erf: unary(FLOAT),
    exp: unary(FLOAT),
    floor: unary(FLOAT),
    identity: unary(ALL),
    log: unary(FLOAT),
    neg: unary(SIGNED),
    reciprocal: unary(FLOAT),
    roundEven: unary(FLOAT),
    sin: unary(FLOAT),
    sign: unary(SIGNED),
    sqrt: unary(FLOAT),
    tan: unary(FLOAT),
    dequantizeLinear: {
      input: tensor(QUANTIZED),
      scale: tensor(FLOAT),
      zeroPoint: tensor(QUANTIZED),
      output: tensor(FLOAT),
    },
    quantizeLinear: {
      input: tensor(FLOAT),
      scale: tensor(FLOAT),
      zeroPoint: tensor(QUANTIZED),
      output: tensor(QUANTIZED),
    },
    elu: unary(FLOAT),
    expand: unary(ALL),
    gather: {
      input: tensor(ALL, 1),
      indices: tensor(INDEX),
      output: tensor(ALL),
    },
    gatherElements: {
      input: tensor(ALL, 1),
      indices: tensor(INDEX, 1),
      output: tensor(ALL, 1),
    },
    gatherND: {
      input: tensor(ALL, 1),
      indices: tensor(INDEX, 1),
      output: tensor(ALL),
    },
    gelu: unary(FLOAT),
    gemm: {
      a: tensor(FLOAT, 2, 2),
      b: tensor(FLOAT, 2, 2),
      c: tensor(FLOAT, 0, 2),
      output: tensor(FLOAT, 2, 2),
    },
    gru: {
      input: tensor(FLOAT, 3, 3),
      weight: tensor(FLOAT, 3, 3),
      recurrentWeight: tensor(FLOAT, 3, 3),
      bias: tensor(FLOAT, 2, 2),
      recurrentBias: tensor(FLOAT, 2, 2),
      initialHiddenState: tensor(FLOAT, 3, 3),
      output0: tensor(FLOAT, 3, 3),
      output1: tensor(FLOAT, 4, 4),
    },
    gruCell: {
      input: tensor(FLOAT, 2, 2),
      weight: tensor(FLOAT, 2, 2),
      recurrentWeight: tensor(FLOAT, 2, 2),
      hiddenState: tensor(FLOAT, 2, 2),
      bias: tensor(FLOAT, 1, 1),
      recurrentBias: tensor(FLOAT, 1, 1),
      output: tensor(FLOAT, 2, 2),
    },
    hardSigmoid: unary(FLOAT),
    hardSwish: unary(FLOAT),
    instanceNormalization: {
      input: tensor(FLOAT, 4, 4),
      scale: tensor(FLOAT, 1, 1),
      bias: tensor(FLOAT, 1, 1),
      output: tensor(FLOAT, 4, 4),
    },
    layerNormalization: {
      input: tensor(FLOAT),
      scale: tensor(FLOAT),
      bias: tensor(FLOAT),
      output: tensor(FLOAT),
    },
    leakyRelu: unary(FLOAT),
    linear: unary(FLOAT),
    lstm: {
      input: tensor(FLOAT, 3, 3),
      weight: tensor(FLOAT, 3, 3),
      recurrentWeight: tensor(FLOAT, 3, 3),
      bias: tensor(FLOAT, 2, 2),
      recurrentBias: tensor(FLOAT, 2, 2),
      peepholeWeight: tensor(FLOAT, 2, 2),
      initialHiddenState: tensor(FLOAT, 3, 3),
      initialCellState: tensor(FLOAT, 3, 3),
      output0: tensor(FLOAT, 3, 3),
      output1: tensor(FLOAT, 3, 3),
      output2: tensor(FLOAT, 4, 4),
    },
    lstmCell: {
      input: tensor(FLOAT, 2, 2),
      weight: tensor(FLOAT, 2, 2),
      recurrentWeight: tensor(FLOAT, 2, 2),
      hiddenState: tensor(FLOAT, 2, 2),
      cellState: tensor(FLOAT, 2, 2),
      bias: tensor(FLOAT, 1, 1),
      recurrentBias: tensor(FLOAT, 1, 1),
      peepholeWeight: tensor(FLOAT, 1, 1),
      output0: tensor(FLOAT, 2, 2),
      output1: tensor(FLOAT, 2, 2),
    },
    matmul: {
      a: tensor(FLOAT, 2),
      b: tensor(FLOAT, 2),
      output: tensor(FLOAT, 2),
    },
    pad: unary(ALL),
    averagePool2d: unary(FLOAT, 4, 4),
    l2Pool2d: unary(FLOAT, 4, 4),
    maxPool2d: unary(ALL, 4, 4),
    prelu: {
      input: tensor(SIGNED),
      slope: tensor(SIGNED),
      output: tensor(SIGNED),
    },
    reduceL1: unary(NUMBER),
    reduceL2: unary(FLOAT),
    reduceLogSum: unary(FLOAT),
    reduceLogSumExp: unary(FLOAT),
    reduceMax: unary(ALL),
    reduceMean: unary(FLOAT),
    reduceMin: unary(ALL),
    reduceProduct: unary(NUMBER),
    reduceSum: unary(NUMBER),
    reduceSumSquare: unary(NUMBER),
    relu: unary(SIGNED),
    resample2d: unary(RESAMPLE, 4, 4),
    reshape: unary(ALL),
    reverse: unary(ALL),
    scatterElements: {
      input: tensor(ALL, 1),
      indices: tensor(INDEX, 1),
      updates: tensor(ALL, 1),
      output: tensor(ALL, 1),
    },
    scatterND: {
      input: tensor(ALL, 1),
      indices: tensor(INDEX, 1),
      updates: tensor(ALL),
      output: tensor(ALL, 1),
    },
    sigmoid: unary(FLOAT),
    slice: unary(ALL),
    softmax: unary(FLOAT, 1),
    softplus: unary(FLOAT),
    softsign: unary(FLOAT),
    split: {
      input: tensor(ALL, 1),
      outputs: tensor(ALL, 1),
    },
    tanh: unary(FLOAT),
    tile: unary(ALL),
    transpose: unary(ALL),
    triangular: unary(ALL, 2),
    where: {
      condition: tensor(BOOL),
      trueValue: tensor(ALL),
      falseValue: tensor(ALL),
      output: tensor(ALL),
    },
  };
}

export type MLOpSupportLimits = ReturnType<typeof createOpSupportLimits>;
