// napi::Error status codes do not choose the JavaScript exception constructor.
// Convert only explicit argument/validation failures; preserve other errors.
function mapNativeError(error) {
  if (!(error instanceof Error) || error instanceof TypeError || error.code !== 'InvalidArg') {
    return error;
  }
  const mapped = new TypeError(error.message, { cause: error });
  mapped.code = error.code;
  return mapped;
}

function wrapNativeErrors(binding) {
  return Object.fromEntries(Object.entries(binding).map(([name, value]) => {
    if (typeof value !== 'function') return [name, value];
    return [name, function (...args) {
      try {
        const result = Reflect.apply(value, binding, args);
        return result instanceof Promise
          ? result.catch((error) => { throw mapNativeError(error); })
          : result;
      } catch (error) {
        throw mapNativeError(error);
      }
    }];
  }));
}

module.exports = { wrapNativeErrors };
