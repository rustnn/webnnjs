NPM ?= npm
# rustnn enables ort's api-29 feature; keep the runtime compatible with it.
ORT_VERSION ?= 1.29.0
ORT_BASE ?= https://github.com/microsoft/onnxruntime/releases/download/v$(ORT_VERSION)
ORT_DIR ?= target/onnxruntime
WPT_DIR ?= .cache/wpt
TEST_FILTER ?=
WPT_ARGS ?=

UNAME_S := $(shell uname)
UNAME_M := $(shell uname -m)

ifeq ($(UNAME_S),Darwin)
	ifeq ($(UNAME_M),arm64)
		ORT_TARBALL ?= onnxruntime-osx-arm64-$(ORT_VERSION).tgz
	else
		ORT_TARBALL ?= onnxruntime-osx-x86_64-$(ORT_VERSION).tgz
	endif
	ORT_DYLIB_BASENAME := libonnxruntime.$(ORT_VERSION).dylib
else ifeq ($(OS),Windows_NT)
	ORT_TARBALL ?= onnxruntime-win-x64-$(ORT_VERSION).zip
	ORT_DYLIB_BASENAME := onnxruntime.dll
else
	ifeq ($(UNAME_M),aarch64)
		ORT_TARBALL ?= onnxruntime-linux-aarch64-$(ORT_VERSION).tgz
	else
		ORT_TARBALL ?= onnxruntime-linux-x64-$(ORT_VERSION).tgz
	endif
	ORT_DYLIB_BASENAME := libonnxruntime.so.$(ORT_VERSION)
endif

ORT_DIR_NAME_TMP := $(ORT_TARBALL:.tgz=)
ORT_DIR_NAME_TMP := $(ORT_DIR_NAME_TMP:.tar.gz=)
ORT_DIR_NAME ?= $(ORT_DIR_NAME_TMP:.zip=)
ORT_LIB_DIR ?= $(ORT_DIR)/$(ORT_DIR_NAME)/lib
ORT_DYLIB_FILE ?= $(ORT_LIB_DIR)/$(ORT_DYLIB_BASENAME)
ORT_DYLIB_FILE_ABS := $(abspath $(ORT_DYLIB_FILE))
ORT_LIB_DIR_ABS := $(abspath $(ORT_LIB_DIR))

ifeq ($(UNAME_S),Darwin)
	ORT_ENV_VARS = ORT_DYLIB_PATH=$(ORT_DYLIB_FILE_ABS)
else ifeq ($(OS),Windows_NT)
	ORT_ENV_VARS = ORT_DYLIB_PATH=$(ORT_DYLIB_FILE_ABS)
else
	ORT_ENV_VARS = LD_LIBRARY_PATH=$(ORT_LIB_DIR_ABS):$$LD_LIBRARY_PATH ORT_DYLIB_PATH=$(ORT_DYLIB_FILE_ABS)
endif

.PHONY: install build demo demo-only onnxruntime-download test-wpt-validation clean help

install:
	$(NPM) install

build:
	$(NPM) run build

onnxruntime-download:
	@set -e; if [ -f "$(ORT_DYLIB_FILE)" ]; then \
		echo "ONNX Runtime already downloaded at $(ORT_LIB_DIR)"; \
	else \
		echo "Downloading ONNX Runtime $(ORT_VERSION)..."; \
		mkdir -p $(ORT_DIR); \
		curl -fL $(ORT_BASE)/$(ORT_TARBALL) -o $(ORT_DIR)/$(ORT_TARBALL); \
		if echo "$(ORT_TARBALL)" | grep -q '\.zip$$'; then \
			unzip -q $(ORT_DIR)/$(ORT_TARBALL) -d $(ORT_DIR); \
		else \
			tar -xzf $(ORT_DIR)/$(ORT_TARBALL) -C $(ORT_DIR); \
		fi; \
		echo "[OK] ONNX Runtime downloaded and extracted"; \
	fi

demo: onnxruntime-download
	$(ORT_ENV_VARS) $(NPM) run demo

demo-only: onnxruntime-download
	$(ORT_ENV_VARS) $(NPM) --prefix demo run demo

test-wpt-validation: onnxruntime-download build
	WPT_DIR="$(WPT_DIR)" $(NPM) run test:wpt:fetch
	$(ORT_ENV_VARS) $(NPM) run test:wpt:validation -- --wpt-dir "$(WPT_DIR)" $(if $(TEST_FILTER),--filter "$(TEST_FILTER)") $(WPT_ARGS)

clean:
	$(NPM) run clean
	rm -rf target

help:
	@echo "webnnjs - Available Targets"
	@echo "==========================="
	@echo "  make install              - Install npm dependencies"
	@echo "  make build                - Build native addon + TypeScript packages"
	@echo "  make onnxruntime-download - Download ONNX Runtime shared library"
	@echo "  make demo                 - Build and run demo with ORT env set"
	@echo "  make demo-only            - Run already-built demo with ORT env set"
	@echo "  make test-wpt-validation  - Build and run WPT validation tests with ORT env set"
	@echo "  make clean                - Clean build artifacts and downloaded ORT"
	@echo ""
	@echo "Variables:"
	@echo "  ORT_VERSION=$(ORT_VERSION)"
	@echo "  ORT_DIR=$(ORT_DIR)"
	@echo "  WPT_DIR=$(WPT_DIR)"
	@echo "  TEST_FILTER=...           - Filter validation subtest names"
	@echo "  WPT_ARGS=...              - Extra validation runner options"
