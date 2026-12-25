CXX ?= clang++
CC  ?= clang
BUILD ?= build
UNAME_S := $(shell uname -s)

ZSTD_CFLAGS := $(shell pkg-config --cflags libzstd 2>/dev/null || echo -I/opt/homebrew/opt/zstd/include)
ZSTD_LIBS   := $(shell pkg-config --libs libzstd 2>/dev/null || echo -L/opt/homebrew/opt/zstd/lib -lzstd)

ifeq ($(UNAME_S),Darwin)
  SHLIB := libscrollcodec.dylib
  SHFLAGS := -dynamiclib -Wl,-install_name,@rpath/libscrollcodec.dylib
  RPATH_FLAG := -Wl,-rpath,@executable_path
  ARCH_FLAGS := -mcpu=native
  SONAME_LINK =
else
  SHLIB := libscrollcodec.so
  SHFLAGS := -shared -Wl,-soname,libscrollcodec.so.2
  RPATH_FLAG := -Wl,-rpath,'$$ORIGIN'
  ARCH_FLAGS := -march=native
  SONAME_LINK = && ln -sf libscrollcodec.so $(BUILD)/libscrollcodec.so.2
endif

CXXFLAGS := -O3 -std=c++20 $(ARCH_FLAGS) -Wall -Wextra -Iinclude $(ZSTD_CFLAGS)
CFLAGS   := -O3 -std=c23 $(ARCH_FLAGS) -Wno-unused-function
SANFLAGS := -O1 -g -std=c++20 -Wall -Wextra -Iinclude $(ZSTD_CFLAGS) -fsanitize=address,undefined -fno-omit-frame-pointer

.PHONY: all test test-asan test-vc3d-shim clean

all: $(BUILD)/scrollcodec $(BUILD)/$(SHLIB) $(BUILD)/scrollcodec_tests $(BUILD)/test_vc3d_shim

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/volcomp_wrapper.o: src/volcomp_wrapper.c third_party/volcomp/volcomp.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/scrollcodec: src/main.cpp $(BUILD)/volcomp_wrapper.o include/scrollcodec/*.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) src/main.cpp $(BUILD)/volcomp_wrapper.o -o $@ -lpthread $(ZSTD_LIBS) -lm

$(BUILD)/$(SHLIB): src/c_api.cpp include/scrollcodec_c.h include/scrollcodec/*.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -fPIC -fvisibility=hidden $(SHFLAGS) src/c_api.cpp -o $@ -lpthread $(ZSTD_LIBS) -lm $(SONAME_LINK)

$(BUILD)/scrollcodec_tests: tests/test_scrollcodec_cpp.cpp $(BUILD)/$(SHLIB) include/scrollcodec_c.h include/scrollcodec/*.hpp | $(BUILD)
	$(CXX) -O2 -std=c++20 -Wall -Wextra -Iinclude $(ZSTD_CFLAGS) tests/test_scrollcodec_cpp.cpp $(BUILD)/$(SHLIB) $(RPATH_FLAG) -lpthread $(ZSTD_LIBS) -lm -o $@

$(BUILD)/test_vc3d_shim: integrations/vc3d/test_vc3d_shim.cpp integrations/vc3d/utils/src/scrollcodec_codec.cpp integrations/vc3d/utils/include/utils/scrollcodec_codec.hpp $(BUILD)/$(SHLIB) include/scrollcodec_c.h | $(BUILD)
	$(CXX) -O2 -std=c++20 -Wall -Wextra -Iinclude -Iintegrations/vc3d/utils/include integrations/vc3d/test_vc3d_shim.cpp integrations/vc3d/utils/src/scrollcodec_codec.cpp $(BUILD)/$(SHLIB) $(RPATH_FLAG) -lm -o $@

test-vc3d-shim: $(BUILD)/test_vc3d_shim
	./$(BUILD)/test_vc3d_shim

test: $(BUILD)/scrollcodec_tests $(BUILD)/test_vc3d_shim
	./$(BUILD)/scrollcodec_tests
	./$(BUILD)/test_vc3d_shim

$(BUILD)/scrollcodec_tests_asan: tests/test_scrollcodec_cpp.cpp src/c_api.cpp include/scrollcodec_c.h include/scrollcodec/*.hpp | $(BUILD)
	$(CXX) $(SANFLAGS) tests/test_scrollcodec_cpp.cpp src/c_api.cpp -lpthread $(ZSTD_LIBS) -lm -o $@

test-asan: $(BUILD)/scrollcodec_tests_asan
	ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./$(BUILD)/scrollcodec_tests_asan

clean:
	rm -rf $(BUILD)
