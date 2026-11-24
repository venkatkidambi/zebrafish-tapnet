CXX = c++
CPPFLAGS += $(shell xml2-config --cflags)
ifeq ($(shell uname -s),Darwin)
CPPFLAGS += -I$(shell xcrun --show-sdk-path)/usr/include/libxml2
endif
CXXFLAGS ?= -O3 -DNDEBUG -std=c++17 -Wall -Wextra -Wpedantic
LDLIBS += $(shell xml2-config --libs)

.PHONY: all test test-tracking
all: build/czi-video

build/czi-video: src/main.cpp
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $@ $(LDFLAGS) $(LDLIBS)

test: build/czi-video
	python3 tests/test_pipeline.py

test-tracking:
	.venv/bin/python tests/test_tracking.py
