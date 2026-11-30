CXX = c++
CPPFLAGS += $(shell xml2-config --cflags)
ifeq ($(shell uname -s),Darwin)
CPPFLAGS += -I$(shell xcrun --show-sdk-path)/usr/include/libxml2
endif
CXXFLAGS ?= -O3 -DNDEBUG -std=c++17 -Wall -Wextra -Wpedantic
LDLIBS += $(shell xml2-config --libs)

.PHONY: all split test test-tracking test-analysis test-features test-cells test-tracking-bias test-tracking-corrections test-native-crop test-full-tissue test-fem
all: build/czi-video

split: build/czi-video
	build/czi-video sine_frequency_sweep_somites_PSM.czi output/frequency_split \
	  --segments config/frequency_segments.csv --fps acquisition --factor 6 --encoder libx264 --threads 4

build/czi-video: src/main.cpp
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $@ $(LDFLAGS) $(LDLIBS)

test: build/czi-video
	python3 tests/test_pipeline.py

test-tracking:
	.venv/bin/python tests/test_tracking.py

test-analysis:
	.venv/bin/python tests/test_kinematic_analysis.py

test-features:
	.venv/bin/python tests/test_motion_features.py

test-cells:
	.venv/bin/python tests/test_cell_correspondence.py

.PHONY: test-native-cells
test-native-cells:
	.venv/bin/python -m unittest discover -s tests -p 'test*cell*.py'

.PHONY: test-mechanics-videos
test-mechanics-videos:
	.venv/bin/python tests/test_mechanics_videos.py

.PHONY: test-neighbor-phase
test-neighbor-phase:
	.venv/bin/python tests/test_neighbor_phase.py

.PHONY: test-motion-clusters
test-motion-clusters:
	.venv/bin/python tests/test_motion_clusters.py

test-tracking-bias:
	.venv/bin/python tests/test_tracking_bias.py

test-tracking-corrections:
	.venv/bin/python tests/test_tracking_corrections.py

test-native-crop:
	.venv/bin/python tests/test_native_crop.py

test-full-tissue:
	.venv/bin/python tests/test_full_tissue.py

test-fem:
	.venv/bin/python tests/test_fem.py
