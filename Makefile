# -fno-vectorize -fno-slp-vectorize stop the compiler from adding SIMD by itself,
# so the sequential version really is sequential.
# -Iinclude lets the .c files find the headers in include/.
CC = clang
CFLAGS = -O2 -Wall -Iinclude -fno-vectorize -fno-slp-vectorize

SRC = src/matmul_seq.c src/matmul_simd.c src/utils.c
HEADERS = include/matmul.h include/utils.h

BUILD_DIR = build
ifdef TILE
BUILD_DIR = build/tile-$(TILE)
TILE_CFLAGS = -DMATMUL_TILE_SIZE=$(TILE)
endif

all: $(BUILD_DIR)/bench $(BUILD_DIR)/ablation $(BUILD_DIR)/test_matmul

# Benchmark program
$(BUILD_DIR)/bench: $(SRC) src/main.c $(HEADERS) Makefile
	mkdir -p $(@D)
	$(CC) $(CFLAGS) $(TILE_CFLAGS) -DACCELERATE_NEW_LAPACK $(SRC) src/main.c -o $@ -framework Accelerate

# Speedup breakdown program
$(BUILD_DIR)/ablation: $(SRC) src/ablation.c $(HEADERS) Makefile
	mkdir -p $(@D)
	$(CC) $(CFLAGS) $(TILE_CFLAGS) $(SRC) src/ablation.c -o $@

# Test program
$(BUILD_DIR)/test_matmul: $(SRC) tests/test_matmul.c $(HEADERS) Makefile
	mkdir -p $(@D)
	$(CC) $(CFLAGS) $(TILE_CFLAGS) $(SRC) tests/test_matmul.c -o $@

# SIZES picks the matrix sizes, for example: make run SIZES="1000 1024 1100"
# Results also go to a CSV file in the build directory, for make charts.
run: $(BUILD_DIR)/bench
	./$(BUILD_DIR)/bench --csv $(BUILD_DIR)/bench.csv $(SIZES)

ablation: $(BUILD_DIR)/ablation
	./$(BUILD_DIR)/ablation --csv $(BUILD_DIR)/ablation.csv $(SIZES)

test: $(BUILD_DIR)/test_matmul
	./$(BUILD_DIR)/test_matmul

# Charts from the CSV files under build/, written to build/charts/
charts:
	python3 scripts/charts.py build build/charts

# Cross-device comparison from the archived results/<mac>/ folders, written to results/comparison/
compare:
	python3 scripts/compare.py results results/comparison

clean:
	rm -rf build

.PHONY: all run ablation test charts compare clean
