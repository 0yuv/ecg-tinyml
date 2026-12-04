CC ?= cc
CFLAGS := -O2 -std=c17 -Wall -Wextra -Ic

.PHONY: test export parity

# Data tests (no deletion of anything).
test:
	python -m pytest -q

# Write the C weight file from the trained artifacts.
export:
	PYTHONPATH=src python -m ecgtiny.export_c

# Build the C-vs-NumPy parity harness into build/ (creates the dir if absent).
parity: c/infer.c c/model_weights.c c/parity.c
	@mkdir -p build
	$(CC) $(CFLAGS) -o build/parity c/parity.c c/infer.c c/model_weights.c -lm
	./build/parity

# NOTE: there is deliberately no `clean` target. Nothing here deletes files.
# Build outputs live in build/ and can be removed by hand if ever needed.
