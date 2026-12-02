# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

CARGO ?= cargo
ANPR := target/release/anpr
# The pinned OpenALPR revision has one annotation 1 px outside its image: the importer clips
# it (recorded in import-report.json). --lenient would also drop annotations further out.
LENIENT ?=

.PHONY: build test check import data clean

build:
	$(CARGO) build --release

test:
	$(CARGO) test

check:
	$(CARGO) fmt --check
	$(CARGO) clippy --all-targets -- -D warnings
	$(CARGO) test

# make import SOURCE=/path/to/openalpr-benchmarks
import: build
	@test -n "$(SOURCE)" || { echo "usage: make import SOURCE=<openalpr-benchmarks checkout>"; exit 2; }
	$(ANPR) import-openalpr --source "$(SOURCE)" --region all --out out/openalpr $(LENIENT)

# Every external source the recipes read, pinned, into data/ (gitignored).
data:
	scripts/fetch-data.sh data

clean:
	$(CARGO) clean
