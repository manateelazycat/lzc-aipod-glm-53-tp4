.PHONY: test lpk
PYTHON ?= python3
VERSION ?= 0.1.1

test:
	go test ./cmd/... ./internal/...
	go vet ./cmd/... ./internal/...
	$(PYTHON) -m unittest runtime/test_network_helper.py runtime/test_run.py

lpk: test
	mkdir -p dist
	lzc-cli project lint .
	lzc-cli project release . -o dist/cloud.lazycat.aipod.glm-53-exlr8-k4-tp4-$(VERSION).lpk
