
.PHONY: run evaluate serve test docker-build docker-run

# Primary challenge execution command: build and run using Docker
run: docker-run

# Run synthetic evaluation locally
evaluate:
	python -m src.cli evaluate --calls 1000

# Start local FastAPI web console
serve:
	python -m src.cli serve

# Run complete automated test suite
test:
	python -m unittest discover -s tests -v

# Build production container (tests execute during build)
docker-build:
	docker build -t sentinel-voice:latest .

# Run evaluation inside the container
docker-run: docker-build
	docker run --rm sentinel-voice:latest
