# SPDX-License-Identifier: Apache-2.0
# CPU image for the standalone optimizer: runs the example and the no-Lance test suite.
#
#   docker build -f docker/Dockerfile -t gr00t-bonsai:cpu .
#   docker run --rm gr00t-bonsai:cpu                      # toy example
#   docker run --rm gr00t-bonsai:cpu pytest -q tests/test_turbo_lowmem_adamw.py
#
# GR00T fine-tuning is not covered by this image: it needs Isaac-GR00T, a CUDA base image
# and a gated Hugging Face model. See docs/FAQ.md.
FROM python:3.12-slim

WORKDIR /opt/gr00t-bonsai
COPY requirements/ci-standalone.txt requirements/ci-standalone.txt
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements/ci-standalone.txt

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY examples ./examples
COPY scripts ./scripts
COPY tests ./tests
COPY results ./results
COPY docs ./docs
RUN pip install --no-cache-dir --no-deps -e .

CMD ["python", "examples/standalone_lowmem_adamw.py"]
