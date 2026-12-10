#!/bin/bash
# One-time setup, no root needed. Builds mlir-aie and installs IRON into mlir-aie's venv.
# Afterwards, in every new shell: source scripts/env.sh
set -e
cd "$(dirname "$0")/.."

git submodule update --init --recursive

cd submodules/mlir-aie
# env_install.sh upgrades an existing venv's packages; a rerun keeps them
if [ -d ironenv ]; then source ironenv/bin/activate; else source utils/env_install.sh --dev; fi
./utils/build-mlir-aie-from-wheels.sh
cd ../..

source scripts/env.sh
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0+cpu torchao==0.13.0
pip install -e submodules/IRON -r submodules/IRON/requirements_examples.txt -r requirements.txt

# Weights for the Llama experiments (random, seed 0)
python3 submodules/IRON/iron/applications/llama_3.2_1b/make_dummy_model.py build/llama-dummy
