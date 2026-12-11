# Adversarial landing league. Every target runs from the repository root, `make help` lists them.
#
# PufferLib compiles one environment into its extension module at a time, so the two builds
# live in two checkouts:
#   .deps/pufferlib          adversarial build (lander + adversary), used by everything in league/
#   .deps/pufferlib-nominal  nominal build, used only by the native trainer of stage 1 (pi_0)

SHELL      := /bin/bash
PY         ?= python
PUFFER     ?= .deps/pufferlib
PUFFER_NOM ?= .deps/pufferlib-nominal
export PYTHONPATH := $(CURDIR):$(abspath $(PUFFER))

.PHONY: help setup build build-cpu build-nominal smoke checkpoints checkpoints-repeats eval \
        foundation league league-extension paper-data figures render clean

help:  ## list the targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*## /\t/' | column -t -s $$'\t'

setup:  ## fetch PufferLib at the pinned commit, patch it and link the environments in
	scripts/setup_pufferlib.sh $(PUFFER)

build: setup  ## compile the adversarial environment for CUDA, float32 (training on a GPU)
	cd $(PUFFER) && bash build.sh planetary_landing_6dof_adversarial --float

build-cpu: setup  ## compile the adversarial environment for CPU only (tests, evaluation, recording)
	cd $(PUFFER) && bash build.sh planetary_landing_6dof_adversarial --cpu

build-nominal:  ## compile the nominal environment for PufferLib's native trainer (stage 1)
	scripts/setup_pufferlib.sh $(PUFFER_NOM)
	cd $(PUFFER_NOM) && bash build.sh planetary_landing_6dof_nominal

smoke: build-cpu  ## the test suite on CPU (under a minute)
	$(PY) -m pytest -q -p no:cacheprovider tests

checkpoints:  ## download the released policies into checkpoints/ and verify them
	scripts/download_checkpoints.sh

checkpoints-repeats:  ## the same, and the policies of the repeated leagues
	scripts/download_checkpoints.sh repeats

eval:  ## one quick evaluation: pi_L against alpha_0 at s_8 (paper protocol, 256 episodes)
	$(PY) scripts/evaluate.py --lander checkpoints/pi_L_10.pt --opponent checkpoints/alpha_0.pt \
	    --severity 0.5 --episodes 256

foundation:  ## stages 2 and 3: stochastic lander pi_S and first adversary alpha_0 (GPU)
	$(PY) -m league.foundation --config configs/foundation.json --name foundation

league:  ## the 8-round league with its audit (GPU)
	$(PY) -m league.league --config configs/league.json --name league

league-extension:  ## rounds 9 and 10, replaying rounds 1-8 of the league (GPU)
	$(PY) -m league.league --config configs/league_extension.json --name league-extension

paper-data:  ## the evaluation data behind the figures, from the released policies (GPU, 2 h)
	$(PY) tools/paper_data.py --out runs/paper_data

figures:  ## every paper figure from results/ (figures/README.md)
	for f in figures/scripts/fig_*.py; do SOURCE_DATE_EPOCH=1765000000 $(PY) -B "$$f" || exit 1; done

render: build-cpu  ## build the video renderer (render/README.md)
	render/build.sh

clean:  ## remove the PufferLib checkouts and their builds
	rm -rf .deps
