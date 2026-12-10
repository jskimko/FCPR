#   make hosts   build the hosts into ../build/harness
#   make test    offline tests

XILINX_XRT ?= /opt/xilinx/xrt
out        := ../build/harness
hosts      := $(patsubst hosts/%.cpp,$(out)/%.exe,$(wildcard hosts/*.cpp))
warnings   := -Wall -Wextra
host_flags := -std=c++17 -O2 $(warnings) -I$(XILINX_XRT)/include -L$(XILINX_XRT)/lib -luuid -lxrt_coreutil -lrt -lm

.PHONY: hosts test
hosts: $(hosts)

$(out)/%.exe: hosts/%.cpp harness.h
	@mkdir -p $(out)
	clang++ -o $@ $< $(host_flags)

$(out)/test_harness: test_harness.cpp harness.h
	@mkdir -p $(out)
	clang++ -std=c++17 $(warnings) -o $@ $<

test: $(out)/test_harness
	cd $(out) && ./test_harness
	python3 test_experiment.py
