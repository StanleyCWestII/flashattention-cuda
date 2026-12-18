NVCC  := nvcc
ARCH  := -arch=sm_89
FLAGS := -O2 $(ARCH)

all: test_flash bench_flash test_heads bench_heads test_flashv2 bench_flashv2

test_flash: test_flash.cu flashattention.cu
	$(NVCC) $(FLAGS) -o test_flash test_flash.cu

test_flashv2: test_flashv2.cu flashattentionv2.cu
	$(NVCC) $(FLAGS) -o test_flashv2 test_flashv2.cu

bench_flash: bench_flash.cu flashattention.cu basekernel.cu
	$(NVCC) $(FLAGS) -o bench_flash bench_flash.cu

bench_flashv2: bench_flashv2.cu flashattention.cu flashattentionv2.cu basekernel.cu
	$(NVCC) $(FLAGS) -o bench_flashv2 bench_flashv2.cu

test: test_flash test_heads
	./test_flash
	./test_heads

test_heads: test_heads.cu flashattention.cu
	$(NVCC) $(FLAGS) -o test_heads test_heads.cu

bench_heads: bench_heads.cu flashattention.cu
	$(NVCC) $(FLAGS) -o bench_heads bench_heads.cu

heads: bench_heads
	./bench_heads


testv2: test_flashv2
	./test_flashv2

bench: bench_flash
	./bench_flash

benchv2: bench_flashv2
	./bench_flashv2

clean:
	rm -f test_flash bench_flash test_heads bench_heads test_flashv2 bench_flashv2

.PHONY: all test bench heads testv2 benchv2 clean
