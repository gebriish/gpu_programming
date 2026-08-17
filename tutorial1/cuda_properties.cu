#include <stdio.h>
#include <cuda_runtime.h>

int get_cores_per_sm(int major, int minor)
{
	switch (major)
	{
	case 2: /* Fermi */
		return (minor == 1) ? 48 : 32;
	case 3: /* Kepler */
		return 192;
	case 5: /* Maxwell */
		return 128;
	case 6: /* Pascal */
		if (minor == 1 || minor == 2) return 128;
		if (minor == 0) return 64;
		return 128; /* Default fallback for Pascal */
	case 7: /* Volta (7.0), Turing (7.5) */
		return 64;
	case 8: /* Ampere (8.0, 8.6, 8.7), Ada Lovelace (8.9) */
		if (minor == 0) return 64;
		if (minor == 6 || minor == 9) return 128;
		return 64; /* Default fallback for Ampere variants */
	case 9: /* Hopper (9.0), Blackwell (9.5) */
		return 128;
	default:
		return 128; /* Standard fallback for future architectures */
	}
}

int main()
{
	int device_count = 0;

	cudaError_t err = cudaGetDeviceCount(&device_count);

	if (err != cudaSuccess)
	{
		fprintf(stderr, "CUDA Error: %s\n", cudaGetErrorString(err));
		return 1;
	}

	printf("Found %d CUDA device(s).\n\n", device_count);

	for (int i=0; i<device_count; ++i)
	{
		cudaDeviceProp props = {0};
		cudaGetDeviceProperties(&props, i);

		int cores_per_sm = get_cores_per_sm(props.major, props.minor);

		printf("Device(%d): %s\n", i, props.name);
		printf("  compute capability:           %d.%d\n", props.major, props.minor);
		printf("  total global memory:          %zu MB\n", props.totalGlobalMem / (1024 * 1024));
		printf("  total constant memory:        %zu KB\n", props.totalConstMem / 1024);
		printf("  streaming multiprocessors:    %d\n", props.multiProcessorCount);
		printf("  cores per SM:                 %d\n", cores_per_sm);
		printf("  total cores:                  %d\n", props.multiProcessorCount * cores_per_sm);
		printf("  clock rate:                   %.2f GHz\n", props.clockRate / 1.0e6);
		printf("  memory clock rate:            %.2f GHz\n", props.memoryClockRate / 1.0e6);
		printf("  memory bus width:             %d bits\n", props.memoryBusWidth);
		printf("  L2 cache:                     %d KB\n", props.l2CacheSize / 1024);
		printf("  max threads per block:        %d\n", props.maxThreadsPerBlock);
		printf("  max threads per SM:           %d\n", props.maxThreadsPerMultiProcessor);
		printf("  max blocks per SM:            %d\n", props.maxBlocksPerMultiProcessor);
		printf("  shared memory per block:      %zu KB\n", props.sharedMemPerBlock / 1024);
		printf("  shared memory per SM:         %zu KB\n", props.sharedMemPerMultiprocessor / 1024);
		printf("  registers per block:          %d\n", props.regsPerBlock);
		printf("  registers per SM:             %d\n", props.regsPerMultiprocessor);
		printf("  warp size:                    %d\n", props.warpSize);
		printf("  async copy engines:           %d\n", props.asyncEngineCount);
		printf("  concurrent kernels:           %s\n", props.concurrentKernels ? "yes" : "no");
		printf("  unified addressing:           %s\n", props.unifiedAddressing ? "yes" : "no");
		printf("  managed memory:               %s\n", props.managedMemory ? "yes" : "no");
		printf("\n");
	}
}

