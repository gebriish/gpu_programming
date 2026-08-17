#include <cuda_runtime.h>
#include <stdio.h>

///////////////////////////////////////
// NOTE(gaureesh): solution to the question

__device__ int count = 0;

__device__ void
barrier()
{
	__syncthreads();

	if (threadIdx.x == 0)
		atomicAdd(&count, 1);

	__syncthreads();
}

///////////////////////////////////////
// NOTE(gaureesh): test code

__global__ void
test_kernel(int *a, int n)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;

	if (i < n)
		a[i] = i * 2;

	barrier();

	if (i < n)
		a[i] += 1;
}

int
main()
{
	int n = 1024;
	int tpb = 128;

	int *a;
	cudaMalloc(&a, n * sizeof(int));

	test_kernel<<<n / tpb, tpb>>>(a, n);

	cudaError_t err = cudaDeviceSynchronize();

	if (err != cudaSuccess)
	{
		printf("CUDA error: %s\n", cudaGetErrorString(err));
	}

	int out[8];
	cudaMemcpy(out, a, sizeof(out), cudaMemcpyDeviceToHost);

	for (int i = 0; i < 8; ++i)
	{
		printf("%d ", out[i]);
	}

	printf("\n");

	cudaFree(a);
}
