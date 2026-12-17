#include <cuda_runtime.h>
#include <cmath>

// What is FlashAttention?
//
// FlashAttention is similar to Attention. The math, from steps 1-4, are identical.
// The thing that changes is when each step runs, and what gets stored.
//
// Change 1: Tile the keys and values.
// Instead of computing all of S, take the first block of keys. Compute only those
// weights for the query row you are working on.
//
// Change 2: Consume the block immediately, then throw it away.
// Do not store the weights. Fold them straight into a running output accumular O_acc
// and discard.
//
// Change 3: Online softmax, to make change 2 legal.
// You cannot normalize without the row max, and you do not have it yet. So carry
// two extra scalars per row:
// m = biggest weight seen so far
// l = running sum of exp
// Normalize against m provisionally. When a later block contains a bigger weight,
// m was wrong, so fix all the accumulated work with one multiply:
// l = l * correction + new terms
// O_acc = O_acc * correction + new terms
//
// Change 4: Normalize once, at the end.
// After the last block, divide O_acc by the final l. That is your output row.

#define D (64) // numbers in one row
#define BR (32) // query rows per block
#define TH (256) // threads per SM/block
#define BC (32) // keys staged in shared per trip
#define FIT (BC * D) // floats in one tile
#define R (4)

__global__

// Kernel Layout:
// 128 blocks, 512 threads per block, 16 warps per SM
// Each block handles 32 query rows
// 16 threads share each row. Each thread owns 4 columns of the row

// Q, K, and V are input matrices. O is the output matrix
// Q holds query vectors
// K holds key vectors
// V holds value vectors
// T is total tokens, so keys total and query rows total
void flashAttention(float* Q, float* K, float* V, float* O, int T)
{
    __shared__ __align__(16) float Kds[BC][D]; // shared memory for K of BC x D size
    __shared__ __align__(16) float Vds[BC][D]; // shared memory for V of BC x D size

    int bx = blockIdx.x; // which query block this block owns
    int tx = threadIdx.x; // which thread 0-511

    float maxR1 = -INFINITY; // records the highest value measured
    float maxR2 = -INFINITY;
    float lR1 = 0.0f; // stores the sum of e^(weight - m) weights
    float lR2 = 0.0f;

    float QSR1[R]; // each thread gets its own QS for row 1
    float QSR2[R]; // for row 2

    // loads Q into float
    // there are 4096 query rows, so incase T is uneven we guard it
    // bx*BR moves to the first row of each block; tx/16 jumps to which row in that block
    if ((bx*BR + ((tx / 16) * 2)) < T)
    {
        // goes to 4
        for (int i = 0; i < R; ++i)
        {
            // *D jumps to the row's column 0
            // ((tx % 16) * 4) gives you the column to start with for each thread
            // + i walks the thread's four owned columns
            QSR1[i] = Q[(bx*BR + ((tx / 16) * 2)) * D + ((tx % 16) * 4) + i];
        }
    }

    if ((bx*BR + ((tx / 16) * 2) + 1) < T)
    {
        // for row 2
        for (int i = 0; i < R; ++i)
        {
            QSR2[i] = Q[(bx*BR + ((tx / 16) * 2) + 1) * D + ((tx % 16) * 4) + i];
        }
    }

    float accR1[R] {0.0f}; // holds the sum of every weight * one column of V, for each four columns a thread owns
    float accR2[R] {0.0f}; // row 2
    float weightR1[BC]; // stores weightR1s for each thread owning 4 columns, each 32 rows tall
    float weightR2[BC];

    // runs over all 4096 keys, 32 at a time, equaling 128 trips
    for (int i = 0; i < ((T + BC - 1) / BC); ++i)
    {
        // of the 32 keys, each holds 64 floats. thats 2048 total values (FIT)
        // each of the 512 threads load 4 floats, equalling 2048 loads
        int start = tx * 8;
        int row = start / D;
        int col = start % D;

        if ((i*BC + row) < T)
        {
            // grabs float values from global memory
            float4 kLoadR1 = *reinterpret_cast<float4*>(&K[(i*BC + row) * D + col]);
            float4 vLoadR1 = *reinterpret_cast<float4*>(&V[(i*BC + row) * D + col]);

            float4 kLoadR2 = *reinterpret_cast<float4*>(&K[(i*BC + row) * D + col + 4]);
            float4 vLoadR2 = *reinterpret_cast<float4*>(&V[(i*BC + row) * D + col + 4]);
            // pushes float values into shared memory

            *reinterpret_cast<float4*>(&Kds[row][col]) = kLoadR1;
            *reinterpret_cast<float4*>(&Vds[row][col]) = vLoadR1;

            *reinterpret_cast<float4*>(&Kds[row][col + 4]) = kLoadR2;
            *reinterpret_cast<float4*>(&Vds[row][col + 4]) = vLoadR2;
        }

        __syncthreads();

        // walks all 32 key rows
        for (int j = 0; j < BC; ++j)
        {
            // holds the local sumR1
            float sumR1 = 0.0f;
            float sumR2 = 0.0f;

            // grabs all four floats in one request
            float4 sumR1Load = *reinterpret_cast<float4*>(&Kds[j][(tx % 16) * 4]);

            // forms weightR1s for each query and key
            sumR1 += QSR1[0] * sumR1Load.x;
            sumR1 += QSR1[1] * sumR1Load.y;
            sumR1 += QSR1[2] * sumR1Load.z;
            sumR1 += QSR1[3] * sumR1Load.w;

            sumR2 += QSR2[0] * sumR1Load.x;
            sumR2 += QSR2[1] * sumR1Load.y;
            sumR2 += QSR2[2] * sumR1Load.z;
            sumR2 += QSR2[3] * sumR1Load.w;

            // sumR1 only holds 4 floating values, so we call on other threads in the warp to offer their values.
            // 16 threads holds 64 floats, so it walks to 16. the stride is doubling because __shfl_xor_sync
            // decides the partner lane off of a xor
            for (int k = 1; k < 16; k += k)
            {
                float other = __shfl_xor_sync(0xffffffff, sumR1, k);
                sumR1 += other;
            }

            for (int k = 1; k < 16; k += k)
            {
                float other = __shfl_xor_sync(0xffffffff, sumR2, k);
                sumR2 += other;
            }

            weightR1[j] = sumR1 / sqrtf(D); // apart of softmax, scales each value back down closer to 1
            weightR2[j] = sumR2 / sqrtf(D);

            if ((i * BC + j) >= T)
            {
                weightR1[j] = -INFINITY;
                weightR2[j] = -INFINITY;
            }
        }

        float newmaxR1 = maxR1; // assigns the maximum value seen to newmaxR1
        float newmaxR2 = maxR2;
        for (int j = 0; j < BC; ++j)
        {
            newmaxR1 = fmaxf(newmaxR1, weightR1[j]); // compares the max to new values, picks the higher one
        }

        for (int j = 0; j < BC; ++j)
        {
            newmaxR2 = fmaxf(newmaxR2, weightR2[j]);
        }

        float correctionR1 = expf(maxR1 - newmaxR1);
        float correctionR2 = expf(maxR2 - newmaxR2);

        lR1 = lR1 * correctionR1;
        lR2 = lR2 * correctionR2;

        maxR1 = newmaxR1;
        maxR2 = newmaxR2;

        for (int j = 0; j < R; ++j)
        {
            accR1[j] = accR1[j] * correctionR1;
        }

        for (int j = 0; j < R; ++j)
        {
            accR2[j] = accR2[j] * correctionR2;
        }

        for (int j = 0; j < BC; ++j)
        {
            weightR1[j] = expf(weightR1[j] - newmaxR1); // calculate weightR1 of each key
            weightR2[j] = expf(weightR2[j] - newmaxR2);

            lR1 += weightR1[j];
            lR2 += weightR2[j];

            float4 accR1Load = *reinterpret_cast<float4*>(&Vds[j][(tx % 16) * 4]);

            accR1[0] += weightR1[j] * accR1Load.x;
            accR1[1] += weightR1[j] * accR1Load.y;
            accR1[2] += weightR1[j] * accR1Load.z;
            accR1[3] += weightR1[j] * accR1Load.w;

            accR2[0] += weightR2[j] * accR1Load.x;
            accR2[1] += weightR2[j] * accR1Load.y;
            accR2[2] += weightR2[j] * accR1Load.z;
            accR2[3] += weightR2[j] * accR1Load.w;
        }
        __syncthreads();
    }

    if ((bx*BR + ((tx / 16) * 2)) < T)
    {
        float4 oLoad = *reinterpret_cast<float4*>(&accR1[0]);
        oLoad.x /= lR1;
        oLoad.y /= lR1;
        oLoad.z /= lR1;
        oLoad.w /= lR1;

        *reinterpret_cast<float4*>(&O[(bx*BR + ((tx / 16) * 2)) * D + (tx % 16) * 4]) = oLoad;
    }

    if ((bx*BR + ((tx / 16) * 2) + 1) < T)
    {
        float4 oLoad = *reinterpret_cast<float4*>(&accR2[0]);
        oLoad.x /= lR2;
        oLoad.y /= lR2;
        oLoad.z /= lR2;
        oLoad.w /= lR2;

        *reinterpret_cast<float4*>(&O[(bx*BR + ((tx / 16) * 2) + 1) * D + (tx % 16) * 4]) = oLoad;
    }
}
