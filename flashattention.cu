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
#define BR (64) // query rows per block
#define TH (256) // threads per block
#define BC (32) // keys staged in shared per trip
#define FIT (BC * D) // floats in one tile
#define R (8) // amount of columns each thread owns

// forces a launch for 2 blocks of 256 threads per SM
__global__ __launch_bounds__(256, 2)

// Kernel Layout:
// ceil(T/BR) * H blocks, 256 threads per block, 16 warps per SM
// Each block handles 64 query rows
// 8 threads share each row. Each thread owns 8 columns of 2 rows

// Q, K, and V are input matrices. O is the output matrix
// Q holds query vectors
// K holds key vectors
// V holds value vectors
// T is total tokens, so keys total and query rows total
void flashAttention(float* Q, float* K, float* V, float* O, int T)
{
    // both are aligned as a multiple of 16 because of float4 reads/writes
    __shared__ __align__(16) float Kds[BC][D]; // shared memory for K of BC x D size
    __shared__ __align__(16) float Vds[BC][D]; // shared memory for V of BC x D size

    int hx = blockIdx.x / ((T + BR - 1) / BR); // which head the block is in
    int bx = blockIdx.x % ((T + BR - 1) / BR); // which block inside the head
    int tx = threadIdx.x; // which thread 0-255

    float maxR1 = -INFINITY; // records the highest value measured
    float maxR2 = -INFINITY; // for row 2
    float lR1 = 0.0f; // stores the sum of e^(score - m) weights
    float lR2 = 0.0f; // for row 2

    // to avoid bank conflicts, we establish an offset where threads 0-3 are 0 during instruction
    // 1 and 4 during instruction 2; threads 4-7 are 4 during instruction 1 and 0 during instruction
    // 2
    int first = ((tx % 8) >= 4) * 4;
    int second = ((tx % 8) < 4) * 4;

    float QSR1[R]; // each thread gets its own QS for row 1
    float QSR2[R]; // for row 2

    // loads Q into float
    // there are 4096 query rows, so incase T is uneven we guard it
    // bx*BR moves to the first row of each block; (tx/8) * 2 jumps to which row in that block
    if ((bx*BR + ((tx / 8) * 2)) < T)
    {
        // goes to 4
        for (int i = 0; i < R / 2; ++i)
        {
            // (T * hx) starts at the head's owned rows
            // *D jumps to the row's column 0
            // ((tx % 8) * 8) gives you the column to start with for each thread
            // + i walks the thread's eight owned columns
            QSR1[i] = Q[(bx*BR + ((tx / 8) * 2) + (T * hx)) * D + ((tx % 8) * 8) + first + i];
        }

        // goes to 4
        for (int i = 0; i < R / 2; ++i)
        {
            // (T * hx) starts at the head's owned rows
            // *D jumps to the row's column 0
            // ((tx % 8) * 8) gives you the column to start with for each thread
            // + i walks the thread's eight owned columns
            QSR1[i+4] = Q[(bx*BR + ((tx / 8) * 2) + (T * hx)) * D + ((tx % 8) * 8) + second + i];
        }
    }

    // same as the loop above, just handles row 2
    if ((bx*BR + ((tx / 8) * 2) + 1) < T)
    {
        for (int i = 0; i < R / 2; ++i)
        {
            QSR2[i] = Q[(bx*BR + ((tx / 8) * 2) + (T * hx) + 1) * D + ((tx % 8) * 8) + first + i];
        }

        for (int i = 0; i < R / 2; ++i)
        {
            QSR2[i+4] = Q[(bx*BR + ((tx / 8) * 2) + (T * hx) + 1) * D + ((tx % 8) * 8) + second + i];
        }
    }

    float accR1[R] {0.0f}; // holds the sum of every weight * one column of V, for each eight columns a thread owns
    float accR2[R] {0.0f}; // row 2
    float weightR1[BC]; // stores weightR1s for each thread owning 8 columns, each 32 rows tall
    float weightR2[BC]; // row 2

    // runs over all 4096 keys, 32 at a time, equaling 128 trips
    for (int i = 0; i < ((T + BC - 1) / BC); ++i)
    {
        // of the 32 keys, each holds 64 floats. thats 2048 total values (FIT)
        // each of the 256 threads load 8 floats, equalling 512 loads
        int start = tx * 8; // (*8) gives the placement for where each thread should start their work
        int row = start / D; // (/D) gives the row for each thread
        int col = start % D; // (%D) gives the col for each thread

        // makes sure the kernel only loads K/V values in global memory
        if ((i*BC + row) < T)
        {
            // grabs float values from global memory
            float4 kLoadR1 = *reinterpret_cast<float4*>(&K[(i*BC + row + (T * hx)) * D + col + first]);
            float4 vLoadR1 = *reinterpret_cast<float4*>(&V[(i*BC + row + (T * hx)) * D + col + first]);

            // second float4 on the same key row
            float4 kLoadR2 = *reinterpret_cast<float4*>(&K[(i*BC + row + (T * hx)) * D + col + second]);
            float4 vLoadR2 = *reinterpret_cast<float4*>(&V[(i*BC + row + (T * hx)) * D + col + second]);

            // pushes float values into shared memory
            *reinterpret_cast<float4*>(&Kds[row][col + first]) = kLoadR1;
            *reinterpret_cast<float4*>(&Vds[row][col + first]) = vLoadR1;

            // second float4 on the same key row
            *reinterpret_cast<float4*>(&Kds[row][col + second]) = kLoadR2;
            *reinterpret_cast<float4*>(&Vds[row][col + second]) = vLoadR2;
        }

        // for values past global memory, resets them to 0 to avoid NaN
        if ((i*BC + row) >= T)
        {
            float4 empty = make_float4(0, 0, 0, 0);
            *reinterpret_cast<float4*>(&Kds[row][col]) = empty;
            *reinterpret_cast<float4*>(&Vds[row][col]) = empty;

            *reinterpret_cast<float4*>(&Kds[row][col + 4]) = empty;
            *reinterpret_cast<float4*>(&Vds[row][col + 4]) = empty;
        }

        // ensures all threads are done transferring values from global to shared memory
        __syncthreads();

        // walks all 32 key rows
        for (int j = 0; j < BC; ++j)
        {
            float sumR1 = 0.0f; // holds the local sum for Q * K operations
            float sumR2 = 0.0f; // for row 2

            // grabs all eight key floats in two requests
            // we do not need an additional R2 load because both query rows the thread handles reuses
            // the same key columns
            float4 sumLoad1 = *reinterpret_cast<float4*>(&Kds[j][(tx % 8) * 8 + first]);
            float4 sumLoad2 = *reinterpret_cast<float4*>(&Kds[j][(tx % 8) * 8 + second]);

            // forms scores for each query and key
            sumR1 += QSR1[0] * sumLoad1.x;
            sumR1 += QSR1[1] * sumLoad1.y;
            sumR1 += QSR1[2] * sumLoad1.z;
            sumR1 += QSR1[3] * sumLoad1.w;
            sumR1 += QSR1[4] * sumLoad2.x;
            sumR1 += QSR1[5] * sumLoad2.y;
            sumR1 += QSR1[6] * sumLoad2.z;
            sumR1 += QSR1[7] * sumLoad2.w;


            // for row 2
            sumR2 += QSR2[0] * sumLoad1.x;
            sumR2 += QSR2[1] * sumLoad1.y;
            sumR2 += QSR2[2] * sumLoad1.z;
            sumR2 += QSR2[3] * sumLoad1.w;
            sumR2 += QSR2[4] * sumLoad2.x;
            sumR2 += QSR2[5] * sumLoad2.y;
            sumR2 += QSR2[6] * sumLoad2.z;
            sumR2 += QSR2[7] * sumLoad2.w;

            // sumR1 only holds 8 floating values, so we call on other threads in the warp to offer their values.
            // 8 threads holds 64 floats, so it walks to 8. the stride is doubling because __shfl_xor_sync
            // decides the partner lane off of a xor
            for (int k = 1; k < 8; k += k)
            {
                float other = __shfl_xor_sync(0xffffffff, sumR1, k);
                sumR1 += other;
            }

            // for row 2
            for (int k = 1; k < 8; k += k)
            {
                float other = __shfl_xor_sync(0xffffffff, sumR2, k);
                sumR2 += other;
            }

            weightR1[j] = sumR1 / sqrtf(D); // forms similarity scores by scaling everything closer to 1
            weightR2[j] = sumR2 / sqrtf(D); // for row 2

            // for scores outside the range of T, reset them to -inf
            if ((i * BC + j) >= T)
            {
                weightR1[j] = -INFINITY;
                weightR2[j] = -INFINITY;
            }
        }

        float newmaxR1 = maxR1; // assigns the maximum value seen to newmaxR1
        float newmaxR2 = maxR2; // for row 2

        for (int j = 0; j < BC; ++j)
        {
            newmaxR1 = fmaxf(newmaxR1, weightR1[j]); // compares the max to new values, picks the higher one
        }

        for (int j = 0; j < BC; ++j)
        {
            newmaxR2 = fmaxf(newmaxR2, weightR2[j]); // row 2
        }

        // this forms a correction float that we use to correct weights calculated by the old max
        float correctionR1 = expf(maxR1 - newmaxR1);
        float correctionR2 = expf(maxR2 - newmaxR2);

        // l is the running sum of all weights. multiplying by the correction removes the error from the
        // old max
        lR1 = lR1 * correctionR1;
        lR2 = lR2 * correctionR2;

        // make sure we document the new max
        maxR1 = newmaxR1;
        maxR2 = newmaxR2;

        // because acc is the accumulator for weights * V, it must also be corrected
        for (int j = 0; j < R; ++j)
        {
            accR1[j] = accR1[j] * correctionR1;
        }

        // row 2
        for (int j = 0; j < R; ++j)
        {
            accR2[j] = accR2[j] * correctionR2;
        }

        // adds the current tile into each running sum; walks each key of 32
        for (int j = 0; j < BC; ++j)
        {
            // turns the scores into positive weights
            weightR1[j] = expf(weightR1[j] - newmaxR1);
            weightR2[j] = expf(weightR2[j] - newmaxR2);

            lR1 += weightR1[j]; // accumulates all the weights to the running sum
            lR2 += weightR2[j]; // for row 2

            // like sumLoad, we only need the eight V columns this thread owns
            float4 accLoad1 = *reinterpret_cast<float4*>(&Vds[j][(tx % 8) * 8 + first]);
            float4 accLoad2 = *reinterpret_cast<float4*>(&Vds[j][(tx % 8) * 8 + second]);

            // accumulates all the V values scaled by their respective weights
            accR1[0] += weightR1[j] * accLoad1.x;
            accR1[1] += weightR1[j] * accLoad1.y;
            accR1[2] += weightR1[j] * accLoad1.z;
            accR1[3] += weightR1[j] * accLoad1.w;
            accR1[4] += weightR1[j] * accLoad2.x;
            accR1[5] += weightR1[j] * accLoad2.y;
            accR1[6] += weightR1[j] * accLoad2.z;
            accR1[7] += weightR1[j] * accLoad2.w;

            // for row 2
            accR2[0] += weightR2[j] * accLoad1.x;
            accR2[1] += weightR2[j] * accLoad1.y;
            accR2[2] += weightR2[j] * accLoad1.z;
            accR2[3] += weightR2[j] * accLoad1.w;
            accR2[4] += weightR2[j] * accLoad2.x;
            accR2[5] += weightR2[j] * accLoad2.y;
            accR2[6] += weightR2[j] * accLoad2.z;
            accR2[7] += weightR2[j] * accLoad2.w;
        }
        __syncthreads();
    }

    // makes sure we do not write into extra memory
    if ((bx*BR + ((tx / 8) * 2)) < T)
    {
        float4 oLoad1 = *reinterpret_cast<float4*>(&accR1[0]);
        float4 oLoad2 = *reinterpret_cast<float4*>(&accR1[4]);

        // normalizes all outputs by dividing by their sum
        oLoad1.x /= lR1;
        oLoad1.y /= lR1;
        oLoad1.z /= lR1;
        oLoad1.w /= lR1;
        oLoad2.x /= lR1;
        oLoad2.y /= lR1;
        oLoad2.z /= lR1;
        oLoad2.w /= lR1;

        // writes each output into the output matrix
        *reinterpret_cast<float4*>(&O[(bx*BR + ((tx / 8) * 2 + (T * hx))) * D + (tx % 8) * 8 + first]) = oLoad1;
        *reinterpret_cast<float4*>(&O[(bx*BR + ((tx / 8) * 2 + (T * hx))) * D + (tx % 8) * 8] + second) = oLoad2;
    }

    // for row 2
    if ((bx*BR + ((tx / 8) * 2) + 1) < T)
    {
        float4 oLoad1 = *reinterpret_cast<float4*>(&accR2[0]);
        float4 oLoad2 = *reinterpret_cast<float4*>(&accR2[4]);

        oLoad1.x /= lR2;
        oLoad1.y /= lR2;
        oLoad1.z /= lR2;
        oLoad1.w /= lR2;
        oLoad2.x /= lR2;
        oLoad2.y /= lR2;
        oLoad2.z /= lR2;
        oLoad2.w /= lR2;

        *reinterpret_cast<float4*>(&O[(bx*BR + ((tx / 8) * 2) + (T * hx) + 1) * D + (tx % 8) * 8 + first]) = oLoad1;
        *reinterpret_cast<float4*>(&O[(bx*BR + ((tx / 8) * 2) + (T * hx) + 1) * D + (tx % 8) * 8 + second]) = oLoad2;
    }
}
