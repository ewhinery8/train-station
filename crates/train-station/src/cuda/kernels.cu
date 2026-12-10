// Explicit F32 rounding, ordered NaN payload repair, no FTZ. The first NaN operand wins with
// its quiet bit set; a NaN produced from non-NaN operands is canonical 0xffc00000.
template <bool MUL>
__device__ __forceinline__ float ordered(float a, float b) {
    unsigned int ab = __float_as_uint(a), bb = __float_as_uint(b);
    float value = MUL ? __fmul_rn(a, b) : __fadd_rn(a, b);
    if ((ab & 0x7fffffffU) > 0x7f800000U) return __uint_as_float(ab | 0x00400000U);
    if ((bb & 0x7fffffffU) > 0x7f800000U) return __uint_as_float(bb | 0x00400000U);
    return isnan(value) ? __uint_as_float(0xffc00000U) : value;
}
template <bool MUL>
__device__ __forceinline__ void binary(const float* left, const float* right, float* output, unsigned long long count) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) output[index] = ordered<MUL>(left[index], right[index]);
}
template <bool MUL>
__device__ __forceinline__ void binary_vector(const float* left, const float* right, float* output, unsigned long long count) {
    unsigned long long index = ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (index + 3 < count) {
        float4 a = reinterpret_cast<const float4*>(left)[index / 4];
        float4 b = reinterpret_cast<const float4*>(right)[index / 4];
        float4 value = {ordered<MUL>(a.x,b.x), ordered<MUL>(a.y,b.y), ordered<MUL>(a.z,b.z), ordered<MUL>(a.w,b.w)};
        reinterpret_cast<float4*>(output)[index / 4] = value;
    } else {
        for (int lane = 0; lane < 4 && index + lane < count; ++lane)
            output[index+lane] = ordered<MUL>(left[index+lane], right[index+lane]);
    }
}
extern "C" __global__ void add(const float* left, const float* right, float* output, unsigned long long count) {
    binary<false>(left, right, output, count);
}
extern "C" __global__ void add_vector(const float* left, const float* right, float* output, unsigned long long count) {
    binary_vector<false>(left, right, output, count);
}
extern "C" __global__ void mul(const float* left, const float* right, float* output, unsigned long long count) {
    binary<true>(left, right, output, count);
}
extern "C" __global__ void mul_vector(const float* left, const float* right, float* output, unsigned long long count) {
    binary_vector<true>(left, right, output, count);
}
extern "C" __global__ void fill(unsigned int* output, unsigned int bits, unsigned long long count) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) output[index] = bits;
}
extern "C" __global__ void matmul(const float* left, const float* right, float* output,
    unsigned long long rows, unsigned long long columns, unsigned long long inner,
    long long left_row, long long left_inner, long long right_inner, long long right_column) {
    __shared__ float a[32][32];
    __shared__ float b[32][32];
    int x = threadIdx.x, y = threadIdx.y;
    unsigned long long row = (unsigned long long)blockIdx.y * 32 + y;
    unsigned long long column = (unsigned long long)blockIdx.x * 32 + x;
    float sums[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    for (unsigned long long start = 0; start < inner; start += 32) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                unsigned long long ar = row + i * 16, ak = start + x + j * 16;
                unsigned long long bk = start + y + i * 16, bc = column + j * 16;
                a[y+i*16][x+j*16] = ar < rows && ak < inner ? left[(long long)ar*left_row+(long long)ak*left_inner] : 0.0f;
                b[y+i*16][x+j*16] = bk < inner && bc < columns ? right[(long long)bk*right_inner+(long long)bc*right_column] : 0.0f;
            }
        }
        __syncthreads();
        int extent = (int)(inner - start < 32 ? inner - start : 32);
        for (int k = 0; k < extent; ++k) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) sums[i][j] = __fmaf_rn(a[y+i*16][k], b[k][x+j*16], sums[i][j]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (row+i*16 < rows && column+j*16 < columns) {
                float value = sums[i][j];
                output[(row+i*16)*columns+column+j*16] = isnan(value) ? __uint_as_float(0xffc00000U) : value;
            }
        }
    }
}
