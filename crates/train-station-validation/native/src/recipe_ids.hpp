#pragma once

#include <cstdint>

/// Wire identity of a native recipe, the `recipe_id` of a case descriptor. The values mirror
/// `RecipeId` in `src/worker/recipe_id/mod.rs` and never change; a value outside the list is an
/// unknown recipe.
enum class RecipeId : uint32_t {
  Add = 1,
  Mul = 2,
  Sub = 3,
  Square = 4,
  Sum = 5,
  Matmul = 6,
  Copy = 7,
  Fill = 8,
  Div = 9,
  Eq = 10,
  Ne = 11,
  Lt = 12,
  Le = 13,
  Gt = 14,
  Ge = 15,
  LogicalAnd = 16,
  LogicalOr = 17,
  LogicalNot = 18,
  Pow = 19,
  PowScalar = 20,
  Fmod = 21,
  ViewProbe = 22,
  Exp = 23,
  Exp2 = 24,
  Expm1 = 25,
  Log = 26,
  Log2 = 27,
  Log10 = 28,
  Log1p = 29,
  Sqrt = 30,
  Rsqrt = 31,
  Reciprocal = 32,
  Abs = 33,
  Neg = 34,
  Sign = 35,
  GraphProbe = 36,
  Sin = 37,
  Cos = 38,
  Tan = 39,
  Asin = 40,
  Acos = 41,
  Atan = 42,
  Sinh = 43,
  Cosh = 44,
  Tanh = 45,
  Asinh = 46,
  Acosh = 47,
  Atanh = 48,
  Erf = 49,
  Erfc = 50,
  Atan2 = 51,
  Relu = 52,
  LeakyRelu = 53,
  Sigmoid = 54,
  Silu = 55,
  Gelu = 56,
  Clamp = 57,
  Softmax = 58,
  WhereCond = 59,
  Bmm = 60,
  Linear = 61,
  SumDims = 62,
  Product = 63,
  Mean = 64,
  Min = 65,
  Max = 66,
  ArgMin = 67,
  ArgMax = 68,
  Any = 69,
  All = 70,
  Norm = 71,
  Var = 72,
  Std = 73,
  LogSumExp = 74,
  LogSoftmax = 75,
  CumSum = 76,
  CumProd = 77,
  LogAddExp = 78,
  Maximum = 79,
  Minimum = 80,
  IsFinite = 81,
  IsNan = 82,
  IsInf = 83,
  Stack = 84,
  Concatenate = 85,
  Select = 86,
  Unfold = 87,
  Compact = 88,
  Index = 89,
  SetIndex = 90,
  Gather = 91,
  IndexSelect = 92,
  MaskedSelect = 93,
  MaskedFill = 94,
  Scatter = 95,
  ScatterAdd = 96,
  MaskedScatter = 97,
  /// `tensor.to(float64)` on an F32 operand.
  CastToF64 = 98,
  /// `tensor.to(float32)` on an F64 operand.
  CastToF32 = 99,
  /// Integer quotient truncated toward zero (`at::div(..., "trunc")`).
  DivTrunc = 100,
  BitwiseAnd = 101,
  BitwiseOr = 102,
  BitwiseXor = 103,
  BitwiseNot = 104,
  ShiftLeft = 105,
  ShiftRight = 106,
  /// `tensor.to(dtype)` with the target dtype and cast mode carried as attributes.
  Cast = 107,
  Arange = 108,
  Linspace = 109,
  Uniform = 110,
  Normal = 111,
  Randint = 112,
  Randperm = 113,
  Conv1d = 114,
  Conv2d = 115,
  LayerNorm = 116,
  RmsNorm = 117,
  CrossEntropy = 118,
  Attention = 119,
  Remainder = 120,
  DivFloor = 121,
  Ones = 122,
  Full = 123,
  Empty = 124,
  EmptyLike = 125,
  ZerosLike = 126,
  OnesLike = 127,
  FullLike = 128,
  /// `torch.min(dim)`: values then first-winner I64 indices, two published outputs.
  MinDim = 129,
  MaxDim = 130,
  /// Full `torch.min()` / `torch.max()` overloads, not `amin`/`amax`.
  MinAll = 131,
  MaxAll = 132,
  /// `self + value * t1 * t2` with the default integer value 1.
  Addcmul = 133,
  /// `start + weight * (end - start)` with the boundary weight 0.5.
  Lerp = 134,
  /// `self + (value * t1) / t2` with the default integer value 1.
  Addcdiv = 135,
  /// Throws `std::bad_alloc` so the shim can export an allocation kind.
  AllocationThrow = 253,
  /// `TORCH_CHECK` with no kind. Incomplete reference evidence, not Shape.
  UnclassifiedThrow = 254,
  HarnessThrow = 255,
};

/// Whether `recipe` is one of the four training primitives: layer norm, RMS norm, cross entropy
/// and scaled dot-product attention.
constexpr bool is_training_primitive(RecipeId recipe) {
  return recipe >= RecipeId::LayerNorm && recipe <= RecipeId::Attention;
}

/// First attribute word of the graph probe recipe (`RecipeId::GraphProbe`): the probe to run.
enum class GraphProbeOpcode : uint32_t {
    NoGrad = 1,
    Detach = 2,
    Retain = 3,
    Unused = 4,
    Rebind = 5,
    ExplicitFusion = 6,
    Optimizer = 7,
    PhysicalLayout = 8,
    CompiledSpecialization = 9,
    Structured = 10,
    GradientBoundary = 12,
    DeviceIdentity = 13,
    HigherOrder = 15,
    Workload = 19,
    DivisionFusion = 20,
    LeafGradientLifecycle = 21,
    DeferredChain = 24,
    Iteration = 25,
    OwningConstruction = 27,
    FrozenAdamW = 26,
};

/// Second attribute word of the structured probe (`GraphProbeOpcode::Structured`): the fused
/// pattern. Any value not listed below, including `Epilogue`, runs the matmul, add and relu
/// epilogue.
enum class StructuredPattern : uint32_t {
  ProductSum = 0,
  Epilogue = 1,
  DerivativeChain = 2,
  SoftmaxLastAxis = 3,
  LogSoftmaxLastAxis = 4,
  SoftmaxFirstAxis = 5,
  LogSoftmaxFirstAxis = 6,
};

/// Whether `pattern` is a row producer: an add followed by a softmax or log-softmax.
constexpr bool is_row_producer(StructuredPattern pattern) {
  return pattern >= StructuredPattern::SoftmaxLastAxis &&
         pattern <= StructuredPattern::LogSoftmaxFirstAxis;
}

/// Whether the row producer `pattern` applies softmax (otherwise log-softmax).
constexpr bool is_softmax_row(StructuredPattern pattern) {
  return pattern == StructuredPattern::SoftmaxLastAxis ||
         pattern == StructuredPattern::SoftmaxFirstAxis;
}

/// The axis the row producer `pattern` normalizes.
constexpr int64_t row_axis(StructuredPattern pattern) {
  return pattern >= StructuredPattern::SoftmaxFirstAxis ? 0 : -1;
}

/// Second attribute word of the higher-order probe (`GraphProbeOpcode::HigherOrder`): the loss
/// whose derivatives are taken.
enum class HigherOrderProbe : uint32_t {
  ProductSquare = 0,
  Exp = 1,
  ExpandSquare = 2,
  UnfoldSquare = 3,
  MatmulSquare = 4,
  Quotient = 5,
};

/// First attribute word of the view probe (`RecipeId::ViewProbe`).
enum class ViewProbeOpcode : uint32_t {
  Expand = 1,
  Slice = 2,
  SliceTranspose = 3,
  Narrow = 4,
};

/// First settings word of the regression workload: the per-element loss.
enum class RegressionLoss : uint32_t {
  MeanSquare = 0,
  Absolute = 1,
  Huber = 2,
  SmoothAbsolute = 3,
  CosineDistance = 4,
};
