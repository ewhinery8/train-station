//! Unpublished development harness: contracts, fixtures, and schema-valid JSONL.

#[cfg(test)]
extern crate self as train_station_validation;

pub mod benchmark;
pub mod contract;
pub mod correctness;
pub mod developer;
mod error;
mod experiment;
pub mod fixture;
pub mod ml_workload;
pub mod report;
pub mod support_ledger;
pub mod worker;

pub use contract::{
    AbsF64Validation, AbsValidation, AcosF64Validation, AcosValidation, AcoshF64Validation,
    AcoshValidation, AddF64Validation, AddValidation, AsinF64Validation, AsinValidation,
    AsinhF64Validation, AsinhValidation, Atan2Validation, AtanF64Validation, AtanValidation,
    AtanhF64Validation, AtanhValidation, BmmValidation, CastF32ToF64Validation,
    CastF64ToF32Validation, ClampF64Validation, CompactValidation, ConcatenateValidation,
    CopyF64Validation, CopyValidation, CosF64Validation, CosValidation, CoshF64Validation,
    CoshValidation, DivF64Validation, DivValidation, EqValidation, ErfF64Validation, ErfValidation,
    ErfcF64Validation, ErfcValidation, Exp2F64Validation, Exp2Validation, ExpF64Validation,
    ExpValidation, Expm1F64Validation, Expm1Validation, FillValidation, FmodValidation,
    GatherValidation, GeValidation, GeluF64Validation, GtValidation, IndexSelectValidation,
    IndexValidation, IsFiniteValidation, IsInfValidation, IsNanValidation, LeValidation,
    LeakyReluF64Validation, LinearValidation, Log1pF64Validation, Log1pValidation,
    Log2F64Validation, Log2Validation, Log10F64Validation, Log10Validation, LogAddExpValidation,
    LogF64Validation, LogValidation, LogicalAndValidation, LogicalNotValidation,
    LogicalOrValidation, LtValidation, MaskedFillValidation, MaskedScatterValidation,
    MaskedSelectValidation, MatmulF64Validation, MatmulValidation, MaximumValidation,
    MinimumValidation, MulF64Validation, MulValidation, NeValidation, NegF64Validation,
    NegValidation, OperationContract, PowScalarValidation, PowValidation, ReciprocalF64Validation,
    ReciprocalValidation, ReluF64Validation, RsqrtF64Validation, RsqrtValidation,
    ScatterAddValidation, ScatterValidation, SelectValidation, SetIndexValidation,
    SigmoidF64Validation, SignF64Validation, SignValidation, SiluF64Validation, SinF64Validation,
    SinValidation, SinhF64Validation, SinhValidation, SqrtF64Validation, SqrtValidation,
    SquareF64Validation, SquareValidation, StackValidation, SubF64Validation, SubValidation,
    SumF64Validation, SumValidation, TanF64Validation, TanValidation, TanhF64Validation,
    TanhValidation, UnfoldValidation, ValidationCatalog, ValidationOperation,
};
pub use error::{ValidationError, ValidationErrorKind};
pub use fixture::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};
pub use report::{
    JsonObject, JsonRecord, JsonValue, RecordHeader, RecordKind, validate_jsonl_record_schema,
    validate_jsonl_report, write_jsonl_record,
};
pub use worker::{
    CandidateRegistry, CaseRequest, EncodedTensor, IsolatedWorker, MessageKind, PreparedCase,
    ProtocolLimits, WorkerConfiguration, WorkerOutcome, decode_frame, encode_frame, read_frame,
    read_frame_with,
};
