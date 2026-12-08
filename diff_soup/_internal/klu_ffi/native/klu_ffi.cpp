// SuiteSparse KLU sparse LU on the host, exposed to JAX through XLA FFI handlers.
//
// Objects:
//   * an analysis per sparsity pattern: the compressed-column structure of
//     the operator, the map from the caller's coordinate entries to it, the
//     Dirichlet rows, the KLU control parameters and the symbolic
//     factorization from klu_analyze (block triangular form and fill-reducing
//     ordering);
//   * a slot per factor: the KLU numeric factorization, real or complex, and a
//     copy of the values it was built from;
//   * a site per lowered factor or refactor call and call number: the slots
//     that call writes are keyed at the site by the context id the call
//     carries at run time. A factor call picks its slot by (context, slot
//     token), so lanes that carry distinct tokens get one slot each, every
//     context gets its own, and a repeated execution reuses them (the slot and
//     its storage, not its pivot sequence: see below). A refactor
//     call picks its slot by (context, the handle it refactors), and
//     refactors in place when that handle is already one of its own slots,
//     so a loop that carries a factor keeps one slot. The call number comes
//     from the call's state (slot_registry.h, CallState): a function that a
//     program calls k times is lowered once, and its k calls carry one site
//     key but k call numbers, so each has its slots and factors its values
//     once.
//
// Slots belong to a context (diff_soup.linear.SolveContext): a factor handle
// is the pair (context id, slot id), every slot records its context, and
// context_release(id) frees every slot of that context and records the id as
// released. A call that meets a released context, a slot that does not exist
// or a slot of another context fails with an error. Solve and refactor calls
// carry the id of their analysis as the attribute "analysis_id" and fail on
// a slot built for another analysis. Sites belong to no context and live as
// long as their analysis, which every live call that names it holds.
//
// Every handler takes a fresh XLA token as its first operand and returns one as
// its first result, and takes the factor's order word as its last operand without
// reading it. The lowering passes the call's status as the next order word, so a
// refactorization of a slot never runs before a solve whose returned factor it refactors.
//
// A slot that already holds a numeric factorization is refactored with
// klu_refactor, which keeps the pivot sequence and the storage of L and U.
// When the refactorization meets a zero pivot, or its reciprocal pivot ratio
// (klu_rcond) and condition estimate (klu_condest) say the kept pivot
// sequence has become inaccurate, the slot is factored afresh with
// klu_factor and its partial pivoting.
//
// A pivot sequence is kept only where it is an input of the call: a refactor
// that refactors, in place, the factor its handle names (the handle carries
// the sequence), or any call on a factorization made earlier in the same
// execution of the program (XLA's run id). A factorization left in a slot by
// another execution (an earlier run of the program, or another program on
// the same shared storage) is freed first and the values are factored with
// klu_factor. The solution of a system depends on the pivot sequence in its
// last bits, so without this rule a program run twice on the same operands
// would give two answers: the second run would start from the sequence the
// first one ended with.
//
// Solves use klu_solve or klu_tsolve on the same factorization, with every
// right-hand side in one column-major block.
//
// Complex values: every handler has a complex128 twin (the targets ending in _c128) that runs
// the same steps with klu_z_factor, klu_z_refactor, klu_z_rcond, klu_z_condest, klu_z_solve and
// klu_z_tsolve on interleaved (real, imaginary) values. The symbolic analysis is the real one,
// since klu_analyze depends on the pattern alone. A transposed complex solve is the plain
// transpose (klu_z_tsolve with conj_solve = 0), the transpose that reverse-mode differentiation
// of a solve needs. A slot holds one kind of factorization; a call of the other kind factors it
// afresh, as a call with other values does. A solve whose values operand
// differs from the values its slot was last factored with refactors the slot
// from the operand first, so a solve never reads a factor built from other
// values.
//
// Shared storage: a factor that empty_factor(..., storage=...) started names a slot keyed by
// (context id, device ordinal, analysis, storage key, empty-lane marker) instead of a site's
// slot, shared by every call site and program on that device; its calls carry the storage key.
// The devices of one program (host devices placed over a mesh) each hold their own slot, so
// neither trusts a factorization the other made. Its refactor runs in that slot
// whichever site runs it and, with a false predicate, factors the values it keeps when the slot
// holds other ones. Its solve uses the slot as it stands when a refactor of the slot ran earlier
// in the same execution of the program (XLA's run id), and compares values as above otherwise.
// A site is named by a key the lowering computes from the call and created on the first call
// that carries it.
//
// One mutex serialises every call into the library; the Python-facing
// functions release the GIL before taking it.

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "nanobind/nanobind.h"
#include "nanobind/ndarray.h"
#include "xla/ffi/api/ffi.h"

#include "klu.h"
#include "slot_registry.h"

namespace ffi = xla::ffi;
namespace nb = nanobind;

namespace {

// Result codes shared with diff_soup.linear.SolveStatus.
constexpr int32_t kSuccess = 0;
constexpr int32_t kSingular = 1;
constexpr int32_t kNonfinite = 2;

// Below this reciprocal pivot ratio a refactorization is checked with
// klu_condest; above its inverse the slot is factored afresh. The value is
// the unit roundoff to the power 2/3.
const double kRcondFloor = std::pow(DBL_EPSILON, 2.0 / 3.0);

struct Stats {
    int64_t factorizations = 0;      // klu_factor runs
    int64_t refactorizations = 0;    // klu_refactor runs whose result was kept
    int64_t refactor_fallbacks = 0;  // klu_refactor results replaced by klu_factor
    int64_t rebuilds = 0;            // factorizations started by a solve
    int64_t solves = 0;              // klu_solve and klu_tsolve calls
    int64_t nonfinite = 0;           // factor requests refused for non-finite values
    int64_t singular = 0;            // factor requests that ended singular
    int64_t released_context_errors = 0;  // calls refused because their context was released
};

// The pattern (slot_registry.h), the KLU control parameters and the symbolic factorization.
struct Analysis : slot_registry::HostPattern<int32_t> {
    klu_common common{};
    klu_symbolic* symbolic = nullptr;

    Analysis() = default;
    Analysis(const Analysis&) = delete;
    Analysis& operator=(const Analysis&) = delete;
    ~Analysis() {
        if (symbolic != nullptr) {
            klu_free_symbolic(&symbolic, &common);
        }
    }
};

struct Slot : slot_registry::SlotBase<Analysis> {
    klu_numeric* numeric = nullptr;
    // The XLA execution (run id) that made or last refactored `numeric`: a call of another
    // execution keeps its pivot sequence only through the handle it refactors (FactorSlot).
    int64_t numeric_run = -1;
    bool has_values = false;  // `values` holds the operand of the last factor request
    bool complex = false;     // `numeric`, `values` and `csc` hold complex entries
    int32_t status = kSingular;
    std::vector<double> values;  // nnz entries, or 2 nnz interleaved for a complex slot
    std::vector<double> csc;     // the compressed matrix, interleaved for a complex slot

    Slot() = default;
    Slot(const Slot&) = delete;
    Slot& operator=(const Slot&) = delete;
    ~Slot() { FreeNumeric(); }

    void FreeNumeric() {
        if (numeric != nullptr) {
            if (complex) {
                klu_z_free_numeric(&numeric, &analysis->common);
            } else {
                klu_free_numeric(&numeric, &analysis->common);
            }
            numeric = nullptr;
        }
    }
};

using Site = slot_registry::SiteBase<Analysis>;

struct Registry
    : slot_registry::RegistryBase<Analysis, Slot, Site, Stats, slot_registry::HostStorageKey> {
    static constexpr const char* kName = "KLU";
    static constexpr const char* kStorage = "host storage";
};

Registry& Reg() { return slot_registry::Instance<Registry>(); }

using CallState = slot_registry::CallState<Registry>;
using slot_registry::CheckAnalysis;
using slot_registry::CheckContext;
using slot_registry::CheckValues;
using slot_registry::Doubles;
using slot_registry::DrainEndedCalls;
using slot_registry::FindHeld;
using slot_registry::Forgetter;
using slot_registry::kComplex;
using slot_registry::SameValues;
using slot_registry::SiteFor;
using slot_registry::SiteOwns;
using slot_registry::SiteSlot;
using slot_registry::StorageSlot;

std::string KluStatusText(int status) {
    switch (status) {
        case KLU_OK:
            return "KLU_OK";
        case KLU_SINGULAR:
            return "KLU_SINGULAR";
        case KLU_OUT_OF_MEMORY:
            return "KLU_OUT_OF_MEMORY";
        case KLU_INVALID:
            return "KLU_INVALID";
        case KLU_TOO_LARGE:
            return "KLU_TOO_LARGE";
        default:
            return "status " + std::to_string(status);
    }
}

ffi::Error KluFailure(const char* routine, int status) {
    const auto code = status == KLU_OUT_OF_MEMORY ? ffi::ErrorCode::kResourceExhausted
                                                  : ffi::ErrorCode::kInternal;
    return ffi::Error(code, std::string("KLU ") + routine + " failed with " +
                                KluStatusText(status) +
                                (status == KLU_OUT_OF_MEMORY
                                     ? "; release unused SolveContexts or run on a host with "
                                       "more memory."
                                     : "."));
}

// Whether the refactorization in `slot` is accurate enough to keep: the
// reciprocal pivot ratio is above the floor, or the condition estimate is
// below its inverse.
bool RefactorAccurate(Slot& slot) {
    Analysis& a = *slot.analysis;
    const int rcond_ok = slot.complex ? klu_z_rcond(a.symbolic, slot.numeric, &a.common)
                                      : klu_rcond(a.symbolic, slot.numeric, &a.common);
    if (!rcond_ok) {
        return false;
    }
    if (a.common.rcond >= kRcondFloor) {
        return true;
    }
    const int condest_ok =
        slot.complex
            ? klu_z_condest(a.colptr.data(), slot.csc.data(), a.symbolic, slot.numeric, &a.common)
            : klu_condest(a.colptr.data(), slot.csc.data(), a.symbolic, slot.numeric, &a.common);
    if (!condest_ok) {
        return false;
    }
    return a.common.condest <= 1.0 / kRcondFloor;
}

// Factor `values` (the caller's coordinate entries, interleaved real and imaginary parts when
// `complex`) into `slot` and set its status. A slot that holds a factorization of the other
// kind is factored afresh, and so is one whose factorization this call may not inherit: the
// pivot sequence of the held factorization is kept (klu_refactor) only when the call carries
// it (`carried`: a refactor, in place, of the factor its handle names) or when execution `run`
// itself made it. Caller holds the library mutex. Returns an error only for a KLU failure
// other than singularity (out of memory, integer overflow).
ffi::Error FactorSlot(Slot& slot, const double* values, bool complex, int64_t run, bool carried) {
    Registry& reg = Reg();
    Analysis& a = *slot.analysis;
    const int64_t width = complex ? 2 : 1;
    const int64_t count = width * a.nnz_entries;
    if (slot.complex != complex || (!carried && slot.numeric_run != run)) {
        slot.FreeNumeric();
        slot.complex = complex;
    }
    slot.numeric_run = run;
    slot.values.assign(values, values + count);
    slot.has_values = true;

    for (int64_t k = 0; k < count; ++k) {
        if (!std::isfinite(values[k])) {
            slot.status = kNonfinite;
            ++reg.stats.nonfinite;
            return ffi::Error::Success();
        }
    }

    slot.csc.assign(static_cast<size_t>(width) * a.rowind.size(), 0.0);
    for (int64_t k = 0; k < a.nnz_entries; ++k) {
        if (!a.zeroed[k]) {
            for (int64_t part = 0; part < width; ++part) {
                slot.csc[width * a.entry_to_csc[k] + part] += values[width * k + part];
            }
        }
    }
    for (int64_t p : a.unit_diagonal) {
        slot.csc[width * p] += 1.0;
    }

    if (slot.numeric != nullptr) {
        const int ok =
            complex ? klu_z_refactor(a.colptr.data(), a.rowind.data(), slot.csc.data(),
                                     a.symbolic, slot.numeric, &a.common)
                    : klu_refactor(a.colptr.data(), a.rowind.data(), slot.csc.data(), a.symbolic,
                                   slot.numeric, &a.common);
        const int refactor_status = a.common.status;
        if (ok && refactor_status == KLU_OK && RefactorAccurate(slot)) {
            ++reg.stats.refactorizations;
            slot.status = kSuccess;
            return ffi::Error::Success();
        }
        if (refactor_status < KLU_OK) {
            slot.FreeNumeric();
            slot.status = kSingular;
            return KluFailure("klu_refactor", refactor_status);
        }
        ++reg.stats.refactor_fallbacks;
        slot.FreeNumeric();
    }

    slot.numeric =
        complex
            ? klu_z_factor(a.colptr.data(), a.rowind.data(), slot.csc.data(), a.symbolic,
                           &a.common)
            : klu_factor(a.colptr.data(), a.rowind.data(), slot.csc.data(), a.symbolic,
                         &a.common);
    ++reg.stats.factorizations;
    const int status = a.common.status;
    if (slot.numeric == nullptr) {
        slot.status = kSingular;
        if (status == KLU_SINGULAR) {
            ++reg.stats.singular;
            return ffi::Error::Success();
        }
        return KluFailure("klu_factor", status);
    }
    const bool rank_deficient = a.common.numerical_rank >= 0 && a.common.numerical_rank < a.n;
    if (status == KLU_SINGULAR || rank_deficient) {
        ++reg.stats.singular;
        slot.status = kSingular;
    } else {
        slot.status = kSuccess;
    }
    return ffi::Error::Success();
}

// Bytes held by a numeric factorization: the L and U blocks, the diagonal of
// U, the row scaling, the permutations and column pointers, the off-diagonal
// blocks and the solve workspace.
int64_t NumericBytes(const klu_numeric* num, bool complex) {
    if (num == nullptr) {
        return 0;
    }
    const int64_t n = num->n;
    // L, U, the diagonal of U and the off-diagonal blocks hold complex entries in a complex
    // factorization; the row scaling is real either way.
    const int64_t entry = static_cast<int64_t>(sizeof(double)) * (complex ? 2 : 1);
    int64_t bytes = 0;
    // klu_factor allocates LUsize uninitialised and sets an entry only for a block it factors
    // with the kernel, which also sets the block's LUbx; a singleton block keeps its LUbx NULL
    // and its LUsize unset (KLU 2.3, klu_factor.c, factor2), so only kernel blocks count.
    for (int32_t block = 0; block < num->nblocks; ++block) {
        if (num->LUbx[block] != nullptr) {
            bytes += static_cast<int64_t>(num->LUsize[block]) * entry;
        }
    }
    bytes += n * entry;  // diagonal of U
    if (num->Rs != nullptr) {
        bytes += n * static_cast<int64_t>(sizeof(double));
    }
    bytes += 6 * n * static_cast<int64_t>(sizeof(int32_t));  // Pnum, Pinv, Lip, Uip, Llen, Ulen
    bytes += (n + 1) * static_cast<int64_t>(sizeof(int32_t));  // Offp
    bytes += static_cast<int64_t>(num->nzoff) * (static_cast<int64_t>(sizeof(int32_t)) + entry);
    bytes += static_cast<int64_t>(num->worksize);
    return bytes;
}

// The stored entries of one numeric factorization: L and U, whose counts lnz and unz each
// include the diagonal (so it is counted once here), and the off-diagonal blocks of the block
// triangular form (nzoff).
int64_t FactorEntries(const klu_numeric* num) {
    return static_cast<int64_t>(num->lnz) + num->unz - num->n + num->nzoff;
}

int64_t SlotBytes(const Slot& slot) {
    const int64_t copies = static_cast<int64_t>(slot.values.capacity() + slot.csc.capacity()) *
                           static_cast<int64_t>(sizeof(double));
    return copies + NumericBytes(slot.numeric, slot.complex);
}

// --------------------------------------------------------------------------
// XLA FFI handlers
// --------------------------------------------------------------------------

// Every handler takes the factor's order word as its last buffer operand and never reads it:
// the word makes the call a data dependency of the operation that produced it, and the call's
// status result becomes the next order word.
// The state of a factor or refactor call (CallState), made when XLA instantiates the call.
ffi::ErrorOr<std::unique_ptr<CallState>> InstantiateImpl(int64_t site_id, int64_t analysis_id,
                                                         int64_t /*storage*/) {
    return slot_registry::InstantiateCall<Registry>(site_id, analysis_id);
}

template <ffi::DataType T>
ffi::Error FactorImpl(CallState* call, ffi::RunId run, int32_t device, ffi::Token,
                      ffi::Buffer<T> values,
                      ffi::Buffer<ffi::S32> key,
                      ffi::Buffer<ffi::S32> context_id, ffi::Buffer<ffi::S32> /*order*/,
                      ffi::Result<ffi::Token>,
                      ffi::ResultBuffer<ffi::S32> handle_context,
                      ffi::ResultBuffer<ffi::S32> handle_slot, ffi::ResultBuffer<ffi::S32> status,
                      int64_t site_id, int64_t analysis_id, int64_t storage) {
    const int32_t context = context_id.typed_data()[0];
    const int64_t token = key.typed_data()[0];
    Registry& reg = Reg();
    std::lock_guard<std::mutex> lock(reg.mutex);
    DrainEndedCalls(reg, Forgetter(reg));
    if (auto err = CheckContext(reg, context); err.failure()) {
        return err;
    }
    Site* site = nullptr;
    if (auto err = SiteFor(reg, site_id, call->call, analysis_id, &site); err.failure()) {
        return err;
    }
    // A factor of shared storage (the fill of an empty factor that names it) goes to the
    // storage's slot, keyed by the empty handle's slot id; any other to the site's slot.
    Slot* slot = nullptr;
    if (auto err = storage != 0 ? StorageSlot(reg, *site, context, device, storage, token, &slot)
                                : SiteSlot(reg, *site, context, token, &slot);
        err.failure()) {
        return err;
    }
    if (auto err = CheckValues(reg, *slot, values); err.failure()) {
        return err;
    }
    // A factor call carries no factorization: it keeps a pivot sequence of this execution only.
    if (auto err = FactorSlot(*slot, Doubles(values), kComplex<T>, run.run_id, false);
        err.failure()) {
        return err;
    }
    status->typed_data()[0] = slot->status;
    handle_context->typed_data()[0] = context;
    if (storage != 0) slot->trusted_run = run.run_id;
    handle_slot->typed_data()[0] = slot->id;
    return ffi::Error::Success();
}

template <ffi::DataType T>
ffi::Error RefactorImpl(CallState* call, ffi::RunId run, ffi::Token, ffi::Buffer<T> values,
                        ffi::Buffer<ffi::PRED> predicate, ffi::Buffer<ffi::S32> held_context,
                        ffi::Buffer<ffi::S32> held_slot, ffi::Buffer<ffi::S32> /*order*/,
                        ffi::Result<ffi::Token>,
                        ffi::ResultBuffer<ffi::S32> handle_context,
                        ffi::ResultBuffer<ffi::S32> handle_slot,
                        ffi::ResultBuffer<ffi::S32> status,
                        int64_t site_id,
                        int64_t analysis_id, int64_t storage) {
    const bool refactor = predicate.typed_data()[0];
    const int32_t context = held_context.typed_data()[0];
    const int32_t held_id = held_slot.typed_data()[0];
    Registry& reg = Reg();
    std::lock_guard<std::mutex> lock(reg.mutex);
    DrainEndedCalls(reg, Forgetter(reg));
    Slot* held = nullptr;
    if (auto err = FindHeld(reg, context, held_id, &held); err.failure()) {
        return err;
    }
    if (auto err = CheckAnalysis(reg, *held, analysis_id); err.failure()) {
        return err;
    }
    handle_context->typed_data()[0] = context;
    // A factor of shared storage makes the storage hold the values it keeps (the values operand
    // carries them): with a false predicate it is refactored only when the storage holds other
    // values, for instance at the entry of a replayed segment.
    if (!refactor && (storage == 0 || SameValues(*held, Doubles(values), kComplex<T>))) {
        if (storage != 0) held->trusted_run = run.run_id;
        handle_slot->typed_data()[0] = held_id;
        status->typed_data()[0] = held->status;
        return ffi::Error::Success();
    }
    Site* site = nullptr;
    if (auto err = SiteFor(reg, site_id, call->call, analysis_id, &site); err.failure()) {
        return err;
    }
    // In place when the held factor is already this site's (this call's) or names shared
    // storage; otherwise the site's slot for that held factor, so other holders of it keep it.
    Slot* slot = held;
    if (!SiteOwns(*site, *held) && storage == 0) {
        if (auto err = SiteSlot(reg, *site, context, held_id, &slot); err.failure()) {
            return err;
        }
    }
    if (auto err = CheckValues(reg, *slot, values); err.failure()) {
        return err;
    }
    // In place, the handle carries the factorization and its pivot sequence; the site's own
    // slot for a factor held elsewhere carries none.
    if (auto err = FactorSlot(*slot, Doubles(values), kComplex<T>, run.run_id, slot == held);
        err.failure()) {
        return err;
    }
    status->typed_data()[0] = slot->status;
    if (storage != 0) slot->trusted_run = run.run_id;
    handle_slot->typed_data()[0] = slot->id;
    return ffi::Error::Success();
}

// A complex solve takes values, right-hand sides and solution in complex128; a real factor
// with a complex right-hand side is solved by the lowering as one real block of the real and
// imaginary parts, so no handler mixes the kinds.
template <ffi::DataType T>
ffi::Error ApplyImpl(ffi::RunId run, ffi::Token, ffi::Buffer<T> values,
                     ffi::Buffer<ffi::S32> held_context,
                     ffi::Buffer<ffi::S32> held_slot, ffi::Buffer<T> b,
                     ffi::Buffer<ffi::S32> /*order*/,
                     ffi::Result<ffi::Token>, ffi::ResultBuffer<T> x,
                     ffi::ResultBuffer<ffi::S32> status,
                     bool transpose, int64_t analysis_id, int64_t storage) {
    const int32_t context = held_context.typed_data()[0];
    const int32_t id = held_slot.typed_data()[0];
    Registry& reg = Reg();
    std::lock_guard<std::mutex> lock(reg.mutex);
    Slot* slot = nullptr;
    if (auto err = FindHeld(reg, context, id, &slot); err.failure()) {
        return err;
    }
    if (auto err = CheckAnalysis(reg, *slot, analysis_id); err.failure()) {
        return err;
    }
    if (auto err = CheckValues(reg, *slot, values); err.failure()) {
        return err;
    }
    const int64_t n = slot->analysis->n;
    const int64_t total = static_cast<int64_t>(b.element_count());
    if (n == 0 || total % n != 0) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "KLU right-hand side has " + std::to_string(total) +
                              " entries, which is not a whole number of columns of length " +
                              std::to_string(n) + ".");
    }
    const int64_t nrhs = total / n;
    if (nrhs > std::numeric_limits<int32_t>::max()) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "KLU solves at most 2**31 - 1 right-hand sides in one block; got " +
                              std::to_string(nrhs) + ". Split the block.");
    }

    // A solve of a factor that names shared storage (storage != 0) uses the storage as it
    // stands when a refactor of it ran earlier in this execution (that refactor made it hold
    // the matrix of the factor it returned); any other solve refactors a slot that holds other
    // values than the ones it carries. Such a refactor (a derivative solve of an older factor
    // runs after a later refactor of the storage) leaves the slot holding this solve's matrix,
    // so the slot stops being trusted: a later solve of this execution compares values again.
    constexpr bool complex = kComplex<T>;
    // A slot of the other kind (a shared storage first filled by a factor of the other kind)
    // never counts as holding these values, so it is factored afresh like a slot of other values.
    const bool trusted = storage != 0 && slot->trusted_run == run.run_id && slot->complex == complex;
    if (!trusted && !SameValues(*slot, Doubles(values), complex)) {
        slot->trusted_run = -1;
        // The slot holds another matrix's factorization, which this solve's handle never named.
        if (auto err = FactorSlot(*slot, Doubles(values), complex, run.run_id, false);
            err.failure()) {
            return err;
        }
        ++reg.stats.rebuilds;
    }

    // Interleaved doubles: one per entry, or the real and imaginary parts of a complex entry.
    const int64_t width = complex ? 2 : 1;
    double* out = reinterpret_cast<double*>(x->typed_data());
    status->typed_data()[0] = slot->status;
    if (slot->status != kSuccess) {
        std::fill(out, out + width * total, std::numeric_limits<double>::quiet_NaN());
        return ffi::Error::Success();
    }
    if (total == 0) {
        return ffi::Error::Success();
    }
    std::memcpy(out, b.typed_data(), static_cast<size_t>(width * total) * sizeof(double));

    Analysis& a = *slot->analysis;
    const auto ldim = static_cast<int32_t>(n);
    const auto cols = static_cast<int32_t>(nrhs);
    int ok = 0;
    if constexpr (complex) {
        // conj_solve = 0: the plain transpose A^T, never the conjugate transpose.
        ok = transpose ? klu_z_tsolve(a.symbolic, slot->numeric, ldim, cols, out, 0, &a.common)
                       : klu_z_solve(a.symbolic, slot->numeric, ldim, cols, out, &a.common);
    } else {
        ok = transpose ? klu_tsolve(a.symbolic, slot->numeric, ldim, cols, out, &a.common)
                       : klu_solve(a.symbolic, slot->numeric, ldim, cols, out, &a.common);
    }
    ++reg.stats.solves;
    if (!ok) {
        const char* routine = complex ? (transpose ? "klu_z_tsolve" : "klu_z_solve")
                                      : (transpose ? "klu_tsolve" : "klu_solve");
        return KluFailure(routine, a.common.status);
    }
    return ffi::Error::Success();
}

}  // namespace

// One binding per element type: the values (and right-hand sides and solution) are F64 for the
// real handlers and C128 for the complex ones; everything else is the same.
// The factor and refactor handlers take the call's state (CallState), which the instantiate
// handler makes; both carry the attributes site, analysis_id and storage.
XLA_FFI_DEFINE_HANDLER_SYMBOL(kKluInstantiate, InstantiateImpl,
                              ffi::Ffi::BindInstantiate()
                                  .Attr<int64_t>("site")
                                  .Attr<int64_t>("analysis_id")
                                  .Attr<int64_t>("storage"));

#define DIFFSOUP_KLU_HANDLERS(SUFFIX, TYPE)                                                       \
    XLA_FFI_DEFINE_HANDLER_SYMBOL(                                                                \
        kKluFactor##SUFFIX, FactorImpl<TYPE>,                                                     \
        ffi::Ffi::Bind()                                                                          \
            .Ctx<ffi::State<CallState>>() /* the call's number and its analysis */                \
            .Ctx<ffi::RunId>()            /* the XLA execution */                                 \
            .Ctx<ffi::DeviceOrdinal>()    /* the device that runs the call: keys shared storage */\
            .Arg<ffi::Token>()            /* XLA token in (fresh per call) */                     \
            .Arg<ffi::Buffer<TYPE>>()     /* values */                                            \
            .Arg<ffi::Buffer<ffi::S32>>() /* slot key (call-site token) */                        \
            .Arg<ffi::Buffer<ffi::S32>>() /* context id */                                        \
            .Arg<ffi::Buffer<ffi::S32>>() /* order word in (read by no one: it orders the call) */\
            .Ret<ffi::Token>()            /* XLA token out */                                     \
            .Ret<ffi::Buffer<ffi::S32>>() /* handle: context id */                                \
            .Ret<ffi::Buffer<ffi::S32>>() /* handle: slot */                                      \
            .Ret<ffi::Buffer<ffi::S32>>() /* status */                                            \
            .Attr<int64_t>("site")                                                                \
            .Attr<int64_t>("analysis_id")                                                         \
            .Attr<int64_t>("storage"));                                                           \
    XLA_FFI_DEFINE_HANDLER_SYMBOL(                                                                \
        kKluRefactor##SUFFIX, RefactorImpl<TYPE>,                                                 \
        ffi::Ffi::Bind()                                                                          \
            .Ctx<ffi::State<CallState>>()  /* the call's number and its analysis */               \
            .Ctx<ffi::RunId>()             /* the XLA execution */                                \
            .Arg<ffi::Token>()             /* XLA token in (fresh per call) */                    \
            .Arg<ffi::Buffer<TYPE>>()      /* values */                                           \
            .Arg<ffi::Buffer<ffi::PRED>>() /* predicate */                                        \
            .Arg<ffi::Buffer<ffi::S32>>()  /* held handle: context id */                          \
            .Arg<ffi::Buffer<ffi::S32>>()  /* held handle: slot */                                \
            .Arg<ffi::Buffer<ffi::S32>>()  /* order word in (read by no one) */                   \
            .Ret<ffi::Token>()             /* XLA token out */                                    \
            .Ret<ffi::Buffer<ffi::S32>>()  /* handle: context id */                               \
            .Ret<ffi::Buffer<ffi::S32>>()  /* handle: slot */                                     \
            .Ret<ffi::Buffer<ffi::S32>>()  /* status */                                           \
            .Attr<int64_t>("site")                                                                \
            .Attr<int64_t>("analysis_id")                                                         \
            .Attr<int64_t>("storage"));                                                           \
    XLA_FFI_DEFINE_HANDLER_SYMBOL(                                                                \
        kKluApply##SUFFIX, ApplyImpl<TYPE>,                                                       \
        ffi::Ffi::Bind()                                                                          \
            .Ctx<ffi::RunId>()            /* the XLA execution */                                 \
            .Arg<ffi::Token>()            /* XLA token in (fresh per call) */                     \
            .Arg<ffi::Buffer<TYPE>>()     /* values */                                            \
            .Arg<ffi::Buffer<ffi::S32>>() /* handle: context id */                                \
            .Arg<ffi::Buffer<ffi::S32>>() /* handle: slot */                                      \
            .Arg<ffi::Buffer<TYPE>>()     /* right-hand sides */                                  \
            .Arg<ffi::Buffer<ffi::S32>>() /* order word in (read by no one) */                    \
            .Ret<ffi::Token>()            /* XLA token out */                                     \
            .Ret<ffi::Buffer<TYPE>>()     /* solution */                                          \
            .Ret<ffi::Buffer<ffi::S32>>() /* status */                                            \
            .Attr<bool>("transpose")                                                              \
            .Attr<int64_t>("analysis_id")                                                         \
            .Attr<int64_t>("storage"))

DIFFSOUP_KLU_HANDLERS(F64, ffi::F64);
DIFFSOUP_KLU_HANDLERS(C128, ffi::C128);

#undef DIFFSOUP_KLU_HANDLERS

// --------------------------------------------------------------------------
// Python module
// --------------------------------------------------------------------------

namespace {

using IndexArray = nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using MaskArray = nb::ndarray<const bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

int64_t AnalysisCreate(int64_t n, IndexArray rows, IndexArray cols, MaskArray zeroed,
                       IndexArray unit_rows, int64_t ordering, bool btf, int64_t scale,
                       double pivot_tolerance) {
    const int64_t nnz = static_cast<int64_t>(rows.shape(0));
    const int32_t* r = rows.data();
    const int32_t* c = cols.data();
    slot_registry::CheckCoordinates<Registry>(n, nnz, r, c, static_cast<int64_t>(cols.shape(0)),
                                              static_cast<int64_t>(zeroed.shape(0)));
    if (ordering != 0 && ordering != 1) {
        throw std::invalid_argument("KLU ordering code must be 0 (AMD) or 1 (COLAMD); got " +
                                    std::to_string(ordering) + ".");
    }
    if (scale < 0 || scale > 2) {
        throw std::invalid_argument(
            "KLU row scaling code must be 0 (none), 1 (sum) or 2 (max); got " +
            std::to_string(scale) + ".");
    }
    if (!(pivot_tolerance > 0.0 && pivot_tolerance <= 1.0)) {
        throw std::invalid_argument("KLU pivot tolerance must lie in (0, 1]; got " +
                                    std::to_string(pivot_tolerance) + ".");
    }

    auto a = std::make_shared<Analysis>();
    {
        nb::gil_scoped_release release;
        slot_registry::BuildPattern<Registry>(*a, n, nnz, r, c, zeroed.data(), unit_rows.data(),
                                              unit_rows.shape(0));
        std::lock_guard<std::mutex> lock(Reg().mutex);
        DrainEndedCalls(Reg(), Forgetter(Reg()));
        klu_defaults(&a->common);
        a->common.ordering = static_cast<int>(ordering);
        a->common.btf = btf ? 1 : 0;
        a->common.scale = static_cast<int>(scale);
        a->common.tol = pivot_tolerance;
        a->common.halt_if_singular = 1;
        a->symbolic = klu_analyze(a->n, a->colptr.data(), a->rowind.data(), &a->common);
        if (a->symbolic == nullptr) {
            throw std::invalid_argument("KLU klu_analyze rejected the pattern with " +
                                        KluStatusText(a->common.status) + ".");
        }
        Registry& reg = Reg();
        a->id = reg.next_analysis++;
        reg.analyses[a->id] = a;
    }
    return a->id;
}

}  // namespace

NB_MODULE(_native_klu, m) {
    m.doc() = "SuiteSparse KLU sparse LU factorization exposed through XLA FFI handlers.";

    m.def("analysis_create", &AnalysisCreate, nb::arg("n"), nb::arg("rows"), nb::arg("cols"),
          nb::arg("zeroed"), nb::arg("unit_rows"), nb::arg("ordering"), nb::arg("btf"),
          nb::arg("scale"), nb::arg("pivot_tolerance"),
          "Analyse a sparsity pattern: compressed-column structure, Dirichlet rows and the "
          "KLU symbolic factorization. Returns the analysis id.");
    m.def("analysis_release", &slot_registry::AnalysisRelease<Registry>, nb::arg("analysis_id"),
          "Release an analysis: free its call sites and its factor slots in every "
          "SolveContext, and drop the registry's reference.");
    m.def("context_release", &slot_registry::ContextRelease<Registry>, nb::arg("context_id"),
          "Free every slot of the given SolveContext id and record the id as released, so a "
          "later call that carries it fails.");
    m.def("resident_bytes", &slot_registry::ResidentBytes<Registry>, nb::arg("context_id"),
          "Bytes held by the slots of the given SolveContext id: value copies and the numeric "
          "factorizations.");
    m.def(
        "stats",
        []() {
            Stats s;
            int64_t live_slots = 0;
            int64_t live_analyses = 0;
            int64_t live_sites = 0;
            int64_t live_lu_entries = 0;
            int64_t live_calls = 0;
            {
                nb::gil_scoped_release release;
                std::lock_guard<std::mutex> lock(Reg().mutex);
                DrainEndedCalls(Reg(), Forgetter(Reg()));
                s = Reg().stats;
                live_calls = slot_registry::LiveCalls(Reg());
                live_slots = static_cast<int64_t>(Reg().slots.size());
                live_analyses = static_cast<int64_t>(Reg().analyses.size());
                live_sites = static_cast<int64_t>(Reg().sites.size());
                for (const auto& entry : Reg().slots) {
                    if (const klu_numeric* num = entry.second->numeric) {
                        live_lu_entries += FactorEntries(num);
                    }
                }
            }
            nb::dict d;
            d["factorizations"] = s.factorizations;
            d["refactorizations"] = s.refactorizations;
            d["refactor_fallbacks"] = s.refactor_fallbacks;
            d["rebuilds"] = s.rebuilds;
            d["solves"] = s.solves;
            d["nonfinite"] = s.nonfinite;
            d["singular"] = s.singular;
            d["released_context_errors"] = s.released_context_errors;
            d["live_slots"] = live_slots;
            d["live_analyses"] = live_analyses;
            d["live_sites"] = live_sites;
            d["live_lu_entries"] = live_lu_entries;
            d["live_calls"] = live_calls;
            return d;
        },
        "Process-wide counters of factorizations (klu_factor), refactorizations "
        "(klu_refactor kept), refactorizations replaced by a factorization, rebuilds started "
        "by a solve, solves, refused and singular requests, calls refused for a released "
        "context, live objects (slots, analyses, sites, and the factor and refactor calls of "
        "the live compiled programs), and the stored entries of the live numeric "
        "factorizations, summed (see factor_entries).");
    m.def(
        "factor_entries",
        [](int32_t context_id, int32_t slot_id) -> int64_t {
            nb::gil_scoped_release release;
            std::lock_guard<std::mutex> lock(Reg().mutex);
            DrainEndedCalls(Reg(), Forgetter(Reg()));
            const Slot* slot = slot_registry::FindSlot(Reg(), slot_id);
            if (slot == nullptr || slot->context != context_id || slot->numeric == nullptr) {
                return -1;
            }
            return FactorEntries(slot->numeric);
        },
        nb::arg("context_id"), nb::arg("slot_id"),
        "The stored entries of the numeric factorization held by slot `slot_id` of SolveContext "
        "`context_id`: L and U with the diagonal counted once, and the off-diagonal blocks of "
        "the block triangular form. -1 when the slot holds no factorization.");
    m.def(
        "reset_stats",
        []() {
            nb::gil_scoped_release release;
            std::lock_guard<std::mutex> lock(Reg().mutex);
            Reg().stats = Stats{};
        },
        "Zero the counters reported by stats().");
    m.def(
        "registrations",
        []() {
            const auto stages = [](XLA_FFI_Handler* execute) {
                nb::dict bundle;
                bundle["instantiate"] = nb::capsule(reinterpret_cast<void*>(kKluInstantiate));
                bundle["execute"] = nb::capsule(reinterpret_cast<void*>(execute));
                return bundle;
            };
            nb::dict d;
            d["diffsoup_klu_factor_f64"] = stages(kKluFactorF64);
            d["diffsoup_klu_refactor_f64"] = stages(kKluRefactorF64);
            d["diffsoup_klu_apply_f64"] = nb::capsule(reinterpret_cast<void*>(kKluApplyF64));
            d["diffsoup_klu_factor_c128"] = stages(kKluFactorC128);
            d["diffsoup_klu_refactor_c128"] = stages(kKluRefactorC128);
            d["diffsoup_klu_apply_c128"] = nb::capsule(reinterpret_cast<void*>(kKluApplyC128));
            return d;
        },
        "XLA FFI handlers by target name, for jax.ffi.register_ffi_target on the CPU: a "
        "capsule, or for the factor and refactor targets a dict of the instantiate and "
        "execute stages. Register call_state_type() first.");
    m.def(
        "call_state_type",
        []() {
            static const XLA_FFI_TypeInfo info = ffi::MakeTypeInfo<CallState>();
            nb::dict d;
            d["type_id"] = nb::capsule(reinterpret_cast<void*>(&CallState::id));
            d["type_info"] = nb::capsule(const_cast<XLA_FFI_TypeInfo*>(&info));
            return d;
        },
        "The registration of the factor and refactor calls' state type, for "
        "jax.ffi.register_ffi_type on the CPU before the handlers are registered.");
}
