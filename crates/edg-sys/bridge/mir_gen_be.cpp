// mir_gen_be.cpp -- EDG IL -> glcc_mir text back end (v1 slice).
//
// Runs after the front end with the lowered IL resident in memory
// (DO_IL_LOWERING=1): the IL is C-shaped, so the walk mirrors
// c_gen_be.c's generate_C_output_file but emits MIR text per
// docs/edg-mir-backend.md instead of C. The same translation unit
// defines the back_end dispatcher: GLCPP_EDG_BACKEND=cgen routes to
// the legacy generated-C back end (compiled as c_gen_be_back_end),
// anything else takes this MIR path.
//
// Aggregate convention (mirrors crates/glcc_lower_cl/src/lib.rs): an
// aggregate-typed MIR value IS the address of its storage. Struct
// values flow as `struct<...>`-typed SSA values produced by loads and
// calls; places (addresses of storage) are `ptr(struct<...>)`. Array
// values decay at eok_array_to_pointer.
//
// Unsupported constructs (EH, bit-fields, reloc initializers, ...)
// print a diagnostic naming the construct and exit nonzero -- never
// silently wrong code.

#include <cinttypes>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <set>
#include <vector>

#include "fe_common.h"
#include "cmd_line.h"
#include "il_alloc.h"
#include "il_file.h"
#include "il_read.h"
#include "il_write.h"
#include "lower_il.h" // an_init_pos_descr / a_destructible_entity_descr

extern "C++" void c_gen_be_back_end(void);

// mingw-w64 headers define `alloca` as a macro; the function emitter below
// has a member function with that name.
#ifdef alloca
#undef alloca
#endif

// EDG stores a floating-point constant's host representation in at most 16
// bytes, so the emitters here carry the payload as one 128-bit block of bits.
// GCC and clang spell that `unsigned __int128`; MSVC has no 128-bit integer
// type, so it gets a small struct with the operations used below (whole-block
// shift, and/or/not, truncation to 64 bits). Both spellings are bit-exact.
//
// Windows and EDG take the struct. Windows has no `__int128`; EDG is the
// self-hosting path, and the MIR back end cannot emit an integer constant
// wider than 64 bits, so `~(Bits128)0` in `low_bits` would stop the bridge
// from compiling its own source. EDG predefines `__EDG__` for the compile.
#if defined(_MSC_VER) || defined(_WIN32) || defined(__EDG__)
struct Bits128 {
  unsigned long long lo;
  unsigned long long hi;
  Bits128() : lo(0), hi(0) {}
  Bits128(unsigned long long low) : lo(low), hi(0) {}
  // Explicit: an implicit conversion would make `bits >> 64` ambiguous with
  // the built-in operator (viable via the conversion). Use `low64` below to
  // reach the payload bits.
  explicit operator unsigned long long() const { return lo; }
};

inline Bits128 operator<<(const Bits128 &a, unsigned n) {
  Bits128 r;
  if (n >= 128) return r;
  if (n >= 64) {
    r.hi = a.lo << (n - 64);
  } else if (n > 0) {
    r.hi = (a.hi << n) | (a.lo >> (64 - n));
    r.lo = a.lo << n;
  } else {
    r = a;
  }
  return r;
}

inline Bits128 operator>>(const Bits128 &a, unsigned n) {
  Bits128 r;
  if (n >= 128) return r;
  if (n >= 64) {
    r.lo = a.hi >> (n - 64);
  } else if (n > 0) {
    r.lo = (a.lo >> n) | (a.hi << (64 - n));
    r.hi = a.hi >> n;
  } else {
    r = a;
  }
  return r;
}

inline Bits128 operator|(const Bits128 &a, const Bits128 &b) {
  Bits128 r;
  r.lo = a.lo | b.lo;
  r.hi = a.hi | b.hi;
  return r;
}

inline Bits128 &operator|=(Bits128 &a, const Bits128 &b) {
  a.lo |= b.lo;
  a.hi |= b.hi;
  return a;
}

inline Bits128 operator&(const Bits128 &a, const Bits128 &b) {
  Bits128 r;
  r.lo = a.lo & b.lo;
  r.hi = a.hi & b.hi;
  return r;
}

inline Bits128 operator~(const Bits128 &a) {
  Bits128 r;
  r.lo = ~a.lo;
  r.hi = ~a.hi;
  return r;
}

inline bool operator==(const Bits128 &a, const Bits128 &b) {
  return a.lo == b.lo && a.hi == b.hi;
}

inline bool operator!=(const Bits128 &a, const Bits128 &b) {
  return !(a == b);
}

// The low `n` bits set.
inline Bits128 low_bits(unsigned n) {
  Bits128 r;
  if (n >= 128) return ~Bits128(0);
  if (n >= 64) {
    r.lo = ~0ULL;
    if (n > 64) r.hi = (1ULL << (n - 64)) - 1;
  } else if (n > 0) {
    r.lo = (1ULL << n) - 1;
  }
  return r;
}

inline unsigned long long low64(const Bits128 &b) {
  return (unsigned long long)b;
}
#else
using Bits128 = unsigned __int128;

// The low `n` bits set, as Bits128(1) << n - 1 without the wrap at 128.
inline Bits128 low_bits(unsigned n) {
  return n >= 128 ? ~Bits128(0) : (Bits128(1) << n) - 1;
}

inline unsigned long long low64(const Bits128 &b) {
  return (unsigned long long)b;
}
#endif

namespace {

[[noreturn]] void unsupported(const char *what) {
  std::fprintf(stderr, "glcc mir_gen_be: unsupported construct: %s\n", what);
  std::exit(3);
}

[[noreturn]] void unsupported_f(const char *fmt, ...) {
  std::va_list ap;
  va_start(ap, fmt);
  std::fprintf(stderr, "glcc mir_gen_be: unsupported construct: ");
  std::vfprintf(stderr, fmt, ap);
  va_end(ap);
  std::fputc('\n', stderr);
  std::exit(3);
}

// Entity being emitted, for diagnostics that lack a source position.
std::string current_entity;
// File-scope routine list of the current TU, for symbol lookups
// (alternate constructor/destructor entries are not linked from the
// routine the call names).
a_scope_ptr primary_scope = NULL;
std::map<std::string, a_routine_ptr> routines_by_symbol;

bool type_is_aggregate(a_type_ptr type) {
  a_type_kind kind = type->kind;
  if (kind == (a_type_kind)tk_vector) return type->size > 16;
  return kind == (a_type_kind)tk_struct || kind == (a_type_kind)tk_class ||
         kind == (a_type_kind)tk_union || kind == (a_type_kind)tk_array;
}

bool type_is_empty_class(a_type_ptr type) {
  type = skip_typerefs(type);
  return (type->kind == (a_type_kind)tk_struct ||
          type->kind == (a_type_kind)tk_class ||
          type->kind == (a_type_kind)tk_union) &&
         type->variant.class_struct_union.field_list == NULL;
}

bool type_is_bool(a_type_ptr type) {
  return type->kind == (a_type_kind)tk_integer &&
         type->variant.integer.bool_type;
}

// Width of a synthesized scalar type the IL does not carry (see
// synth_int_type): those have no size, so the kind is all there is.
unsigned int_prim_bits(an_integer_kind kind) {
  switch (kind) {
    case ik_char:
    case ik_signed_char:
    case ik_unsigned_char:
      return 8;
    case ik_short:
    case ik_unsigned_short:
      return 16;
    case ik_int:
    case ik_unsigned_int:
      return 32;
    case ik_long:
    case ik_unsigned_long:
    case ik_long_long:
    case ik_unsigned_long_long:
      return 64;
    case ik_int128:
    case ik_unsigned_int128:
      return 128;
    default:
      unsupported_f("integer kind %d", (int)kind);
  }
}

// The IL's integer kinds are target-relative: `long` is 64 bits on
// Linux but 32 on Windows, so the size EDG laid the type out with is
// the only reliable width.
unsigned int_bits(a_type_ptr type) {
  type = skip_typerefs(type);
  if (type->kind == (a_type_kind)tk_integer) {
    if (type->variant.integer.bool_type) return 8;
    if (type->size > 0) return (unsigned)(type->size * 8);
    return int_prim_bits(type->variant.integer.int_kind);
  }
  unsupported_f("int bits of non-integer type kind %d (while emitting %s)",
                (int)type->kind, current_entity.c_str());
}

bool il_int_signed(a_type_ptr type) {
  type = skip_typerefs(type);
  if (type->kind != (a_type_kind)tk_integer) {
    unsupported_f("signedness of non-integer type kind %d (while emitting %s)",
                (int)type->kind, current_entity.c_str());
  }
  // EDG's table, not the kind alone: plain `char` is `ik_char`, whose
  // signedness is target-relative (signed on x86, unsigned on aarch64)
  // and filled in by target_init.
  return int_kind_is_signed[(int)type->variant.integer.int_kind] != 0;
}

// Long double is a property of the compilation target, and glcpp retargets
// EDG at runtime, so consult the target table rather than the host compiler.
// The mantissa width separates the shapes EDG models: 53-bit binary64
// (Windows), 64-bit x87 extended (x86), 113-bit binary128 (aarch64,
// riscv64).
const char *long_double_kind_name() {
  switch (targ_ldbl_mant_dig) {
    case 53:
      return "f64";
    case 113:
      return "f128";
    case 64:
      // EDG's linux_aarch64 table ships an x87-shaped 64-bit mantissa
      // (build.rs patches it for an aarch64 host), so the architecture
      // decides what a 64-bit mantissa means.
      return target_is_x86_based() ? "f80" : "f128";
    default:
      return "f80";
  }
}

const char *float_kind_name(a_float_kind kind) {
  switch (kind) {
    case fk_float16:
    case fk_fp16:
    case fk_std_float16:
      return "f16";
    case fk_float:
    case fk_std_float32:
      return "f32";
    case fk_double:
    case fk_std_float64:
      return "f64";
    case fk_long_double:
      return long_double_kind_name();
    case fk_float80:
      return "f80";
    case fk_float128:
    case fk_std_float128:
      return "f128";
    default:
      unsupported_f("float kind %d", (int)kind);
  }
}

int float_kind_bytes(a_float_kind kind) {
  switch (kind) {
    case fk_float16:
    case fk_fp16:
    case fk_std_float16:
      return 2;
    case fk_float:
    case fk_std_float32:
      return 4;
    case fk_double:
    case fk_std_float64:
      return 8;
    case fk_long_double:
      return targ_ldbl_mant_dig == 53 ? 8 : 16;
    case fk_float80:
    case fk_float128:
    case fk_std_float128:
      return 16;
    default:
      return 0;
  }
}

bool pointee_is_struct(a_type_ptr pointee_il) {
  a_type_ptr pointee = skip_typerefs(pointee_il);
  a_type_kind kind = pointee->kind;
  return kind == (a_type_kind)tk_struct || kind == (a_type_kind)tk_class ||
         kind == (a_type_kind)tk_union;
}

// Whether a base expression of the given IL type navigates through an
// erased pointer (needing byte-offset arithmetic instead of a gep step).
// Struct pointees spell as `ptr(void)` in MIR; a real void pointer is
// already erased.
bool base_pointee_erased(a_type_ptr base_il) {
  a_type_ptr ty = skip_typerefs(base_il);
  if (ty->kind != (a_type_kind)tk_pointer) return false;
  a_type_ptr pointee = skip_typerefs(ty->variant.pointer.type);
  // Struct pointees spell as `ptr(void)`; a void pointee is already
  // erased. Both need byte-offset navigation instead of a gep step.
  return pointee_is_struct(pointee) || pointee->kind == (a_type_kind)tk_void;
}

// Whether an INDEX gep step on a pointer to this pointee must be
// spelled as explicit byte arithmetic instead. The MIR parser only
// strides index steps over scalar pointees (by the pointee size) and
// array pointees (by the ELEMENT size -- wrong for T(*)[N] pointer
// arithmetic) and rejects them over structs and void entirely.
bool pointee_index_step_illegal(a_type_ptr pointee) {
  pointee = skip_typerefs(pointee);
  a_type_kind kind = pointee->kind;
  return kind == (a_type_kind)tk_struct || kind == (a_type_kind)tk_class ||
         kind == (a_type_kind)tk_union || kind == (a_type_kind)tk_array ||
         kind == (a_type_kind)tk_void || kind == (a_type_kind)tk_routine ||
         kind == (a_type_kind)tk_vector;
}

// Bit-fields never appear as MIR struct members. A maximal run of
// consecutive bit-field members whose bits fit in an 8-byte window
// starting at the run's first byte emits ONE integer unit entry (same
// convention as glcc_lower_mir's lower_bitfield_struct for the native
// front end); every other member emits its own entry. All bit-field
// access goes through byte offsets and explicit masking, never gep
// field steps.
struct BitFieldUnit {
  unsigned long long off; // byte offset of the unit within the struct
  unsigned bytes;         // 1, 2, 4 or 8
  a_field_ptr run_begin;  // first member of the run
  a_field_ptr run_end;    // first member AFTER the run
};

unsigned unit_bytes_for_bits(unsigned long long bits) {
  if (bits <= 8) return 1;
  if (bits <= 16) return 2;
  if (bits <= 32) return 4;
  return 8;
}

// Consume the storage unit covering the bit-field run beginning at *f.
void bit_field_unit(a_field_ptr *f, BitFieldUnit *out) {
  a_field_ptr first = *f;
  unsigned long long start = first->offset;
  unsigned long long end_bit = 0;
  a_field_ptr p = first;
  while (p != NULL && p->is_bit_field) {
    unsigned long long field_end =
        (p->offset - start) * 8 + p->offset_bit_remainder + p->bit_size;
    if (field_end > 64) break;
    if (field_end > end_bit) end_bit = field_end;
    p = p->next;
  }
  out->off = start;
  out->bytes = unit_bytes_for_bits(end_bit);
  out->run_begin = first;
  out->run_end = p;
  *f = p;
}

// Bit-position of `field` (in a bit-field run) within its unit: the
// caller walks from the list head, so this also locates the run. Run
// membership is decided by walking the run's own `next` chain: EDG does
// not allocate field nodes in declaration order, so pointer ordering
// says nothing about which run a field belongs to.
unsigned bit_field_pos(a_type_ptr cls, a_field_ptr field, BitFieldUnit *unit) {
  a_field_ptr f = cls->variant.class_struct_union.field_list;
  for (; f != NULL;) {
    if (f->is_bit_field) {
      bit_field_unit(&f, unit);
      for (a_field_ptr g = unit->run_begin; g != unit->run_end; g = g->next) {
        if (g == field) {
          return (unsigned)((field->offset - unit->off) * 8 +
                            field->offset_bit_remainder);
        }
      }
    } else {
      if (f == field) {
        unsupported("bit_field_pos on a non-bit-field member");
      }
      f = f->next;
    }
  }
  // Inherited/rewritten bit-field entry: locate by offset, or fall back
  // to the field's own run.
  for (a_field_ptr g = cls->variant.class_struct_union.field_list; g != NULL;
       g = g->next) {
    if (g->is_bit_field && g->offset == field->offset &&
        g->bit_size == field->bit_size) {
      a_field_ptr h = g;
      bit_field_unit(&h, unit);
      return (unsigned)((g->offset - unit->off) * 8 +
                        g->offset_bit_remainder);
    }
  }
  if (field->is_bit_field) {
    a_field_ptr h = field;
    bit_field_unit(&h, unit);
    return field->offset_bit_remainder;
  }
  unsupported("bit-field member not found in class layout");
}

// Index of `field` in the MIR field list spelled by ty_name: one entry
// per non-bit-field member, one per bit-field storage unit. As in
// bit_field_pos, membership in a run is an identity test against the
// run's members, never a pointer comparison.
int mir_field_index(a_type_ptr cls, a_field_ptr field) {
  int index = 0;
  a_field_ptr f = cls->variant.class_struct_union.field_list;
  for (; f != NULL;) {
    if (f->is_bit_field) {
      BitFieldUnit unit;
      bit_field_unit(&f, &unit);
      for (a_field_ptr g = unit.run_begin; g != unit.run_end; g = g->next) {
        if (g == field) return index;
      }
    } else {
      if (f == field) return index;
      f = f->next;
    }
    index++;
  }
  unsupported_f("field not found in struct layout");
}

// MIR type text for an IL type. Typerefs are transparent and types are
// inline, so nothing needs declaring ahead of use.
std::string ty_name(a_type_ptr type) {
  type = skip_typerefs(type);
  switch (type->kind) {
    case tk_void:
      return "void";
    case tk_integer:
      if (type->variant.integer.bool_type) return "bool";
      return "i" + std::to_string(int_bits(type));
    case tk_float:
      return float_kind_name(type->variant.float_kind);
    case tk_pointer:
      // C++ references (is_reference) have pointer representation
      // after lowering: a reference lvalue's value is the address of
      // the referent, so they spell like plain pointers here.
      // Struct pointees erase to void (mirrors glcc_lower_mir's
      // lower_ty): navigating into one re-derives the layout from the
      // IL per hop, and keeping the definition would recurse forever
      // on self-referential structs (struct S { S *next; }, FILE).
      if (pointee_is_struct(type->variant.pointer.type)) {
        return "ptr(void)";
      }
      return "ptr(" + ty_name(type->variant.pointer.type) + ")";
    case tk_array: {
      if (type->variant.array.is_vla ||
          type->variant.array.is_variable_size_array) {
        unsupported("variable-length array");
      }
      unsigned long long n = (unsigned long long)
          type->variant.array.variant.number_of_elements;
      return "[" + std::to_string(n) + " x " +
             ty_name(type->variant.array.element_type) + "]";
    }
    case tk_vector: {
      a_type_ptr elem = skip_typerefs(type->variant.vector.element_type);
      unsigned long long elem_size = (unsigned long long)elem->size;
      if (elem_size == 0 ||
          (unsigned long long)type->size % elem_size != 0) {
        unsupported_f("malformed vector type size=%llu elem=%s",
                      (unsigned long long)type->size, ty_name(elem).c_str());
      }
      unsigned long long lanes =
          (unsigned long long)type->size / elem_size;
      if (elem->kind == (a_type_kind)tk_integer &&
          elem->variant.integer.bool_type) {
        unsupported("GNU vector of bool");
      }
      std::string lane;
      if (elem->kind == (a_type_kind)tk_integer) {
        lane = "i" + std::to_string(int_bits(elem));
      } else if (elem->kind == (a_type_kind)tk_float) {
        lane = float_kind_name(elem->variant.float_kind);
      } else {
        unsupported_f("vector element type %s", ty_name(elem).c_str());
      }
      if (type->size == 16 && lanes != 0 && (lanes & (lanes - 1)) == 0 &&
          (lane == "i8" || lane == "i16" || lane == "i32" ||
           lane == "i64" || lane == "f32" || lane == "f64")) {
        return "v" + std::to_string(lanes) + "x" + lane;
      }
      // Every other 128-bit vector is only storage: mirror the C front
      // end's `lower_ty`, which keeps it as an integer bit-bag. Half
      // lanes are the common case (`__m128h`, NEON float16x8_t).
      if (type->size == 16) {
        return "i128";
      }
      // Smaller vectors bit-pun to an integer image, matching the C
      // front end's `lower_ty`; larger shapes stay unsupported.
      if (type->size == 1 || type->size == 2 || type->size == 4 ||
          type->size == 8) {
        return "i" + std::to_string((unsigned long long)type->size * 8);
      }
      if (type->size > 16) {
        return "[" + std::to_string(lanes) + " x " + lane + "]";
      }
      unsupported_f("vector shape %llu x %s (only up to 128 bits are modeled)",
                    lanes, lane.c_str());
    }
    case tk_struct:
    case tk_class:
    case tk_union: {
      std::string s = "struct<" +
                      std::to_string((unsigned long long)type->size) + ">{";
      for (a_field_ptr field = type->variant.class_struct_union.field_list;
           field != NULL;) {
        if (field->is_bit_field) {
          BitFieldUnit unit;
          bit_field_unit(&field, &unit);
          s += std::to_string(unit.off) + ":i" +
               std::to_string(unit.bytes * 8) + ",";
          continue;
        }
        s += std::to_string((unsigned long long)field->offset);
        s += ":";
        s += ty_name(field->type);
        s += ",";
        field = field->next;
      }
      s += "}";
      return s;
    }
    case tk_routine:
      // Function types have no MIR type; function pointers are plain
      // addresses (signatures travel on call.ind and the callee).
      return "ptr(void)";
    default:
      unsupported_f("type kind %d size=%llu incomplete=%d (while emitting %s)",
                    (int)type->kind, (unsigned long long)type->size,
                    (int)type->incomplete, current_entity.c_str());
  }
}

// Stack-synthesized scalar types, for values the IL does not carry
// (e.g. an i64 zero for pointer arithmetic). Nothing retains pointers
// to them and ty_name only reads the fields set here.
a_type synth_int_type(unsigned bits, bool is_signed) {
  a_type t;
  std::memset(&t, 0, sizeof(t));
  t.kind = (a_type_kind)tk_integer;
  an_integer_kind kind;
  if (bits <= 8) {
    kind = is_signed ? ik_signed_char : ik_unsigned_char;
  } else if (bits <= 16) {
    kind = is_signed ? ik_short : ik_unsigned_short;
  } else if (bits <= 32) {
    kind = is_signed ? ik_int : ik_unsigned_int;
  } else {
    kind = is_signed ? ik_long_long : ik_unsigned_long_long;
  }
  t.variant.integer.int_kind = kind;
  return t;
}

a_type synth_bool_type() {
  a_type t;
  std::memset(&t, 0, sizeof(t));
  t.kind = (a_type_kind)tk_integer;
  t.variant.integer.bool_type = TRUE;
  t.variant.integer.int_kind = ik_unsigned_char;
  return t;
}

a_type synth_float_type(const char *mir_name) {
  a_type t;
  std::memset(&t, 0, sizeof(t));
  t.kind = (a_type_kind)tk_float;
  a_float_kind kind = fk_double;
  if (std::strcmp(mir_name, "f32") == 0) kind = fk_float;
  if (std::strcmp(mir_name, "f128") == 0) kind = fk_float128;
  t.variant.float_kind = kind;
  return t;
}

// ---------------------------------------------------------------------------
// Static initializer text
// ---------------------------------------------------------------------------

std::string const_init_text(a_constant_ptr con);

unsigned long long int_const_text_value(a_constant_ptr con) {
  // Pointer-typed integer constants are absolute addresses; they have
  // no integer kind of their own.
  bool pointer = skip_typerefs(con->type)->kind == (a_type_kind)tk_pointer;
  unsigned bits = pointer ? 64 : int_bits(con->type);
  if (bits > 64) {
    unsupported_f("integer constant wider than 64 bits (%u-bit %s in %s)",
                  bits, ty_name(con->type).c_str(), current_entity.c_str());
  }
  a_host_large_integer value;
  a_boolean err;
  conv_integer_value_to_host_large_integer(
      &con->variant.integer_value,
      pointer ? (a_boolean)FALSE : il_int_signed(con->type), &value, &err);
  if (err) {
    // The stored value may be sign-extended even for an unsigned type
    // (a char constant above 0x7f when the target's plain char is
    // unsigned); the low bits are what the type width keeps.
    conv_integer_value_to_host_large_integer(
        &con->variant.integer_value, (a_boolean)TRUE, &value, &err);
  }
  if (err) {
    unsupported_f("integer constant conversion failed (type %s, size %u) while emitting %s",
                  ty_name(con->type).c_str(), (unsigned)skip_typerefs(con->type)->size,
                  current_entity.c_str());
  }
  return (unsigned long long)value;
}

std::string int_const_text(a_constant_ptr con) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%lld",
                (long long)int_const_text_value(con));
  return buf;
}

std::string float_bits_text(a_float_kind kind, Bits128 bits) {
  int nbytes = float_kind_bytes(kind);
  char buf[48];
  std::snprintf(buf, sizeof(buf), "%s:0x%016" PRIx64 "%016" PRIx64,
                float_kind_name(kind), (unsigned long long)(bits >> 64),
                (unsigned long long)bits);
  std::string s(buf);
  if (nbytes <= 8) {
    // Drop the zero high half so 8-byte constants read like the spec
    // example: f64:0x3ff0000000000000.
    std::size_t start = s.find("0x") + 2;
    std::size_t end = start;
    while (end + 1 < s.size() && s[end] == '0' && s[end + 1] == '0') end += 2;
    if (s[end] == '0' && (s.size() - end) % 2 == 0) end++;
    // An all-zero constant must still spell at least one digit.
    if (end >= s.size()) end = s.size() - 1;
    s = s.substr(0, start - 2) + "0x" + s.substr(end);
  }
  return s;
}

std::string float_const_text(a_constant_ptr con) {
  a_type_ptr type = skip_typerefs(con->type);
  a_float_kind kind = type->variant.float_kind;
  int nbytes = float_kind_bytes(kind);
  // The internal float value holds the target representation, which on
  // x86-64 is the IEEE bit pattern for f32/f64 and the 16-byte x87
  // extended carrier for f80 -- exactly the MIR carrier.
  Bits128 bits = 0;
  std::memcpy(&bits, con->variant.float_value.bytes, (size_t)nbytes);
  return float_bits_text(kind, bits);
}

std::string string_const_text(a_constant_ptr con) {
  static const char hex[] = "0123456789abcdef";
  std::string s = "bytes<";
  for (a_targ_size_t i = 0; i < con->variant.string.length; i++) {
    unsigned char byte = (unsigned char)con->variant.string.value[i];
    s.push_back(hex[byte >> 4]);
    s.push_back(hex[byte & 0xf]);
  }
  s += ">";
  return s;
}

// Number of repeated-constant units a type holds: one per innermost
// array element (EDG expresses a ck_init_repeat count in those units,
// so a repeat of a class constant over an array of classes counts
// classes rather than their scalar fields).
unsigned long long type_repeat_units(a_type_ptr type) {
  type = skip_typerefs(type);
  if (type->kind == (a_type_kind)tk_array) {
    unsigned long long n =
        (unsigned long long)type->variant.array.variant.number_of_elements;
    return n * type_repeat_units(type->variant.array.element_type);
  }
  return 1;
}

// One top-level initializer element. `repeat` is nonzero when `con` is
// repeated over that many units of the element (a partial
// multi-dimensional repeat spilled from a ck_init_repeat).
struct InitSlot {
  a_constant_ptr con = NULL;
  unsigned long long repeat = 0;
};

void build_array_slots(a_constant_ptr first, a_type_ptr elem_ty,
                       unsigned long long n, std::vector<InitSlot> *out) {
  out->assign((size_t)n, InitSlot());
  unsigned long long cursor = 0;
  for (a_constant_ptr elem = first; elem != NULL;) {
    if (elem->kind == (a_constant_repr_kind)ck_designator) {
      if (elem->variant.designator.is_generic ||
          elem->variant.designator.is_field_designator) {
        unsupported("non-array designator in an array initializer");
      }
      unsigned long long idx =
          (unsigned long long)elem->variant.designator.variant.array_element;
      a_constant_ptr value = elem->next;
      if (idx < n) {
        (*out)[(size_t)idx].con = value;
        (*out)[(size_t)idx].repeat = 0;
      }
      cursor = idx + 1;
      elem = value != NULL ? value->next : NULL;
      continue;
    }
    if (elem->kind == (a_constant_repr_kind)ck_init_repeat) {
      if (elem->variant.init_repeat.multidimensional_aggr_tail_not_repeated) {
        unsupported("GNU range designator in a multi-dimensional initializer");
      }
      a_constant_ptr rep = elem->variant.init_repeat.constant;
      unsigned long long count =
          (unsigned long long)elem->variant.init_repeat.count;
      if (constant_fully_initializes_type(rep, elem_ty)) {
        while (count > 0 && cursor < n) {
          (*out)[(size_t)cursor].con = rep;
          cursor++;
          count--;
        }
      } else {
        unsigned long long units = type_repeat_units(elem_ty);
        unsigned long long remaining = count;
        while (remaining > 0 && cursor < n) {
          unsigned long long sub = remaining < units ? remaining : units;
          (*out)[(size_t)cursor].con = rep;
          (*out)[(size_t)cursor].repeat = sub;
          remaining -= sub;
          cursor++;
        }
      }
      elem = elem->next;
      continue;
    }
    if (cursor < n) (*out)[(size_t)cursor].con = elem;
    cursor++;
    elem = elem->next;
  }
}

void struct_field_order(a_type_ptr type, std::vector<a_field_ptr> *fields) {
  for (a_field_ptr f = type->variant.class_struct_union.field_list; f != NULL;
       f = f->next) {
    fields->push_back(f);
  }
}

void build_struct_slots(a_constant_ptr first, a_type_ptr type,
                        const std::vector<a_field_ptr> &fields,
                        std::vector<InitSlot> *out) {
  out->assign(fields.size(), InitSlot());
  size_t cursor = 0;
  for (a_constant_ptr elem = first; elem != NULL;) {
    if (elem->kind == (a_constant_repr_kind)ck_designator) {
      if (elem->variant.designator.is_generic ||
          !elem->variant.designator.is_field_designator) {
        unsupported("generic designator in a struct initializer");
      }
      a_field_ptr target = elem->variant.designator.variant.field;
      a_constant_ptr value = elem->next;
      size_t idx = 0;
      for (; idx < fields.size(); idx++) {
        if (fields[idx] == target) break;
      }
      if (idx >= fields.size()) {
        unsupported("designated field is not in the aggregate type");
      }
      (*out)[idx].con = value;
      cursor = idx + 1;
      elem = value != NULL ? value->next : NULL;
      continue;
    }
    if (elem->kind == (a_constant_repr_kind)ck_init_repeat) {
      unsupported("repeat aggregate initializer for a struct");
    }
    if (cursor < fields.size()) (*out)[cursor].con = elem;
    cursor++;
    elem = elem->next;
  }
}

std::string vector_const_text(a_constant_ptr con, a_type_ptr type) {
  a_type_ptr elem = skip_typerefs(type->variant.vector.element_type);
  unsigned long long elem_size = (unsigned long long)elem->size;
  unsigned long long lanes = (unsigned long long)type->size / elem_size;
  std::vector<unsigned char> image((size_t)type->size, 0);
  a_constant_ptr c = con;
  if (con != NULL && con->kind == (a_constant_repr_kind)ck_aggregate) {
    c = con->variant.aggregate.first_constant;
  }
  for (unsigned long long i = 0; i < lanes && c != NULL; i++, c = c->next) {
    if (c->kind == (a_constant_repr_kind)ck_designator ||
        c->kind == (a_constant_repr_kind)ck_init_repeat) {
      unsupported("designated/repeat vector initializer");
    }
    unsigned long long base = i * elem_size;
    if (c->kind == (a_constant_repr_kind)ck_integer) {
      unsigned long long v = int_const_text_value(c);
      for (unsigned long long b = 0; b < elem_size; b++) {
        image[(size_t)(base + b)] = (unsigned char)(v >> (b * 8));
      }
    } else if (c->kind == (a_constant_repr_kind)ck_float) {
      a_float_kind fk = skip_typerefs(c->type)->variant.float_kind;
      Bits128 bits = 0;
      std::memcpy(&bits, c->variant.float_value.bytes,
                  (size_t)float_kind_bytes(fk));
      for (unsigned long long b = 0; b < elem_size; b++) {
        image[(size_t)(base + b)] = (unsigned char)low64(bits >> (b * 8));
      }
    } else {
      unsupported_f("vector element constant kind %d", (int)c->kind);
    }
  }
  static const char hex[] = "0123456789abcdef";
  std::string out = "bytes<";
  for (unsigned char byte : image) {
    out.push_back(hex[byte >> 4]);
    out.push_back(hex[byte & 0xf]);
  }
  out += ">";
  return out;
}

std::string const_init_for_type(a_constant_ptr con, a_type_ptr type);
std::string repeated_init_text(a_constant_ptr con, a_type_ptr type,
                               unsigned long long count);

// One initializer for a union: zero up to the chosen member and stop
// there (members overlap, so later entries must not be written).
std::string union_const_text(a_constant_ptr first, a_type_ptr type) {
  std::vector<a_field_ptr> fields;
  struct_field_order(type, &fields);
  if (fields.empty()) return "zeroinit";
  a_field_ptr target = fields[0];
  a_constant_ptr value = NULL;
  if (first != NULL) {
    if (first->kind == (a_constant_repr_kind)ck_designator) {
      if (first->variant.designator.is_generic ||
          !first->variant.designator.is_field_designator) {
        unsupported("generic designator in a union initializer");
      }
      target = first->variant.designator.variant.field;
      value = first->next;
    } else {
      value = first;
    }
  }
  size_t idx = 0;
  for (; idx < fields.size(); idx++) {
    if (fields[idx] == target) break;
  }
  if (idx >= fields.size()) {
    unsupported("designated field is not in the aggregate type");
  }
  std::string s = "[";
  for (size_t i = 0; i <= idx; i++) {
    if (i > 0) s += ", ";
    if (i < idx || value == NULL) {
      s += "zeroinit";
    } else {
      s += const_init_for_type(value, target->type);
    }
  }
  s += "]";
  return s;
}

// Dense aggregate init: one element per array element / struct field
// (bit-field runs collapse into their storage unit, matching ty_name),
// `zeroinit` for elements the constant does not cover.
std::string aggregate_list_text(a_constant_ptr first, a_type_ptr type) {
  type = skip_typerefs(type);
  std::string s = "[";
  if (type->kind == (a_type_kind)tk_array) {
    a_type_ptr elem_ty = type->variant.array.element_type;
    unsigned long long count =
        (unsigned long long)type->variant.array.variant.number_of_elements;
    std::vector<InitSlot> slots;
    build_array_slots(first, elem_ty, count, &slots);
    for (unsigned long long i = 0; i < count; i++) {
      if (i > 0) s += ", ";
      const InitSlot &slot = slots[(size_t)i];
      if (slot.con == NULL) {
        s += "zeroinit";
      } else if (slot.repeat != 0) {
        s += repeated_init_text(slot.con, elem_ty, slot.repeat);
      } else {
        s += const_init_for_type(slot.con, elem_ty);
      }
    }
  } else if (type->kind == (a_type_kind)tk_union) {
    return union_const_text(first, type);
  } else {
    std::vector<a_field_ptr> fields;
    struct_field_order(type, &fields);
    std::vector<InitSlot> slots;
    build_struct_slots(first, type, fields, &slots);
    unsigned long long elem_idx = 0;
    bool first_elem = true;
    for (a_field_ptr f = type->variant.class_struct_union.field_list;
         f != NULL;) {
      if (!first_elem) s += ", ";
      first_elem = false;
      if (f->is_bit_field) {
        BitFieldUnit unit;
        bit_field_unit(&f, &unit);
        Bits128 merged = 0;
        for (a_field_ptr m = unit.run_begin; m != unit.run_end;
             m = m->next, elem_idx++) {
          a_constant_ptr c = elem_idx < slots.size()
                                 ? slots[(size_t)elem_idx].con
                                 : NULL;
          if (c == NULL) continue;
          if (c->kind != (a_constant_repr_kind)ck_integer) {
            unsupported("non-integer bit-field constant initializer");
          }
          Bits128 mask = low_bits(m->bit_size);
          Bits128 value = Bits128((unsigned long long)int_const_text_value(c));
          merged |= (value & mask)
                    << ((m->offset - unit.off) * 8 + m->offset_bit_remainder);
        }
        s += std::to_string((unsigned long long)merged);
        continue;
      }
      const InitSlot &slot =
          elem_idx < slots.size() ? slots[(size_t)elem_idx] : InitSlot();
      if (slot.con == NULL) {
        s += "zeroinit";
      } else if (slot.repeat != 0) {
        s += repeated_init_text(slot.con, f->type, slot.repeat);
      } else {
        s += const_init_for_type(slot.con, f->type);
      }
      elem_idx++;
      f = f->next;
    }
  }
  s += "]";
  return s;
}

std::string repeated_init_text(a_constant_ptr con, a_type_ptr type,
                               unsigned long long count) {
  type = skip_typerefs(type);
  if (con == NULL || count == 0) return "zeroinit";
  if (type->kind != (a_type_kind)tk_array) {
    if (count != 1) {
      unsupported("repeat initializer for a non-array type");
    }
    return const_init_for_type(con, type);
  }
  if (constant_fully_initializes_type(con, type)) {
    if (count != 1) {
      unsupported("repeat of a fully initialized aggregate");
    }
    return const_init_for_type(con, type);
  }
  if (type->kind == (a_type_kind)tk_array) {
    a_type_ptr elem_ty = type->variant.array.element_type;
    unsigned long long n =
        (unsigned long long)type->variant.array.variant.number_of_elements;
    unsigned long long units = type_repeat_units(elem_ty);
    unsigned long long remaining = count;
    std::string s = "[";
    for (unsigned long long i = 0; i < n; i++) {
      if (i > 0) s += ", ";
      if (remaining == 0) {
        s += "zeroinit";
      } else {
        unsigned long long sub = remaining < units ? remaining : units;
        s += repeated_init_text(con, elem_ty, sub);
        remaining -= sub;
      }
    }
    s += "]";
    return s;
  }
  return const_init_for_type(con, type);
}

std::string const_init_for_type(a_constant_ptr con, a_type_ptr type) {
  if (con == NULL) return "zeroinit";
  if (con->kind == (a_constant_repr_kind)ck_template_param &&
      con->variant.template_param.kind ==
          (a_template_param_constant_kind)tpck_dependent_constant) {
    return const_init_for_type(con->variant.template_param.variant.constant,
                               type);
  }
  if (type == NULL) type = con->type;
  if (type == NULL) unsupported("constant initializer without a type");
  type = skip_typerefs(type);
  if (con->kind == (a_constant_repr_kind)ck_string &&
      type->kind == (a_type_kind)tk_array) {
    unsigned long long size = (unsigned long long)type->size;
    std::vector<unsigned char> image((size_t)size, 0);
    unsigned long long n = (unsigned long long)con->variant.string.length;
    if (n > size) n = size;
    std::memcpy(image.data(), con->variant.string.value, (size_t)n);
    static const char hex[] = "0123456789abcdef";
    std::string out = "bytes<";
    for (unsigned char byte : image) {
      out.push_back(hex[byte >> 4]);
      out.push_back(hex[byte & 0xf]);
    }
    out += ">";
    return out;
  }
  if (type->kind == (a_type_kind)tk_vector) {
    if (con->kind == (a_constant_repr_kind)ck_aggregate ||
        con->kind == (a_constant_repr_kind)ck_integer ||
        con->kind == (a_constant_repr_kind)ck_float) {
      return vector_const_text(con, type);
    }
    unsupported_f("vector constant kind %d in static initializer",
                  (int)con->kind);
  }
  if (con->kind == (a_constant_repr_kind)ck_init_repeat) {
    if (con->variant.init_repeat.multidimensional_aggr_tail_not_repeated) {
      unsupported("GNU range designator in a multi-dimensional initializer");
    }
    return repeated_init_text(con->variant.init_repeat.constant, type,
                              (unsigned long long)con->variant.init_repeat.count);
  }
  if (con->kind == (a_constant_repr_kind)ck_designator) {
    return aggregate_list_text(con, type);
  }
  if (con->kind == (a_constant_repr_kind)ck_aggregate) {
    return aggregate_list_text(con->variant.aggregate.first_constant, type);
  }
  return const_init_text(con);
}

std::string string_global_name(a_constant_ptr con);
std::string global_name_for_variable(a_variable_ptr var);
std::string routine_symbol_name(a_routine_ptr rout);

std::string address_const_text(a_constant_ptr con) {
  // Relocation initializer: `reloc @sym` optionally followed by a byte
  // offset, `+<n>`, with no intervening whitespace (see
  // docs/edg-mir-backend.md "Format amendments").
  std::string sym;
  if (con->variant.address.kind == (an_address_base_kind)abk_variable) {
    a_variable_ptr var = con->variant.address.variant.variable;
    sym = "@" + global_name_for_variable(var);
  } else if (con->variant.address.kind == (an_address_base_kind)abk_routine) {
    sym = "@" + routine_symbol_name(con->variant.address.variant.routine);
  } else if (con->variant.address.kind == (an_address_base_kind)abk_constant) {
    a_constant_ptr inner = con->variant.address.variant.constant;
    if (inner->kind != (a_constant_repr_kind)ck_string) {
      unsupported("address-of-nonstring constant initializer");
    }
    sym = "@" + string_global_name(inner);
  } else {
    unsupported_f("address constant kind %d in static initializer",
                  (int)con->variant.address.kind);
  }
  if (con->variant.address.offset != 0) {
    sym += "+" + std::to_string((unsigned long long)con->variant.address.offset);
  }
  return "reloc " + sym;
}

std::string const_init_text(a_constant_ptr con) {
  switch (con->kind) {
    case ck_integer:
      // A zero integer cast to a pointer type is a null pointer
      // (make_zero_of_proper_type); any other value is an absolute
      // address and keeps its integer value.
      if (skip_typerefs(con->type)->kind == (a_type_kind)tk_pointer &&
          int_const_text_value(con) == 0) {
        return "null";
      }
      return int_const_text(con);
    case ck_float:
      return float_const_text(con);
    case ck_string:
      return string_const_text(con);
    case ck_aggregate:
      return aggregate_list_text(con->variant.aggregate.first_constant,
                                 con->type);
    case ck_init_repeat:
    case ck_designator:
      return const_init_for_type(con, con->type);
    case ck_template_param:
      if (con->variant.template_param.kind ==
          (a_template_param_constant_kind)tpck_dependent_constant) {
        return const_init_for_type(con, con->type);
      }
      unsupported("template parameter constant in static initializer");
    case ck_address:
      return address_const_text(con);
    default:
      unsupported_f("constant kind %d in static initializer", (int)con->kind);
  }
}

} // namespace

BEGIN_EDG_NAMESPACE

namespace {

FILE *f_out = NULL;

// A memory-backed stream for buffering one function body, which the
// emitter must hold until it knows whether an `invoke` (and therefore a
// personality) was emitted. `open_memstream` is POSIX; Windows (MSVC or
// mingw) gets the same interface backed by a temporary file.
#if defined(_MSC_VER) || defined(_WIN32)
#define GLCC_BODY_BUFFER_TMPFILE 1
#else
#define GLCC_BODY_BUFFER_TMPFILE 0
#endif
class BodyBuffer {
 public:
  FILE *open() {
#if GLCC_BODY_BUFFER_TMPFILE
    spill = std::tmpfile();
    f = spill;
#else
    f = ::open_memstream(&data, &size);
#endif
    return f;
  }

  void close() {
#if GLCC_BODY_BUFFER_TMPFILE
    if (spill != NULL) {
      std::fflush(spill);
      std::fseek(spill, 0, SEEK_END);
      long n = std::ftell(spill);
      std::fseek(spill, 0, SEEK_SET);
      size = n > 0 ? (size_t)n : 0;
      if (size != 0) {
        data = (char *)std::malloc(size + 1);
        if (data == NULL || std::fread(data, 1, size, spill) != size) {
          size = 0;
        }
      }
      std::fclose(spill);
      spill = NULL;
    }
#else
    if (f != NULL) std::fclose(f);
#endif
    f = NULL;
  }

  ~BodyBuffer() { std::free(data); }

  FILE *f = NULL;
  char *data = NULL;
  size_t size = 0;

 private:
#if GLCC_BODY_BUFFER_TMPFILE
  FILE *spill = NULL;
#endif
};

int anon_counter = 0;
// Entity being emitted, for diagnostics that lack a source position.
// String literal constants referenced from function bodies, mapped to
// synthesized global names. Collected in a pre-pass so the `.global`
// lines precede the bodies that reference them.
std::map<a_constant_ptr, std::string> string_globals;
std::vector<std::string> pending_string_lines;
// Module items discovered while emitting function bodies (unnamed
// static temporaries), flushed at end of file.
std::vector<std::string> pending_module_lines;
// Global names already declared (.global/.dataextern), so lazily
// registered temporaries do not collide with the module walk.
std::map<std::string, bool> declared_globals;
// Routine symbols already given a .extern interface: libstdc++ headers
// declare the same function through several IL routine entries
// (re-declarations, overloads across headers), and the MIR parser
// rejects a duplicate .extern.
std::map<std::string, bool> emitted_extern_syms;
// Names for unnamed static-storage variables, per IL entry: every
// reference to the same variable must name the same object.
std::map<a_variable_ptr, std::string> var_global_names;
// Names for unnamed routines, per IL entry (compiler-generated helpers
// that EDG did not need to mangle).
std::map<a_routine_ptr, std::string> routine_global_names;

std::string next_anon_name(const char *prefix) {
  return std::string(prefix) + std::to_string(++anon_counter);
}

// The module symbol for a variable with static storage duration:
// source name when the front end gave one, otherwise a stable
// synthesized name (compiler-generated temporaries, including those
// promoted from function scope to the file scope).
std::string global_name_for_variable(a_variable_ptr var) {
  if (var->source_corresp.name != NULL &&
      var->source_corresp.name[0] != '\0') {
    return std::string(var->source_corresp.name);
  }
  auto it = var_global_names.find(var);
  if (it != var_global_names.end()) return it->second;
  std::string name = next_anon_name(".temp.");
  var_global_names.emplace(var, name);
  return name;
}

std::string global_name_for_routine(a_routine_ptr rout) {
  if (rout->source_corresp.name != NULL &&
      rout->source_corresp.name[0] != '\0') {
    return std::string(rout->source_corresp.name);
  }
  auto it = routine_global_names.find(rout);
  if (it != routine_global_names.end()) return it->second;
  std::string name = next_anon_name(".temp.func.");
  routine_global_names.emplace(rout, name);
  return name;
}

// EDG splits thread-local storage over two IL channels: is_thread_local
// for the `thread_local` keyword and DM_THREAD in decl_modifiers for GNU
// `__thread`. c_gen_be's is_thread_local_in_generated_c ORs both; do the
// same here or `__thread` objects (including variable-template
// instantiations, which EDG now marks DM_THREAD) silently share storage
// across threads.
bool var_is_thread_local(a_variable_ptr var) {
  return var->is_thread_local || (var->decl_modifiers & DM_THREAD) != 0;
}

// Linkage attributes for a data definition: internal for `static`
// storage and for the EH-lowering bookkeeping definitions (per-TU
// state that must not collide with the runtime's own copies, crtbegin's
// __dso_handle included).
std::string var_data_attrs(a_variable_ptr var, const std::string &name) {
  std::string attrs;
  if (var->storage_class == (a_storage_class)sc_static ||
      name == "__curr_eh_stack_entry" || name == "__eh_curr_region" ||
      name == "__dso_handle") {
    attrs += " local";
  }
  if (var_is_thread_local(var)) attrs += " tls";
  // Vague-linkage entities (vtables, typeinfo, inline static data) are
  // emitted in every TU that needs them and must be link-once.
  if (var->comdat_group != NULL) attrs += " weak";
  // `alignment_of_variable` prefers the variable's own `aligned`
  // attribute and otherwise reports the type's alignment. The type
  // alignment matters: mingw's jmp_buf is 16-byte aligned, and a
  // misaligned buffer makes _setjmp's SSE stores fault.
  a_targ_alignment align = alignment_of_variable(var);
  if (align > 1) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), " align=%llu",
                  (unsigned long long)align);
    attrs += buf;
  }
  return attrs;
}

// Compiler builtins the back end models itself (never a symbol). The
// clz/ctz family is prefix-matched: suffixes g/l/ll pick the generic
// or long variants, all modeled the same way.
// libstdc++'s <cmath> forwards std::isnan & co. to these builtins; they
// are lowered to glibc's per-width classification entry points.
std::string fp_class_base(const std::string &name) {
  static const char *const bases[] = {
      "__builtin_isnan", "__builtin_isinf", "__builtin_isinf_sign",
      "__builtin_isfinite", "__builtin_isnormal", "__builtin_signbit",
      "__builtin_fpclassify", NULL};
  for (unsigned i = 0; bases[i] != NULL; i++) {
    std::string base = bases[i];
    if (name == base || name == base + "f" || name == base + "l") {
      return base;
    }
  }
  return std::string();
}

bool fp_class_builtin(const std::string &name) {
  return !fp_class_base(name).empty();
}

bool builtin_intercepted(const std::string &name) {
  if (name == "__builtin_is_constant_evaluated" ||
      name == "__builtin_expect" || name == "__builtin_unreachable" ||
      name == "__builtin_constant_p" || name == "__builtin_launder" ||
      name == "__builtin_assume_aligned" || name == "__builtin_trap") {
    return true;
  }
  return name.rfind("__builtin_clz", 0) == 0 ||
         name.rfind("__builtin_ctz", 0) == 0;
}

// The external symbol for a routine: known __builtin_X libc wrappers
// map to X itself (the compiler does not provide definitions).
std::string routine_symbol_name(a_routine_ptr rout) {
  // An asm label overrides the language linkage name (`strchr` overloads
  // in glibc's string.h are declared __asm("strchr") under extern "C++").
  if (has_gnu_routine_supp(rout) && gnu_routine_supp(rout)->asm_name != NULL) {
    return std::string(gnu_routine_supp(rout)->asm_name);
  }
  std::string name = global_name_for_routine(rout);
  static const char *const libc_builtins[] = {
      "strlen", "memcpy", "memmove", "memset", "memcmp", "memchr",
      "strchr", "strrchr", "strcmp", "strncmp", "strcpy", "strncpy",
      "strcat", "strncat", "strstr", "abort",  "exit",
      // stdio (GCC maps the __builtin_ forms straight to the libc
      // functions); libm math, all f/l suffix families.
      "printf", "fprintf", "sprintf", "snprintf", "vprintf", "puts",
      "putchar", "putc", "fputs", "fwrite", "fabs", "fabsf", "fabsl",
      "sqrt", "sqrtf", "sqrtl", "sin", "sinf", "cos", "cosf", "tan",
      "tanf", "asin", "asinf", "acos", "acosf", "atan", "atanf",
      "atan2", "atan2f", "exp", "expf", "log", "logf", "log2",
      "log2f", "log10", "log10f", "pow", "powf", "fmod", "fmodf",
      "floor", "floorf", "ceil", "ceilf", "round", "roundf", "trunc",
      "truncf", "copysign", "copysignf", "copysignl", "fmin", "fminf",
      "fmodl",
      "fmax", "fmaxf", "hypot", "hypotf", "sinh", "sinhf", "cosh",
      "coshf", "tanh", "tanhf",
      // Complex libm: libstdc++'s <complex> forwards to the
      // __builtin_c* forms (fftbench needs __builtin_cexp).
      "cexp", "cexpf", "cexpl", "csqrt", "csqrtf", "csqrtl", "cpow",
      "cpowf", "cpowl", "clog", "clogf", "clogl", "ccos", "ccosf",
      "ccosl", "csin", "csinf", "csinl", "ccosh", "ccoshf", "ccoshl",
      "csinh", "csinhf", "csinhl", "ctanh", "ctanhf", "ctanhl",
      "cacos", "cacosf", "cacosl", "casin", "casinf", "casinl",
      "catan", "catanf", "catanl", "cacosh", "cacoshf", "cacoshl",
      "catanh", "catanhf", "catanhl", "carg", "cargf", "cargl",
      "abs", "labs", "llabs", "malloc", "calloc", "realloc", "free", NULL};
  if (name.rfind("__builtin_", 0) == 0) {
    std::string rest = name.substr(10);
    for (unsigned i = 0; libc_builtins[i] != NULL; i++) {
      if (rest == libc_builtins[i]) {
        return rest;
      }
    }
  }
  return name;
}

// A routine with a definition in this TU: normally function_def_number
// is set, but thread_local init alias routines (_ZTH<n>) have no IL body
// and are defined by emit_tls_init_alias_routine when the variable is
// defined here (storage class other than sc_extern).
bool routine_defined_here(a_routine_ptr rout) {
  return rout->function_def_number != NULL_function_def_number ||
         (rout->is_tls_init_alias &&
          rout->storage_class != (a_storage_class)sc_extern);
}

// Number of named parameters of a routine (prototype list, no ellipsis).
int routine_named_params(a_routine_ptr rout) {
  a_type_ptr type = skip_typerefs(rout->type);
  a_routine_type_supplement_ptr extra = type->variant.routine.extra_info;
  int n = 0;
  if (extra != NULL && extra->prototyped) {
    for (a_param_type_ptr p = extra->param_type_list; p != NULL; p = p->next) {
      ++n;
    }
  }
  return n;
}

// The routine entry with `symbol`, if the TU has one.
a_routine_ptr find_routine_symbol(const std::string &symbol) {
  if (routines_by_symbol.empty() && primary_scope != NULL) {
    for (a_routine_ptr r = primary_scope->routines; r != NULL; r = r->next) {
      if (r->source_corresp.name == NULL) continue;
      routines_by_symbol.emplace(routine_symbol_name(r), r);
    }
  }
  auto it = routines_by_symbol.find(symbol);
  return it == routines_by_symbol.end() ? NULL : it->second;
}

// A complete-object destruction that EDG lowered to the subobject
// destructor (D2) with the hidden VTT parameter omitted. That entry
// dereferences the VTT it is given, so a null/missing argument is not
// valid; the complete destructor (D1) takes just `this`, fetches the
// VTT from the class's VTT table, and destroys the same object (and its
// virtual bases). Returns D1 for such a call, NULL to keep the callee.
a_routine_ptr complete_destructor_for(a_routine_ptr rout, int nargs) {
  if (rout->special_kind != (a_special_function_kind)sfk_destructor) {
    return NULL;
  }
  if (routine_named_params(rout) <= nargs) {
    return NULL;
  }
  std::string sym = routine_symbol_name(rout);
  static const std::string subobject_suffix = "D2Ev";
  if (sym.size() < subobject_suffix.size() ||
      sym.compare(sym.size() - subobject_suffix.size(),
                  subobject_suffix.size(), subobject_suffix) != 0) {
    return NULL;
  }
  a_routine_ptr complete =
      find_routine_symbol(sym.substr(0, sym.size() - subobject_suffix.size()) +
                          "D1Ev");
  if (complete == NULL || routine_named_params(complete) != nargs) {
    return NULL;
  }
  return complete;
}

// Synthesized IL type for a string-literal constant:
// `<char kind> [len]` (char, char8_t, char16_t, wchar_t, char32_t).
// The constant's own type entry may not survive the IL round trip
// (only "needed" types are written), but the byte length and character
// kind do. The returned pointer is stable for the process lifetime.
a_type_ptr string_array_il_type(a_constant_ptr con) {
  an_integer_kind elem_kind;
  unsigned elem_bytes;
  switch (con->character_kind) {
    case chk_char:
    case chk_char8_t: elem_kind = ik_char; elem_bytes = 1; break;
    case chk_char16_t:
      elem_kind = targ_char16_t_int_kind;
      elem_bytes = (unsigned)targ_sizeof_char16_t;
      break;
    // wchar_t is target-dependent (4 bytes on Linux, 2 on Windows);
    // char32_t is always uint32_t.
    case chk_wchar_t:
      elem_kind = targ_wchar_t_int_kind;
      elem_bytes = (unsigned)targ_sizeof_wchar_t;
      break;
    case chk_char32_t: elem_kind = ik_unsigned_int; elem_bytes = 4; break;
    default: unsupported("string literal character kind");
  }
  static std::map<std::pair<unsigned, unsigned long long>, a_type *> cache;
  unsigned long long len = (unsigned long long)con->variant.string.length;
  if (len % elem_bytes != 0) unsupported("mis-sized string literal");
  unsigned long long count = len / elem_bytes;
  auto key = std::make_pair(elem_bytes, count);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  a_type *pair = (a_type *)std::malloc(sizeof(a_type) * 2);
  std::memset(pair, 0, sizeof(a_type) * 2);
  pair[0].kind = (a_type_kind)tk_integer;
  pair[0].variant.integer.int_kind = elem_kind;
  pair[0].size = (a_targ_size_t)elem_bytes;
  pair[0].alignment = (a_targ_size_t)elem_bytes;
  pair[1].kind = (a_type_kind)tk_array;
  pair[1].variant.array.element_type = &pair[0];
  pair[1].variant.array.variant.number_of_elements =
      (a_targ_size_t)count;
  pair[1].size = (a_targ_size_t)len;
  pair[1].alignment = (a_targ_size_t)elem_bytes;
  cache.emplace(key, &pair[1]);
  return &pair[1];
}

// The (registered) global name for a string-literal constant; also
// schedules its .global line. Shared by function-body slots and
// static-initializer relocations.
std::string string_global_name(a_constant_ptr con) {
  auto it = string_globals.find(con);
  if (it != string_globals.end()) return it->second;
  std::string name = next_anon_name(".str.");
  string_globals.emplace(con, name);
  // Literal pools are per-TU (every TU carries its own), like GCC's
  // .rodata objects: without `local` two TUs collide at link time.
  pending_string_lines.push_back(".global @" + name + " local const ty=" +
                                 ty_name(string_array_il_type(con)) +
                                 " init=" + string_const_text(con));
  return name;
}

// ---------------------------------------------------------------------------
// Function body emitter
// ---------------------------------------------------------------------------

a_type_ptr static_float_il_type(a_float_kind kind) {
  // One process-lifetime type per EDG float kind (including the
  // `_Float16`/`__fp16`/`std::float16_t` spellings).
  struct Entry {
    a_float_kind kind;
    a_type ty;
  };
  static Entry entries[16] = {};
  static unsigned count = 0;
  for (unsigned i = 0; i < count; i++) {
    if (entries[i].kind == kind) return &entries[i].ty;
  }
  a_type t;
  std::memset(&t, 0, sizeof(t));
  t.kind = (a_type_kind)tk_float;
  t.variant.float_kind = kind;
  entries[count].kind = kind;
  entries[count].ty = t;
  return &entries[count++].ty;
}

// Process-lifetime synthesized pointer type for an IL pointee: address
// values carry ptr(T) so later ptr->int arithmetic types correctly.
// Keyed by the IL pointee entry, which lives in the (permanent) IL
// regions.
a_type_ptr synth_ptr_il_type(a_type_ptr pointee) {
  static std::map<a_type_ptr, a_type *> cache;
  auto it = cache.find(pointee);
  if (it != cache.end()) return it->second;
  a_type *t = (a_type *)std::malloc(sizeof(a_type));
  std::memset(t, 0, sizeof(a_type));
  t->kind = (a_type_kind)tk_pointer;
  t->variant.pointer.type = pointee;
  cache.emplace(pointee, t);
  return t;
}

a_type_ptr static_void_type();
void emit_routine_sig(a_routine_ptr rout, std::string *out);

static a_type_ptr void_ptr_il_type() {
  return synth_ptr_il_type(static_void_type());
}

struct Val {
  int n = -1; // %n; unused when is_const.
  a_type_ptr ty = NULL;
  // Constants ride inline as operands (the MIR text format has no
  // constant instructions); they carry their payload until printed.
  enum ConstKind { NotConst, IntC, FloatC, MiscC } const_kind = NotConst;
  long long int_val = 0;
  Bits128 float_bits = 0;
  const char *misc = NULL; // "undef" / "zeroinit" / "null"
};

bool bitfield_is_signed(a_field_ptr field) {
  return field->bit_field_is_signed != 0;
}

std::string asm_quote(const std::string &text) {
  std::string out = "\"";
  static const char hex[] = "0123456789abcdef";
  for (unsigned char ch : text) {
    switch (ch) {
      case '\\': out += "\\\\"; break;
      case '"': out += "\\\""; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      case '\0': out += "\\0"; break;
      default:
        if (ch < 0x20 || ch >= 0x7f) {
          out += "\\x";
          out.push_back(hex[ch >> 4]);
          out.push_back(hex[ch & 0xf]);
        } else {
          out.push_back((char)ch);
        }
    }
  }
  out += '"';
  return out;
}

std::string asm_template_text(a_constant_ptr con) {
  if (con == NULL || con->kind != (a_constant_repr_kind)ck_string) {
    unsupported("asm template is not a string constant");
  }
  a_targ_size_t len = con->variant.string.length;
  if (len > 0 && con->variant.string.value[len - 1] == '\0') len--;
  std::string text;
  text.reserve((size_t)len);
  for (a_targ_size_t i = 0; i < len; i++) {
    text.push_back((char)con->variant.string.value[i]);
  }
  return text;
}

std::string asm_operand_constraint_text(an_asm_operand_ptr op) {
  std::string text;
  if (op->modifiers == (an_asm_operand_modifier)aom_output) text += '=';
  else if (op->modifiers == (an_asm_operand_modifier)aom_modify) text += '+';
  for (an_asm_operand_constraint_ptr c = op->constraints; c != NULL;
       c = c->next) {
    if (c->kind == (an_asm_operand_constraint_kind)aoc_end_of_constraint) {
      text += ',';
      continue;
    }
    if (c->kind == (an_asm_operand_constraint_kind)aoc_invalid) continue;
    char letter = asm_operand_constraint_letters[(int)c->kind];
    if (letter != '\0') text += letter;
  }
  return text;
}

std::string asm_normalize_constraint(const std::string &text,
                                     bool aggregate_operand) {
  std::string prefix;
  std::string body = text;
  while (!body.empty() &&
         (body[0] == '=' || body[0] == '+' || body[0] == '&')) {
    prefix += body[0];
    body.erase(0, 1);
  }
  std::vector<std::string> alternatives;
  std::string cur;
  for (char ch : body) {
    if (ch == ',') {
      if (!cur.empty()) alternatives.push_back(cur);
      cur.clear();
    } else {
      cur += ch;
    }
  }
  if (!cur.empty()) alternatives.push_back(cur);
  if (alternatives.empty()) return text;
  std::string chosen = alternatives[0];
  if (aggregate_operand) {
    std::string memory;
    for (const std::string &alt : alternatives) {
      std::string filtered;
      for (char ch : alt) {
        if (ch == 'm' || ch == 'o' || ch == 'V' || ch == 'p') {
          filtered += ch;
        }
      }
      if (!filtered.empty()) {
        memory = filtered;
        break;
      }
    }
    if (memory.empty()) {
      unsupported("aggregate asm operand without a memory constraint");
    }
    chosen = memory;
  }
  return prefix + chosen;
}

const char *asm_clobber_name(a_named_register reg) {
#if GNU_X86_ASM_EXTENSIONS_ALLOWED
  if (reg == (a_named_register)anr_flags) return "cc";
#endif
  if (reg == (a_named_register)anr_memory) return "memory";
  if (reg == (a_named_register)anr_invalid) return NULL;
  return named_register_names[(int)reg];
}

struct FuncEmitter {
  int next_value = 0;
  int next_block = 1; // b0 is the entry block.
  int cur_block = 0;
  bool terminated = false;
  std::vector<a_variable_ptr> params;
  std::map<a_variable_ptr, int> slots;         // variable -> alloca value id
  std::map<a_label_ptr, int> label_blocks;     // label -> block id
  // Block parameters, declared on the label line: (block, pos) ->
  // (value id, type text).
  std::map<std::pair<int, int>, std::pair<int, std::string>> block_params;
  std::map<a_dynamic_init_ptr, bool> inits_done_at_decl;
  std::map<a_statement_ptr, int> case_blocks; // stmk_switch_case -> block
  // Block statements whose locals were already declared (a switch body
  // declares its locals before the switch so they dominate the cases).
  std::map<a_statement_ptr, bool> block_locals_declared;
  // Local static variable init entries reachable from the scopes
  // visited so far: a variable with init_kind initk_function_local
  // keeps its initializer in one of these (the variable itself lives
  // in the file-scope region, the initializer in a function-scope
  // region).
  std::map<a_variable_ptr, a_local_static_variable_init_ptr> local_static_inits;
  // Local static variables whose constant initializer has been applied.
  std::map<a_variable_ptr, bool> flocal_inits_done;
  // In-progress GNU statement expressions: the slot receiving the
  // result and whether that slot holds an address (statement
  // expressions used as glvalues) or the value itself.
  struct StmtExprCtx {
    Val slot;
    bool want_place;
  };
  std::vector<StmtExprCtx> stmt_expr_ctx;

  // ---- exception handling ------------------------------------------------

  // One catch clause of a try block, resolved to its landing-pad block
  // and the function-wide type-table selector.
  struct CatchClause {
    a_handler_ptr handler = NULL;
    std::string typeinfo; // empty for catch(...)
    int selector = 0;     // 1-based type-table index; 0 for catchall
    int block = -1;
    // Handler blocks take the exception pair as params so a nested
    // landing pad can hand its own payload to an enclosing handler.
    int exn_param = -1;
    int sel_param = -1;
  };
  // A try statement currently being emitted. The landing pad dispatches
  // catches of this scope first, then those of enclosing scopes, so a
  // throw in a nested try can still reach an outer handler in the same
  // function.
  struct EhScope {
    a_try_supplement_ptr trysup = NULL;
    int lpad = -1;
    int end = -1;
    int exn = -1;
    int sel = -1;
    std::vector<CatchClause> catches;
    int catchall_block = -1;
    // Active lifetime-scope and cleanup-attribute depths when the
    // guarded statement started: unwinding to a handler in this try
    // destroys everything above them.
    size_t lifetime_base = 0;
    size_t cleanup_base = 0;
    // For `leck_internal_try`: the expression to run on the unwind path
    // (freeing `new` storage, etc.) before resuming.
    an_expr_node_ptr cleanup_expr = NULL;
  };
  std::vector<EhScope *> eh_scopes; // innermost last
  // Object-lifetime scopes of the blocks currently being emitted,
  // outermost first. Destruction lists are per lifetime and ordered
  // last-created-first.
  struct LifetimeScope {
    an_object_lifetime_ptr lifetime = NULL;
  };
  std::vector<LifetimeScope *> lifetime_scopes;
  // Dynamic-initialization entries whose construction has been emitted
  // at this point in the walk; only those may be destroyed on unwind.
  std::map<a_dynamic_init_ptr, bool> constructed;
  // Destructor epilogue entries come from the constructor-init list and
  // carry no IL location; resolve them against `this` plus the member or
  // non-virtual base offset.
  struct CtorCleanupLoc {
    unsigned long long offset = 0;
    a_type_ptr type = NULL;
    bool is_virtual = false;
  };
  std::map<a_dynamic_init_ptr, CtorCleanupLoc> ctor_cleanup_locs;
  bool destruction_has_location(a_dynamic_init_ptr dip);
  // Runtime VLA extents: per a_vla_dimension and per VLA array type.
  std::map<a_vla_dimension_ptr, Val> vla_dimension_values;
  std::map<a_type_ptr, Val> vla_type_extents;
  bool vla_type_byte_size(a_type_ptr type, Val *bytes);
  // GNU `__attribute__((cleanup(fn)))` variables currently in scope.
  struct CleanupAttr {
    a_variable_ptr var = NULL;
    a_routine_ptr routine = NULL;
    a_statement_ptr block = NULL;
  };
  std::vector<CleanupAttr> active_cleanup_attrs;
  std::map<a_label_ptr, size_t> label_cleanup_depth;
  void scan_label_cleanup_depths(a_statement_ptr stmt, size_t depth);
  void push_block_cleanup_attrs(a_scope_ptr scope, a_statement_ptr block);
  void emit_cleanup_call(a_variable_ptr var);
  void emit_block_cleanup_attrs(a_statement_ptr block);
  void emit_inline_asm_stmt(an_asm_entry_ptr entry);
  void emit_cleanup_attrs_from(size_t base);
  void pop_block_cleanup_attrs(a_statement_ptr block);
  void emit_destruction_call(Val addr, a_routine_ptr dtor);
  void emit_destruction_region(Val base, a_type_ptr type, a_routine_ptr dtor,
                               unsigned long long offset);
  // The front end's cleanup-state chain at the current point, in
  // destruction order (most recently constructed first).
  std::vector<a_dynamic_init_ptr> active_destructions;
  // Function-wide catch type table: typeinfo symbol spelling per
  // selector (empty entry = catch-all slot). The first landing pad of a
  // function spells the full list; later pads use `.lpad [cleanup]` so
  // the LSDA/type table sees each catch once. Dispatch code still only
  // routes to handlers active at the invoking site.
  std::vector<std::string> eh_type_order;
  std::map<std::string, int> eh_type_selector;
  int eh_catchall_selector = 0;
  int canonical_lpad = -1;
  bool saw_try = false;
  // Set when the body actually emitted an invoke: the personality
  // attribute is decided after the body walk.
  bool emitted_invoke = false;
  // Values for leck_caught_object_address / leck_thrown_object_address.
  Val caught_object;
  bool in_catch = false;
  Val thrown_object;
  bool in_throw = false;
  // Head of the `__builtin_alloca` block list (a slot holding the last
  // malloc'd block, whose first word links the previous one). Draining
  // it at each return frees the temporaries `alloca` hands out.
  Val alloca_head;
  // Calls emitted by the EH runtime itself (__cxa_throw, begin/end
  // catch) must not turn into invokes.
  int invoke_suppress = 0;
  // `.lpad [...]` suffix per block label.
  std::map<int, std::string> block_lpad_suffix;

  a_scope_ptr func_scope = NULL;
  a_routine_ptr func_rout = NULL;

  // ---- plumbing -------------------------------------------------------

  int new_value() { return next_value++; }

  int new_block() { return next_block++; }

  // A block parameter is allocated once; every br targeting the block
  // at that position passes the same %n, and the label line declares
  // it with its type.
  int block_param(int block, int pos, a_type_ptr ty) {
    auto key = std::make_pair(block, pos);
    auto it = block_params.find(key);
    if (it != block_params.end()) return it->second.first;
    int v = new_value();
    block_params.emplace(key, std::make_pair(v, ty_name(ty)));
    return v;
  }

  void start_block(int block) {
    if (!terminated && block != cur_block) {
      std::fprintf(f_out, "  br b%d\n", block);
    }
    bool have_params = false;
    for (auto &entry : block_params) {
      if (entry.first.first == block) have_params = true;
    }
    if (have_params) {
      std::fprintf(f_out, "b%d(", block);
      bool first = true;
      for (auto &entry : block_params) {
        if (entry.first.first != block) continue;
        if (!first) std::fprintf(f_out, ", ");
        first = false;
        std::fprintf(f_out, "%%%d:%s", entry.second.first,
                     entry.second.second.c_str());
      }
      std::fprintf(f_out, ")");
    } else {
      std::fprintf(f_out, "b%d", block);
    }
    auto suffix = block_lpad_suffix.find(block);
    if (suffix != block_lpad_suffix.end()) {
      std::fprintf(f_out, " %s", suffix->second.c_str());
    }
    std::fprintf(f_out, ":\n");
    cur_block = block;
    terminated = false;
  }

  void emit(const char *fmt, ...) {
    std::va_list ap;
    va_start(ap, fmt);
    std::fputs("  ", f_out);
    std::vfprintf(f_out, fmt, ap);
    va_end(ap);
    std::fputc('\n', f_out);
  }

  // Unreachable code after a terminator still needs somewhere to go.
  void ensure_open() {
    if (terminated) start_block(new_block());
  }

  void emit_br(int target) {
    ensure_open();
    emit("br b%d", target);
    terminated = true;
  }

  void emit_br_with(int target, int pos, int value) {
    ensure_open();
    emit("br b%d(%%%d)", target, value);
    (void)pos;
    terminated = true;
  }

  void emit_br2(int target, int a, int b) {
    ensure_open();
    emit("br b%d(%%%d, %%%d)", target, a, b);
    terminated = true;
  }

  void emit_brif(Val cond, int then_block, int then_arg, int else_block,
                 int else_arg) {
    ensure_open();
    if (cond.const_kind == Val::IntC) {
      // A constant condition never reaches the text as a brif (the
      // parser requires a value operand): branch directly.
      emit_br(cond.int_val != 0 ? then_block : else_block);
      return;
    }
    (void)then_arg;
    (void)else_arg;
    emit("brif %%%d b%d b%d", cond.n, then_block, else_block);
    terminated = true;
  }

  // ---- values ----------------------------------------------------------

  Val val(int n, a_type_ptr ty) {
    Val v;
    v.n = n;
    v.ty = ty;
    return v;
  }

  Val const_int_val(long long value, a_type_ptr ty) {
    Val v;
    v.ty = ty;
    v.const_kind = Val::IntC;
    v.int_val = value;
    return v;
  }

  Val const_misc_val(a_type_ptr ty, const char *text) {
    Val v;
    v.ty = ty;
    v.const_kind = Val::MiscC;
    v.misc = text;
    return v;
  }

  // Operand spelling: a %n reference or an inline constant.
  std::string opnd(const Val &v) {
    if (v.const_kind == Val::NotConst) return "%" + std::to_string(v.n);
    if (v.const_kind == Val::IntC) return std::to_string(v.int_val);
    if (v.const_kind == Val::MiscC) return v.misc;
    return float_bits_text(skip_typerefs(v.ty)->variant.float_kind,
                           v.float_bits);
  }

  Val inst1(const char *op, a_type_ptr ty) {
    ensure_open();
    int n = new_value();
    emit("%%%d:%s = %s", n, ty_name(ty).c_str(), op);
    return val(n, ty);
  }

  Val int_const(long long value, a_type_ptr ty) {
    return const_int_val(value, ty);
  }

  Val zero_const(a_type_ptr ty) {
    ty = skip_typerefs(ty);
    if (ty->kind == (a_type_kind)tk_float) {
      Val v;
      v.ty = ty;
      v.const_kind = Val::FloatC;
      return v; // all-zero bits = +0.0
    }
    return int_const(0, ty);
  }

  Val undef_val(a_type_ptr ty) { return const_misc_val(ty, "undef"); }

  Val float_const_bits(a_float_kind kind, Bits128 bits) {
    Val v;
    v.ty = static_float_il_type(kind);
    v.const_kind = Val::FloatC;
    v.float_bits = bits;
    return v;
  }

  long long int_const_value(a_constant_ptr con) {
    bool pointer =
        skip_typerefs(con->type)->kind == (a_type_kind)tk_pointer;
    unsigned bits = pointer ? 64 : int_bits(con->type);
    if (bits > 64) {
      unsupported_f("integer constant wider than 64 bits (%u-bit %s in %s)",
                    bits, ty_name(con->type).c_str(), current_entity.c_str());
    }
    a_host_large_integer value;
    a_boolean err;
    conv_integer_value_to_host_large_integer(
        &con->variant.integer_value,
        pointer ? (a_boolean)FALSE : il_int_signed(con->type), &value, &err);
    if (err) {
      // The stored value may be sign-extended even for an unsigned type
      // (a char constant above 0x7f when the target's plain char is
      // unsigned); the low bits are what the type width keeps.
      conv_integer_value_to_host_large_integer(
          &con->variant.integer_value, (a_boolean)TRUE, &value, &err);
    }
    if (err) {
      unsupported_f("integer constant conversion failed (type %s, size %u) while emitting %s",
                    ty_name(con->type).c_str(), (unsigned)skip_typerefs(con->type)->size,
                    current_entity.c_str());
    }
    return (long long)value;
  }

  // ---- bit-fields --------------------------------------------------------

  // A bit-field member access resolved to its storage unit: RMW
  // through `unit` with the field's bits at [bit, bit+width).
  struct BitRef {
    Val unit;
    unsigned bit;
    unsigned width;
    bool is_signed;
    a_type unit_ty_obj;
    a_type_ptr unit_ty;
  };

  // True when `expr` selects a bit-field member (directly or through
  // an lvalue-preserving cast); *out then describes the access.
  bool bitfield_ref(an_expr_node_ptr expr, BitRef *out) {
    while (expr->kind == (an_expr_node_kind)enk_operation) {
      an_expr_operator_kind op = expr->variant.operation.kind;
      if (op != (an_expr_operator_kind)eok_lvalue_adjust &&
          op != (an_expr_operator_kind)eok_lvalue_cast) {
        break;
      }
      expr = expr->variant.operation.operands;
    }
    if (expr->kind != (an_expr_node_kind)enk_operation) return false;
    an_expr_operator_kind op = expr->variant.operation.kind;
    if (op != (an_expr_operator_kind)eok_dot_field &&
        op != (an_expr_operator_kind)eok_points_to_field) {
      return false;
    }
    an_expr_node_ptr obj = expr->variant.operation.operands;
    a_field_ptr field = obj->next->variant.field.ptr;
    if (!field->is_bit_field) return false;
    a_type_ptr cls =
        op == (an_expr_operator_kind)eok_dot_field
            ? skip_typerefs(obj->type)
            : skip_typerefs(skip_typerefs(obj->type)->variant.pointer.type);
    BitFieldUnit unit;
    out->bit = bit_field_pos(cls, field, &unit);
    out->width = field->bit_size;
    out->is_signed = bitfield_is_signed(field);
    out->unit_ty_obj = synth_int_type(unit.bytes * 8, /*is_signed=*/false);
    out->unit_ty = &out->unit_ty_obj;
    Val base = op == (an_expr_operator_kind)eok_dot_field ? field_base(obj)
                                                          : eval(obj);
    out->unit = byte_offset_addr(base, unit.off, out->unit_ty);
    return true;
  }

  // Reads the field's bits, sign/zero-extended to its declared type.
  Val bitfield_load(const BitRef &bf, a_type_ptr result_ty) {
    a_type i64t = synth_int_type(64, TRUE);
    Val unit = load(bf.unit, bf.unit_ty);
    Val v = convert(unit, bf.unit_ty, &i64t);
    if (bf.bit > 0) {
      ensure_open();
      int n = new_value();
      emit("%%%d:i64 = lshr %s, %u", n, opnd(v).c_str(), bf.bit);
      v = val(n, &i64t);
    }
    if (bf.width < 64) {
      if (bf.is_signed) {
        unsigned sh = 64 - bf.width;
        ensure_open();
        int n = new_value();
        emit("%%%d:i64 = shl %s, %u", n, opnd(v).c_str(), sh);
        ensure_open();
        int m = new_value();
        emit("%%%d:i64 = ashr %%%d, %u", m, n, sh);
        v = val(m, &i64t);
      } else {
        Bits128 mask = low_bits(bf.width);
        ensure_open();
        int n = new_value();
        emit("%%%d:i64 = and %s, %lld", n, opnd(v).c_str(),
             (long long)low64(mask));
        v = val(n, &i64t);
      }
    }
    return convert(v, &i64t, result_ty);
  }

  // Replaces the field's bits with `value` (read-modify-write).
  void bitfield_store(const BitRef &bf, Val value, a_type_ptr value_ty) {
    a_type i64t = synth_int_type(64, TRUE);
    Bits128 mask = low_bits(bf.width);
    Val old = convert(load(bf.unit, bf.unit_ty), bf.unit_ty, &i64t);
    Val v = convert(value, value_ty, &i64t);
    if (bf.width < 64) {
      ensure_open();
      int n = new_value();
      emit("%%%d:i64 = and %s, %lld", n, opnd(v).c_str(), (long long)low64(mask));
      v = val(n, &i64t);
    }
    Bits128 field_mask = mask << bf.bit;
    ensure_open();
    int c = new_value();
    emit("%%%d:i64 = and %s, %lld", c, opnd(old).c_str(),
         (long long)low64(~field_mask));
    if (bf.bit > 0) {
      ensure_open();
      int n = new_value();
      emit("%%%d:i64 = shl %s, %u", n, opnd(v).c_str(), bf.bit);
      v = val(n, &i64t);
    }
    ensure_open();
    int n = new_value();
    emit("%%%d:i64 = or %%%d, %s", n, c, opnd(v).c_str());
    store(bf.unit, convert(val(n, &i64t), &i64t, bf.unit_ty));
  }

  // ---- memory ----------------------------------------------------------

  Val alloca(a_type_ptr type) {
    ensure_open();
    int n = new_value();
    emit("%%%d:ptr(%s) = alloca %s", n, ty_name(type).c_str(),
         ty_name(type).c_str());
    return val(n, synth_ptr_il_type(type));
  }

  Val materialize_pointer(Val v) {
    if (v.n >= 0 || v.ty == NULL) return v;
    long long value = 0;
    if (v.const_kind == Val::IntC) {
      value = v.int_val;
    } else if (v.const_kind == Val::MiscC && v.misc != NULL &&
               std::strcmp(v.misc, "null") != 0) {
      return v;
    }
    a_type i64 = synth_int_type(64, TRUE);
    ensure_open();
    int c = new_value();
    emit("%%%d:i64 = add 0, %lld", c, value);
    return convert(val(c, &i64), &i64, v.ty);
  }

  Val load(Val addr, a_type_ptr type) {
    addr = materialize_pointer(addr);
    if (addr.n < 0) return undef_val(type);
    ensure_open();
    int n = new_value();
    emit("%%%d:%s = load %%%d", n, ty_name(type).c_str(), addr.n);
    return val(n, type);
  }

  void store(Val addr, Val value) {
    addr = materialize_pointer(addr);
    if (addr.n < 0) return;
    ensure_open();
    emit("store %%%d, %s", addr.n, opnd(value).c_str());
  }

  // Stores a value into storage; aggregates copy with memcpy (their
  // value is the address of the storage to copy from).
  void store_or_copy(Val addr, Val value, a_type_ptr type) {
    if (type_is_aggregate(skip_typerefs(type))) {
      memcpy_bytes(addr, value, (unsigned long long)skip_typerefs(type)->size);
    } else {
      store(addr, value);
    }
  }

  void memcpy_bytes(Val dst, Val src, unsigned long long len) {
    dst = materialize_pointer(dst);
    src = materialize_pointer(src);
    if (dst.n < 0 || src.n < 0) return;
    ensure_open();
    emit("memcpy %%%d, %%%d, len=%llu", dst.n, src.n, len);
  }

  Val gep(Val base, a_type_ptr elem_ty, const std::string &steps) {
    base = materialize_pointer(base);
    ensure_open();
    int n = new_value();
    emit("%%%d:ptr(%s) = gep %%%d %s", n, ty_name(elem_ty).c_str(), base.n,
         steps.c_str());
    return val(n, synth_ptr_il_type(elem_ty));
  }

  // Address-width value number for a non-constant index, widened with
  // the IL type's signedness: the lowering sign-extends sub-word
  // indices, so an `unsigned char` above 0x7f would become negative.
  int index_wide_value(Val idx) {
    if (idx.const_kind != Val::NotConst) return idx.n;
    a_type i64 = synth_int_type(64, TRUE);
    return convert(idx, idx.ty, &i64).n;
  }

  // GEP step text for an index: a constant index spells a bare
  // ConstIndex (the `index %v` form requires a value operand);
  // non-constant indices use `index %n`.
  std::string gep_step(Val idx, bool *is_const) {
    if (idx.const_kind == Val::IntC && idx.int_val >= 0) {
      *is_const = true;
      return std::to_string(idx.int_val);
    }
    *is_const = false;
    return "index %" + std::to_string(index_wide_value(idx));
  }

  // base + offset bytes, retyped to ptr(result_pointee) -- used to
  // navigate erased struct pointers (whose MIR pointee is void).
  Val byte_offset_addr(Val base, unsigned long long offset,
                       a_type_ptr result_pointee) {
    a_type i64 = synth_int_type(64, TRUE);
    Val as_int = convert(base, base.ty, &i64);
    if (offset != 0) {
      Val off = int_const((long long)offset, &i64);
      ensure_open();
      int n = new_value();
      emit("%%%d:i64 = add %s, %s", n, opnd(as_int).c_str(),
           opnd(off).c_str());
      as_int = val(n, &i64);
    }
    ensure_open();
    int m = new_value();
    emit("%%%d:ptr(%s) = inttoptr %s", m, ty_name(result_pointee).c_str(),
         opnd(as_int).c_str());
    return val(m, synth_ptr_il_type(result_pointee));
  }

  // base + idx * scale bytes (scaled indexing through an erased
  // struct pointer or struct-element array pointer).
  Val scaled_byte_addr(Val base, Val idx, unsigned long long scale,
                       a_type_ptr result_pointee) {
    a_type i64 = synth_int_type(64, TRUE);
    Val as_int = convert(base, base.ty, &i64);
    Val wide = convert(idx, idx.ty, &i64);
    if (scale != 1) {
      Val n_scale = int_const((long long)scale, &i64);
      ensure_open();
      int n = new_value();
      emit("%%%d:i64 = mul %s, %s", n, opnd(wide).c_str(),
           opnd(n_scale).c_str());
      wide = val(n, &i64);
    }
    ensure_open();
    int n = new_value();
    emit("%%%d:i64 = add %s, %s", n, opnd(as_int).c_str(), opnd(wide).c_str());
    Val sum = val(n, &i64);
    ensure_open();
    int m = new_value();
    emit("%%%d:ptr(%s) = inttoptr %s", m, ty_name(result_pointee).c_str(),
         opnd(sum).c_str());
    return val(m, synth_ptr_il_type(result_pointee));
  }

  // ---- conversions -------------------------------------------------------

  Val convert(Val v, a_type_ptr from_il, a_type_ptr to_il);
  Val convert_const(Val v, a_type_ptr from, a_type_ptr to);
  Val double_const_to(a_type_ptr to, double d);

  Val to_bool(Val v) {
    a_type_ptr ty = skip_typerefs(v.ty);
    a_type bty = synth_bool_type();
    if (v.const_kind != Val::NotConst) {
      long long truth;
      if (v.const_kind == Val::IntC) {
        truth = v.int_val != 0;
      } else if (v.const_kind == Val::MiscC) {
        truth = 0; // null
      } else {
        truth = v.float_bits != 0;
      }
      return const_int_val(truth, &bty);
    }
    if (type_is_bool(ty)) return v;
    if (ty->kind == (a_type_kind)tk_float) {
      Val zero = zero_const(ty);
      int n = new_value();
      ensure_open();
      emit("%%%d:bool = fcmp.ne %s, %s", n, opnd(v).c_str(),
           opnd(zero).c_str());
      return val(n, &bty);
    }
    if (ty->kind == (a_type_kind)tk_pointer) {
      a_type i64 = synth_int_type(64, TRUE);
      Val as_int = convert(v, ty, &i64);
      Val zero = int_const(0, &i64);
      int n = new_value();
      ensure_open();
      emit("%%%d:bool = icmp.ne %s, %s", n, opnd(as_int).c_str(),
           opnd(zero).c_str());
      return val(n, &bty);
    }
    Val zero = zero_const(ty);
    int n = new_value();
    ensure_open();
    emit("%%%d:bool = icmp.ne %s, %s", n, opnd(v).c_str(),
         opnd(zero).c_str());
    return val(n, &bty);
  }

  Val icmp(const char *pred, Val a, Val b, a_type_ptr result_ty) {
    if (a.n < 0 && b.n < 0 && a.const_kind == Val::IntC &&
        b.const_kind == Val::IntC) {
      long long av = a.int_val;
      long long bv = b.int_val;
      bool r;
      if (std::strcmp(pred, "eq") == 0) r = av == bv;
      else if (std::strcmp(pred, "ne") == 0) r = av != bv;
      else if (std::strcmp(pred, "slt") == 0) r = av < bv;
      else if (std::strcmp(pred, "sle") == 0) r = av <= bv;
      else if (std::strcmp(pred, "sgt") == 0) r = av > bv;
      else if (std::strcmp(pred, "sge") == 0) r = av >= bv;
      else if (std::strcmp(pred, "ult") == 0)
        r = (unsigned long long)av < (unsigned long long)bv;
      else if (std::strcmp(pred, "ule") == 0)
        r = (unsigned long long)av <= (unsigned long long)bv;
      else if (std::strcmp(pred, "ugt") == 0)
        r = (unsigned long long)av > (unsigned long long)bv;
      else
        r = (unsigned long long)av >= (unsigned long long)bv;
      return int_const(r ? 1 : 0, result_ty);
    }
    a_type bty = synth_bool_type();
    ensure_open();
    int n = new_value();
    emit("%%%d:bool = icmp.%s %s, %s", n, pred, opnd(a).c_str(),
         opnd(b).c_str());
    Val res = val(n, &bty);
    if (type_is_bool(skip_typerefs(result_ty))) return res;
    return convert(res, &bty, result_ty);
  }

  Val fcmp(const char *pred, Val a, Val b, a_type_ptr result_ty) {
    a_type bty = synth_bool_type();
    ensure_open();
    int n = new_value();
    emit("%%%d:bool = fcmp.%s %s, %s", n, pred, opnd(a).c_str(),
         opnd(b).c_str());
    Val res = val(n, &bty);
    if (type_is_bool(skip_typerefs(result_ty))) return res;
    return convert(res, &bty, result_ty);
  }

  // ---- variable storage --------------------------------------------------

  Val var_storage(a_variable_ptr var) {
    auto it = slots.find(var);
    if (it != slots.end()) {
      if (var->is_vla) {
        a_type_ptr elem =
            skip_typerefs(var->type)->variant.array.element_type;
        return load(val(it->second, NULL), synth_ptr_il_type(elem));
      }
      return val(it->second, synth_ptr_il_type(var->type));
    }
    if (var->is_parameter) {
      unsupported_f("parameter '%s' referenced without a slot",
                    var->source_corresp.name ? var->source_corresp.name : "?");
    }
    a_storage_class sc = var->storage_class;
    if (sc == (a_storage_class)sc_auto || sc == (a_storage_class)sc_register) {
      Val slot = alloca(var->type);
      slots.emplace(var, slot.n);
      return slot;
    }
    // Static storage duration: a global. Unnamed compiler-generated
    // static temporaries (guard objects, troublesome-aggregate
    // constant holders) get a synthesized name and a deferred
    // .global line.
    std::string name = global_name_for_variable(var);
    if (!declared_globals.count(name)) {
      declared_globals.emplace(name, true);
      // A declaration-only extern referenced from a body must become a
      // .dataextern, never a zero definition that would shadow the
      // real object at link time (glibc's stderr was the failure).
      if (sc == (a_storage_class)sc_extern) {
        pending_module_lines.push_back(".dataextern @" + name + " ty=" +
                                       ty_name(var->type) +
                                       (var_is_thread_local(var) ? " tls" : ""));
        ensure_open();
        int n = new_value();
        emit("%%%d:ptr(%s) = globaladdr @%s", n, ty_name(var->type).c_str(),
             name.c_str());
        Val slot = val(n, synth_ptr_il_type(var->type));
        return slot;
      }
      // Unnamed static temporaries (guard objects, troublesome
      // aggregate constants). Most carry initk_function_local --
      // their initializer lives in a local-static-variable-init
      // entry, applied at first reference below -- but a plain
      // static constant can sit on the variable itself.
      std::string init = "zeroinit";
      switch (var->init_kind) {
        case initk_static:
          init = const_init_for_type(var->initializer.constant, var->type);
          break;
        case initk_none:
        case initk_zero:
        case initk_dynamic:
        case initk_function_local:
          init = "zeroinit";
          break;
        default:
          unsupported_f("init kind %d for an unnamed static temporary",
                        (int)var->init_kind);
      }
      pending_module_lines.push_back(".global @" + name +
                                     var_data_attrs(var, name) + " ty=" +
                                     ty_name(var->type) +
                                     " init=" + init);
    }
    ensure_open();
    int n = new_value();
    emit("%%%d:ptr(%s) = globaladdr @%s", n, ty_name(var->type).c_str(),
         name.c_str());
    Val slot = val(n, synth_ptr_il_type(var->type));
    // A local static variable's constant initializer lives in a
    // local-static-variable-init entry (its variable is in the
    // file-scope region); apply it once, at first reference. Dynamic
    // initializers run through the guarded stmk_init in the body.
    if (var->init_kind == (an_init_kind)initk_function_local &&
        !flocal_inits_done.count(var)) {
      flocal_inits_done.emplace(var, true);
      auto it = local_static_inits.find(var);
      if (it != local_static_inits.end() &&
          it->second->init_kind == (an_init_kind)initk_static) {
        store_const_into(slot, it->second->initializer.constant, var->type);
      }
    }
    return slot;
  }

  Val string_slot(a_constant_ptr con) {
    std::string name = string_global_name(con);
    a_type_ptr arr_ty = string_array_il_type(con);
    ensure_open();
    int n = new_value();
    emit("%%%d:ptr(%s) = globaladdr @%s", n, ty_name(arr_ty).c_str(),
         name.c_str());
    return val(n, synth_ptr_il_type(arr_ty));
  }

  // ---- expressions ---------------------------------------------------------

  // Evaluates an expression. Scalar prvalues produce the value; a
  // glvalue (is_lvalue/is_xvalue) produces the ADDRESS of the object
  // (ptr(T)); an aggregate prvalue produces the aggregate-typed value,
  // which itself is an address of a copy (the MIR convention).
  Val eval(an_expr_node_ptr expr);

  // Address of the storage backing an lvalue expression.
  Val place(an_expr_node_ptr expr);

  // Whether an expression denotes a place (an address), including the
  // lvalue-preserving operators EDG does not flag with is_lvalue.
  static bool yields_place(an_expr_node_ptr expr) {
    if (expr->is_lvalue || expr->is_xvalue) return true;
    if (expr->kind == (an_expr_node_kind)enk_operation) {
      an_expr_operator_kind op = expr->variant.operation.kind;
      return op == (an_expr_operator_kind)eok_lvalue_adjust ||
             op == (an_expr_operator_kind)eok_lvalue_cast;
    }
    return false;
  }

  // Evaluate in an rvalue context: a scalar lvalue operand yields the
  // stored value, not its address (EDG leaves `?:` arms as glvalues).
  Val eval_rvalue(an_expr_node_ptr expr) {
    Val v = eval(expr);
    a_type_ptr ty = skip_typerefs(expr->type);
    if (yields_place(expr) && !type_is_aggregate(ty) &&
        ty->kind != (a_type_kind)tk_array) {
      return load(v, expr->type);
    }
    return v;
  }

  // A va_list operand: an lvalue whose place is the list object, or an
  // rvalue already holding its address (array-typed va_list, SysV).
  Val va_list_place(an_expr_node_ptr expr) {
    return expr->is_lvalue || expr->is_xvalue ? place(expr) : eval(expr);
  }

  // GNU statement expression ({...}): emits the enclosed block inline
  // and captures the value (or address, for want_place) written by its
  // trailing stmk_stmt_expr_result into a temporary slot.
  Val statement_expr(an_expr_node_ptr expr, bool want_place);

  // The two-node operand of a field selection, as a base address. An
  // aggregate rvalue operand is copied to a temporary first so its
  // members have stable storage.
  Val field_base(an_expr_node_ptr obj);

  Val binop(an_expr_operator_kind op, Val a, Val b, a_type_ptr result_ty,
            a_type_ptr operand_ty);
  Val splat_val(Val scalar, a_type_ptr vec_ty);
  Val vector_binop(an_expr_operator_kind op, Val a, Val b,
                   a_type_ptr result_ty, a_type_ptr operand_ty);
  Val vector_compare(an_expr_operator_kind op, Val a, Val b,
                     a_type_ptr result_ty);
  Val vector_logical(an_expr_operator_kind op, Val a, Val b,
                     a_type_ptr result_ty);
  Val vector_address(Val v);
  Val vector_storage(Val v, a_type_ptr vec_ty);
  Val vector_lane_load(Val v, a_type_ptr vec_ty, unsigned long long lane);
  void vector_lane_store(Val slot, a_type_ptr vec_ty, unsigned long long lane,
                         Val value);
  Val vector_result(Val slot, a_type_ptr vec_ty);

  Val call_emit(an_expr_node_ptr selector, an_expr_node_ptr args,
                a_type_ptr result_ty);

  Val emit_count_zeros(const std::string &name, an_expr_node_ptr args,
                       a_type_ptr result_ty);
  Val emit_fp_class(const std::string &name, an_expr_node_ptr args,
                    a_type_ptr result_ty);
  Val emit_alloca(Val size, a_type_ptr result_ty);
  void emit_alloca_drain();

  Val call_addr(a_routine_ptr rout);
  Val increment(Val v, bool up);
  Val pointer_arith(an_expr_operator_kind op, Val base, Val idx,
                    a_type_ptr result_ty);

  // ---- statements ----------------------------------------------------------

  void walk_statement(a_statement_ptr stmt);
  void walk_statements(a_statement_ptr stmt);
  void declare_block_locals(a_statement_ptr block);
  void do_dynamic_init(a_dynamic_init_ptr dip);

  // ---- exception handling ------------------------------------------------
  void scan_eh_statement(a_statement_ptr stmt);
  void scan_eh_expr(an_expr_node_ptr expr);
  void scan_eh_dynamic_init(a_dynamic_init_ptr dip);
  void note_eh_typeinfo(const std::string &name);
  void finalize_eh_types();
  std::string canonical_lpad_clauses();
  std::string active_lpad_clauses();
  void emit_try_block(a_statement_ptr stmt);
  void emit_eh_dispatch(EhScope *scope);
  void emit_throw(an_expr_node_ptr expr);
  std::string typeinfo_symbol(a_variable_ptr typeinfo_var);
  void ensure_typeinfo_decl(a_variable_ptr typeinfo_var);
  bool has_pending_cleanup();
  void set_cleanup_state(a_dynamic_init_ptr ptr);
  void emit_cleanup_to(size_t base, size_t cleanup_base);
  Val destruction_address(a_dynamic_init_ptr dip);
  bool eh_invoke_active();
  int new_invoke_lpad(int *exn, int *sel);
  void emit_pad_dispatch(int lpad, int exn, int sel);
  void store_const_into(Val addr, a_constant_ptr con, a_type_ptr type);
  void store_const_repeat(Val addr, a_constant_ptr con, a_type_ptr type,
                          unsigned long long count);
  void store_bit_field_const(Val addr, a_field_ptr field,
                             a_constant_ptr con);
  // Value of an address constant (relocation) as an expression
  // operand: the address of the referenced entity plus the constant's
  // byte offset.
  Val address_const_value(a_constant_ptr con);
  int label_block(a_label_ptr label);
};

// Compile-time conversion of a constant operand: the MIR text format
// has no constant instructions, so casts of constants must fold.
//
// These are the IEEE binary16 conversions from rt/glccrt.c, duplicated
// here because the emitter cannot call the runtime while folding.
static float half_bits_to_float(unsigned short h) {
  unsigned sign = ((unsigned)h & 0x8000u) << 16;
  unsigned exp = (h >> 10) & 0x1fu;
  unsigned frac = h & 0x3ffu;
  unsigned bits;
  if (exp == 0) {
    if (frac == 0) {
      bits = sign;
    } else {
      int e = -1;
      do {
        e++;
        frac <<= 1;
      } while ((frac & 0x400u) == 0);
      frac &= 0x3ffu;
      bits = sign | (((unsigned)(127 - 15 - e)) << 23) | (frac << 13);
    }
  } else if (exp == 0x1fu) {
    bits = sign | 0x7f800000u | (frac << 13);
    if (frac != 0) bits |= 0x00400000u;
  } else {
    bits = sign | ((exp + (127 - 15)) << 23) | (frac << 13);
  }
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

static unsigned short double_bits_to_half(unsigned long long u) {
  unsigned short sign = (unsigned short)((u >> 48) & 0x8000u);
  unsigned exp = (unsigned)((u >> 52) & 0x7ffu);
  unsigned long long mant = u & 0x000fffffffffffffull;
  int e;
  if (exp == 0x7ffu) {
    if (mant == 0) return (unsigned short)(sign | 0x7c00u);
    return (unsigned short)(sign | 0x7e00u | (unsigned short)(mant >> 42));
  }
  if (exp == 0) return sign;
  e = (int)exp - 1023 + 15;
  if (e >= 0x1f) return (unsigned short)(sign | 0x7c00u);
  if (e <= 0) {
    unsigned long long m, rem, halfway;
    unsigned shift = 43u - (unsigned)e;
    if (shift >= 64) return sign;
    m = mant | 0x0010000000000000ull;
    rem = m & ((1ull << shift) - 1);
    m >>= shift;
    halfway = 1ull << (shift - 1);
    if (rem > halfway || (rem == halfway && (m & 1ull))) m++;
    return (unsigned short)(sign | (unsigned short)m);
  }
  unsigned long long m = mant;
  unsigned long long rem = m & 0x000003ffffffffffull;
  m >>= 42;
  if (rem > 0x0000020000000000ull ||
      (rem == 0x0000020000000000ull && (m & 1ull))) {
    m++;
    if (m == 0x400ull) {
      m = 0;
      e++;
      if (e >= 0x1f) return (unsigned short)(sign | 0x7c00u);
    }
  }
  return (unsigned short)(sign | ((unsigned short)e << 10) | (unsigned short)m);
}

static long double float_const_value(a_float_kind kind, Bits128 bits) {
  switch (float_kind_bytes(kind)) {
    case 2: {
      unsigned short h;
      std::memcpy(&h, &bits, 2);
      return half_bits_to_float(h);
    }
    case 4: {
      float f;
      std::memcpy(&f, &bits, 4);
      return f;
    }
    case 8: {
      double d;
      std::memcpy(&d, &bits, 8);
      return d;
    }
    default: {
      long double ld;
      std::memcpy(&ld, &bits, 16);
      return ld;
    }
  }
}

static Bits128 float_bits_from_value(a_float_kind kind, long double value) {
  Bits128 bits = 0;
  switch (float_kind_bytes(kind)) {
    case 2: {
      unsigned long long u;
      double d = (double)value;
      std::memcpy(&u, &d, 8);
      unsigned short h = double_bits_to_half(u);
      std::memcpy(&bits, &h, 2);
      break;
    }
    case 4: {
      float f = (float)value;
      std::memcpy(&bits, &f, 4);
      break;
    }
    case 8: {
      double d = (double)value;
      std::memcpy(&bits, &d, 8);
      break;
    }
    default:
      std::memcpy(&bits, &value, 16);
      break;
  }
  return bits;
}

Val FuncEmitter::convert_const(Val v, a_type_ptr from, a_type_ptr to) {
  if (v.const_kind == Val::MiscC) {
    // null stays null across pointer casts; as an integer it is 0.
    if (to->kind == (a_type_kind)tk_pointer) {
      v.ty = to;
      return v;
    }
    if (to->kind == (a_type_kind)tk_integer) {
      // A null pointer constant converted to an integer type.
      return const_int_val(0, to);
    }
    unsupported("constant pointer used as an integer");
  }
  if (v.const_kind == Val::IntC) {
    // The constant may be an absolute address (an integer constant with
    // pointer type), which has no integer kind of its own.
    bool from_integer = from->kind == (a_type_kind)tk_integer;
    bool from_signed = from_integer && il_int_signed(from);
    if (to->kind == (a_type_kind)tk_integer) {
      // Bit pattern in the low bits of int_val is already correct for
      // truncation; zero/sign extension re-derives the mathematical
      // value of the result width.
      unsigned fb = from_integer ? int_bits(from) : 64;
      unsigned tb = int_bits(to);
      long long result = v.int_val;
      if (tb > fb && !from_signed) {
        result = (long long)(unsigned long long)v.int_val &
                 (fb >= 64 ? -1 : (long long)((1ULL << fb) - 1));
      }
      if (type_is_bool(to)) {
        result = result != 0;
      }
      v.int_val = result;
      v.ty = to;
      return v;
    }
    if (to->kind == (a_type_kind)tk_float) {
      double d = from_signed ? (double)v.int_val
                             : (double)(unsigned long long)v.int_val;
      return double_const_to(to, d);
    }
    unsupported_f("constant conversion %s -> %s", ty_name(from).c_str(),
                  ty_name(to).c_str());
  }
  // Float constant.
  long double ld = float_const_value(from->variant.float_kind, v.float_bits);
  if (to->kind == (a_type_kind)tk_float) {
    unsigned fb = float_kind_bytes(from->variant.float_kind);
    unsigned tb = float_kind_bytes(to->variant.float_kind);
    if (fb == tb) {
      v.ty = to;
      return v;
    }
    return float_const_bits(to->variant.float_kind,
                            float_bits_from_value(to->variant.float_kind, ld));
  }
  if (to->kind == (a_type_kind)tk_integer) {
    long long result = il_int_signed(to) ? (long long)ld
                                         : (long long)(unsigned long long)ld;
    return const_int_val(result, to);
  }
  unsupported_f("constant conversion %s -> %s", ty_name(from).c_str(),
                ty_name(to).c_str());
}

Val FuncEmitter::double_const_to(a_type_ptr to, double d) {
  a_float_kind kind = skip_typerefs(to)->variant.float_kind;
  return float_const_bits(kind, float_bits_from_value(kind, (long double)d));
}

Val FuncEmitter::convert(Val v, a_type_ptr from_il, a_type_ptr to_il) {
  a_type_ptr from = skip_typerefs(from_il);
  a_type_ptr to = skip_typerefs(to_il);
  // Rebind to the destination IL type on every identity path: `v.ty`
  // may be a stack-synthesized type (pointer_arith's i64) that dies with
  // the caller's frame, and the value outlives it.
  auto retyped = [&](Val value) {
    value.ty = to_il;
    return value;
  };
  if (ty_name(from) == ty_name(to)) return retyped(v);
  if (to->kind == (a_type_kind)tk_void) return retyped(v);
  if (to->kind == (a_type_kind)tk_vector) {
    if (to->size > 16) {
      Val slot = alloca(to_il);
      if (from->kind == (a_type_kind)tk_vector) {
        if (from->size != to->size) {
          unsupported_f("cast from vector %s to %s", ty_name(from).c_str(),
                        ty_name(to).c_str());
        }
        memcpy_bytes(slot, vector_address(v), (unsigned long long)to->size);
        return val(slot.n, to_il);
      }
      return splat_val(v, to_il);
    }
    if (from->kind == (a_type_kind)tk_vector) {
      int n = new_value();
      ensure_open();
      emit("%%%d:%s = bitcast %%%d", n, ty_name(to).c_str(), v.n);
      return val(n, to);
    }
    return splat_val(v, to_il);
  }
  if (from->kind == (a_type_kind)tk_vector) {
    if (from->size > 16) {
      if (from->size == to->size) {
        Val slot = alloca(to_il);
        memcpy_bytes(slot, vector_address(v), (unsigned long long)to->size);
        return vector_result(slot, to_il);
      }
      unsupported_f("cast from vector %s to %s", ty_name(from).c_str(),
                    ty_name(to).c_str());
    }
    if (from->size == to->size) {
      int n = new_value();
      ensure_open();
      emit("%%%d:%s = bitcast %%%d", n, ty_name(to).c_str(), v.n);
      return val(n, to);
    }
    unsupported_f("cast from vector %s to %s", ty_name(from).c_str(),
                  ty_name(to).c_str());
  }
  if (from->kind == (a_type_kind)tk_array &&
      to->kind == (a_type_kind)tk_pointer) {
    // Array-to-pointer decay: the value already is the address.
    return retyped(v);
  }
  if (type_is_aggregate(from) || type_is_aggregate(to)) {
    unsupported_f("cast involving aggregate type (%s -> %s)",
                  ty_name(from).c_str(), ty_name(to).c_str());
  }
  if (v.const_kind != Val::NotConst) {
    return convert_const(v, from, to);
  }
  if (from->kind == (a_type_kind)tk_pointer &&
      to->kind == (a_type_kind)tk_pointer) {
    int n = new_value();
    ensure_open();
    emit("%%%d:%s = bitcast %%%d", n, ty_name(to).c_str(), v.n);
    return val(n, to);
  }
  if (from->kind == (a_type_kind)tk_pointer &&
      to->kind == (a_type_kind)tk_integer) {
    int n = new_value();
    ensure_open();
    emit("%%%d:%s = ptrtoint %%%d", n, ty_name(to).c_str(), v.n);
    return val(n, to);
  }
  if (from->kind == (a_type_kind)tk_integer &&
      to->kind == (a_type_kind)tk_pointer) {
    int n = new_value();
    ensure_open();
    emit("%%%d:%s = inttoptr %%%d", n, ty_name(to).c_str(), v.n);
    return val(n, to);
  }
  if (from->kind == (a_type_kind)tk_integer &&
      to->kind == (a_type_kind)tk_integer) {
    if (type_is_bool(from) && !type_is_bool(to)) {
      int n = new_value();
      ensure_open();
      emit("%%%d:%s = zext %%%d", n, ty_name(to).c_str(), v.n);
      return val(n, to);
    }
    unsigned fb = int_bits(from);
    unsigned tb = int_bits(to);
    if (tb < fb) {
      int n = new_value();
      ensure_open();
      emit("%%%d:%s = trunc %%%d", n, ty_name(to).c_str(), v.n);
      return val(n, to);
    }
    if (tb > fb) {
      const char *op = il_int_signed(from) ? "sext" : "zext";
      int n = new_value();
      ensure_open();
      emit("%%%d:%s = %s %%%d", n, ty_name(to).c_str(), op, v.n);
      return val(n, to);
    }
    return retyped(v);
  }
  if (from->kind == (a_type_kind)tk_integer &&
      to->kind == (a_type_kind)tk_float) {
    const char *op = il_int_signed(from) ? "sitof" : "uitof";
    int n = new_value();
    ensure_open();
    emit("%%%d:%s = %s %%%d", n, ty_name(to).c_str(), op, v.n);
    return val(n, to);
  }
  if (from->kind == (a_type_kind)tk_float &&
      to->kind == (a_type_kind)tk_integer) {
    const char *op = il_int_signed(to) ? "sftoi" : "uftoi";
    int n = new_value();
    ensure_open();
    emit("%%%d:%s = %s %%%d", n, ty_name(to).c_str(), op, v.n);
    return val(n, to);
  }
  if (from->kind == (a_type_kind)tk_float &&
      to->kind == (a_type_kind)tk_float) {
    unsigned fb = float_kind_bytes(from->variant.float_kind);
    unsigned tb = float_kind_bytes(to->variant.float_kind);
    const char *op = tb < fb ? "fptrunc" : "fpext";
    if (fb == tb) return retyped(v);
    int n = new_value();
    ensure_open();
    emit("%%%d:%s = %s %%%d", n, ty_name(to).c_str(), op, v.n);
    return val(n, to);
  }
  unsupported_f("conversion %s -> %s", ty_name(from).c_str(),
                ty_name(to).c_str());
}

// `__builtin_alloca`: a malloc'd block whose first word links the
// previous one, so every return can drain the list (the C front end's
// scheme). Sixteen bytes of header keep malloc's 16-byte alignment for
// the caller's bytes.
Val FuncEmitter::emit_alloca(Val size, a_type_ptr result_ty) {
  a_type i64t = synth_int_type(64, TRUE);
  a_type_ptr vp = void_ptr_il_type();
  if (alloca_head.n < 0) {
    alloca_head = alloca(vp);
    store(alloca_head, const_misc_val(vp, "null"));
  }
  Val sz = convert(size, size.ty, &i64t);
  Val header = int_const(16, &i64t);
  ensure_open();
  int t = new_value();
  emit("%%%d:i64 = add %s, %s", t, opnd(sz).c_str(), opnd(header).c_str());
  ensure_open();
  int b = new_value();
  emit("%%%d:ptr(void) = call.ext @malloc i64 %%%d", b, t);
  Val block = val(b, vp);
  Val prev = load(alloca_head, vp);
  store(block, prev);
  store(alloca_head, block);
  return byte_offset_addr(block, 16, result_ty);
}

// Free every `alloca` block before a return. Unwind paths keep their
// blocks until the frame is gone (same limitation as the C front end's
// cleanup ordering for VLA storage).
void FuncEmitter::emit_alloca_drain() {
  if (alloca_head.n < 0) return;
  a_type bty = synth_bool_type();
  a_type_ptr vp = void_ptr_il_type();
  int loop = new_block();
  int body = new_block();
  int done = new_block();
  emit_br(loop);
  start_block(loop);
  Val head = load(alloca_head, vp);
  Val is_null = icmp("eq", head, const_misc_val(vp, "null"), &bty);
  emit_brif(is_null, done, -1, body, -1);
  start_block(body);
  Val next = load(head, vp);
  ensure_open();
  emit("call.ext @free ptr(void) %%%d", head.n);
  store(alloca_head, next);
  emit_br(loop);
  start_block(done);
}

Val FuncEmitter::vector_address(Val v) {
  if (v.ty != NULL) {
    a_type_ptr ty = skip_typerefs(v.ty);
    if (ty->kind == (a_type_kind)tk_vector && ty->size > 16) {
      return val(v.n, synth_ptr_il_type(ty));
    }
  }
  return v;
}

Val FuncEmitter::vector_storage(Val v, a_type_ptr vec_ty) {
  a_type_ptr vt = skip_typerefs(vec_ty);
  if (vt->size > 16) return vector_address(v);
  Val slot = alloca(vec_ty);
  store(slot, v);
  return slot;
}

Val FuncEmitter::vector_lane_load(Val v, a_type_ptr vec_ty,
                                  unsigned long long lane) {
  a_type_ptr vt = skip_typerefs(vec_ty);
  a_type_ptr elem = skip_typerefs(vt->variant.vector.element_type);
  unsigned long long elem_size = (unsigned long long)elem->size;
  if (vt->size > 16) {
    Val base = vector_address(v);
    return load(byte_offset_addr(base, lane * elem_size, elem), elem);
  }
  Val slot = alloca(vt);
  store(slot, v);
  return load(byte_offset_addr(slot, lane * elem_size, elem), elem);
}

void FuncEmitter::vector_lane_store(Val slot, a_type_ptr vec_ty,
                                    unsigned long long lane, Val value) {
  a_type_ptr vt = skip_typerefs(vec_ty);
  a_type_ptr elem = skip_typerefs(vt->variant.vector.element_type);
  unsigned long long elem_size = (unsigned long long)elem->size;
  store(byte_offset_addr(slot, lane * elem_size, elem), value);
}

Val FuncEmitter::vector_result(Val slot, a_type_ptr vec_ty) {
  a_type_ptr vt = skip_typerefs(vec_ty);
  if (vt->size > 16) return val(slot.n, vt);
  return load(slot, vt);
}

Val FuncEmitter::splat_val(Val scalar, a_type_ptr vec_ty) {
  a_type_ptr vt = skip_typerefs(vec_ty);
  a_type_ptr elem = skip_typerefs(vt->variant.vector.element_type);
  if (skip_typerefs(scalar.ty)->kind != elem->kind ||
      ty_name(scalar.ty) != ty_name(elem)) {
    scalar = convert(scalar, scalar.ty, elem);
  }
  if (vt->size != 16) {
    unsigned long long elem_size = (unsigned long long)elem->size;
    unsigned long long lanes = (unsigned long long)vt->size / elem_size;
    Val slot = alloca(vt);
    for (unsigned long long i = 0; i < lanes; i++) {
      Val dst = byte_offset_addr(slot, i * elem_size, elem);
      store(dst, scalar);
    }
    return vector_result(slot, vt);
  }
  ensure_open();
  int n = new_value();
  emit("%%%d:%s = splat %s", n, ty_name(vt).c_str(), opnd(scalar).c_str());
  return val(n, vt);
}

Val FuncEmitter::vector_binop(an_expr_operator_kind op, Val a, Val b,
                              a_type_ptr result_ty, a_type_ptr operand_ty) {
  a_type_ptr vt = skip_typerefs(result_ty);
  if (vt->kind != (a_type_kind)tk_vector) vt = skip_typerefs(a.ty);
  if (vt->kind != (a_type_kind)tk_vector) vt = skip_typerefs(b.ty);
  a_type_ptr elem = skip_typerefs(vt->variant.vector.element_type);
  bool is_float = elem->kind == (a_type_kind)tk_float;
  auto is_vector_val = [&](Val v) {
    a_type_ptr t = skip_typerefs(v.ty);
    if (t->kind == (a_type_kind)tk_vector) return true;
    return t->kind == (a_type_kind)tk_pointer &&
           ty_name(skip_typerefs(t->variant.pointer.type)) == ty_name(vt);
  };
  if (!is_vector_val(a)) a = splat_val(a, vt);
  if (!is_vector_val(b)) b = splat_val(b, vt);
  if (vt->size > 16) {
    unsigned long long lanes = (unsigned long long)vt->size / elem->size;
    Val out = alloca(vt);
    for (unsigned long long i = 0; i < lanes; i++) {
      Val ae = vector_lane_load(a, vt, i);
      Val be = vector_lane_load(b, vt, i);
      Val r = binop(op, ae, be, elem, elem);
      vector_lane_store(out, vt, i, r);
    }
    return vector_result(out, vt);
  }
  if (vt->size != 16) {
    unsigned long long elem_size = (unsigned long long)elem->size;
    unsigned long long lanes = (unsigned long long)vt->size / elem_size;
    Val sa = alloca(vt);
    Val sb = alloca(vt);
    Val out = alloca(vt);
    store(sa, a);
    store(sb, b);
    for (unsigned long long i = 0; i < lanes; i++) {
      Val ae = load(byte_offset_addr(sa, i * elem_size, elem), elem);
      Val be = load(byte_offset_addr(sb, i * elem_size, elem), elem);
      Val r = binop(op, ae, be, elem, elem);
      store(byte_offset_addr(out, i * elem_size, elem), r);
    }
    return vector_result(out, vt);
  }
  if (!is_float && (op == eok_divide || op == eok_remainder)) {
    unsigned long long lanes =
        (unsigned long long)vt->size / (unsigned long long)elem->size;
    unsigned long long elem_size = (unsigned long long)elem->size;
    Val out = alloca(vt);
    for (unsigned long long i = 0; i < lanes; i++) {
      ensure_open();
      int an = new_value();
      emit("%%%d:%s = extractlane %s, %llu", an, ty_name(elem).c_str(),
           opnd(a).c_str(), i);
      int bn = new_value();
      emit("%%%d:%s = extractlane %s, %llu", bn, ty_name(elem).c_str(),
           opnd(b).c_str(), i);
      Val lane = binop(op, val(an, elem), val(bn, elem), elem, elem);
      Val lane_addr = byte_offset_addr(out, i * elem_size, elem);
      store(lane_addr, lane);
    }
    return load(out, vt);
  }
  const char *name;
  bool signed_ops =
      elem->kind == (a_type_kind)tk_integer && il_int_signed(elem);
  switch (op) {
    case eok_add: name = is_float ? "fadd" : "add"; break;
    case eok_subtract: name = is_float ? "fsub" : "sub"; break;
    case eok_multiply: name = is_float ? "fmul" : "mul"; break;
    case eok_divide: name = "fdiv"; break;
    case eok_and: name = "and"; break;
    case eok_or: name = "or"; break;
    case eok_xor: name = "xor"; break;
    case eok_shiftl: name = "shl"; break;
    case eok_shiftr: name = signed_ops ? "ashr" : "lshr"; break;
    default: unsupported_f("vector binop %d", (int)op);
  }
  if (is_float && (op == eok_and || op == eok_or || op == eok_xor ||
                   op == eok_shiftl || op == eok_shiftr)) {
    unsupported_f("bitwise/shift vector operation %d on floating lanes",
                  (int)op);
  }
  ensure_open();
  int n = new_value();
  emit("%%%d:%s = %s %s, %s", n, ty_name(vt).c_str(), name,
       opnd(a).c_str(), opnd(b).c_str());
  return val(n, vt);
}

Val FuncEmitter::vector_compare(an_expr_operator_kind op, Val a, Val b,
                                a_type_ptr result_ty) {
  auto vector_type_of = [](Val v) -> a_type_ptr {
    a_type_ptr t = skip_typerefs(v.ty);
    if (t->kind == (a_type_kind)tk_vector) return t;
    if (t->kind == (a_type_kind)tk_pointer) {
      a_type_ptr p = skip_typerefs(t->variant.pointer.type);
      if (p->kind == (a_type_kind)tk_vector) return p;
    }
    return NULL;
  };
  a_type_ptr src = vector_type_of(a);
  if (src == NULL) src = vector_type_of(b);
  if (src == NULL) {
    unsupported("vector comparison without a vector operand");
  }
  a_type_ptr elem = skip_typerefs(src->variant.vector.element_type);
  bool is_float = elem->kind == (a_type_kind)tk_float;
  auto is_vector_val = [&](Val v) {
    a_type_ptr t = skip_typerefs(v.ty);
    if (t->kind == (a_type_kind)tk_vector) return true;
    return t->kind == (a_type_kind)tk_pointer &&
           ty_name(skip_typerefs(t->variant.pointer.type)) == ty_name(src);
  };
  if (!is_vector_val(a)) a = splat_val(a, src);
  if (!is_vector_val(b)) b = splat_val(b, src);
  if (src->size > 16 || skip_typerefs(result_ty)->size > 16) {
    a_type_ptr rt = skip_typerefs(result_ty);
    a_type_ptr mask_elem = skip_typerefs(rt->variant.vector.element_type);
    unsigned long long lanes = (unsigned long long)src->size / elem->size;
    Val out = alloca(rt);
    a_type bty = synth_bool_type();
    for (unsigned long long i = 0; i < lanes; i++) {
      Val ae = vector_lane_load(a, src, i);
      Val be = vector_lane_load(b, src, i);
      const char *p = "eq";
      switch (op) {
        case eok_vector_eq: p = "eq"; break;
        case eok_vector_ne: p = "ne"; break;
        case eok_vector_lt:
          p = is_float ? "lt" : (il_int_signed(elem) ? "slt" : "ult");
          break;
        case eok_vector_le:
          p = is_float ? "le" : (il_int_signed(elem) ? "sle" : "ule");
          break;
        case eok_vector_gt:
          p = is_float ? "gt" : (il_int_signed(elem) ? "sgt" : "ugt");
          break;
        case eok_vector_ge:
          p = is_float ? "ge" : (il_int_signed(elem) ? "sge" : "uge");
          break;
        default: unsupported_f("vector comparison %d", (int)op);
      }
      ensure_open();
      int cn = new_value();
      emit("%%%d:bool = %s.%s %s, %s", cn, is_float ? "fcmp" : "icmp", p,
           opnd(ae).c_str(), opnd(be).c_str());
      Val mask = convert(val(cn, &bty), &bty, mask_elem);
      vector_lane_store(out, rt, i, mask);
    }
    return vector_result(out, rt);
  }
  if (src->size != 16 || skip_typerefs(result_ty)->size != 16) {
    a_type_ptr rt = skip_typerefs(result_ty);
    a_type_ptr mask_elem = skip_typerefs(rt->variant.vector.element_type);
    unsigned long long elem_size = (unsigned long long)elem->size;
    unsigned long long lanes = (unsigned long long)src->size / elem_size;
    Val sa = alloca(src);
    Val sb = alloca(src);
    Val out = alloca(rt);
    store(sa, a);
    store(sb, b);
    a_type bty = synth_bool_type();
    for (unsigned long long i = 0; i < lanes; i++) {
      Val ae = load(byte_offset_addr(sa, i * elem_size, elem), elem);
      Val be = load(byte_offset_addr(sb, i * elem_size, elem), elem);
      const char *p = "eq";
      switch (op) {
        case eok_vector_eq: p = "eq"; break;
        case eok_vector_ne: p = "ne"; break;
        case eok_vector_lt:
          p = is_float ? "lt" : (il_int_signed(elem) ? "slt" : "ult");
          break;
        case eok_vector_le:
          p = is_float ? "le" : (il_int_signed(elem) ? "sle" : "ule");
          break;
        case eok_vector_gt:
          p = is_float ? "gt" : (il_int_signed(elem) ? "sgt" : "ugt");
          break;
        case eok_vector_ge:
          p = is_float ? "ge" : (il_int_signed(elem) ? "sge" : "uge");
          break;
        default: unsupported_f("vector comparison %d", (int)op);
      }
      ensure_open();
      int cn = new_value();
      emit("%%%d:bool = %s.%s %s, %s", cn, is_float ? "fcmp" : "icmp", p,
           opnd(ae).c_str(), opnd(be).c_str());
      Val mask = convert(val(cn, &bty), &bty, mask_elem);
      store(byte_offset_addr(out, i * elem_size, mask_elem), mask);
    }
    return vector_result(out, rt);
  }
  const char *pred = "eq";
  switch (op) {
    case eok_vector_eq: pred = "eq"; break;
    case eok_vector_ne: pred = "ne"; break;
    case eok_vector_lt:
      pred = is_float ? "lt" : (il_int_signed(elem) ? "slt" : "ult");
      break;
    case eok_vector_le:
      pred = is_float ? "le" : (il_int_signed(elem) ? "sle" : "ule");
      break;
    case eok_vector_gt:
      pred = is_float ? "gt" : (il_int_signed(elem) ? "sgt" : "ugt");
      break;
    case eok_vector_ge:
      pred = is_float ? "ge" : (il_int_signed(elem) ? "sge" : "uge");
      break;
    default: unsupported_f("vector comparison %d", (int)op);
  }
  ensure_open();
  int n = new_value();
  emit("%%%d:%s = %s.%s %s, %s", n, ty_name(result_ty).c_str(),
       is_float ? "fcmp" : "icmp", pred, opnd(a).c_str(), opnd(b).c_str());
  return val(n, skip_typerefs(result_ty));
}

Val FuncEmitter::vector_logical(an_expr_operator_kind op, Val a, Val b,
                                a_type_ptr result_ty) {
  a_type_ptr vt = skip_typerefs(result_ty);
  if (vt->kind != (a_type_kind)tk_vector) {
    unsupported("vector logical operation without a vector result");
  }
  a_type_ptr mask_elem = skip_typerefs(vt->variant.vector.element_type);
  if (vt->size > 16) {
    a_type_ptr elem = skip_typerefs(vt->variant.vector.element_type);
    unsigned long long lanes = (unsigned long long)vt->size / elem->size;
    a_type bty = synth_bool_type();
    auto is_vector_val = [&](Val v) {
      if (v.ty == NULL) return false;
      a_type_ptr t = skip_typerefs(v.ty);
      if (ty_name(t) == ty_name(vt)) return true;
      return t->kind == (a_type_kind)tk_pointer &&
             ty_name(skip_typerefs(t->variant.pointer.type)) == ty_name(vt);
    };
    auto lane = [&](Val v, unsigned long long i) -> Val {
      if (is_vector_val(v)) return vector_lane_load(v, vt, i);
      return convert(v, v.ty, elem);
    };
    auto mask_of = [&](Val v, unsigned long long i) -> Val {
      Val lv = lane(v, i);
      Val z = elem->kind == (a_type_kind)tk_float
                  ? float_const_bits(elem->variant.float_kind, 0)
                  : int_const(0, elem);
      ensure_open();
      int cn = new_value();
      emit("%%%d:bool = %s.ne %s, %s", cn,
           elem->kind == (a_type_kind)tk_float ? "fcmp" : "icmp",
           opnd(lv).c_str(), opnd(z).c_str());
      return convert(val(cn, &bty), &bty, mask_elem);
    };
    Val out = alloca(vt);
    for (unsigned long long i = 0; i < lanes; i++) {
      Val m;
      if (op == eok_vector_not) {
        m = mask_of(a, i);
      } else {
        Val ma = mask_of(a, i);
        Val mb = mask_of(b, i);
        ensure_open();
        int mn = new_value();
        emit("%%%d:%s = %s %s, %s", mn, ty_name(mask_elem).c_str(),
             op == eok_vector_land ? "and" : "or", opnd(ma).c_str(),
             opnd(mb).c_str());
        m = val(mn, mask_elem);
      }
      vector_lane_store(out, vt, i, m);
    }
    return vector_result(out, vt);
  }
  if (vt->size != 16) {
    a_type_ptr elem = skip_typerefs(vt->variant.vector.element_type);
    unsigned long long elem_size = (unsigned long long)elem->size;
    unsigned long long lanes = (unsigned long long)vt->size / elem_size;
    a_type bty = synth_bool_type();
    auto lane = [&](Val v, unsigned long long i) -> Val {
      if (v.ty != NULL && ty_name(v.ty) == ty_name(vt)) {
        Val slot = alloca(vt);
        store(slot, v);
        return load(byte_offset_addr(slot, i * elem_size, elem), elem);
      }
      return convert(v, v.ty, elem);
    };
    auto mask_of = [&](Val v, unsigned long long i) -> Val {
      Val lv = lane(v, i);
      Val z = int_const(0, elem);
      ensure_open();
      int cn = new_value();
      emit("%%%d:bool = icmp.ne %s, %s", cn, opnd(lv).c_str(),
           opnd(z).c_str());
      return convert(val(cn, &bty), &bty, mask_elem);
    };
    Val out = alloca(vt);
    for (unsigned long long i = 0; i < lanes; i++) {
      Val m;
      if (op == eok_vector_not) {
        m = mask_of(a, i);
      } else {
        Val ma = mask_of(a, i);
        Val mb = mask_of(b, i);
        ensure_open();
        int mn = new_value();
        emit("%%%d:%s = %s %s, %s", mn, ty_name(mask_elem).c_str(),
             op == eok_vector_land ? "and" : "or", opnd(ma).c_str(),
             opnd(mb).c_str());
        m = val(mn, mask_elem);
      }
      store(byte_offset_addr(out, i * elem_size, mask_elem), m);
    }
    return vector_result(out, vt);
  }
  auto truth = [&](Val v) -> Val {
    a_type_ptr vty = skip_typerefs(v.ty);
    a_type_ptr src = vty->kind == (a_type_kind)tk_vector ? vty : vt;
    a_type_ptr elem = skip_typerefs(src->variant.vector.element_type);
    bool is_float = elem->kind == (a_type_kind)tk_float;
    if (vty->kind != (a_type_kind)tk_vector) {
      v = convert(v, v.ty, elem);
      v = splat_val(v, src);
    }
    Val zero = is_float ? float_const_bits(elem->variant.float_kind, 0)
                        : int_const(0, elem);
    Val z = splat_val(zero, src);
    ensure_open();
    int n = new_value();
    emit("%%%d:%s = %s.%s %s, %s", n, ty_name(vt).c_str(),
         is_float ? "fcmp" : "icmp", "ne", opnd(v).c_str(), opnd(z).c_str());
    return val(n, vt);
  };
  if (op == eok_vector_not) return truth(a);
  if (op != eok_vector_land && op != eok_vector_lor) {
    unsupported_f("vector logical operation %d", (int)op);
  }
  Val av = truth(a);
  Val bv = truth(b);
  ensure_open();
  int n = new_value();
  emit("%%%d:%s = %s %s, %s", n, ty_name(vt).c_str(),
       op == eok_vector_land ? "and" : "or", opnd(av).c_str(),
       opnd(bv).c_str());
  return val(n, vt);
}

// Binary arithmetic/comparison op dispatch, with the signedness taken
// from the IL operand type. Mixed-width operands (lowering hands back
// widened temporaries) compute in the wider width, then narrow to the
// result; MIR requires equal operand widths.
Val FuncEmitter::binop(an_expr_operator_kind op, Val a, Val b,
                       a_type_ptr result_ty, a_type_ptr operand_ty) {
  a_type_ptr ta = skip_typerefs(a.ty);
  a_type_ptr tb = skip_typerefs(b.ty);
  a_type_ptr res = skip_typerefs(result_ty);
  if (res->kind == (a_type_kind)tk_vector ||
      ta->kind == (a_type_kind)tk_vector ||
      tb->kind == (a_type_kind)tk_vector) {
    return vector_binop(op, a, b, result_ty, operand_ty);
  }
  if (res->kind == (a_type_kind)tk_integer &&
      ta->kind == (a_type_kind)tk_integer &&
      tb->kind == (a_type_kind)tk_integer &&
      int_bits(ta) != int_bits(tb)) {
    a_type_ptr wide_ty = int_bits(ta) > int_bits(tb) ? ta : tb;
    a = convert(a, a.ty, wide_ty);
    b = convert(b, b.ty, wide_ty);
    Val r = binop(op, a, b, wide_ty, wide_ty);
    return convert(r, wide_ty, result_ty);
  }
  if (res->kind == (a_type_kind)tk_float) {
    const char *name;
    switch (op) {
      case eok_add: name = "fadd"; break;
      case eok_subtract: name = "fsub"; break;
      case eok_multiply: name = "fmul"; break;
      case eok_divide: name = "fdiv"; break;
      default: unsupported_f("float binop %d", (int)op);
    }
    ensure_open();
    int n = new_value();
    emit("%%%d:%s = %s %s, %s", n, ty_name(res).c_str(), name, opnd(a).c_str(),
         opnd(b).c_str());
    return val(n, res);
  }
  const char *name;
  bool signed_ops = il_int_signed(operand_ty);
  switch (op) {
    case eok_add: name = "add"; break;
    case eok_subtract: name = "sub"; break;
    case eok_multiply: name = "mul"; break;
    case eok_divide: name = signed_ops ? "sdiv" : "udiv"; break;
    case eok_remainder: name = signed_ops ? "srem" : "urem"; break;
    case eok_and: name = "and"; break;
    case eok_or: name = "or"; break;
    case eok_xor: name = "xor"; break;
    case eok_shiftl: name = "shl"; break;
    case eok_shiftr: name = signed_ops ? "ashr" : "lshr"; break;
    default: unsupported_f("integer binop %d", (int)op);
  }
  ensure_open();
  int n = new_value();
  emit("%%%d:%s = %s %s, %s", n, ty_name(res).c_str(), name, opnd(a).c_str(),
       opnd(b).c_str());
  return val(n, res);
}

Val FuncEmitter::field_base(an_expr_node_ptr obj) {
  a_type_ptr obj_ty = skip_typerefs(obj->type);
  if (obj->is_lvalue || obj->is_xvalue) {
    return place(obj);
  }
  if (type_is_aggregate(obj_ty)) {
    // Aggregate rvalue: its value IS an address; give it stable
    // storage so member selection has a place to work on.
    Val value = eval(obj);
    Val slot = alloca(obj_ty);
    memcpy_bytes(slot, value, (unsigned long long)obj_ty->size);
    return slot;
  }
  return place(obj);
}

Val FuncEmitter::place(an_expr_node_ptr expr) {
  switch (expr->kind) {
    case enk_variable:
      return var_storage(expr->variant.variable.ptr);
    case enk_constant: {
      a_constant_ptr con = expr->variant.constant.ptr;
      if (con->kind == (a_constant_repr_kind)ck_string) {
        return string_slot(con);
      }
      if (con->kind == (a_constant_repr_kind)ck_address) {
        a_constant_ptr addr = con;
        if (addr->variant.address.kind == (an_address_base_kind)abk_variable) {
          return var_storage(addr->variant.address.variant.variable);
        }
        if (addr->variant.address.kind == (an_address_base_kind)abk_routine) {
          unsupported("address-of-routine constant");
        }
        unsupported_f("address constant kind %d",
                      (int)addr->variant.address.kind);
      }
      unsupported_f("constant kind %d used as an lvalue", (int)con->kind);
    }
    case enk_operation: {
      an_expr_node_ptr op1 = expr->variant.operation.operands;
      switch (expr->variant.operation.kind) {
        case eok_indirect: {
          Val ptr = eval(op1);
          // The operand may be an erased `void *` (e.g. `this` in a
          // member function); retype it to the object pointer so field
          // navigation sees the real pointee.
          return convert(ptr, ptr.ty,
                         synth_ptr_il_type(skip_typerefs(expr->type)));
        }
        case eok_dot_field:
        case eok_points_to_field: {
          BitRef bf;
          if (bitfield_ref(expr, &bf)) return bf.unit;
          Val base;
          bool erased_base = false;
          if (expr->variant.operation.kind == (an_expr_operator_kind)eok_dot_field) {
            base = field_base(op1);
          } else {
            erased_base = base_pointee_erased(op1->type);
            base = eval(op1);
          }
          if (!erased_base) erased_base = base_pointee_erased(base.ty);
          a_field_ptr field = op1->next->variant.field.ptr;
          if (erased_base) {
            return byte_offset_addr(base, (unsigned long long)field->offset,
                                    field->type);
          }
          a_type_ptr cls = skip_typerefs(
              expr->variant.operation.kind == (an_expr_operator_kind)eok_dot_field
                  ? op1->type
                  : (skip_typerefs(op1->type)->variant.pointer.type));
          int index = mir_field_index(cls, field);
          return gep(base, field->type, "field " + std::to_string(index));
        }
        case eok_subscript: {
          an_expr_node_ptr base_expr = op1;
          an_expr_node_ptr idx_expr = op1->next;
          a_type_kind bt = skip_typerefs(base_expr->type)->kind;
          a_type_kind it =
              idx_expr != NULL ? skip_typerefs(idx_expr->type)->kind
                               : (a_type_kind)tk_error;
          // Evaluate both operands in source order before choosing the
          // pointer/array side; reversed subscripts put the pointer on
          // the right.
          Val first = eval(base_expr);
          Val second = eval(idx_expr);
          bool swapped =
              bt != (a_type_kind)tk_array && bt != (a_type_kind)tk_pointer &&
              (it == (a_type_kind)tk_array || it == (a_type_kind)tk_pointer);
          if (swapped) std::swap(base_expr, idx_expr);
          a_type_ptr base_ty = skip_typerefs(base_expr->type);
          Val base = swapped ? second : first;
          Val idx = swapped ? first : second;
          bool idx_int_const = idx.const_kind == Val::IntC;
          bool idx_const_nonneg = idx_int_const && idx.int_val >= 0;
          if (base_ty->kind == (a_type_kind)tk_array) {
            if (idx_const_nonneg) {
              return gep(base, skip_typerefs(expr->type),
                         std::to_string(idx.int_val));
            }
            if (!idx_int_const) {
              return gep(base, skip_typerefs(expr->type),
                         "index %" + std::to_string(index_wide_value(idx)));
            }
            // Negative constant index into an array lvalue: byte
            // arithmetic (ConstIndex steps are unsigned), scaled by
            // the element size.
            a_type i64t = synth_int_type(64, TRUE);
            Val wide = convert(idx, idx.ty, &i64t);
            long long scale =
                (long long)skip_typerefs(expr->type)->size;
            if (scale != 1) {
              Val n_scale = int_const(scale, &i64t);
              ensure_open();
              int s = new_value();
              emit("%%%d:i64 = mul %s, %s", s, opnd(wide).c_str(),
                   opnd(n_scale).c_str());
              wide = val(s, &i64t);
            }
            Val base_int = convert(base, base.ty, &i64t);
            ensure_open();
            int n = new_value();
            emit("%%%d:i64 = add %s, %s", n, opnd(base_int).c_str(),
                 opnd(wide).c_str());
            Val sum = val(n, &i64t);
            ensure_open();
            int m = new_value();
            emit("%%%d:ptr(%s) = inttoptr %s", m, ty_name(expr->type).c_str(),
                 opnd(sum).c_str());
            return val(m, synth_ptr_il_type(skip_typerefs(expr->type)));
          }
          if (!idx_int_const) {
            if (base_ty->kind == (a_type_kind)tk_pointer &&
                pointee_index_step_illegal(
                    skip_typerefs(base_ty->variant.pointer.type))) {
              a_type_ptr pointee =
                  skip_typerefs(base_ty->variant.pointer.type);
              return scaled_byte_addr(base, idx, (unsigned long long)pointee->size,
                                      skip_typerefs(expr->type));
            }
            return gep(base, skip_typerefs(expr->type),
                       "index %" + std::to_string(index_wide_value(idx)));
          }
          // A negative constant index goes through scaled byte
          // arithmetic (ConstIndex steps are unsigned).
          a_targ_size_t elem_size =
              base_pointee_erased(base_expr->type)
                  ? skip_typerefs(base_ty->variant.pointer.type)->size
                  : skip_typerefs(expr->type)->size;
          a_type i64t = synth_int_type(64, TRUE);
          if (idx.int_val < 0) {
            // Scale the negative index by the element size.
            Val wide = convert(idx, idx.ty, &i64t);
            long long scale = (long long)elem_size;
            if (scale != 1) {
              Val n_scale = int_const(scale, &i64t);
              ensure_open();
              int s = new_value();
              emit("%%%d:i64 = mul %s, %s", s, opnd(wide).c_str(),
                   opnd(n_scale).c_str());
              wide = val(s, &i64t);
            }
            Val base_int = convert(base, base.ty, &i64t);
            ensure_open();
            int n = new_value();
            emit("%%%d:i64 = add %s, %s", n, opnd(base_int).c_str(),
                 opnd(wide).c_str());
            Val sum = val(n, &i64t);
            ensure_open();
            int m = new_value();
            emit("%%%d:ptr(%s) = inttoptr %s", m, ty_name(expr->type).c_str(),
                 opnd(sum).c_str());
            return val(m, synth_ptr_il_type(skip_typerefs(expr->type)));
          }
          if (base_ty->kind == (a_type_kind)tk_pointer &&
              pointee_index_step_illegal(
                  skip_typerefs(base_ty->variant.pointer.type))) {
            // The pointee erased to void, or is a struct/array whose
            // stride gep cannot express: scale bytes explicitly.
            return scaled_byte_addr(base, idx, (unsigned long long)elem_size,
                                    expr->type);
          }
          // GEP strides by the element size for both array and
          // pointer bases.
          return gep(base, skip_typerefs(expr->type),
                     std::to_string(idx.int_val));
        }
        case eok_vector_subscript: {
          a_type_ptr vt = skip_typerefs(op1->type);
          if (vt->kind != (a_type_kind)tk_vector) {
            unsupported("vector subscript on a non-vector value");
          }
          Val base;
          if (op1->is_lvalue || op1->is_xvalue) {
            base = place(op1);
          } else if (vt->size > 16) {
            base = eval(op1);
          } else {
            Val value = eval(op1);
            base = alloca(vt);
            store(base, value);
          }
          a_type_ptr elem = skip_typerefs(expr->type);
          unsigned long long elem_size = (unsigned long long)elem->size;
          base = vector_address(base);
          Val idx = eval(op1->next);
          if (idx.const_kind == Val::IntC) {
            if (idx.int_val < 0) unsupported("negative vector lane index");
            return byte_offset_addr(
                base, (unsigned long long)idx.int_val * elem_size, elem);
          }
          return scaled_byte_addr(base, idx, elem_size, elem);
        }
        case eok_comma:
          eval(op1);
          if (terminated) return val(-1, expr->type);
          return place(op1->next);
        case eok_array_to_pointer: {
          a_type_ptr op_ty = skip_typerefs(op1->type);
          if (op_ty->kind == (a_type_kind)tk_array) {
            Val base = place(op1);
            return gep(base, op_ty->variant.array.element_type, "0");
          }
          return eval(op1);
        }
        case eok_lvalue_cast:
        case eok_lvalue_adjust:
          return place(op1);
        case eok_address_of:
          return place(op1);
        default:
          unsupported_f("operation %d used as an lvalue",
                        (int)expr->variant.operation.kind);
      }
    }
    case enk_param_ref: {
      unsigned num = expr->variant.param_ref.param_num;
      if (num == 0 || num > params.size()) {
        unsupported_f("param_ref %u out of range", num);
      }
      return var_storage(params[num - 1]);
    }
    case enk_statement:
      return statement_expr(expr, /*want_place=*/true);
    default:
      unsupported_f("expression kind %d used as an lvalue", (int)expr->kind);
  }
}

Val FuncEmitter::statement_expr(an_expr_node_ptr expr, bool want_place) {
  a_statement_ptr block = expr->variant.statement;
  bool glvalue = want_place || expr->is_lvalue || expr->is_xvalue;
  bool has_value =
      glvalue || skip_typerefs(expr->type)->kind != (a_type_kind)tk_void;
  // A glvalue result stores the result's address; a scalar prvalue
  // stores the value; an aggregate prvalue is memcpy'd (its value is
  // the address of the storage to copy from).
  a_type_ptr slot_ty = glvalue ? synth_ptr_il_type(expr->type) : expr->type;
  Val slot = alloca(slot_ty);
  stmt_expr_ctx.push_back({slot, want_place});
  declare_block_locals(block);
  walk_statements(block->variant.block.statements);
  stmt_expr_ctx.pop_back();
  Val res = load(slot, slot_ty);
  return glvalue ? val(res.n, expr->type) : res;
}

Val FuncEmitter::eval(an_expr_node_ptr expr) {
  switch (expr->kind) {
    case enk_constant: {
      a_constant_ptr con = expr->variant.constant.ptr;
      while (con->kind == (a_constant_repr_kind)ck_template_param &&
             con->variant.template_param.kind ==
                 (a_template_param_constant_kind)tpck_dependent_constant) {
        con = con->variant.template_param.variant.constant;
      }
      switch (con->kind) {
        case ck_integer:
          // A zero integer cast to a pointer type is a null pointer;
          // any other value is an absolute address.
          if (skip_typerefs(con->type)->kind == (a_type_kind)tk_pointer) {
            long long value = (long long)int_const_text_value(con);
            if (value == 0) return const_misc_val(con->type, "null");
            return const_int_val(value, con->type);
          }
          return const_int_val(int_const_value(con), con->type);
        case ck_float: {
          Bits128 bits = 0;
          std::memcpy(&bits, con->variant.float_value.bytes,
                      (size_t)float_kind_bytes(
                          skip_typerefs(con->type)->variant.float_kind));
          return float_const_bits(skip_typerefs(con->type)->variant.float_kind,
                                  bits);
        }
        case ck_string: {
          // A string literal is an array glvalue; its value is the
          // address of the synthesized global.
          Val slot = string_slot(con);
          if (expr->is_lvalue || expr->is_xvalue) return slot;
          return gep(slot,
                     skip_typerefs(string_array_il_type(con))
                         ->variant.array.element_type,
                     "0");
        }
        case ck_address: {
          Val base;
          if (con->variant.address.kind == (an_address_base_kind)abk_variable) {
            base = var_storage(con->variant.address.variant.variable);
          } else if (con->variant.address.kind ==
                     (an_address_base_kind)abk_routine) {
            base = call_addr(con->variant.address.variant.routine);
          } else if (con->variant.address.kind ==
                     (an_address_base_kind)abk_constant) {
            a_constant_ptr inner = con->variant.address.variant.constant;
            if (inner->kind != (a_constant_repr_kind)ck_string) {
              unsupported("address-of-nonstring constant");
            }
            base = string_slot(inner);
          } else {
            unsupported_f("address constant kind %d",
                          (int)con->variant.address.kind);
          }
          if (con->variant.address.offset != 0) {
            a_type i64 = synth_int_type(64, TRUE);
            Val as_int = convert(base, base.ty, &i64);
            Val off = int_const((long long)con->variant.address.offset, &i64);
            ensure_open();
            int n = new_value();
            emit("%%%d:i64 = add %s, %s", n, opnd(as_int).c_str(),
                 opnd(off).c_str());
            Val sum = val(n, &i64);
            return convert(sum, &i64, expr->type);
          }
          return convert(base, base.ty, expr->type);
        }
        case ck_void:
          // A folded "(void)" prvalue; its value is always discarded.
          return val(-1, con->type);
        default:
          unsupported_f("constant kind %d in an expression", (int)con->kind);
      }
    }
    case enk_variable: {
      a_variable_ptr var = expr->variant.variable.ptr;
      bool glvalue = expr->is_lvalue || expr->is_xvalue;
      if (glvalue) return var_storage(var);
      if (skip_typerefs(expr->type)->kind == (a_type_kind)tk_vector &&
          type_is_aggregate(skip_typerefs(expr->type))) {
        return var_storage(var);
      }
      return load(var_storage(var), expr->type);
    }
    case enk_param_ref: {
      unsigned num = expr->variant.param_ref.param_num;
      if (num == 0 || num > params.size()) {
        unsupported_f("param_ref %u out of range", num);
      }
      a_variable_ptr var = params[num - 1];
      bool glvalue = expr->is_lvalue || expr->is_xvalue;
      if (glvalue) return var_storage(var);
      if (skip_typerefs(expr->type)->kind == (a_type_kind)tk_vector &&
          type_is_aggregate(skip_typerefs(expr->type))) {
        return var_storage(var);
      }
      return load(var_storage(var), expr->type);
    }
    case enk_routine:
      return call_addr(expr->variant.routine.ptr);
    case enk_result_of_overriding_function: {
      // Body of a covariant-return thunk: call the overriding routine
      // with this wrapper's parameters. The surrounding IL casts the
      // result to the overridden (base) return type.
      a_routine_ptr underlying =
          func_rout != NULL ? func_rout->overriding_function_for_wrapper
                            : NULL;
      if (underlying == NULL) {
        unsupported("covariant thunk without an overriding routine");
      }
      an_expr_node_ptr selector = alloc_expr_node((an_expr_node_kind)enk_routine);
      selector->type = underlying->type;
      selector->variant.routine.ptr = underlying;
      an_expr_node_ptr args = NULL;
      an_expr_node_ptr tail = NULL;
      for (size_t i = 0; i < params.size(); i++) {
        an_expr_node_ptr arg =
            alloc_expr_node((an_expr_node_kind)enk_param_ref);
        arg->type = params[i]->type;
        arg->variant.param_ref.param_num = (unsigned)(i + 1);
        if (tail != NULL) tail->next = arg; else args = arg;
        tail = arg;
      }
      return call_emit(selector, args, expr->type);
    }
    case enk_object_lifetime: {
      // A temporary lifetime bound around a subexpression. Make the
      // lifetime visible while the wrapped expression is evaluated so
      // unwind cleanup can classify its destructor entries.
      an_object_lifetime_ptr lt = expr->variant.object_lifetime.ptr;
      LifetimeScope lifetime;
      bool pushed = lt != NULL;
      if (pushed) {
        lifetime.lifetime = lt;
        lifetime_scopes.push_back(&lifetime);
      }
      Val result = eval(expr->variant.object_lifetime.expr);
      if (pushed) lifetime_scopes.pop_back();
      return result;
    }
    case enk_throw:
      emit_throw(expr);
      return val(-1, expr->type);
    case enk_lowered_eh_construct: {
      auto &le = expr->variant.lowered_eh;
      switch (le.kind) {
        case leck_caught_object_address:
          if (!in_catch) {
            unsupported("caught-object address outside a catch clause");
          }
          return caught_object;
        case leck_thrown_object_address:
          if (!in_throw) {
            unsupported("thrown-object address outside a throw");
          }
          return thrown_object;
        case leck_catch_epilogue:
          ensure_open();
          ++invoke_suppress;
          emit("call.ext @__cxa_end_catch");
          --invoke_suppress;
          return val(-1, expr->type);
        case leck_internal_try: {
          an_expr_node_ptr try_expr = le.variant.try_and_catch_expr;
          an_expr_node_ptr catch_expr =
              try_expr != NULL ? try_expr->next : NULL;
          ensure_open();
          EhScope *scope = new EhScope();
          scope->cleanup_expr = catch_expr;
          scope->lifetime_base = lifetime_scopes.size();
          scope->cleanup_base = active_cleanup_attrs.size();
          eh_scopes.push_back(scope);
          if (try_expr != NULL) eval(try_expr);
          eh_scopes.pop_back();
          return val(-1, expr->type);
        }
        case leck_initialization_completed:
          // A constructor-call initialization is complete only now; the
          // matching destruction may run if a later call unwinds.
          constructed.emplace(le.variant.dynamic_init, true);
          return val(-1, expr->type);
        case leck_cleanup_state:
        case leck_unreachable_cleanup_state:
          set_cleanup_state(le.variant.cleanup_ptr);
          return val(-1, expr->type);
        case leck_function_prologue:
        case leck_function_epilogue:
        case leck_try_epilogue:
        case leck_exception_caught:
        case leck_exception_started:
          // No runtime state in this scheme: cleanups are emitted as
          // explicit unwind paths from each invoke.
          return val(-1, expr->type);
      }
      unsupported_f("lowered EH construct kind %d", (int)le.kind);
    }
    case enk_builtin_operation: {
      auto &bo = expr->variant.builtin_operation;
      a_type_ptr vt = skip_typerefs(expr->type);
      if (vt->kind != (a_type_kind)tk_vector) {
        unsupported_f("builtin operation %d without a vector result",
                      (int)bo.kind);
      }
      a_type_ptr elem = skip_typerefs(vt->variant.vector.element_type);
      unsigned long long n = (unsigned long long)vt->size / elem->size;
      unsigned long long elem_size = (unsigned long long)elem->size;
      Val out = alloca(vt);
      if (bo.kind == (a_builtin_operation_kind)bok_builtin_shufflevector) {
        an_expr_node_ptr lhs_expr = bo.operands;
        an_expr_node_ptr rhs_expr =
            lhs_expr != NULL ? lhs_expr->next : NULL;
        if (lhs_expr == NULL || rhs_expr == NULL) {
          unsupported("__builtin_shufflevector without two vectors");
        }
        Val lhs = eval(lhs_expr);
        Val rhs = eval(rhs_expr);
        a_type_ptr lhs_ty = skip_typerefs(lhs_expr->type);
        a_type_ptr rhs_ty = skip_typerefs(rhs_expr->type);
        if (lhs_ty->kind != (a_type_kind)tk_vector ||
            rhs_ty->kind != (a_type_kind)tk_vector) {
          unsupported("__builtin_shufflevector on a non-vector operand");
        }
        a_type_ptr lhs_elem =
            skip_typerefs(lhs_ty->variant.vector.element_type);
        a_type_ptr rhs_elem =
            skip_typerefs(rhs_ty->variant.vector.element_type);
        unsigned long long lhs_lanes =
            (unsigned long long)lhs_ty->size / lhs_elem->size;
        unsigned long long rhs_lanes =
            (unsigned long long)rhs_ty->size / rhs_elem->size;
        unsigned long long total_lanes = lhs_lanes + rhs_lanes;
        a_type arr_obj;
        std::memset(&arr_obj, 0, sizeof(arr_obj));
        arr_obj.kind = (a_type_kind)tk_array;
        arr_obj.size = (a_targ_size_t)(total_lanes * elem_size);
        arr_obj.alignment = elem->alignment;
        arr_obj.variant.array.element_type = elem;
        arr_obj.variant.array.variant.number_of_elements =
            (a_targ_size_t)total_lanes;
        Val data = alloca(&arr_obj);
        memcpy_bytes(byte_offset_addr(data, 0, vt),
                     vector_storage(lhs, lhs_expr->type),
                     (unsigned long long)lhs_ty->size);
        memcpy_bytes(byte_offset_addr(data, lhs_lanes * elem_size, vt),
                     vector_storage(rhs, rhs_expr->type),
                     (unsigned long long)rhs_ty->size);
        unsigned long long k = 0;
        for (an_expr_node_ptr idx = rhs_expr->next; idx != NULL && k < n;
             idx = idx->next, k++) {
          if (idx->kind != (an_expr_node_kind)enk_constant) {
            unsupported("__builtin_shufflevector with a nonconstant index");
          }
          a_constant_ptr c = idx->variant.constant.ptr;
          if (c->kind != (a_constant_repr_kind)ck_integer) {
            unsupported("__builtin_shufflevector with a noninteger index");
          }
          unsigned long long at = int_const_text_value(c);
          if (at >= total_lanes) {
            unsupported("__builtin_shufflevector lane out of range");
          }
          Val lane = load(byte_offset_addr(data, at * elem_size, elem), elem);
          vector_lane_store(out, vt, k, lane);
        }
        return vector_result(out, vt);
      }
      if (bo.kind == (a_builtin_operation_kind)bok_builtin_shuffle) {
        an_expr_node_ptr a_expr = bo.operands;
        an_expr_node_ptr b_expr = a_expr != NULL ? a_expr->next : NULL;
        an_expr_node_ptr c_expr =
            b_expr != NULL ? b_expr->next : NULL;
        if (a_expr == NULL || b_expr == NULL) {
          unsupported("__builtin_shuffle without data and mask");
        }
        Val data1 = eval(a_expr);
        Val data2;
        Val mask;
        unsigned long long total = n;
        if (c_expr != NULL) {
          data2 = eval(b_expr);
          mask = eval(c_expr);
          total = n * 2;
        } else {
          mask = eval(b_expr);
        }
        a_type arr_obj;
        std::memset(&arr_obj, 0, sizeof(arr_obj));
        arr_obj.kind = (a_type_kind)tk_array;
        arr_obj.size = (a_targ_size_t)(total * elem_size);
        arr_obj.alignment = elem->alignment;
        arr_obj.variant.array.element_type = elem;
        arr_obj.variant.array.variant.number_of_elements =
            (a_targ_size_t)total;
        Val data = alloca(&arr_obj);
        memcpy_bytes(byte_offset_addr(data, 0, vt),
                     vector_storage(data1, a_expr->type),
                     (unsigned long long)vt->size);
        if (c_expr != NULL) {
          memcpy_bytes(byte_offset_addr(data, n * elem_size, vt),
                       vector_storage(data2, b_expr->type),
                       (unsigned long long)vt->size);
        }
        a_type i64 = synth_int_type(64, TRUE);
        a_type_ptr mask_ty =
            skip_typerefs((c_expr != NULL ? c_expr : b_expr)->type);
        a_type_ptr mask_elem =
            skip_typerefs(mask_ty->variant.vector.element_type);
        for (unsigned long long k = 0; k < n; k++) {
          Val mask_lane = vector_lane_load(mask, mask_ty, k);
          Val idx = convert(mask_lane, mask_elem, &i64);
          Val total_v = int_const((long long)total, &i64);
          ensure_open();
          int rn = new_value();
          emit("%%%d:i64 = urem %s, %s", rn, opnd(idx).c_str(),
               opnd(total_v).c_str());
          Val src = scaled_byte_addr(data, val(rn, &i64), elem_size, elem);
          Val lane = load(src, elem);
          vector_lane_store(out, vt, k, lane);
        }
        return vector_result(out, vt);
      }
      if (bo.kind == (a_builtin_operation_kind)bok_builtin_convertvector) {
        an_expr_node_ptr src_expr = bo.operands;
        if (src_expr == NULL || src_expr->next == NULL ||
            src_expr->next->kind != (an_expr_node_kind)enk_type_operand) {
          unsupported("__builtin_convertvector without a target type");
        }
        a_type_ptr src_ty = skip_typerefs(src_expr->type);
        a_type_ptr dst_ty = skip_typerefs(
            src_expr->next->variant.type_operand.type);
        if (src_ty->kind != (a_type_kind)tk_vector ||
            dst_ty->kind != (a_type_kind)tk_vector) {
          unsupported("__builtin_convertvector on a non-vector type");
        }
        a_type_ptr src_elem =
            skip_typerefs(src_ty->variant.vector.element_type);
        a_type_ptr dst_elem =
            skip_typerefs(dst_ty->variant.vector.element_type);
        unsigned long long src_lanes =
            (unsigned long long)src_ty->size / src_elem->size;
        unsigned long long dst_lanes =
            (unsigned long long)dst_ty->size / dst_elem->size;
        if (dst_lanes > src_lanes) {
          unsupported("__builtin_convertvector widening lane count");
        }
        Val src = eval(src_expr);
        Val res_slot = alloca(dst_ty);
        for (unsigned long long i = 0; i < dst_lanes; i++) {
          Val lane = vector_lane_load(src, src_ty, i);
          Val converted = convert(lane, src_elem, dst_elem);
          vector_lane_store(res_slot, dst_ty, i, converted);
        }
        return vector_result(res_slot, dst_ty);
      }
      unsupported_f("builtin operation %d", (int)bo.kind);
    }
    case enk_vla_dealloc: {
      a_variable_ptr var = expr->variant.vla_variable;
      if (var != NULL && var->is_vla) {
        Val ptr = var_storage(var);
        ptr = convert(ptr, ptr.ty, void_ptr_il_type());
        ensure_open();
        ++invoke_suppress;
        emit("call.ext @free ptr(void) %%%d", ptr.n);
        --invoke_suppress;
      }
      return val(-1, expr->type);
    }
    case enk_sizeof:
    case enk_datasizeof: {
      auto &si = expr->variant.sizeof_info;
      a_type_ptr ty = si.is_type ? si.variant.type : si.variant.expr->type;
      if (skip_typerefs(ty)->kind == (a_type_kind)tk_array &&
          (skip_typerefs(ty)->variant.array.is_vla ||
           skip_typerefs(ty)->variant.array.is_variable_size_array)) {
        Val bytes;
        if (!vla_type_byte_size(ty, &bytes)) {
          unsupported("sizeof a VLA with an unavailable runtime bound");
        }
        return convert(bytes, bytes.ty, expr->type);
      }
      unsupported("nonconstant sizeof/datasizeof expression");
    }
    case enk_operation:
      break; // handled below
    case enk_statement:
      return statement_expr(expr, /*want_place=*/false);
    case enk_temp_init:
      unsupported("enk_temp_init survived lowering");
    default:
      unsupported_f("expression kind %d", (int)expr->kind);
  }

  an_expr_operator_kind op = expr->variant.operation.kind;
  an_expr_node_ptr op1 = expr->variant.operation.operands;
  an_expr_node_ptr op2 = op1 != NULL ? op1->next : NULL;
  an_expr_node_ptr op3 = op2 != NULL ? op2->next : NULL;
  a_type_ptr result_ty = expr->type;

  switch (op) {
    case eok_add:
    case eok_subtract:
    case eok_multiply:
    case eok_divide:
    case eok_remainder:
    case eok_and:
    case eok_or:
    case eok_xor:
    case eok_shiftl:
    case eok_shiftr: {
      Val a = eval(op1);
      Val b = eval(op2);
      return binop(op, a, b, result_ty, op1->type);
    }
    case eok_vector_eq:
    case eok_vector_ne:
    case eok_vector_gt:
    case eok_vector_lt:
    case eok_vector_ge:
    case eok_vector_le: {
      Val a = eval(op1);
      Val b = eval(op2);
      return vector_compare(op, a, b, result_ty);
    }
    case eok_vector_fill:
      return splat_val(eval(op1), result_ty);
    case eok_vector_not:
      return vector_logical(op, eval(op1), Val(), result_ty);
    case eok_vector_land:
    case eok_vector_lor:
      return vector_logical(op, eval(op1), eval(op2), result_ty);
    case eok_negate: {
      Val a = eval(op1);
      a_type_ptr ty = skip_typerefs(result_ty);
      bool is_float = ty->kind == (a_type_kind)tk_float;
      if (ty->kind == (a_type_kind)tk_vector) {
        is_float = skip_typerefs(ty->variant.vector.element_type)->kind ==
                   (a_type_kind)tk_float;
      }
      const char *name = is_float ? "fneg" : "neg";
      int n = new_value();
      ensure_open();
      emit("%%%d:%s = %s %s", n, ty_name(ty).c_str(), name, opnd(a).c_str());
      return val(n, ty);
    }
    case eok_complement: {
      Val a = eval(op1);
      int n = new_value();
      ensure_open();
      emit("%%%d:%s = not %s", n, ty_name(result_ty).c_str(),
           opnd(a).c_str());
      return val(n, result_ty);
    }
    case eok_unary_plus:
      return eval(op1);
    case eok_not: {
      Val b = to_bool(eval(op1));
      if (b.const_kind == Val::IntC) {
        return int_const(b.int_val ? 0 : 1, result_ty);
      }
      // Logical negation: `not` in MIR is bitwise, which would turn a
      // canonical bool 1 into 0xfe (still truthy). Compare with zero.
      a_type bty = synth_bool_type();
      ensure_open();
      int n = new_value();
      emit("%%%d:bool = icmp.eq %s, 0", n, opnd(b).c_str());
      return convert(val(n, &bty), &bty, result_ty);
    }
    case eok_cast: {
      // `eok_cast` also spells the implicit lvalue-to-rvalue conversion
      // EDG inserts for `?:` arms and similar spots: reading an lvalue
      // operand yields the stored value, not its address, and the
      // source and result types are identical so `convert` alone would
      // pass the address through.
      Val v = eval(op1);
      a_type_ptr from = skip_typerefs(op1->type);
      if (yields_place(op1) && !type_is_aggregate(from) &&
          from->kind != (a_type_kind)tk_array) {
        v = load(v, op1->type);
      }
      return convert(v, op1->type, result_ty);
    }
    case eok_lvalue_cast:
    case eok_lvalue_adjust:
      // An lvalue-preserving conversion; the address is unchanged.
      return place(expr);
    case eok_address_of: {
      if (op1->kind == (an_expr_node_kind)enk_routine) {
        return call_addr(op1->variant.routine.ptr);
      }
      return place(op1);
    }
    case eok_indirect: {
      // *p as an rvalue: load through the pointer (aggregates load as
      // their address-typed value). An empty class has no state, so a
      // copy of it is a no-op even when the pointer is null.
      if (type_is_empty_class(result_ty)) return undef_val(result_ty);
      Val ptr = eval(op1);
      if (skip_typerefs(result_ty)->kind == (a_type_kind)tk_vector &&
          type_is_aggregate(skip_typerefs(result_ty))) {
        return ptr;
      }
      a_type_ptr opty = skip_typerefs(op1->type);
      if (opty->kind == (a_type_kind)tk_pointer) {
        opty = skip_typerefs(opty->variant.pointer.type);
      }
      // A dereferenced pointer to routine (or a reference to one) is a
      // function designator: the operand already is the address, so no
      // memory is read. EDG sometimes types the operand as the routine
      // and sometimes as the pointer, so also accept a routine result.
      if (opty->kind == (a_type_kind)tk_routine ||
          skip_typerefs(result_ty)->kind == (a_type_kind)tk_routine) {
        return convert(ptr, ptr.ty, result_ty);
      }
      if (op1->kind == (an_expr_node_kind)enk_constant &&
          op1->variant.constant.ptr != NULL &&
          op1->variant.constant.ptr->kind == (a_constant_repr_kind)ck_address &&
          op1->variant.constant.ptr->variant.address.kind ==
              (an_address_base_kind)abk_routine) {
        return ptr;
      }
      return load(ptr, result_ty);
    }
    case eok_dot_field:
    case eok_points_to_field: {
      BitRef bf;
      if (bitfield_ref(expr, &bf)) return bitfield_load(bf, result_ty);
      Val addr = place(expr);
      if (expr->is_lvalue || expr->is_xvalue) return addr;
      return load(addr, result_ty);
    }
    case eok_subscript:
    case eok_vector_subscript: {
      Val addr = place(expr);
      if (expr->is_lvalue || expr->is_xvalue) return addr;
      return load(addr, result_ty);
    }
    case eok_array_to_pointer:
      return place(expr);
    case eok_assign: {
      // C++17 evaluates the right operand before the left.
      Val src = eval(op2);
      BitRef bf;
      if (bitfield_ref(op1, &bf)) {
        bitfield_store(bf, src, op2->type);
        return src;
      }
      Val dst = place(op1);
      a_type_ptr ty = skip_typerefs(result_ty);
      if (type_is_aggregate(ty)) {
        memcpy_bytes(dst, src, (unsigned long long)ty->size);
      } else {
        store(dst, src);
      }
      return src;
    }
    case eok_add_assign:
    case eok_subtract_assign:
    case eok_multiply_assign:
    case eok_divide_assign:
    case eok_remainder_assign:
    case eok_and_assign:
    case eok_or_assign:
    case eok_xor_assign:
    case eok_shiftl_assign:
    case eok_shiftr_assign: {
      Val rhs = eval(op2);
      BitRef bf;
      bool bitfield = bitfield_ref(op1, &bf);
      Val dst = bitfield ? bf.unit : place(op1);
      Val old = bitfield ? bitfield_load(bf, op1->type) : load(dst, op1->type);
      // The IL enum orders shiftl/shiftr between remainder and and/or/xor
      // (`>>=` must not become `|=`); spell the mapping out instead of
      // indexing by the enum offset.
      an_expr_operator_kind plain;
      switch (op) {
        case eok_add_assign: plain = eok_add; break;
        case eok_subtract_assign: plain = eok_subtract; break;
        case eok_multiply_assign: plain = eok_multiply; break;
        case eok_divide_assign: plain = eok_divide; break;
        case eok_remainder_assign: plain = eok_remainder; break;
        case eok_shiftl_assign: plain = eok_shiftl; break;
        case eok_shiftr_assign: plain = eok_shiftr; break;
        case eok_and_assign: plain = eok_and; break;
        case eok_or_assign: plain = eok_or; break;
        default: plain = eok_xor; break;
      }
      Val newv = binop(plain, old, rhs, op1->type, op1->type);
      if (bitfield) {
        bitfield_store(bf, newv, op1->type);
      } else {
        store(dst, newv);
      }
      return newv;
    }
    case eok_padd_assign:
    case eok_psubtract_assign: {
      BitRef bf;
      bool bitfield = bitfield_ref(op1, &bf);
      Val dst = bitfield ? bf.unit : place(op1);
      Val old = bitfield ? bitfield_load(bf, op1->type) : load(dst, op1->type);
      Val idx = eval(op2);
      Val newv = pointer_arith(
          op == (an_expr_operator_kind)eok_padd_assign ? eok_padd : eok_psubtract,
          old, idx, op1->type);
      if (bitfield) {
        bitfield_store(bf, newv, op1->type);
      } else {
        store(dst, newv);
      }
      return newv;
    }
    case eok_pre_incr:
    case eok_pre_decr:
    case eok_post_incr:
    case eok_post_decr: {
      BitRef bf;
      bool bitfield = bitfield_ref(op1, &bf);
      Val dst = bitfield ? bf.unit : place(op1);
      Val old = bitfield ? bitfield_load(bf, op1->type) : load(dst, op1->type);
      bool incr = op == (an_expr_operator_kind)eok_pre_incr ||
                  op == (an_expr_operator_kind)eok_post_incr;
      Val newv = incr ? increment(old, TRUE) : increment(old, FALSE);
      if (bitfield) {
        bitfield_store(bf, newv, op1->type);
        if (op == (an_expr_operator_kind)eok_pre_incr ||
            op == (an_expr_operator_kind)eok_pre_decr) {
          newv = bitfield_load(bf, op1->type);
        }
      } else {
        store(dst, newv);
      }
      return op == (an_expr_operator_kind)eok_pre_incr ||
                     op == (an_expr_operator_kind)eok_pre_decr
                 ? newv
                 : old;
    }
    case eok_padd:
    case eok_psubtract: {
      Val a = eval(op1);
      Val b = eval(op2);
      if (op == (an_expr_operator_kind)eok_padd &&
          skip_typerefs(op1->type)->kind != (a_type_kind)tk_pointer &&
          skip_typerefs(op2->type)->kind == (a_type_kind)tk_pointer) {
        return pointer_arith(op, b, a, result_ty);
      }
      return pointer_arith(op, a, b, result_ty);
    }
    case eok_pdiff: {
      a_type i64 = synth_int_type(64, TRUE);
      Val a = convert(eval(op1), op1->type, &i64);
      Val b = convert(eval(op2), op2->type, &i64);
      ensure_open();
      int n = new_value();
      emit("%%%d:i64 = sub %%%d, %%%d", n, a.n, b.n);
      Val diff = val(n, &i64);
      a_type_ptr pty = skip_typerefs(op1->type);
      a_targ_size_t elem_size = 1;
      if (pty->kind == (a_type_kind)tk_pointer) {
        elem_size = skip_typerefs(pty->variant.pointer.type)->size;
      }
      Val size = int_const((long long)elem_size, &i64);
      ensure_open();
      int m = new_value();
      emit("%%%d:i64 = sdiv %s, %s", m, opnd(diff).c_str(),
           opnd(size).c_str());
      return convert(val(m, &i64), &i64, result_ty);
    }
    case eok_eq:
    case eok_ne:
    case eok_lt:
    case eok_le:
    case eok_gt:
    case eok_ge: {
      Val a = eval(op1);
      Val b = eval(op2);
      a_type_ptr cmp_ty = skip_typerefs(op1->type);
      if (cmp_ty->kind == (a_type_kind)tk_float) {
        const char *pred;
        switch (op) {
          case eok_eq: pred = "eq"; break;
          case eok_ne: pred = "ne"; break;
          case eok_lt: pred = "lt"; break;
          case eok_le: pred = "le"; break;
          case eok_gt: pred = "gt"; break;
          default: pred = "ge"; break;
        }
        return fcmp(pred, a, b, result_ty);
      }
      if (cmp_ty->kind == (a_type_kind)tk_pointer) {
        a_type i64 = synth_int_type(64, TRUE);
        a = convert(a, cmp_ty, &i64);
        b = convert(b, op2->type, &i64);
        cmp_ty = &i64;
      }
      const char *pred;
      bool sign = il_int_signed(cmp_ty);
      switch (op) {
        case eok_eq: pred = "eq"; break;
        case eok_ne: pred = "ne"; break;
        case eok_lt: pred = sign ? "slt" : "ult"; break;
        case eok_le: pred = sign ? "sle" : "ule"; break;
        case eok_gt: pred = sign ? "sgt" : "ugt"; break;
        default: pred = sign ? "sge" : "uge"; break;
      }
      return icmp(pred, a, b, result_ty);
    }
    case eok_land:
    case eok_lor: {
      Val a = to_bool(eval(op1));
      a_type bty = synth_bool_type();
      Val slot = alloca(&bty);
      store(slot, a);
      int b_rhs = new_block();
      int b_end = new_block();
      if (op == (an_expr_operator_kind)eok_land) {
        emit_brif(a, b_rhs, -1, b_end, -1);
      } else {
        emit_brif(a, b_end, -1, b_rhs, -1);
      }
      start_block(b_rhs);
      Val b = to_bool(eval(op2));
      store(slot, b);
      start_block(b_end);
      Val res = load(slot, &bty);
      return convert(res, &bty, result_ty);
    }
    case eok_vector_question: {
      a_type_ptr vt = skip_typerefs(result_ty);
      if (vt->kind != (a_type_kind)tk_vector) {
        unsupported("vector conditional without a vector result");
      }
      a_type_ptr elem = skip_typerefs(vt->variant.vector.element_type);
      bool is_float = elem->kind == (a_type_kind)tk_float;
      a_type img_obj;
      a_type_ptr img = vt;
      a_type elem_int_obj;
      if (is_float) {
        unsigned bits = (unsigned)elem->size * 8;
        elem_int_obj = synth_int_type(bits, FALSE);
        elem_int_obj.size = (a_targ_size_t)(bits / 8);
        elem_int_obj.alignment = (a_targ_size_t)(bits / 8);
        std::memset(&img_obj, 0, sizeof(img_obj));
        img_obj.kind = (a_type_kind)tk_vector;
        img_obj.size = vt->size;
        img_obj.alignment = vt->alignment;
        img_obj.variant.vector.element_type = &elem_int_obj;
        img_obj.variant.vector.kind = (a_vector_kind)vk_gnu;
        img = &img_obj;
      }
      Val mask = convert(eval(op1), op1->type, img);
      Val a = eval(op2);
      Val b = eval(op3);
      a = convert(a, op2->type, img);
      b = convert(b, op3->type, img);
      a_type_ptr ielem = skip_typerefs(img->variant.vector.element_type);
      Val all = splat_val(int_const(-1, ielem), img);
      ensure_open();
      int nn = new_value();
      emit("%%%d:%s = xor %s, %s", nn, ty_name(img).c_str(),
           opnd(mask).c_str(), opnd(all).c_str());
      Val nmask = val(nn, img);
      Val av = vector_binop(eok_and, a, mask, img, img);
      Val bv = vector_binop(eok_and, b, nmask, img, img);
      Val res = vector_binop(eok_or, av, bv, img, img);
      return is_float ? convert(res, img, result_ty) : res;
    }
    case eok_question: {
      a_type_ptr qty = skip_typerefs(result_ty);
      if (func_rout != NULL &&
          !(qty->kind == (a_type_kind)tk_pointer &&
            qty->variant.pointer.is_reference)) {
        a_type_ptr ret = skip_typerefs(skip_typerefs(func_rout->type)
                                          ->variant.routine.return_type);
        if (ret->kind == (a_type_kind)tk_pointer &&
            ret->variant.pointer.is_reference) {
          qty = ret;
        }
      }
      if (qty->kind == (a_type_kind)tk_pointer &&
          qty->variant.pointer.is_reference) {
        auto is_null_arm = [](an_expr_node_ptr e) -> bool {
          while (e != NULL &&
                 (e->kind == (an_expr_node_kind)enk_operation) &&
                 (e->variant.operation.kind == (an_expr_operator_kind)eok_cast ||
                  e->variant.operation.kind ==
                      (an_expr_operator_kind)eok_lvalue_cast)) {
            e = e->variant.operation.operands;
          }
          return e != NULL && e->kind == (an_expr_node_kind)enk_constant &&
                 e->variant.constant.ptr != NULL &&
                 e->variant.constant.ptr->kind ==
                     (a_constant_repr_kind)ck_integer &&
                 skip_typerefs(e->variant.constant.ptr->type)->kind ==
                     (a_type_kind)tk_pointer &&
                 int_const_text_value(e->variant.constant.ptr) == 0;
        };
        bool then_null = is_null_arm(op2);
        bool else_null = is_null_arm(op3);
        if (then_null != else_null) {
          an_expr_node_ptr chosen = then_null ? op3 : op2;
          return convert(eval_rvalue(chosen), chosen->type, result_ty);
        }
      }
      Val cond = to_bool(eval(op1));
      bool has_value = skip_typerefs(result_ty)->kind != (a_type_kind)tk_void;
      Val slot;
      if (has_value) slot = alloca(result_ty);
      int b_then = new_block();
      int b_else = new_block();
      int b_end = new_block();
      emit_brif(cond, b_then, -1, b_else, -1);
      start_block(b_then);
      // A void ?: still evaluates both arms: they carry side effects
      // (EDG lowers EH-protected statements into a setjmp ?:).
      Val tv = eval_rvalue(op2);
      if (has_value && !terminated) {
        tv = convert(tv, op2->type, result_ty);
        store_or_copy(slot, tv, result_ty);
      }
      if (!terminated) emit_br(b_end);
      start_block(b_else);
      Val ev = eval_rvalue(op3);
      if (has_value && !terminated) {
        ev = convert(ev, op3->type, result_ty);
        store_or_copy(slot, ev, result_ty);
      }
      if (!terminated) emit_br(b_end);
      start_block(b_end);
      if (!has_value) return val(-1, result_ty);
      // A glvalue `?:` is the selected arm's place.
      if (expr->is_lvalue || expr->is_xvalue) return slot;
      return load(slot, result_ty);
    }
    case eok_bassign: {
      // Block assignment (copy ctor/assignment lowering): memcpy the
      // source's object bytes into the destination lvalue. The source
      // is an lvalue or an array rvalue; either way its value is the
      // address of the bytes.
      Val dst = place(op1);
      Val src = eval(op2);
      a_type_ptr src_ty = skip_typerefs(op2->type);
      memcpy_bytes(dst, src, (unsigned long long)src_ty->size);
      return val(-1, result_ty);
    }
    case eok_comma:
      eval(op1);
      if (terminated) return val(-1, result_ty);
      return eval(op2);
    case eok_va_start:
    case eok_va_start_single_operand: {
      Val ap = va_list_place(op1);
      ensure_open();
      emit("vastart %%%d", ap.n);
      return val(-1, result_ty);
    }
    case eok_va_arg: {
      Val ap = va_list_place(op1);
      ensure_open();
      int n = new_value();
      emit("%%%d:%s = vaarg %%%d", n, ty_name(result_ty).c_str(), ap.n);
      return val(n, result_ty);
    }
    case eok_va_end: {
      Val ap = va_list_place(op1);
      ensure_open();
      emit("vaend %%%d", ap.n);
      return val(-1, result_ty);
    }
    case eok_va_copy: {
      Val dst = va_list_place(op1);
      Val src = va_list_place(op2);
      ensure_open();
      emit("vacopy %%%d %%%d", dst.n, src.n);
      return val(-1, result_ty);
    }
    case eok_call:
      return call_emit(op1, op1->next, result_ty);
    default:
      unsupported_f("expression operation %d (%s)", (int)op,
                    (int)op <= (int)eok_last ? db_operator_names[(int)op] : "?");
  }
}

// Process-lifetime IL types for values the IL does not carry: void
// and a pointer to it (the MIR spelling of a function address).
a_type_ptr static_void_type() {
  static a_type v = []() {
    a_type t;
    std::memset(&t, 0, sizeof(t));
    t.kind = (a_type_kind)tk_void;
    return t;
  }();
  return &v;
}

a_type_ptr static_funcptr_type() {
  static a_type p = []() {
    a_type t;
    std::memset(&t, 0, sizeof(t));
    t.kind = (a_type_kind)tk_pointer;
    t.variant.pointer.type = static_void_type();
    return t;
  }();
  return &p;
}

// Address of a routine (funcaddr when defined in this TU, externaddr
// otherwise). Function pointers carry no signature in their MIR type.
Val FuncEmitter::call_addr(a_routine_ptr rout) {
  std::string name = routine_symbol_name(rout);
  bool defined = routine_defined_here(rout);
  ensure_open();
  int n = new_value();
  if (defined) {
    emit("%%%d:ptr(void) = funcaddr @%s", n, name.c_str());
  } else {
    emit("%%%d:ptr(void) = externaddr @%s", n, name.c_str());
  }
  return val(n, static_funcptr_type());
}

// +1 / -1 on a scalar or pointer value.
Val FuncEmitter::increment(Val v, bool up) {
  a_type_ptr ty = skip_typerefs(v.ty);
  if (ty->kind == (a_type_kind)tk_pointer) {
    a_type i64 = synth_int_type(64, TRUE);
    Val as_int = convert(v, ty, &i64);
    a_targ_size_t step = skip_typerefs(ty->variant.pointer.type)->size;
    Val off = int_const(up ? (long long)step : -(long long)step, &i64);
    ensure_open();
    int n = new_value();
    emit("%%%d:i64 = add %s, %s", n, opnd(as_int).c_str(), opnd(off).c_str());
    Val sum = val(n, &i64);
    return convert(sum, &i64, ty);
  }
  Val one = ty->kind == (a_type_kind)tk_float
                 ? double_const_to(ty, up ? 1.0 : -1.0)
                 : int_const(up ? 1 : -1, ty);
  return binop(eok_add, v, one, ty, ty);
}

// Pointer +/- integer, scaled by the pointee size.
Val FuncEmitter::pointer_arith(an_expr_operator_kind op, Val base, Val idx,
                               a_type_ptr result_ty) {
  a_type_ptr base_ty = skip_typerefs(base.ty);
  a_type_ptr elem = base_ty->kind == (a_type_kind)tk_pointer
                        ? base_ty->variant.pointer.type
                        : base_ty;
  if (op == (an_expr_operator_kind)eok_padd) {
    if (idx.const_kind == Val::IntC && idx.int_val < 0) {
      Val mag = const_int_val(-idx.int_val, idx.ty);
      return pointer_arith((an_expr_operator_kind)eok_psubtract, base, mag,
                           result_ty);
    }
    if (base_ty->kind == (a_type_kind)tk_pointer &&
        pointee_index_step_illegal(elem)) {
      // Struct/array/void pointees: gep index steps cannot express the
      // stride; scale bytes explicitly. A typedef pointee (std::string)
      // is a typeref whose own size is 0 by definition. The helper takes
      // the result's *pointee* and builds the pointer type from it; handing
      // it the pointer type made the value one level too deep, so a later
      // `p + n` stepped by a pointer size instead of the element size.
      a_type_ptr elem_ty = skip_typerefs(elem);
      a_type_ptr result_pointee = skip_typerefs(result_ty);
      if (result_pointee->kind == (a_type_kind)tk_pointer) {
        result_pointee = result_pointee->variant.pointer.type;
      }
      return scaled_byte_addr(base, idx, (unsigned long long)elem_ty->size,
                              result_pointee);
    }
    bool is_const;
    return gep(base, elem, gep_step(idx, &is_const));
  }
  a_type i64 = synth_int_type(64, TRUE);
  Val as_int = convert(base, base_ty, &i64);
  Val wide = convert(idx, idx.ty, &i64);
  long long scale = (long long)skip_typerefs(elem)->size;
  ensure_open();
  int n = new_value();
  if (wide.const_kind != Val::NotConst) {
    // A constant index folds: base - idx*scale as one address add.
    Val off = const_int_val(-wide.int_val * scale, &i64);
    emit("%%%d:i64 = add %s, %s", n, opnd(as_int).c_str(), opnd(off).c_str());
  } else {
    if (scale != 1) {
      Val n_scale = int_const(scale, &i64);
      ensure_open();
      int s = new_value();
      emit("%%%d:i64 = mul %s, %s", s, opnd(wide).c_str(),
           opnd(n_scale).c_str());
      wide = val(s, &i64);
    }
    emit("%%%d:i64 = neg %%%d", n, wide.n);
    Val neg = val(n, &i64);
    ensure_open();
    int m = new_value();
    emit("%%%d:i64 = add %s, %s", m, opnd(as_int).c_str(), opnd(neg).c_str());
    n = m;
  }
  Val sum = val(n, &i64);
  return convert(sum, &i64, result_ty);
}

// __builtin_clzg(x[, fb]) / __builtin_ctzg(x[, fb]) and their l/ll
// variants: leading/trailing zero count within the argument's own
// width. A zero argument yields the fallback argument (the argument's
// width when omitted).
Val FuncEmitter::emit_count_zeros(const std::string &name,
                                  an_expr_node_ptr args,
                                  a_type_ptr result_ty) {
  bool lead = name.rfind("__builtin_clz", 0) == 0;
  a_type_ptr arg_ty = skip_typerefs(args->type);
  if (arg_ty->kind != (a_type_kind)tk_integer) {
    unsupported_f("%s on a non-integer argument", name.c_str());
  }
  unsigned width = int_bits(arg_ty);
  Val x = eval(args);
  // Widen bit-pattern-preserving: retype to the same-width unsigned
  // type (no value change) so the widening conversion zero-extends.
  a_type same_u_obj = synth_int_type(width, FALSE);
  a_type u64_obj = synth_int_type(64, FALSE);
  a_type i32_obj = synth_int_type(32, TRUE);
  a_type_ptr same_u = &same_u_obj;
  a_type_ptr u64t = &u64_obj;
  x = convert(x, x.ty, same_u);
  Val wide = convert(x, same_u, u64t);
  ensure_open();
  int c = new_value();
  emit("%%%d:i64 = %s %s", c, lead ? "clz" : "ctz", opnd(wide).c_str());
  Val v = val(c, u64t);
  if (width < 64) {
    // The widening added (64 - width) leading zeros; drop them.
    Val pad = int_const((long long)(64 - width), u64t);
    ensure_open();
    int n = new_value();
    emit("%%%d:i64 = sub %s, %s", n, opnd(v).c_str(), opnd(pad).c_str());
    v = val(n, u64t);
  }
  Val slot = alloca(u64t);
  int b_zero = new_block();
  int b_nz = new_block();
  int b_end = new_block();
  Val is0 = icmp("eq", wide, zero_const(u64t), &i32_obj);
  emit_brif(is0, b_zero, -1, b_nz, -1);
  start_block(b_zero);
  Val fb = args->next != NULL ? eval(args->next)
                              : int_const((long long)width, u64t);
  store(slot, convert(fb, fb.ty, u64t));
  emit_br(b_end);
  start_block(b_nz);
  store(slot, v);
  emit_br(b_end);
  start_block(b_end);
  return convert(load(slot, u64t), u64t, result_ty);
}


// __builtin_isnan / isinf / isfinite / isnormal / signbit / fpclassify.
// glibc exports the classification per float width (__isnan, __isnanf,
// __isnanl, __fpclassify, ...), which keeps these out of the MIR text
// and matches <math.h>'s own implementation. The long-double entry uses
// the same target long-double kind as the type itself.
Val FuncEmitter::emit_fp_class(const std::string &name, an_expr_node_ptr args,
                               a_type_ptr result_ty) {
  an_expr_node_ptr x_expr = args;
  Val codes[5];
  bool has_codes = name == "__builtin_fpclassify";
  if (has_codes) {
    an_expr_node_ptr c = args;
    for (int i = 0; i < 5 && c != NULL; ++i, c = c->next) {
      codes[i] = convert(eval(c), c->type, result_ty);
    }
    x_expr = c;
  }
  if (x_expr == NULL) {
    unsupported_f("%s without an argument", name.c_str());
  }
  a_type_ptr x_ty = skip_typerefs(x_expr->type);
  if (x_ty->kind != (a_type_kind)tk_float) {
    unsupported_f("%s on a non-float argument", name.c_str());
  }
  const char *suffix = "";
  bool widen_half = false;
  switch (x_ty->variant.float_kind) {
    case fk_float16:
    case fk_fp16:
    case fk_std_float16:
      // glibc has no binary16 classifier; widening to float is exact for
      // every finite half and preserves NaN/infinity and the sign bit.
      suffix = "f";
      widen_half = true;
      break;
    case fk_float:
    case fk_std_float32:
      suffix = "f";
      break;
    case fk_long_double:
    case fk_float80:
    case fk_float128:
    case fk_std_float128:
      suffix = "l";
      break;
    default:
      break;
  }
  Val x = eval(x_expr);
  a_type f32_ty;
  if (widen_half) {
    f32_ty = synth_float_type("f32");
    x = convert(x, x_expr->type, &f32_ty);
    x_ty = &f32_ty;
  }
  a_type i32 = synth_int_type(32, TRUE);
  a_type bty = synth_bool_type();
  auto call_helper = [&](const char *base) {
    ensure_open();
    int n = new_value();
    emit("%%%d:i32 = call.ext @%s%s %s %s", n, base, suffix,
         ty_name(x_ty).c_str(), opnd(x).c_str());
    return val(n, &i32);
  };
  auto truth = [&](Val v) {
    ensure_open();
    int n = new_value();
    emit("%%%d:bool = icmp.ne %%%d, 0", n, v.n);
    return val(n, &bty);
  };
  if (name == "__builtin_isnan") {
    return convert(call_helper("__isnan"), &i32, result_ty);
  }
  if (name == "__builtin_isinf") {
    return convert(call_helper("__isinf"), &i32, result_ty);
  }
  if (name == "__builtin_isfinite") {
    return convert(call_helper("__finite"), &i32, result_ty);
  }
  if (name == "__builtin_signbit") {
    return convert(call_helper("__signbit"), &i32, result_ty);
  }
  if (name == "__builtin_isnormal") {
    Val cls = call_helper("__fpclassify");
    ensure_open();
    int n = new_value();
    // glibc's FP_NORMAL is 4 (FP_NAN 0, FP_INFINITE 1, FP_ZERO 2,
    // FP_SUBNORMAL 3).
    emit("%%%d:bool = icmp.eq %%%d, 4", n, cls.n);
    return convert(val(n, &bty), &bty, result_ty);
  }
  if (name == "__builtin_isinf_sign") {
    Val inf = truth(call_helper("__isinf"));
    Val neg = truth(call_helper("__signbit"));
    ensure_open();
    int one = new_value();
    emit("%%%d:i32 = select %%%d, i32(-1), i32(1)", one, neg.n);
    int res = new_value();
    emit("%%%d:i32 = select %%%d, %%%d, i32(0)", res, inf.n, one);
    return convert(val(res, &i32), &i32, result_ty);
  }
  // fpclassify: classify once, then pick the caller's code per category.
  // The codes are ordered nan, infinite, normal, subnormal, zero, while
  // glibc's classifier returns nan=0, infinite=1, zero=2, subnormal=3,
  // normal=4, so normal is the fallthrough case.
  Val cls = call_helper("__fpclassify");
  Val res = codes[2];
  static const int classifier_class[4] = {3, 2, 1, 0};
  static const int code_arg[4] = {3, 4, 1, 0};
  for (int k = 0; k < 4; ++k) {
    ensure_open();
    int cmp = new_value();
    emit("%%%d:bool = icmp.eq %%%d, %d", cmp, cls.n, classifier_class[k]);
    int sel = new_value();
    emit("%%%d:%s = select %%%d, %s, %s", sel, ty_name(result_ty).c_str(), cmp,
         opnd(codes[code_arg[k]]).c_str(), opnd(res).c_str());
    res = val(sel, result_ty);
  }
  return res;
}
Val FuncEmitter::call_emit(an_expr_node_ptr selector, an_expr_node_ptr args,
                           a_type_ptr result_ty) {
  // A reference parameter takes the address of its argument; every other
  // parameter takes the stored value, even when EDG leaves the argument as
  // a bare glvalue (e.g. the synthesized inheriting-constructor base call).
  a_type_ptr callee_ty =
      selector->kind == (an_expr_node_kind)enk_routine
          ? skip_typerefs(selector->variant.routine.ptr->type)
          : skip_typerefs(selector->type);
  if (callee_ty->kind == (a_type_kind)tk_pointer) {
    callee_ty = skip_typerefs(callee_ty->variant.pointer.type);
  }
  a_param_type_ptr formal = NULL;
  if (callee_ty->kind == (a_type_kind)tk_routine) {
    a_routine_type_supplement_ptr extra =
        callee_ty->variant.routine.extra_info;
    if (extra != NULL && extra->prototyped) formal = extra->param_type_list;
  }
  Val indirect_fp;
  bool have_indirect_fp = false;
  if (selector->kind != (an_expr_node_kind)enk_routine) {
    indirect_fp = eval(selector);
    have_indirect_fp = true;
  }
  std::vector<Val> argv;
  std::string args_text;
  an_expr_node_ptr arg_node = args;
  for (an_expr_node_ptr a = args; a != NULL;
       a = a->next, formal = formal != NULL ? formal->next : NULL) {
    bool by_reference = false;
    if (formal != NULL) {
      a_type_ptr pty = skip_typerefs(formal->type);
      by_reference = pty->kind == (a_type_kind)tk_pointer &&
                     pty->variant.pointer.is_reference;
    }
    bool referent_is_routine =
        by_reference && formal != NULL &&
        skip_typerefs(skip_typerefs(formal->type)->variant.pointer.type)
                ->kind == (a_type_kind)tk_routine;
    if (referent_is_routine) {
      Val fp = eval(a);
      Val slot = alloca(void_ptr_il_type());
      store(slot, fp);
      argv.push_back(slot);
    } else {
      argv.push_back(by_reference ? eval(a) : eval_rvalue(a));
    }
  }
  // Argument types come from the IL argument nodes: a decayed array
  // argument spells ptr(elem), an aggregate argument spells its
  // aggregate type (the value is the address of the storage).
  for (size_t i = 0; i < argv.size(); i++, arg_node = arg_node->next) {
    if (i > 0) args_text += ", ";
    args_text += ty_name(arg_node->type) + " " + opnd(argv[i]);
  }
  // A call that can unwind needs a landing pad specific to this call:
  // the set of live destructible objects and cleanup expressions differs
  // from one call site to the next.
  bool eh_active =
      invoke_suppress == 0 && (!eh_scopes.empty() || has_pending_cleanup());
  int lpad = -1, lpad_exn = -1, lpad_sel = -1;
  auto make_lpad = [&]() {
    if (lpad >= 0) return;
    lpad = new_block();
    lpad_exn = block_param(lpad, 0, void_ptr_il_type());
    a_type sel_ty = synth_int_type(64, TRUE);
    lpad_sel = block_param(lpad, 1, &sel_ty);
    bool canonical = canonical_lpad < 0;
    if (canonical) canonical_lpad = lpad;
    block_lpad_suffix[lpad] =
        canonical ? canonical_lpad_clauses() : active_lpad_clauses();
  };
  auto finish_invoke = [&]() {
    if (!eh_active) return;
    emitted_invoke = true;
    make_lpad();
    terminated = true;
    EhScope pad;
    pad.lpad = lpad;
    pad.exn = lpad_exn;
    pad.sel = lpad_sel;
    start_block(lpad);
    emit_eh_dispatch(&pad);
  };
  ensure_open();
  if (selector->kind == (an_expr_node_kind)enk_routine) {
    a_routine_ptr rout = selector->variant.routine.ptr;
    // A complete-object destruction lowered to the subobject destructor
    // without its VTT argument must go to the complete destructor.
    int nargs = 0;
    for (an_expr_node_ptr a = args; a != NULL; a = a->next) ++nargs;
    if (a_routine_ptr complete = complete_destructor_for(rout, nargs)) {
      rout = complete;
    }
    std::string name = routine_symbol_name(rout);
    if (name == "__builtin_cabs" && args != NULL) {
      Val complex = eval_rvalue(args);
      if (skip_typerefs(complex.ty)->kind != (a_type_kind)tk_pointer) {
        complex = val(complex.n, synth_ptr_il_type(skip_typerefs(args->type)));
      }
      a_type f64_obj = synth_float_type("f64");
      a_type_ptr f64 = &f64_obj;
      Val re = load(byte_offset_addr(complex, 0, f64), f64);
      Val im = load(byte_offset_addr(complex, 8, f64), f64);
      ensure_open();
      int n = new_value();
      emit("%%%d:f64 = call.ext @hypot f64 %s, f64 %s", n,
           opnd(re).c_str(), opnd(im).c_str());
      return convert(val(n, f64), f64, result_ty);
    }
    if (fp_class_builtin(name)) {
      return emit_fp_class(fp_class_base(name), args, result_ty);
    }
    if (name == "__builtin_alloca" && args != NULL) {
      return emit_alloca(eval(args), result_ty);
    }
    // Compiler builtins the back end must model itself.
    if (builtin_intercepted(name)) {
      if (name == "__builtin_is_constant_evaluated") {
        // Runtime codegen: never inside a constant evaluation.
        return const_int_val(0, result_ty);
      }
      if (name == "__builtin_expect") {
        // Pure hint: the value is the first argument.
        return eval(args);
      }
      if (name == "__builtin_launder" ||
          name == "__builtin_assume_aligned") {
        // Identity operations: the first argument is the result.
        return eval(args);
      }
      if (name == "__builtin_trap") {
        emit("unreachable");
        terminated = true;
        return val(-1, result_ty);
      }
      if (name == "__builtin_constant_p") {
        // Predicate folded by GCC; at runtime codegen "not a
        // constant" (0) is always a sound answer -- callers use it
        // only to choose between equivalent fast/slow paths.
        return const_int_val(0, result_ty);
      }
      if (name.rfind("__builtin_clz", 0) == 0 ||
          name.rfind("__builtin_ctz", 0) == 0) {
        return emit_count_zeros(name, args, result_ty);
      }
      // __builtin_unreachable
      emit("unreachable");
      terminated = true;
      return val(-1, result_ty);
    }
    bool defined = routine_defined_here(rout);
    const char *kw = defined ? "call" : "call.ext";
    bool is_void = skip_typerefs(result_ty)->kind == (a_type_kind)tk_void;
    if (eh_active) {
      std::string call_sig;
      emit_routine_sig(rout, &call_sig);
      a_type_ptr callee_ret =
          skip_typerefs(rout->type)->variant.routine.return_type;
      bool callee_void =
          skip_typerefs(callee_ret)->kind == (a_type_kind)tk_void;
      make_lpad();
      int normal = new_block();
      int result = -1;
      if (!callee_void) result = block_param(normal, 0, callee_ret);
      ensure_open();
      std::string head = std::string(defined ? "invoke" : "invoke.ext") +
                         " @" + name + " " + call_sig;
      if (!args_text.empty()) head += ", " + args_text;
      head += " to b" + std::to_string(normal) + " unwind b" +
              std::to_string(lpad);
      // The call's result is the normal edge's first block parameter (the
      // parser rejects a result annotation on invoke).
      emit("%s", head.c_str());
      finish_invoke();
      start_block(normal);
      if (callee_void || is_void) return val(-1, result_ty);
      if (type_is_aggregate(skip_typerefs(callee_ret)) ||
          type_is_aggregate(skip_typerefs(result_ty))) {
        return val(result, result_ty);
      }
      return convert(val(result, callee_ret), callee_ret, result_ty);
    }
    if (is_void) {
      emit("%s @%s %s", kw, name.c_str(), args_text.c_str());
      return val(-1, result_ty);
    }
    int n = new_value();
    emit("%%%d:%s = %s @%s %s", n, ty_name(result_ty).c_str(), kw,
         name.c_str(), args_text.c_str());
    return val(n, result_ty);
  }
  // Indirect call through a function pointer. The selector was
  // evaluated before the arguments (C++17 call sequencing).
  Val fp = have_indirect_fp ? indirect_fp : eval(selector);
  a_type_ptr pty = skip_typerefs(selector->type);
  if (pty->kind == (a_type_kind)tk_pointer) {
    pty = skip_typerefs(pty->variant.pointer.type);
  }
  if (pty->kind != (a_type_kind)tk_routine) {
    unsupported("indirect call through a non-function pointer");
  }
  a_routine_type_supplement_ptr extra = pty->variant.routine.extra_info;
  if (extra == NULL || !extra->prototyped || extra->has_ellipsis) {
    unsupported("indirect call through a variadic function pointer");
  }
  std::string sig = "sig=(";
  bool first = TRUE;
  int sret_index = -1;
  if (extra->value_returned_as_parameter) {
    sret_index = extra->return_value_parameter_follows_this ? 1 : 0;
  }
  int param_index = 0;
  for (a_param_type_ptr param = extra->param_type_list; param != NULL;
       param = param->next, ++param_index) {
    if (!first) sig += ", ";
    first = FALSE;
    if (param_index == sret_index) sig += "sret ";
    sig += ty_name(param->type);
  }
  sig += ") -> " + ty_name(pty->variant.routine.return_type);
  bool is_void = skip_typerefs(result_ty)->kind == (a_type_kind)tk_void;
  if (eh_active) {
    a_type_ptr callee_ret = pty->variant.routine.return_type;
    bool callee_void =
        skip_typerefs(callee_ret)->kind == (a_type_kind)tk_void;
    make_lpad();
    int normal = new_block();
    int result = -1;
    if (!callee_void) result = block_param(normal, 0, callee_ret);
    ensure_open();
    std::string head = "invoke.ind %" + std::to_string(fp.n) + " " + sig;
    if (!args_text.empty()) head += ", " + args_text;
    head += " to b" + std::to_string(normal) + " unwind b" +
            std::to_string(lpad);
    emit("%s", head.c_str());
    finish_invoke();
    start_block(normal);
    if (callee_void || is_void) return val(-1, result_ty);
    if (type_is_aggregate(skip_typerefs(callee_ret)) ||
        type_is_aggregate(skip_typerefs(result_ty))) {
      return val(result, result_ty);
    }
    return convert(val(result, callee_ret), callee_ret, result_ty);
  }
  if (is_void) {
    emit("call.ind %s %%%d, %s", sig.c_str(), fp.n, args_text.c_str());
    return val(-1, result_ty);
  }
  int n = new_value();
  emit("%%%d:%s = call.ind %s %%%d, %s", n, ty_name(result_ty).c_str(),
       sig.c_str(), fp.n, args_text.c_str());
  return val(n, result_ty);
}

// Repeat a constant over the first `count` units of `type`. EDG counts
// innermost array elements for a multi-dimensional repeat, so the
// repetition is distributed down the array dimensions.
void FuncEmitter::store_const_repeat(Val addr, a_constant_ptr con,
                                     a_type_ptr type,
                                     unsigned long long count) {
  a_type_ptr ty = skip_typerefs(type);
  if (con == NULL || count == 0) {
    store_const_into(addr, NULL, type);
    return;
  }
  if (ty->kind != (a_type_kind)tk_array) {
    if (count != 1) {
      unsupported("repeat initializer for a non-array type");
    }
    store_const_into(addr, con, type);
    return;
  }
  if (constant_fully_initializes_type(con, ty)) {
    if (count != 1) {
      unsupported("repeat of a fully initialized aggregate");
    }
    store_const_into(addr, con, type);
    return;
  }
  if (ty->kind == (a_type_kind)tk_array) {
    a_type_ptr elem_ty = ty->variant.array.element_type;
    unsigned long long n =
        (unsigned long long)ty->variant.array.variant.number_of_elements;
    unsigned long long units = type_repeat_units(elem_ty);
    unsigned long long remaining = count;
    for (unsigned long long i = 0; i < n; i++) {
      Val elem_addr = gep(addr, elem_ty, std::to_string(i));
      if (remaining == 0) {
        store_const_into(elem_addr, NULL, elem_ty);
      } else {
        unsigned long long sub = remaining < units ? remaining : units;
        store_const_repeat(elem_addr, con, elem_ty, sub);
        remaining -= sub;
      }
    }
    return;
  }
  store_const_into(addr, con, type);
}

void FuncEmitter::store_bit_field_const(Val addr, a_field_ptr field,
                                        a_constant_ptr con) {
  a_field_ptr f = field;
  BitFieldUnit unit;
  bit_field_unit(&f, &unit);
  a_type unit_ty_obj = synth_int_type(unit.bytes * 8, FALSE);
  a_type_ptr unit_ty = &unit_ty_obj;
  Val unit_addr = byte_offset_addr(addr, unit.off, unit_ty);
  if (con == NULL) {
    ensure_open();
    emit("memset %%%d, byte=0, len=%llu", unit_addr.n, unit.bytes);
    return;
  }
  if (con->kind != (a_constant_repr_kind)ck_integer) {
    unsupported("non-integer bit-field constant initializer");
  }
  BitRef bf;
  bf.unit = unit_addr;
  bf.bit = (unsigned)((field->offset - unit.off) * 8 +
                      field->offset_bit_remainder);
  bf.width = field->bit_size;
  bf.is_signed = bitfield_is_signed(field);
  bf.unit_ty = unit_ty;
  bitfield_store(
      bf, const_int_val((long long)int_const_text_value(con), field->type),
      field->type);
}

// Writes a constant into storage (used for local constant
// initializers). A NULL constant means zero fill.
void FuncEmitter::store_const_into(Val addr, a_constant_ptr con,
                                   a_type_ptr type) {
  a_type_ptr ty = skip_typerefs(type);
  if (con == NULL) {
    ensure_open();
    emit("memset %%%d, byte=0, len=%llu", addr.n, (unsigned long long)ty->size);
    return;
  }
  if (con->kind == (a_constant_repr_kind)ck_template_param) {
    if (con->variant.template_param.kind ==
        (a_template_param_constant_kind)tpck_dependent_constant) {
      store_const_into(addr, con->variant.template_param.variant.constant,
                       type);
      return;
    }
    unsupported("template parameter constant stored into a local");
  }
  switch (con->kind) {
    case ck_integer:
      // A zero integer cast to a pointer type is a null pointer; any
      // other value is an absolute address.
      if (skip_typerefs(con->type)->kind == (a_type_kind)tk_pointer) {
        long long value = (long long)int_const_text_value(con);
        if (value == 0) {
          store(addr, const_misc_val(con->type, "null"));
        } else {
          store(addr, const_int_val(value, con->type));
        }
        return;
      }
      store(addr, const_int_val(int_const_value(con), con->type));
      return;
    case ck_float: {
      Bits128 bits = 0;
      std::memcpy(&bits, con->variant.float_value.bytes,
                  (size_t)float_kind_bytes(
                      skip_typerefs(con->type)->variant.float_kind));
      store(addr, float_const_bits(
                      skip_typerefs(con->type)->variant.float_kind, bits));
      return;
    }
    case ck_string: {
      a_type_ptr arr_ty = string_array_il_type(con);
      a_type_ptr elem_ty =
          skip_typerefs(arr_ty)->variant.array.element_type;
      ensure_open();
      emit("memset %%%d, byte=0, len=%llu", addr.n,
           (unsigned long long)ty->size);
      unsigned long long elem_size =
          (unsigned long long)skip_typerefs(elem_ty)->size;
      if (elem_size == 0) unsupported("zero-sized string element");
      unsigned long long count =
          (unsigned long long)con->variant.string.length / elem_size;
      for (unsigned long long i = 0; i < count; i++) {
        unsigned long long value = 0;
        for (unsigned long long b = 0; b < elem_size; b++) {
          value |= (unsigned long long)(unsigned char)
                       con->variant.string.value[i * elem_size + b]
                   << (b * 8);
        }
        Val elem_addr = gep(addr, elem_ty, std::to_string(i));
        store(elem_addr, int_const((long long)value, elem_ty));
      }
      return;
    }
    case ck_init_repeat:
      if (con->variant.init_repeat.multidimensional_aggr_tail_not_repeated) {
        unsupported("GNU range designator in a multi-dimensional initializer");
      }
      store_const_repeat(addr, con->variant.init_repeat.constant, type,
                         (unsigned long long)con->variant.init_repeat.count);
      return;
    case ck_designator: {
      if (con->variant.designator.is_generic) {
        unsupported("generic designator in an initializer");
      }
      a_constant_ptr value = con->next;
      if (value == NULL) unsupported("designator without a value");
      // A designator at the top of an initializer zero-fills the rest of
      // the object.
      ensure_open();
      emit("memset %%%d, byte=0, len=%llu", addr.n,
           (unsigned long long)ty->size);
      if (con->variant.designator.is_field_designator) {
        if (ty->kind != (a_type_kind)tk_struct &&
            ty->kind != (a_type_kind)tk_class &&
            ty->kind != (a_type_kind)tk_union) {
          unsupported("field designator on a non-class type");
        }
        a_field_ptr field = con->variant.designator.variant.field;
        if (field->is_bit_field) {
          store_bit_field_const(addr, field, value);
        } else {
          Val field_addr =
              gep(addr, field->type,
                  "field " + std::to_string(mir_field_index(ty, field)));
          store_const_into(field_addr, value, field->type);
        }
      } else {
        if (ty->kind != (a_type_kind)tk_array) {
          unsupported("array designator on a non-array type");
        }
        a_type_ptr elem_ty = ty->variant.array.element_type;
        unsigned long long idx =
            (unsigned long long)con->variant.designator.variant.array_element;
        Val elem_addr = gep(addr, elem_ty, std::to_string(idx));
        store_const_into(elem_addr, value, elem_ty);
      }
      return;
    }
    case ck_aggregate: {
      if (ty->kind == (a_type_kind)tk_vector) {
        a_type_ptr elem = skip_typerefs(ty->variant.vector.element_type);
        unsigned long long elem_size = (unsigned long long)elem->size;
        unsigned long long lanes =
            (unsigned long long)ty->size / elem_size;
        ensure_open();
        emit("memset %%%d, byte=0, len=%llu", addr.n,
             (unsigned long long)ty->size);
        unsigned long long i = 0;
        for (a_constant_ptr c = con->variant.aggregate.first_constant;
             c != NULL && i < lanes; c = c->next, i++) {
          if (c->kind == (a_constant_repr_kind)ck_designator ||
              c->kind == (a_constant_repr_kind)ck_init_repeat) {
            unsupported("designated/repeat vector initializer");
          }
          Val lane_addr =
              byte_offset_addr(addr, i * elem_size, elem);
          store_const_into(lane_addr, c, elem);
        }
        return;
      }
      if (ty->kind == (a_type_kind)tk_array) {
        a_type_ptr elem_ty = ty->variant.array.element_type;
        unsigned long long count =
            (unsigned long long)ty->variant.array.variant.number_of_elements;
        std::vector<InitSlot> slots;
        build_array_slots(con->variant.aggregate.first_constant, elem_ty,
                          count, &slots);
        for (unsigned long long i = 0; i < count; i++) {
          Val elem_addr = gep(addr, elem_ty, std::to_string(i));
          const InitSlot &slot = slots[(size_t)i];
          if (slot.con == NULL) {
            store_const_into(elem_addr, NULL, elem_ty);
          } else if (slot.repeat != 0) {
            store_const_repeat(elem_addr, slot.con, elem_ty, slot.repeat);
          } else {
            store_const_into(elem_addr, slot.con, elem_ty);
          }
        }
        return;
      }
      if (ty->kind == (a_type_kind)tk_union) {
        ensure_open();
        emit("memset %%%d, byte=0, len=%llu", addr.n,
             (unsigned long long)ty->size);
        a_constant_ptr first = con->variant.aggregate.first_constant;
        a_field_ptr target = ty->variant.class_struct_union.field_list;
        a_constant_ptr value = NULL;
        if (first != NULL) {
          if (first->kind == (a_constant_repr_kind)ck_designator) {
            if (first->variant.designator.is_generic ||
                !first->variant.designator.is_field_designator) {
              unsupported("generic designator in a union initializer");
            }
            target = first->variant.designator.variant.field;
            value = first->next;
          } else {
            value = first;
          }
        }
        if (target == NULL) return;
        if (target->is_bit_field) {
          store_bit_field_const(addr, target, value);
        } else {
          Val field_addr =
              gep(addr, target->type,
                  "field " + std::to_string(mir_field_index(ty, target)));
          store_const_into(field_addr, value, target->type);
        }
        return;
      }
      if (ty->kind == (a_type_kind)tk_struct ||
          ty->kind == (a_type_kind)tk_class) {
        std::vector<a_field_ptr> fields;
        struct_field_order(ty, &fields);
        std::vector<InitSlot> slots;
        build_struct_slots(con->variant.aggregate.first_constant, ty, fields,
                           &slots);
        size_t i = 0;
        for (a_field_ptr f = ty->variant.class_struct_union.field_list;
             f != NULL;) {
          if (f->is_bit_field) {
            BitFieldUnit unit;
            bit_field_unit(&f, &unit);
            a_type unit_ty_obj = synth_int_type(unit.bytes * 8, FALSE);
            a_type_ptr unit_ty = &unit_ty_obj;
            Val unit_addr = byte_offset_addr(addr, unit.off, unit_ty);
            ensure_open();
            emit("memset %%%d, byte=0, len=%llu", unit_addr.n, unit.bytes);
            for (a_field_ptr m = unit.run_begin; m != unit.run_end;
                 m = m->next, i++) {
              a_constant_ptr c = i < slots.size() ? slots[i].con : NULL;
              if (c == NULL) continue;
              if (c->kind != (a_constant_repr_kind)ck_integer) {
                unsupported("non-integer bit-field constant initializer");
              }
              BitRef bf;
              bf.unit = unit_addr;
              bf.bit = (unsigned)((m->offset - unit.off) * 8 +
                                  m->offset_bit_remainder);
              bf.width = m->bit_size;
              bf.is_signed = bitfield_is_signed(m);
              bf.unit_ty = unit_ty;
              bitfield_store(bf,
                             const_int_val(
                                 (long long)int_const_text_value(c),
                                 m->type),
                             m->type);
            }
            continue;
          }
          a_constant_ptr c = i < slots.size() ? slots[i].con : NULL;
          Val field_addr = gep(addr, f->type,
                               "field " + std::to_string(mir_field_index(ty, f)));
          store_const_into(field_addr, c, f->type);
          i++;
          f = f->next;
        }
        return;
      }
      unsupported_f("aggregate constant of type kind %d", (int)ty->kind);
    }
    case ck_address:
      store(addr, convert(address_const_value(con), con->type, type));
      return;
    default:
      unsupported_f("constant kind %d stored into a local", (int)con->kind);
  }
}

Val FuncEmitter::address_const_value(a_constant_ptr con) {
  Val base;
  switch (con->variant.address.kind) {
    case abk_variable:
      base = var_storage(con->variant.address.variant.variable);
      break;
    case abk_routine:
      base = call_addr(con->variant.address.variant.routine);
      break;
    case abk_constant: {
      a_constant_ptr inner = con->variant.address.variant.constant;
      if (inner->kind != (a_constant_repr_kind)ck_string) {
        unsupported("address-of-nonstring constant");
      }
      base = string_slot(inner);
      break;
    }
    default:
      unsupported_f("address constant kind %d", (int)con->variant.address.kind);
  }
  if (con->variant.address.offset != 0) {
    a_type i64 = synth_int_type(64, TRUE);
    Val as_int = convert(base, base.ty, &i64);
    Val off = int_const((long long)con->variant.address.offset, &i64);
    ensure_open();
    int n = new_value();
    emit("%%%d:i64 = add %s, %s", n, opnd(as_int).c_str(),
         opnd(off).c_str());
    return convert(val(n, &i64), &i64, con->type);
  }
  return convert(base, base.ty, con->type);
}

void FuncEmitter::do_dynamic_init(a_dynamic_init_ptr dip) {
  if (dip == NULL) return;
  if (inits_done_at_decl.count(dip)) {
    constructed.emplace(dip, true);
    return;
  }
  a_variable_ptr var = dip->variable;
  switch (dip->kind) {
    case dik_none:
      break;
    case dik_expression: {
      Val value = eval(dip->variant.expression);
      Val slot = var_storage(var);
      a_type_ptr vty = skip_typerefs(var->type);
      if (type_is_aggregate(vty)) {
        memcpy_bytes(slot, value, (unsigned long long)vty->size);
      } else {
        store(slot, value);
      }
      break;
    }
    case dik_constant:
    case dik_nonconstant_aggregate:
      store_const_into(var_storage(var), dip->variant.constant.ptr, var->type);
      break;
    default:
      unsupported_f("dynamic init kind %d", (int)dip->kind);
  }
  if (dip->destructor != NULL) constructed.emplace(dip, true);
}

// Allocas (and constant initializers) for a block's automatic locals.
// Locals live on the associated scope's nonstatic_variables list, not
// on stmk_decl statements -- mirrors c_gen_be's dump_block_declarations.
void FuncEmitter::declare_block_locals(a_statement_ptr block) {
  if (block_locals_declared.count(block)) return;
  block_locals_declared.emplace(block, true);
  a_scope_ptr scope = NULL;
  if (func_scope != NULL && func_scope->assoc_block == block) {
    scope = func_scope;
  } else if (block->variant.block.extra_info != NULL) {
    scope = block->variant.block.extra_info->assoc_scope;
  }
  if (scope == NULL) return;
  // Record the local static variable init entries on this scope and
  // its enclosing function scopes, so initk_function_local variables
  // can find their initializer (find_local_static_variable_init
  // searches the same chain).
  for (a_scope_ptr s = scope;
       s != NULL && is_local_scope_kind(s->kind); s = s->parent) {
    for (a_local_static_variable_init_ptr lsvi = s->local_static_variable_inits;
         lsvi != NULL; lsvi = lsvi->next) {
      local_static_inits.emplace(lsvi->variable, lsvi);
    }
    if (s == func_scope) break;
  }
  for (a_variable_ptr var = scope->nonstatic_variables; var != NULL;
       var = var->next) {
    if (ignore_variable_in_back_end(var)) continue;
    a_storage_class sc = var->storage_class;
    if (sc != (a_storage_class)sc_auto && sc != (a_storage_class)sc_register) {
      // Static storage duration: no alloca. A constant initializer
      // from the local-static-variable-init entry is applied by
      // var_storage at first reference; a dynamic initializer runs
      // through the guarded stmk_init statement in the body.
      continue;
    }
    if (var->is_vla) {
      a_type_ptr elem = skip_typerefs(var->type)->variant.array.element_type;
      Val slot = alloca(synth_ptr_il_type(elem));
      slots.emplace(var, slot.n);
      continue;
    }
    Val slot = alloca(var->type);
    slots.emplace(var, slot.n);
    if (var->init_kind == (an_init_kind)initk_zero) {
      store_const_into(slot, NULL, var->type);
    } else if (var->init_kind == (an_init_kind)initk_dynamic) {
      a_dynamic_init_ptr dip = var->initializer.dynamic;
      if (dip->kind == (a_dynamic_init_kind)dik_constant &&
          !dip->follows_an_exec_statement) {
        store_const_into(slot, dip->variant.constant.ptr, var->type);
        inits_done_at_decl.emplace(dip, true);
        if (dip->destructor != NULL) constructed.emplace(dip, true);
      }
    }
  }
}

int FuncEmitter::label_block(a_label_ptr label) {
  auto it = label_blocks.find(label);
  if (it != label_blocks.end()) return it->second;
  int b = new_block();
  label_blocks.emplace(label, b);
  return b;
}

// ---- exception handling --------------------------------------------------

std::string FuncEmitter::typeinfo_symbol(a_variable_ptr typeinfo_var) {
  if (typeinfo_var == NULL) unsupported("exception type without a typeinfo");
  return global_name_for_variable(typeinfo_var);
}

static bool variable_is_defined_here(a_variable_ptr var) {
  if (var == NULL || var->storage_class == (a_storage_class)sc_extern) {
    return false;
  }
  switch (var->init_kind) {
    case initk_static:
    case initk_zero:
    case initk_dynamic:
    case initk_function_local:
      return true;
    default:
      return false;
  }
}

// A type_info defined by libstdc++ (or merely declared by a header) has
// no definition in this module: declare it as a data extern so the MIR
// parser can resolve `catch @_ZTI...` and `globaladdr` uses. Typeinfos
// defined in this module are left to the data walk (which emits `.global`).
void FuncEmitter::ensure_typeinfo_decl(a_variable_ptr typeinfo_var) {
  std::string name = typeinfo_symbol(typeinfo_var);
  if (declared_globals.count(name)) return;
  if (variable_is_defined_here(typeinfo_var)) return;
  declared_globals.emplace(name, true);
  pending_module_lines.push_back(".dataextern @" + name + " ty=ptr(void)");
}

// Register a catch type in the function-wide table. The table order is
// the clause order the canonical landing pad spells; every other pad
// spells only the handlers active at its call site, so its clause list
// repeats types already in the table (backends index the first
// occurrence, which is the canonical slot).
void FuncEmitter::note_eh_typeinfo(const std::string &name) {
  if (name.empty()) {
    if (eh_catchall_selector == 0) {
      eh_type_order.push_back("");
      eh_catchall_selector = (int)eh_type_order.size();
    }
    return;
  }
  if (eh_type_selector.count(name)) return;
  eh_type_order.push_back(name);
  eh_type_selector.emplace(name, (int)eh_type_order.size());
}

// The catch-all slot must be the last action filter: a null type-table
// entry matches every exception, so putting it before a typed catch
// would shadow that catch's handler (and every enclosing one).
void FuncEmitter::finalize_eh_types() {
  bool catchall = false;
  std::vector<std::string> typed;
  typed.reserve(eh_type_order.size());
  for (const std::string &name : eh_type_order) {
    if (name.empty()) {
      catchall = true;
    } else {
      typed.push_back(name);
    }
  }
  if (catchall) typed.push_back("");
  eh_type_order = std::move(typed);
  eh_type_selector.clear();
  for (size_t i = 0; i < eh_type_order.size(); i++) {
    if (!eh_type_order[i].empty()) {
      eh_type_selector.emplace(eh_type_order[i], (int)i + 1);
    }
  }
  eh_catchall_selector = catchall ? (int)eh_type_order.size() : 0;
}

static bool handler_is_catchall(a_handler_ptr handler) {
  return handler->parameter == NULL;
}

static a_variable_ptr handler_typeinfo_var(a_handler_ptr handler) {
  if (handler->typeinfo_var != NULL) return handler->typeinfo_var;
  if (handler->parameter != NULL) {
    return skip_typerefs(handler->parameter->type)->typeinfo_var;
  }
  return NULL;
}

static bool has_destruction_location(a_dynamic_init_ptr dip);

void FuncEmitter::scan_eh_dynamic_init(a_dynamic_init_ptr dip) {
  if (dip == NULL) return;
  // A constructible object that needs a destructor turns calls during
  // its lifetime into invokes, even when the cleanup-state chain is
  // only reachable through the lowering's own bookkeeping. The
  // personality must then be on the .func line, which is printed
  // before the body; over-approximating here is harmless (a function
  // with no call sites still gets a plain FDE).
  if (dip->destructor != NULL && has_destruction_location(dip)) {
    saw_try = true;
  }
  if (dip->kind == (a_dynamic_init_kind)dik_expression) {
    scan_eh_expr(dip->variant.expression);
  }
}

void FuncEmitter::scan_eh_expr(an_expr_node_ptr expr) {
  for (; expr != NULL; expr = expr->next) {
    switch (expr->kind) {
      case enk_operation:
        scan_eh_expr(expr->variant.operation.operands);
        break;
      case enk_throw:
        if (expr->variant.throw_info != NULL) {
          scan_eh_expr(expr->variant.throw_info->expr);
        }
        break;
      case enk_object_lifetime:
        scan_eh_expr(expr->variant.object_lifetime.expr);
        break;
      case enk_statement:
        scan_eh_statement(expr->variant.statement);
        break;
      case enk_temp_init:
      case enk_lambda:
        scan_eh_dynamic_init(expr->variant.init.dynamic_init);
        break;
      case enk_new_delete: {
        a_new_delete_supplement_ptr nd = expr->variant.new_delete;
        if (nd != NULL) {
          scan_eh_expr(nd->arg);
          scan_eh_expr(nd->number_of_elements);
          scan_eh_dynamic_init(nd->dynamic_init);
          scan_eh_dynamic_init(nd->freeing_of_storage_on_exception);
        }
        break;
      }
      case enk_lowered_eh_construct: {
        auto &le = expr->variant.lowered_eh;
        if (le.kind == leck_internal_try) {
          // An internal try needs a landing pad (and thus a
          // personality) just like a source-level try.
          saw_try = true;
          scan_eh_expr(le.variant.try_and_catch_expr);
        } else if (le.kind == leck_cleanup_state ||
                   le.kind == leck_unreachable_cleanup_state) {
          // A live cleanup state can turn a later call into an invoke.
          saw_try = true;
        }
        break;
      }
      default:
        break;
    }
  }
}

void FuncEmitter::scan_eh_statement(a_statement_ptr stmt) {
  for (; stmt != NULL; stmt = stmt->next) {
    switch (stmt->kind) {
      case stmk_try_block: {
        saw_try = true;
        a_try_supplement_ptr tsp = stmt->variant.try_block;
        scan_eh_statement(tsp->statement);
        for (a_handler_ptr h = tsp->handlers; h != NULL; h = h->next) {
          if (handler_is_catchall(h)) {
            note_eh_typeinfo("");
          } else {
            a_variable_ptr ti = handler_typeinfo_var(h);
            ensure_typeinfo_decl(ti);
            note_eh_typeinfo(typeinfo_symbol(ti));
          }
          scan_eh_statement(h->statement);
        }
        break;
      }
      case stmk_block: {
        // A block whose lifetime owns destructible objects may need a
        // landing pad on unwind even without a source-level try.
        a_scope_ptr block_scope = NULL;
        if (func_scope != NULL && func_scope->assoc_block == stmt) {
          block_scope = func_scope;
        } else if (stmt->variant.block.extra_info != NULL) {
          block_scope = stmt->variant.block.extra_info->assoc_scope;
        }
        if (block_scope != NULL && block_scope->lifetime != NULL &&
            block_scope->lifetime->destructions != NULL) {
          saw_try = true;
        }
        if (block_scope != NULL) {
          for (a_variable_ptr v = block_scope->nonstatic_variables; v != NULL;
               v = v->next) {
            if (v->cleanup_routine != NULL) saw_try = true;
          }
        }
        scan_eh_statement(stmt->variant.block.statements);
        break;
      }
      case stmk_expr:
      case stmk_stmt_expr_result:
      case stmk_return:
        scan_eh_expr(stmt->expr);
        break;
      case stmk_init:
        scan_eh_dynamic_init(stmt->variant.dynamic_init);
        break;
      case stmk_if:
        scan_eh_expr(stmt->expr);
        scan_eh_statement(stmt->variant.if_stmt.then_statement);
        scan_eh_statement(stmt->variant.if_stmt.else_statement);
        break;
      case stmk_while:
      case stmk_end_test_while:
        scan_eh_expr(stmt->expr);
        scan_eh_statement(stmt->variant.loop_statement);
        break;
      case stmk_for:
        scan_eh_statement(stmt->variant.for_loop.extra_info->initialization);
        scan_eh_expr(stmt->expr);
        scan_eh_statement(stmt->variant.for_loop.statement);
        break;
      case stmk_switch:
        scan_eh_expr(stmt->expr);
        scan_eh_statement(stmt->variant.switch_stmt.body_statement);
        break;
      default:
        break;
    }
  }
}

// Clause list of a landing pad reached from the call site being emitted:
// the handlers of the scopes active there, innermost first, then a
// cleanup action. A throw from a handler body must not re-enter that
// handler, and the LSDA's per-site action chain is what keeps the
// personality from selecting the frame again.
std::string FuncEmitter::active_lpad_clauses() {
  std::string out = ".lpad [";
  bool first = true;
  for (auto it = eh_scopes.rbegin(); it != eh_scopes.rend(); ++it) {
    for (const CatchClause &clause : (*it)->catches) {
      if (!first) out += ", ";
      first = false;
      if (clause.typeinfo.empty()) {
        out += "catchall";
      } else {
        out += "catch @" + clause.typeinfo;
      }
    }
  }
  if (!first) out += ", ";
  out += "cleanup]";
  return out;
}

// Clause list of the canonical landing pad: every catch type in the
// function, then catch-all (if any), then a cleanup action. This pad also
// carries the function-wide type table (selectors index it), so it keeps
// the full list even though its own call site has a narrower active set.
std::string FuncEmitter::canonical_lpad_clauses() {
  std::string out = ".lpad [";
  bool first = true;
  for (const std::string &name : eh_type_order) {
    if (!first) out += ", ";
    first = false;
    if (name.empty()) {
      out += "catchall";
    } else {
      out += "catch @" + name;
    }
  }
  if (!first) out += ", ";
  out += "cleanup]";
  return out;
}

void FuncEmitter::emit_try_block(a_statement_ptr stmt) {
  a_try_supplement_ptr tsp = stmt->variant.try_block;
  ensure_open();
  EhScope *scope = new EhScope();
  scope->trysup = tsp;
  scope->end = new_block();

  for (a_handler_ptr h = tsp->handlers; h != NULL; h = h->next) {
    CatchClause clause;
    clause.handler = h;
    clause.block = new_block();
    clause.exn_param = block_param(clause.block, 0, void_ptr_il_type());
    a_type sel_param_ty = synth_int_type(64, TRUE);
    clause.sel_param = block_param(clause.block, 1, &sel_param_ty);
    if (handler_is_catchall(h)) {
      clause.selector = 0;
      if (scope->catchall_block < 0) scope->catchall_block = clause.block;
    } else {
      a_variable_ptr ti = handler_typeinfo_var(h);
      ensure_typeinfo_decl(ti);
      clause.typeinfo = typeinfo_symbol(ti);
      auto it = eh_type_selector.find(clause.typeinfo);
      if (it == eh_type_selector.end()) {
        unsupported_f("catch type %s missing from the function type table",
                      clause.typeinfo.c_str());
      }
      clause.selector = it->second;
    }
    scope->catches.push_back(clause);
  }

  // A function-try-block guards the whole body, so the function-scope
  // lifetime (index 0) stays inside the handler boundary.
  scope->lifetime_base = tsp->is_function_try_block ? 0 : lifetime_scopes.size();
  scope->cleanup_base =
      tsp->is_function_try_block ? 0 : active_cleanup_attrs.size();
  eh_scopes.push_back(scope);
  walk_statement(tsp->statement);
  eh_scopes.pop_back();
  emit_br(scope->end);

  // Handler bodies run with this try popped: an exception thrown in a
  // handler belongs to the enclosing try, not this one.
  for (const CatchClause &clause : scope->catches) {
    start_block(clause.block);
    ensure_open();
    ++invoke_suppress;
    int obj = new_value();
    emit("%%%d:ptr(void) = call.ext @__cxa_begin_catch ptr(void) %%%d",
         obj, clause.exn_param);
    --invoke_suppress;
    Val saved_object = caught_object;
    bool saved_in_catch = in_catch;
    caught_object = val(obj, void_ptr_il_type());
    in_catch = true;
    if (clause.handler->dynamic_init != NULL) {
      do_dynamic_init(clause.handler->dynamic_init);
    }
    walk_statement(clause.handler->statement);
    caught_object = saved_object;
    in_catch = saved_in_catch;
    emit_br(scope->end);
  }
  start_block(scope->end);
}

// Byte offset described by an initializer-position modifier list.
static a_targ_size_t eh_offset_for_modifiers(an_init_pos_modifier_ptr m) {
  if (m == NULL) return 0;
  a_targ_size_t offset = eh_offset_for_modifiers(m->next);
  if (m->curr_field != NULL) {
    offset += m->curr_field->offset;
  } else if (m->curr_base != NULL) {
    offset += m->curr_base->offset;
  } else {
    a_type_ptr ty = skip_typerefs(m->type);
    offset += ty->size * m->curr_elem;
  }
  return offset;
}

static an_init_pos_descr *destruction_position(a_dynamic_init_ptr dip) {
  if (dip->destructible_entity_descr != NULL) {
    return &dip->destructible_entity_descr->init_pos_descr;
  }
  return dip->init_destination;
}

// True when the entry names a runtime object location we can address.
static bool has_destruction_location(a_dynamic_init_ptr dip) {
  if (dip->variable != NULL) return true;
  an_init_pos_descr *ipd = destruction_position(dip);
  return ipd != NULL && (ipd->thrown_object_address || ipd->variable != NULL);
}

bool FuncEmitter::destruction_has_location(a_dynamic_init_ptr dip) {
  if (has_destruction_location(dip)) return true;
  auto it = ctor_cleanup_locs.find(dip);
  return it != ctor_cleanup_locs.end() && !it->second.is_virtual;
}

// Address of the object whose destruction entry is `dip`.
Val FuncEmitter::destruction_address(a_dynamic_init_ptr dip) {
  if (dip->variable != NULL) return var_storage(dip->variable);
  auto ci = ctor_cleanup_locs.find(dip);
  if (ci != ctor_cleanup_locs.end()) {
    if (ci->second.is_virtual) {
      unsupported("destruction of a virtual base class");
    }
    a_variable_ptr this_var =
        func_scope != NULL ? func_scope->variant.routine.this_param_variable
                           : NULL;
    if (this_var == NULL) unsupported("destructor cleanup without this");
    Val base = load(var_storage(this_var), this_var->type);
    return byte_offset_addr(base, ci->second.offset, ci->second.type);
  }
  an_init_pos_descr *ipd = destruction_position(dip);
  if (ipd == NULL) unsupported("destruction entry without a location");
  if (ipd->thrown_object_address) return thrown_object;
  if (ipd->variable == NULL) {
    unsupported("destruction location without a base variable");
  }
  Val base = var_storage(ipd->variable);
  if (ipd->indirect_through_variable) {
    base = load(base, ipd->variable->type);
  }
  a_targ_size_t off = eh_offset_for_modifiers(ipd->modifiers);
  if (off != 0) base = byte_offset_addr(base, off, ipd->base_type);
  return base;
}

// The next destruction to run after `d` in the front end's state chain.
static a_dynamic_init_ptr next_cleanup_entry(a_dynamic_init_ptr d) {
  if (d->destructible_entity_descr != NULL) {
    a_dynamic_init_ptr next =
        d->destructible_entity_descr
            ->cleanup_state_to_set_when_starting_destruction;
    if (next != NULL) return next;
  }
  return d->next_in_destruction_list;
}

void FuncEmitter::set_cleanup_state(a_dynamic_init_ptr ptr) {
  active_destructions.clear();
  for (a_dynamic_init_ptr d = ptr; d != NULL; d = next_cleanup_entry(d)) {
    for (a_dynamic_init_ptr seen : active_destructions) {
      if (seen == d) return; // malformed/cyclic chain
    }
    active_destructions.push_back(d);
  }
}

bool FuncEmitter::has_pending_cleanup() {
  if (!active_cleanup_attrs.empty()) return true;
  for (a_dynamic_init_ptr d : active_destructions) {
    if (d->destructor != NULL && destruction_has_location(d)) return true;
  }
  return false;
}

static a_routine_ptr direct_call_routine(an_expr_node_ptr expr) {
  while (expr != NULL &&
         expr->kind == (an_expr_node_kind)enk_object_lifetime) {
    expr = expr->variant.object_lifetime.expr;
  }
  if (expr == NULL || expr->kind != (an_expr_node_kind)enk_operation ||
      expr->variant.operation.kind != (an_expr_operator_kind)eok_call) {
    return NULL;
  }
  an_expr_node_ptr selector = expr->variant.operation.operands;
  if (selector == NULL || selector->kind != (an_expr_node_kind)enk_routine) {
    return NULL;
  }
  return selector->variant.routine.ptr;
}

static bool statement_is_destructor_call(a_statement_ptr stmt) {
  if (stmt->kind != (a_statement_kind)stmk_expr) return false;
  a_routine_ptr rout = direct_call_routine(stmt->expr);
  return rout != NULL &&
         rout->special_kind == (a_special_function_kind)sfk_destructor;
}

void FuncEmitter::scan_label_cleanup_depths(a_statement_ptr stmt,
                                            size_t depth) {
  for (; stmt != NULL; stmt = stmt->next) {
    switch (stmt->kind) {
      case stmk_block: {
        a_scope_ptr scope = NULL;
        if (func_scope != NULL && func_scope->assoc_block == stmt) {
          scope = func_scope;
        } else if (stmt->variant.block.extra_info != NULL) {
          scope = stmt->variant.block.extra_info->assoc_scope;
        }
        size_t inner = depth;
        if (scope != NULL) {
          for (a_variable_ptr v = scope->nonstatic_variables; v != NULL;
               v = v->next) {
            if (v->cleanup_routine != NULL &&
                !ignore_variable_in_back_end(v)) {
              inner++;
            }
          }
        }
        scan_label_cleanup_depths(stmt->variant.block.statements, inner);
        break;
      }
      case stmk_label:
        label_cleanup_depth[stmt->variant.label.ptr] = depth;
        break;
      case stmk_if:
        scan_label_cleanup_depths(stmt->variant.if_stmt.then_statement, depth);
        scan_label_cleanup_depths(stmt->variant.if_stmt.else_statement, depth);
        break;
      case stmk_while:
      case stmk_end_test_while:
        scan_label_cleanup_depths(stmt->variant.loop_statement, depth);
        break;
      case stmk_for:
        scan_label_cleanup_depths(
            stmt->variant.for_loop.extra_info->initialization, depth);
        scan_label_cleanup_depths(stmt->variant.for_loop.statement, depth);
        break;
      case stmk_switch:
        scan_label_cleanup_depths(stmt->variant.switch_stmt.body_statement,
                                  depth);
        break;
      case stmk_try_block: {
        a_try_supplement_ptr tsp = stmt->variant.try_block;
        scan_label_cleanup_depths(tsp->statement, depth);
        for (a_handler_ptr h = tsp->handlers; h != NULL; h = h->next) {
          scan_label_cleanup_depths(h->statement, depth);
        }
        break;
      }
      default:
        break;
    }
  }
}

void FuncEmitter::push_block_cleanup_attrs(a_scope_ptr scope,
                                           a_statement_ptr block) {
  if (scope == NULL) return;
  for (a_variable_ptr var = scope->nonstatic_variables; var != NULL;
       var = var->next) {
    if (var->cleanup_routine == NULL || ignore_variable_in_back_end(var)) {
      continue;
    }
    CleanupAttr attr;
    attr.var = var;
    attr.routine = var->cleanup_routine;
    attr.block = block;
    active_cleanup_attrs.push_back(attr);
  }
}

void FuncEmitter::emit_cleanup_call(a_variable_ptr var) {
  a_routine_ptr rout = var->cleanup_routine;
  if (rout == NULL) return;
  std::string name = routine_symbol_name(rout);
  bool defined = rout->function_def_number != NULL_function_def_number;
  Val addr = var_storage(var);
  ensure_open();
  ++invoke_suppress;
  emit("%s @%s ptr(void) %%%d", defined ? "call" : "call.ext", name.c_str(),
       addr.n);
  --invoke_suppress;
}

void FuncEmitter::emit_block_cleanup_attrs(a_statement_ptr block) {
  for (size_t i = active_cleanup_attrs.size(); i > 0; i--) {
    CleanupAttr &attr = active_cleanup_attrs[i - 1];
    if (attr.block == block) emit_cleanup_call(attr.var);
  }
}

void FuncEmitter::pop_block_cleanup_attrs(a_statement_ptr block) {
  while (!active_cleanup_attrs.empty() &&
         active_cleanup_attrs.back().block == block) {
    active_cleanup_attrs.pop_back();
  }
}

void FuncEmitter::emit_cleanup_attrs_from(size_t base) {
  if (base > active_cleanup_attrs.size()) base = active_cleanup_attrs.size();
  for (size_t i = active_cleanup_attrs.size(); i > base; i--) {
    emit_cleanup_call(active_cleanup_attrs[i - 1].var);
  }
}


void FuncEmitter::emit_destruction_call(Val addr, a_routine_ptr dtor) {
  // The same complete-object case as in call_emit: never call the
  // subobject destructor without its VTT argument.
  if (a_routine_ptr complete = complete_destructor_for(dtor, 1)) {
    dtor = complete;
  }
  bool defined = dtor->function_def_number != NULL_function_def_number;
  std::string name = routine_symbol_name(dtor);
  ensure_open();
  ++invoke_suppress;
  // Destructors return void: a result value here would be rejected by the
  // MIR parser.
  emit("%s @%s ptr(void) %%%d", defined ? "call" : "call.ext", name.c_str(),
       addr.n);
  --invoke_suppress;
}

void FuncEmitter::emit_destruction_region(Val base, a_type_ptr type,
                                          a_routine_ptr dtor,
                                          unsigned long long offset) {
  type = skip_typerefs(type);
  if (type->kind != (a_type_kind)tk_array) {
    Val addr = offset == 0 ? base : byte_offset_addr(base, offset, type);
    emit_destruction_call(addr, dtor);
    return;
  }
  unsigned long long count = 1;
  a_type_ptr leaf = type;
  while (leaf->kind == (a_type_kind)tk_array) {
    count *= (unsigned long long)leaf->variant.array.variant.number_of_elements;
    leaf = skip_typerefs(leaf->variant.array.element_type);
  }
  if (count == 0) return;
  a_type i64 = synth_int_type(64, TRUE);
  a_type i32 = synth_int_type(32, TRUE);
  a_type_ptr vp = void_ptr_il_type();
  Val idx_slot = alloca(&i64);
  Val flag_slot = alloca(&i32);
  Val exn_slot = alloca(vp);
  Val sel_slot = alloca(&i64);
  store(idx_slot, int_const((long long)count, &i64));
  store(flag_slot, int_const(0, &i32));
  int loop = new_block();
  int body = new_block();
  int done = new_block();
  int resume_block = new_block();
  int exit_block = new_block();
  emit_br(loop);
  start_block(loop);
  Val idx = load(idx_slot, &i64);
  int zero_test = new_value();
  emit("%%%d:bool = icmp.eq %s, 0", zero_test, opnd(idx).c_str());
  a_type bty = synth_bool_type();
  emit_brif(val(zero_test, &bty), done, -1, body, -1);
  start_block(body);
  Val cur = load(idx_slot, &i64);
  Val next = binop(eok_subtract, cur, int_const(1, &i64), &i64, &i64);
  store(idx_slot, next);
  unsigned long long leaf_size = (unsigned long long)skip_typerefs(leaf)->size;
  Val addr = leaf_size == 0 ? base : scaled_byte_addr(base, next, leaf_size, leaf);
  a_routine_ptr called = dtor;
  if (a_routine_ptr complete = complete_destructor_for(called, 1)) {
    called = complete;
  }
  bool defined = called->function_def_number != NULL_function_def_number;
  std::string sig;
  emit_routine_sig(called, &sig);
  int exn = -1, sel = -1;
  int lpad = new_invoke_lpad(&exn, &sel);
  int normal = new_block();
  a_type_ptr ret_ty =
      skip_typerefs(called->type)->variant.routine.return_type;
  bool ret_void = skip_typerefs(ret_ty)->kind == (a_type_kind)tk_void;
  if (!ret_void) block_param(normal, 0, ret_ty);
  ensure_open();
  emit("%s @%s %s, ptr(void) %%%d to b%d unwind b%d",
       defined ? "invoke" : "invoke.ext", routine_symbol_name(called).c_str(),
       sig.c_str(), addr.n, normal, lpad);
  terminated = true;
  start_block(lpad);
  store(flag_slot, int_const(1, &i32));
  store(exn_slot, val(exn, vp));
  store(sel_slot, val(sel, &i64));
  emit_br(loop);
  start_block(normal);
  emit_br(loop);
  start_block(done);
  Val flag = load(flag_slot, &i32);
  int nz = new_value();
  emit("%%%d:bool = icmp.ne %s, 0", nz, opnd(flag).c_str());
  emit_brif(val(nz, &bty), resume_block, -1, exit_block, -1);
  start_block(resume_block);
  Val exn_v = load(exn_slot, vp);
  Val sel_v = load(sel_slot, &i64);
  emit("resume %%%d, %%%d", exn_v.n, sel_v.n);
  terminated = true;
  start_block(exit_block);
}


void FuncEmitter::emit_cleanup_to(size_t base, size_t cleanup_base) {
  if (base > lifetime_scopes.size()) base = lifetime_scopes.size();
  emit_cleanup_attrs_from(cleanup_base);
  // Lifetimes that enclose the handler survive it. The state chain is
  // innermost-first, so the first enclosing lifetime ends the list.
  std::map<an_object_lifetime_ptr, bool> enclosing;
  for (size_t i = 0; i < base; i++) {
    if (lifetime_scopes[i]->lifetime != NULL) {
      enclosing.emplace(lifetime_scopes[i]->lifetime, true);
    }
  }
  for (a_dynamic_init_ptr d : active_destructions) {
    if (d->lifetime != NULL && enclosing.count(d->lifetime)) {
      break;
    }
    if (d->destructor == NULL || !destruction_has_location(d)) continue;
    a_routine_ptr dtor = d->destructor;
    Val addr = destruction_address(d);
    a_type_ptr var_ty =
        d->variable != NULL ? skip_typerefs(d->variable->type) : NULL;
    if (var_ty != NULL && var_ty->kind == (a_type_kind)tk_array) {
      emit_destruction_region(addr, var_ty, dtor, 0);
    } else {
      emit_destruction_call(addr, dtor);
    }
  }
}

bool FuncEmitter::eh_invoke_active() {
  return invoke_suppress == 0 &&
         (!eh_scopes.empty() || has_pending_cleanup());
}

int FuncEmitter::new_invoke_lpad(int *exn, int *sel) {
  int lpad = new_block();
  *exn = block_param(lpad, 0, void_ptr_il_type());
  a_type sel_ty = synth_int_type(64, TRUE);
  *sel = block_param(lpad, 1, &sel_ty);
  bool canonical = canonical_lpad < 0;
  if (canonical) canonical_lpad = lpad;
  block_lpad_suffix[lpad] =
      canonical ? canonical_lpad_clauses() : active_lpad_clauses();
  return lpad;
}

void FuncEmitter::emit_pad_dispatch(int lpad, int exn, int sel) {
  EhScope pad;
  pad.lpad = lpad;
  pad.exn = exn;
  pad.sel = sel;
  start_block(lpad);
  emit_eh_dispatch(&pad);
}

void FuncEmitter::emit_eh_dispatch(EhScope *pad) {
  struct Target {
    int block = -1;
    EhScope *scope = NULL;
  };
  // Selector -> handler body, innermost handler first.
  std::map<int, Target> cases;
  Target default_target;
  for (auto it = eh_scopes.rbegin(); it != eh_scopes.rend(); ++it) {
    EhScope *s = *it;
    for (const CatchClause &clause : s->catches) {
      if (clause.selector != 0 && !cases.count(clause.selector)) {
        cases.emplace(clause.selector, Target{clause.block, s});
      }
    }
    if (s->catchall_block >= 0) {
      // An inner catch(...) wins over every enclosing handler, so stop
      // here: outer typed catches must not become switch cases.
      default_target = Target{s->catchall_block, s};
      break;
    }
  }

  // Handler blocks take the exception pair (so several landing pads can
  // share one outer handler); the dispatch targets trampolines that run
  // the in-between cleanups and forward this pad's payload.
  std::map<int, int> tramp_for_target;
  std::map<int, Target> target_info;
  auto trampoline = [&](Target target) {
    auto it = tramp_for_target.find(target.block);
    if (it != tramp_for_target.end()) return it->second;
    int block = new_block();
    tramp_for_target.emplace(target.block, block);
    target_info.emplace(block, target);
    return block;
  };
  std::map<int, int> case_tramps;
  for (auto &entry : cases) {
    case_tramps.emplace(entry.first, trampoline(entry.second));
  }
  bool have_default = default_target.block >= 0;
  int default_block = have_default ? trampoline(default_target) : new_block();

  if (case_tramps.empty()) {
    emit_br(default_block);
  } else {
    ensure_open();
    std::string text = "  switch %" + std::to_string(pad->sel) + " [";
    bool first = true;
    for (auto &entry : case_tramps) {
      if (!first) text += ", ";
      first = false;
      text += std::to_string(entry.first) + ": b" +
              std::to_string(entry.second);
    }
    text += "] default b" + std::to_string(default_block);
    std::fputs(text.c_str(), f_out);
    std::fputc('\n', f_out);
    terminated = true;
  }

  auto cleanup_before = [&](EhScope *target) {
    int target_index = -1;
    if (target != NULL) {
      for (size_t i = 0; i < eh_scopes.size(); i++) {
        if (eh_scopes[i] == target) {
          target_index = (int)i;
          break;
        }
      }
      if (target_index < 0) target_index = (int)eh_scopes.size();
    }
    emit_cleanup_to(target != NULL ? target->lifetime_base : 0,
                    target != NULL ? target->cleanup_base : 0);
    for (int i = (int)eh_scopes.size() - 1; i > target_index; --i) {
      EhScope *inner = eh_scopes[i];
      if (inner->cleanup_expr == NULL) continue;
      ++invoke_suppress;
      eval(inner->cleanup_expr);
      --invoke_suppress;
    }
  };

  for (auto &entry : tramp_for_target) {
    start_block(entry.second);
    Target target = target_info[entry.second];
    cleanup_before(target.scope);
    emit_br2(target.block, pad->exn, pad->sel);
  }
  if (!have_default) {
    start_block(default_block);
    cleanup_before(NULL);
    ensure_open();
    emit("resume %%%d, %%%d", pad->exn, pad->sel);
    terminated = true;
  }
}

void FuncEmitter::emit_throw(an_expr_node_ptr expr) {
  a_throw_supplement_ptr tsp = expr->variant.throw_info;
  ensure_open();
  bool eh = eh_invoke_active();
  if (tsp == NULL) {
    // `throw;`: end the active catch transaction and resume unwinding.
    // The call itself is an unwind point: enclosing cleanups/handlers in
    // this same function must see it.
    if (eh) {
      int exn = -1, sel = -1;
      int lpad = new_invoke_lpad(&exn, &sel);
      int normal = new_block();
      emit("invoke.ext @__cxa_rethrow sig=() -> void to b%d unwind b%d",
           normal, lpad);
      terminated = true;
      emit_pad_dispatch(lpad, exn, sel);
      start_block(normal);
    } else {
      ++invoke_suppress;
      emit("call.ext @__cxa_rethrow");
      --invoke_suppress;
    }
    emit("unreachable");
    terminated = true;
    return;
  }
  a_type_ptr ty = skip_typerefs(tsp->type);
  a_variable_ptr ti = ty->typeinfo_var;
  std::string fallback_typeinfo;
  if (ti == NULL) {
    // EDG leaves the RTTI variable out for some pointer/nullptr types.
    if (ty_name(tsp->type) == "ptr(void)") {
      fallback_typeinfo = "_ZTIDn";
      if (!declared_globals.count(fallback_typeinfo)) {
        declared_globals.emplace(fallback_typeinfo, true);
        pending_module_lines.push_back(".dataextern @_ZTIDn ty=ptr(void)");
      }
    } else {
      unsupported_f("throw type %s has no typeinfo", ty_name(tsp->type).c_str());
    }
  } else {
    ensure_typeinfo_decl(ti);
  }
  ensure_open();
  int obj = new_value();
  emit("%%%d:ptr(void) = call.ext @__cxa_allocate_exception i64 %llu", obj,
       (unsigned long long)ty->size);
  Val saved_thrown = thrown_object;
  bool saved_in_throw = in_throw;
  thrown_object = val(obj, void_ptr_il_type());
  in_throw = true;
  if (tsp->expr != NULL) eval(tsp->expr);
  thrown_object = saved_thrown;
  in_throw = saved_in_throw;

  ensure_open();
  int tinfo = new_value();
  emit("%%%d:ptr(void) = globaladdr @%s", tinfo,
       ti != NULL ? typeinfo_symbol(ti).c_str() : fallback_typeinfo.c_str());
  std::string dtor = "null";
  if (tsp->destructor != NULL) {
    ensure_open();
    dtor = opnd(call_addr(tsp->destructor));
  }
  if (eh) {
    int exn = -1, sel = -1;
    int lpad = new_invoke_lpad(&exn, &sel);
    int normal = new_block();
    emit("invoke.ext @__cxa_throw sig=(ptr(void), ptr(void), ptr(void)) -> "
         "void, ptr(void) %%%d, ptr(void) %%%d, ptr(void) %s to b%d unwind "
         "b%d",
         obj, tinfo, dtor.c_str(), normal, lpad);
    terminated = true;
    emit_pad_dispatch(lpad, exn, sel);
    start_block(normal);
  } else {
    ++invoke_suppress;
    emit("call.ext @__cxa_throw ptr(void) %%%d, ptr(void) %%%d, ptr(void) %s",
         obj, tinfo, dtor.c_str());
    --invoke_suppress;
  }
  emit("unreachable");
  terminated = true;
}

static int asm_template_max_operand(const std::string &text) {
  int max_index = -1;
  for (size_t i = 0; i + 1 < text.size(); i++) {
    if (text[i] != '%') continue;
    if (text[i + 1] == '%') {
      i++;
      continue;
    }
    if (text[i + 1] >= '0' && text[i + 1] <= '9') {
      int value = text[i + 1] - '0';
      if (value > max_index) max_index = value;
    }
  }
  return max_index;
}

void FuncEmitter::emit_inline_asm_stmt(an_asm_entry_ptr entry) {
  std::vector<a_label_ptr> asm_labels;
  std::vector<std::string> label_names;
  if (entry->is_asm_goto) {
    for (a_label_list_ptr l = entry->labels; l != NULL; l = l->next) {
      a_label_ptr label = l->label;
      if (label == NULL || label->source_corresp.name == NULL) {
        unsupported("asm goto label without a name");
      }
      asm_labels.push_back(label);
      label_names.push_back(std::string(label->source_corresp.name));
    }
    if (asm_labels.empty()) unsupported("asm goto without labels");
  }
  std::string template_text = asm_template_text(entry->asm_string);
  std::vector<std::string> ops;
  std::vector<std::pair<unsigned, std::pair<Val, a_type_ptr>>> plus_outputs;
  unsigned outputs = 0;
  unsigned inputs = 0;
  for (an_asm_operand_ptr op = entry->operands; op != NULL; op = op->next) {
    bool is_output = op->modifiers != (an_asm_operand_modifier)aom_input;
    if (is_output) outputs++;
    else inputs++;
  }
  unsigned output_index = 0;
  for (an_asm_operand_ptr op = entry->operands; op != NULL; op = op->next) {
    bool is_output = op->modifiers != (an_asm_operand_modifier)aom_input;
    std::string constraint = asm_operand_constraint_text(op);
    an_expr_node_ptr expr = op->expression;
    if (expr == NULL) unsupported("asm operand without an expression");
    a_type_ptr expr_ty = skip_typerefs(expr->type);
    constraint =
        asm_normalize_constraint(constraint, type_is_aggregate(expr_ty));
    if (is_output) {
      if (get_top_level_type_qualifiers(expr->type) & TQ_CONST) {
        unsupported("asm output writes a read-only object");
      }
      if (bitfield_ref(expr, NULL)) {
        unsupported("bit-field asm output");
      }
      Val addr = place(expr);
      if (op->modifiers == (an_asm_operand_modifier)aom_modify) {
        plus_outputs.push_back(
            std::make_pair(output_index, std::make_pair(addr, expr->type)));
      }
      std::string item = asm_quote(constraint) + " " + ty_name(expr->type) +
                         " %" + std::to_string(addr.n);
      if (op->name != NULL) {
        item += " name=" + asm_quote(std::string(op->name));
      }
      ops.push_back(item);
      output_index++;
      continue;
    }
    bool memory = constraint.find('m') != std::string::npos ||
                  constraint.find('o') != std::string::npos ||
                  constraint.find('V') != std::string::npos ||
                  constraint.find('p') != std::string::npos;
    Val value;
    a_type_ptr operand_ty = expr->type;
    if (memory) {
      if (yields_place(expr)) {
        value = place(expr);
      } else {
        Val slot = alloca(expr->type);
        if (expr->kind == (an_expr_node_kind)enk_constant) {
          store_const_into(slot, expr->variant.constant.ptr, expr->type);
        } else {
          Val v = eval_rvalue(expr);
          store_or_copy(slot, v, expr->type);
        }
        value = slot;
      }
    } else {
      value = eval_rvalue(expr);
      if (type_is_aggregate(expr_ty)) operand_ty = void_ptr_il_type();
    }
    std::string item = asm_quote(constraint) + " " + ty_name(operand_ty) + " " +
                       opnd(value);
    std::string body = constraint;
    if (!body.empty() && (body[0] == '=' || body[0] == '+' || body[0] == '&')) {
      body.erase(0, 1);
    }
    if (body.size() == 1 && body[0] >= '0' && body[0] <= '9') {
      item += " tie=" + std::string(1, body[0]);
    }
    if (op->name != NULL) item += " name=" + asm_quote(std::string(op->name));
    ops.push_back(item);
  }
  int max_operand = asm_template_max_operand(template_text);
  unsigned total_operands = outputs + inputs;
  if (max_operand >= (int)total_operands) {
    unsigned missing = (unsigned)max_operand + 1 - total_operands;
    if (inputs != 0 || missing > plus_outputs.size()) {
      unsupported("asm template operand index is out of range");
    }
    for (unsigned i = 0; i < missing; i++) {
      unsigned output_index = plus_outputs[i].first;
      Val addr = plus_outputs[i].second.first;
      a_type_ptr ty = plus_outputs[i].second.second;
      Val value = load(addr, ty);
      std::string item = asm_quote("0") + " " + ty_name(ty) + " " + opnd(value);
      item += " tie=" + std::to_string(output_index);
      ops.push_back(item);
    }
  }
  std::string line = "inline.asm " + asm_quote(template_text);
  line += " out=" + std::to_string(outputs);
  line += " ops=[";
  for (size_t i = 0; i < ops.size(); i++) {
    if (i > 0) line += ", ";
    line += ops[i];
  }
  line += "] clobbers=[";
  bool first_clobber = true;
  for (a_named_register_list_ptr c = entry->clobbers; c != NULL; c = c->next) {
    const char *name = asm_clobber_name(c->reg);
    if (name == NULL) continue;
    if (!first_clobber) line += ", ";
    first_clobber = false;
    line += asm_quote(name);
  }
  line += "] labels=[";
  for (size_t i = 0; i < label_names.size(); i++) {
    if (i > 0) line += ", ";
    line += asm_quote(label_names[i]);
  }
  line += "]";
  if (entry->is_volatile) line += " volatile";
  if (!entry->gnu_asm_form) line += " basic";
  ensure_open();
  if (asm_labels.empty()) {
    emit("%s", line.c_str());
    return;
  }
  int sel = new_value();
  emit("%%%d:i64 = %s", sel, line.c_str());
  a_type bty = synth_bool_type();
  for (size_t i = 0; i < asm_labels.size(); i++) {
    ensure_open();
    int n = new_value();
    emit("%%%d:bool = icmp.eq %%%d, %d", n, sel, (int)i + 1);
    int next = new_block();
    emit_brif(val(n, &bty), label_block(asm_labels[i]), -1, next, -1);
    start_block(next);
  }
}

bool FuncEmitter::vla_type_byte_size(a_type_ptr type, Val *bytes) {
  a_type_ptr cur = skip_typerefs(type);
  a_type i64 = synth_int_type(64, TRUE);
  Val total = int_const(1, &i64);
  while (cur->kind == (a_type_kind)tk_array) {
    Val extent;
    if (cur->variant.array.is_vla) {
      auto it = vla_type_extents.find(cur);
      if (it == vla_type_extents.end()) return false;
      extent = it->second;
    } else if (cur->variant.array.is_variable_size_array) {
      return false;
    } else {
      extent = int_const(
          (long long)cur->variant.array.variant.number_of_elements, &i64);
    }
    ensure_open();
    int n = new_value();
    emit("%%%d:i64 = mul %s, %s", n, opnd(total).c_str(),
         opnd(extent).c_str());
    total = val(n, &i64);
    cur = skip_typerefs(cur->variant.array.element_type);
  }
  unsigned long long elem_size = (unsigned long long)cur->size;
  if (elem_size != 1) {
    Val size = int_const((long long)elem_size, &i64);
    ensure_open();
    int n = new_value();
    emit("%%%d:i64 = mul %s, %s", n, opnd(total).c_str(),
         opnd(size).c_str());
    total = val(n, &i64);
  }
  *bytes = total;
  return true;
}

void FuncEmitter::walk_statements(a_statement_ptr stmt) {
  for (; stmt != NULL; stmt = stmt->next) {
    walk_statement(stmt);
  }
}

void FuncEmitter::walk_statement(a_statement_ptr stmt) {
  switch (stmt->kind) {
    case stmk_block: {
      declare_block_locals(stmt);
      a_scope_ptr block_scope = NULL;
      if (func_scope != NULL && func_scope->assoc_block == stmt) {
        block_scope = func_scope;
      } else if (stmt->variant.block.extra_info != NULL) {
        block_scope = stmt->variant.block.extra_info->assoc_scope;
      }
      LifetimeScope lifetime;
      bool pushed = block_scope != NULL && block_scope->lifetime != NULL;
      if (pushed) {
        lifetime.lifetime = block_scope->lifetime;
        lifetime_scopes.push_back(&lifetime);
      }
      push_block_cleanup_attrs(block_scope, stmt);
      std::vector<a_statement_ptr> stmts;
      for (a_statement_ptr s = stmt->variant.block.statements; s != NULL;
           s = s->next) {
        stmts.push_back(s);
      }
      // A block's normal destruction calls are its trailing statements;
      // cleanup functions run before them (GCC runs a cleanup function
      // before the destructor of the same variable).
      size_t split = stmts.size();
      while (split > 0 && statement_is_destructor_call(stmts[split - 1])) {
        split--;
      }
      for (size_t i = 0; i < split; i++) walk_statement(stmts[i]);
      if (split == stmts.size()) {
        if (!terminated) emit_block_cleanup_attrs(stmt);
      } else {
        emit_block_cleanup_attrs(stmt);
        for (size_t i = split; i < stmts.size(); i++) walk_statement(stmts[i]);
      }
      pop_block_cleanup_attrs(stmt);
      if (pushed) lifetime_scopes.pop_back();
      break;
    }
    case stmk_expr:
      eval(stmt->expr);
      break;
    case stmk_stmt_expr_result: {
      // Trailing statement of a GNU statement expression: capture the
      // result into the enclosing statement_expr context.
      if (stmt_expr_ctx.empty()) {
        unsupported("stmk_stmt_expr_result outside a statement expression");
      }
      StmtExprCtx &ctx = stmt_expr_ctx.back();
      if (ctx.want_place) {
        Val addr = place(stmt->expr);
        store(ctx.slot, addr);
      } else {
        Val v = eval(stmt->expr);
        store_or_copy(ctx.slot, v, stmt->expr->type);
      }
      break;
    }
    case stmk_init:
      do_dynamic_init(stmt->variant.dynamic_init);
      break;
    case stmk_if_consteval:
      // Runtime execution is never constant-evaluated: take the else
      // branch (if any).
      if (stmt->variant.if_stmt.else_statement != NULL) {
        walk_statement(stmt->variant.if_stmt.else_statement);
      }
      break;
    case stmk_if_not_consteval:
      walk_statement(stmt->variant.if_stmt.then_statement);
      break;
    case stmk_if: {
      Val cond = to_bool(eval(stmt->expr));
      a_statement_ptr then_stmt = stmt->variant.if_stmt.then_statement;
      a_statement_ptr else_stmt = stmt->variant.if_stmt.else_statement;
      int b_then = new_block();
      int b_end = new_block();
      if (else_stmt != NULL) {
        int b_else = new_block();
        emit_brif(cond, b_then, -1, b_else, -1);
        start_block(b_then);
        walk_statement(then_stmt);
        emit_br(b_end);
        start_block(b_else);
        walk_statement(else_stmt);
      } else {
        emit_brif(cond, b_then, -1, b_end, -1);
        start_block(b_then);
        walk_statement(then_stmt);
      }
      start_block(b_end);
      break;
    }
    case stmk_constexpr_if: {
      // The condition was resolved by the front end; only the live
      // branch is present in the IL (mirrors c_gen_be's dumping).
      a_constexpr_if_ptr cip = stmt->variant.constexpr_if;
      if (cip->value) {
        walk_statement(cip->then_statement);
      } else if (cip->else_statement != NULL) {
        walk_statement(cip->else_statement);
      }
      break;
    }
    case stmk_while: {
      int b_cond = new_block();
      int b_body = new_block();
      int b_end = new_block();
      emit_br(b_cond);
      start_block(b_cond);
      Val cond = to_bool(eval(stmt->expr));
      emit_brif(cond, b_body, -1, b_end, -1);
      start_block(b_body);
      walk_statement(stmt->variant.loop_statement);
      emit_br(b_cond);
      start_block(b_end);
      break;
    }
    case stmk_end_test_while: {
      int b_body = new_block();
      int b_cond = new_block();
      int b_end = new_block();
      emit_br(b_body);
      start_block(b_body);
      walk_statement(stmt->variant.loop_statement);
      emit_br(b_cond);
      start_block(b_cond);
      Val cond = to_bool(eval(stmt->expr));
      emit_brif(cond, b_body, -1, b_end, -1);
      start_block(b_end);
      break;
    }
    case stmk_for: {
      a_for_loop_ptr extra = stmt->variant.for_loop.extra_info;
      if (extra->initialization != NULL) {
        walk_statement(extra->initialization);
      }
      int b_cond = new_block();
      int b_body = new_block();
      int b_incr = new_block();
      int b_end = new_block();
      emit_br(b_cond);
      start_block(b_cond);
      if (stmt->expr != NULL) {
        Val cond = to_bool(eval(stmt->expr));
        emit_brif(cond, b_body, -1, b_end, -1);
      } else {
        a_type bty = synth_bool_type();
        Val one = int_const(1, &bty);
        emit_brif(one, b_body, -1, b_end, -1);
      }
      start_block(b_body);
      walk_statement(stmt->variant.for_loop.statement);
      emit_br(b_incr);
      start_block(b_incr);
      if (extra->increment != NULL) {
        eval(extra->increment);
      }
      emit_br(b_cond);
      start_block(b_end);
      break;
    }
    case stmk_switch: {
      Val v = eval(stmt->expr);
      bool scrut_const = v.const_kind == Val::IntC;
      long long scrut_val = scrut_const ? v.int_val : 0;
      // Collect the case labels in source order.
      std::vector<std::pair<long long, int>> cases;
      struct RangeCase {
        long long lo;
        long long hi;
        int block;
      };
      std::vector<RangeCase> ranges;
      int default_block = -1;
      std::vector<a_statement_ptr> stack;
      stack.push_back(stmt->variant.switch_stmt.body_statement);
      while (!stack.empty()) {
        a_statement_ptr s = stack.back();
        stack.pop_back();
        for (; s != NULL; s = s->next) {
          if (s->kind == (a_statement_kind)stmk_switch_case) {
            a_switch_case_entry_ptr scep = s->variant.switch_case.extra_info;
            int b = new_block();
            case_blocks.emplace(s, b);
            if (scep->case_value == NULL) {
              default_block = b;
            } else {
              long long first =
                  std::strtoll(int_const_text(scep->case_value).c_str(),
                               NULL, 10);
              if (scep->range_end != NULL) {
                long long last =
                    std::strtoll(int_const_text(scep->range_end).c_str(),
                                 NULL, 10);
                if (last < first) {
                  unsupported("reversed GNU case range in switch");
                }
                ranges.push_back(RangeCase{first, last, b});
              } else {
                cases.emplace_back(first, b);
              }
            }
          } else if (s->kind == (a_statement_kind)stmk_block) {
            stack.push_back(s->variant.block.statements);
          }
        }
      }
      bool has_explicit_default = default_block >= 0;
      // A switch without an explicit `default` falls through to the
      // statement after it. The default edge targets that join block so
      // a non-matching value reaches the fallthrough code.
      int after = new_block();
      if (!has_explicit_default) default_block = after;
      // The body is a block; its locals (the case bodies' temporaries)
      // must be allocated in a block that dominates every case. Emit
      // them here, before the switch terminator: declaring them when
      // the block is walked would put them in a block no case branches
      // to.
      a_statement_ptr switch_body = stmt->variant.switch_stmt.body_statement;
      if (switch_body != NULL &&
          switch_body->kind == (a_statement_kind)stmk_block) {
        declare_block_locals(switch_body);
      }
      if (!ranges.empty()) {
        // GNU case ranges cannot be spelled as MIR switch labels; use an
        // equality/range comparison chain instead.
        int fallthrough = default_block;
        for (auto &c : cases) {
          int next = new_block();
          Val cv = int_const(c.first, v.ty);
          a_type bty = synth_bool_type();
          Val eq = icmp("eq", v, cv, &bty);
          emit_brif(eq, c.second, -1, next, -1);
          start_block(next);
        }
        a_type i64 = synth_int_type(64, TRUE);
        for (auto &r : ranges) {
          int next = new_block();
          Val wide = convert(v, v.ty, &i64);
          Val lo = int_const(r.lo, &i64);
          Val hi = int_const(r.hi, &i64);
          ensure_open();
          int ge = new_value();
          emit("%%%d:bool = icmp.sge %s, %s", ge, opnd(wide).c_str(),
               opnd(lo).c_str());
          ensure_open();
          int le = new_value();
          emit("%%%d:bool = icmp.sle %s, %s", le, opnd(wide).c_str(),
               opnd(hi).c_str());
          a_type bty = synth_bool_type();
          ensure_open();
          int both = new_value();
          emit("%%%d:bool = and %%%d, %%%d", both, ge, le);
          emit_brif(val(both, &bty), r.block, -1, next, -1);
          start_block(next);
        }
        emit_br(fallthrough);
        walk_statement(switch_body);
        start_block(after);
        break;
      }
      if (scrut_const) {
        // A constant scrutinee never reaches the text as a switch
        // (the parser requires a value operand): branch to the
        // matching case (or default, or past the body when neither
        // exists).
        int target = -1;
        for (auto &c : cases) {
          if (c.first == scrut_val) {
            target = c.second;
            break;
          }
        }
        if (target < 0) target = default_block;
        emit_br(target);
        walk_statement(stmt->variant.switch_stmt.body_statement);
        start_block(after);
        break;
      }
      ensure_open();
      std::string text = "  switch %" + std::to_string(v.n) + " [";
      bool first = TRUE;
      for (auto &c : cases) {
        if (!first) text += ", ";
        first = FALSE;
        text += std::to_string(c.first) + ": b" + std::to_string(c.second);
      }
      text += "] default b" + std::to_string(default_block);
      std::fputs(text.c_str(), f_out);
      std::fputc('\n', f_out);
      terminated = true;
      walk_statement(stmt->variant.switch_stmt.body_statement);
      start_block(after);
      break;
    }
    case stmk_switch_case: {
      auto it = case_blocks.find(stmt);
      if (it != case_blocks.end()) start_block(it->second);
      break;
    }
    case stmk_return: {
      ensure_open();
      if (stmt->expr != NULL) {
        Val v = eval(stmt->expr);
        a_type_ptr ret_ty =
            skip_typerefs(func_rout->type)->variant.routine.return_type;
        if (skip_typerefs(ret_ty)->kind != (a_type_kind)tk_void) {
          if (!type_is_aggregate(skip_typerefs(ret_ty))) {
            v = convert(v, stmt->expr->type, ret_ty);
          }
          emit_cleanup_attrs_from(0);
          emit_alloca_drain();
          emit("ret %s", opnd(v).c_str());
        } else {
          emit_cleanup_attrs_from(0);
          emit_alloca_drain();
          emit("ret");
        }
      } else {
        a_type_ptr ret_ty =
            skip_typerefs(func_rout->type)->variant.routine.return_type;
        if (skip_typerefs(ret_ty)->kind != (a_type_kind)tk_void) {
          // A value-less return in a non-void function: unreachable
          // code after a [[noreturn]] call. Keep the terminator well
          // formed.
          emit_cleanup_attrs_from(0);
          emit_alloca_drain();
          emit("ret undef");
        } else {
          emit_cleanup_attrs_from(0);
          emit_alloca_drain();
          emit("ret");
        }
      }
      terminated = true;
      break;
    }
    case stmk_goto: {
      auto it = label_cleanup_depth.find(stmt->variant.label.ptr);
      if (it != label_cleanup_depth.end() &&
          active_cleanup_attrs.size() > it->second) {
        emit_cleanup_attrs_from(it->second);
      }
      emit_br(label_block(stmt->variant.label.ptr));
      break;
    }
    case stmk_label:
      start_block(label_block(stmt->variant.label.ptr));
      break;
    case stmk_empty:
      break;
    case stmk_decl:
      // Locals are declared from the block's associated scope (see
      // declare_block_locals); the statement itself carries nothing.
      break;
    case stmk_set_vla_size: {
      a_vla_dimension_ptr vd = stmt->variant.vla_dimension;
      a_type i64 = synth_int_type(64, TRUE);
      Val extent;
      if (vd->dimension_expr != NULL) {
        extent = convert(eval_rvalue(vd->dimension_expr),
                         vd->dimension_expr->type, &i64);
      } else {
        auto it = vla_dimension_values.find(vd->original_dimension);
        if (it == vla_dimension_values.end()) {
          unsupported("VLA dimension copy without its original extent");
        }
        extent = it->second;
      }
      vla_dimension_values[vd] = extent;
      if (vd->type != NULL) vla_type_extents[vd->type] = extent;
      break;
    }
    case stmk_vla_decl: {
      if (stmt->variant.vla.is_typedef_decl) break;
      a_variable_ptr var = stmt->variant.vla.variant.variable;
      if (var == NULL || !var->is_vla) break;
      Val bytes;
      if (!vla_type_byte_size(var->type, &bytes)) {
        unsupported("VLA with an unavailable runtime bound");
      }
      ensure_open();
      int p = new_value();
      emit("%%%d:ptr(void) = call.ext @malloc i64 %s", p,
           opnd(bytes).c_str());
      a_type_ptr elem =
          skip_typerefs(var->type)->variant.array.element_type;
      Val ptr = convert(val(p, void_ptr_il_type()), void_ptr_il_type(),
                        synth_ptr_il_type(elem));
      auto slot = slots.find(var);
      if (slot == slots.end()) {
        unsupported("VLA declaration without a pointer slot");
      }
      store(val(slot->second, NULL), ptr);
      break;
    }
    case stmk_try_block:
      emit_try_block(stmt);
      break;
    case stmk_asm:
      emit_inline_asm_stmt(stmt->variant.asm_entry);
      break;
    default:
      unsupported_f("statement kind %d (in '%s')", (int)stmt->kind,
                    func_rout != NULL && func_rout->source_corresp.name != NULL
                        ? func_rout->source_corresp.name
                        : "?");
  }
}

// ---------------------------------------------------------------------------
// Module-level walk
// ---------------------------------------------------------------------------

void scan_const_strings(a_constant_ptr con);
void scan_stmt_strings(a_statement_ptr stmt);

void scan_expr_strings(an_expr_node_ptr expr) {
  for (; expr != NULL; expr = expr->next) {
    if (expr->kind == (an_expr_node_kind)enk_constant) {
      scan_const_strings(expr->variant.constant.ptr);
    } else if (expr->kind == (an_expr_node_kind)enk_operation) {
      scan_expr_strings(expr->variant.operation.operands);
    } else if (expr->kind == (an_expr_node_kind)enk_statement) {
      scan_stmt_strings(expr->variant.statement->variant.block.statements);
    }
  }
}

void scan_const_strings(a_constant_ptr con) {
  if (con == NULL) return;
  if (con->kind == (a_constant_repr_kind)ck_string) {
    string_global_name(con);
  } else if (con->kind == (a_constant_repr_kind)ck_aggregate) {
    for (a_constant_ptr elem = con->variant.aggregate.first_constant;
         elem != NULL; elem = elem->next) {
      scan_const_strings(elem);
    }
  } else if (con->kind == (a_constant_repr_kind)ck_address &&
             con->variant.address.kind == (an_address_base_kind)abk_constant) {
    scan_const_strings(con->variant.address.variant.constant);
  } else if (con->kind == (a_constant_repr_kind)ck_init_repeat) {
    scan_const_strings(con->variant.init_repeat.constant);
  } else if (con->kind == (a_constant_repr_kind)ck_designator) {
    scan_const_strings(con->next);
  } else if (con->kind == (a_constant_repr_kind)ck_template_param &&
             con->variant.template_param.kind ==
                 (a_template_param_constant_kind)tpck_dependent_constant) {
    scan_const_strings(con->variant.template_param.variant.constant);
  }
}

void scan_stmt_strings(a_statement_ptr stmt) {
  for (; stmt != NULL; stmt = stmt->next) {
    switch (stmt->kind) {
      case stmk_block:
        scan_stmt_strings(stmt->variant.block.statements);
        break;
      case stmk_expr:
        scan_expr_strings(stmt->expr);
        break;
      case stmk_init: {
        a_dynamic_init_ptr dip = stmt->variant.dynamic_init;
        if (dip != NULL &&
            dip->kind == (a_dynamic_init_kind)dik_expression) {
          scan_expr_strings(dip->variant.expression);
        }
        break;
      }
      case stmk_if:
        scan_expr_strings(stmt->expr);
        scan_stmt_strings(stmt->variant.if_stmt.then_statement);
        scan_stmt_strings(stmt->variant.if_stmt.else_statement);
        break;
      case stmk_while:
      case stmk_end_test_while:
        scan_expr_strings(stmt->expr);
        scan_stmt_strings(stmt->variant.loop_statement);
        break;
      case stmk_for:
        if (stmt->variant.for_loop.extra_info->initialization != NULL) {
          scan_stmt_strings(stmt->variant.for_loop.extra_info->initialization);
        }
        scan_expr_strings(stmt->expr);
        if (stmt->variant.for_loop.extra_info->increment != NULL) {
          scan_expr_strings(stmt->variant.for_loop.extra_info->increment);
        }
        scan_stmt_strings(stmt->variant.for_loop.statement);
        break;
      case stmk_switch:
        scan_expr_strings(stmt->expr);
        scan_stmt_strings(stmt->variant.switch_stmt.body_statement);
        break;
      case stmk_return:
        scan_expr_strings(stmt->expr);
        break;
      default:
        break;
    }
  }
}

void emit_variable(a_variable_ptr var) {
  // Types not marked "needed" are not written to the IL file; their
  // read-back pointer lands on the shared error entry. That only
  // happens for front-end bookkeeping variables (EH region/stack
  // trackers), which v1 does not model.
  if (skip_typerefs(var->type)->kind == (a_type_kind)tk_error) {
    // The type entry did not survive the IL round trip (types are
    // written only when "needed"). That is fine for a declaration
    // nobody needed -- it is spelled ptr(void) for pointers anyway --
    // but never for a definition.
    if (var->storage_class == (a_storage_class)sc_extern) {
      std::fprintf(f_out, ".dataextern @%s ty=ptr(void)\n",
                   global_name_for_variable(var).c_str());
      return;
    }
    unsupported_f("variable '%s' with an unwritten type",
                  var->source_corresp.name ? var->source_corresp.name : "?");
  }
  std::string name = global_name_for_variable(var);
  if (declared_globals.count(name)) {
    // Already declared: either an earlier data definition in this
    // walk, or a deferred .temp line created while emitting a body.
    return;
  }
  // Thread-local storage rides on var_data_attrs ("tls") below.
  std::string ty = ty_name(var->type);
  if (var->storage_class == (a_storage_class)sc_extern) {
    if (!declared_globals.count(name)) {
      declared_globals.emplace(name, true);
      std::fprintf(f_out, ".dataextern @%s ty=%s%s\n", name.c_str(),
                   ty.c_str(), var_is_thread_local(var) ? " tls" : "");
    }
    return;
  }
  std::string init = "zeroinit";
  switch (var->init_kind) {
    case initk_static:
      init = const_init_for_type(var->initializer.constant, var->type);
      break;
    case initk_zero:
    case initk_function_local:
      init = "zeroinit";
      break;
    case initk_dynamic: {
      a_dynamic_init_ptr dip = var->initializer.dynamic;
      if (dip != NULL &&
          dip->kind == (a_dynamic_init_kind)dik_constant &&
          !dip->follows_an_exec_statement) {
        init = const_init_for_type(dip->variant.constant.ptr, var->type);
      } else if (var->initialization_rewritten_as_assignment) {
        // The dynamic init runs in a generated __sti__ routine before
        // main; the storage starts zeroed.
        init = "zeroinit";
      } else {
        unsupported_f("dynamic initializer for global '%s'", name.c_str());
      }
      break;
    }
    case initk_none:
      init = "zeroinit";
      break;
    default:
      unsupported_f("init kind %d for variable '%s'", (int)var->init_kind,
                    name.c_str());
  }
  std::string attrs = var_data_attrs(var, name);
  if (declared_globals.count(name)) return;
  declared_globals.emplace(name, true);
  std::fprintf(f_out, ".global @%s%s ty=%s init=%s\n", name.c_str(),
               attrs.c_str(), ty.c_str(), init.c_str());
}

void emit_routine_sig(a_routine_ptr rout, std::string *out) {
  a_type_ptr type = skip_typerefs(rout->type);
  a_routine_type_supplement_ptr extra = type->variant.routine.extra_info;
  bool variadic = extra != NULL && extra->has_ellipsis;
  std::string sig = "sig=(";
  bool first = TRUE;
  // A by-value aggregate return whose class has a copy constructor is
  // spelled as an explicit leading out-pointer parameter. Mark it so the
  // ABI passes it in the struct-return location (x8 on AAPCS64, the
  // first GP register elsewhere) like precompiled C++ code expects.
  int sret_index = -1;
  if (extra != NULL && extra->value_returned_as_parameter) {
    sret_index = extra->return_value_parameter_follows_this ? 1 : 0;
  }
  if (extra != NULL && extra->prototyped) {
    int index = 0;
    for (a_param_type_ptr param = extra->param_type_list; param != NULL;
         param = param->next, ++index) {
      if (!first) sig += ", ";
      first = FALSE;
      if (index == sret_index) sig += "sret ";
      sig += ty_name(param->type);
    }
  }
  if (variadic) {
    if (!first) sig += ", ";
    sig += "...";
  }
  sig += ") -> " + ty_name(type->variant.routine.return_type);
  *out = sig;
}

void emit_extern_routine(a_routine_ptr rout) {
  std::string sym = routine_symbol_name(rout);
  if (emitted_extern_syms.count(sym)) return;
  emitted_extern_syms.emplace(sym, true);
  std::string sig;
  emit_routine_sig(rout, &sig);
  // Weak references (EDG marks e.g. the _ZTH<n> thread_local init routines
  // for variables defined in other TUs weak: an undefined weak reference
  // resolves to null, which the generated wrapper tests before calling).
  std::fprintf(f_out, ".extern @%s %s%s\n", sym.c_str(), sig.c_str(),
               rout->is_weak ? " weak" : "");
}

// EDG's lazy thread_local initialization: a variable defined in this TU
// gets an alias routine (_ZTH<name>, is_tls_init_alias, no IL body) that
// the wrapper calls to run this TU's __tls_init routine. c_gen_be emits
// an asm alias to __tls_init for gcc targets, or a body calling it;
// MIR text has no function alias, so emit the body form.
void emit_tls_init_alias_routine(a_routine_ptr rout, const std::string &tls_init) {
  std::string sym = routine_symbol_name(rout);
  if (emitted_extern_syms.count(sym)) return;
  emitted_extern_syms.emplace(sym, true);
  std::string sig;
  emit_routine_sig(rout, &sig);
  std::string attrs;
  if (rout->storage_class == (a_storage_class)sc_static) attrs += " local";
  if (rout->is_weak) attrs += " weak";
  std::fprintf(f_out, ".func @%s%s %s\n", sym.c_str(), attrs.c_str(),
               sig.c_str());
  std::fprintf(f_out, "b0():\n");
  if (!tls_init.empty()) {
    std::fprintf(f_out, "  call @%s\n", tls_init.c_str());
  }
  std::fprintf(f_out, "  ret\n");
}

// Per-width floating-point classification entry points exported by
// glibc (libm/libc), reached from libstdc++'s <cmath> builtins.
void emit_fp_class_externs() {
  const char *ld = long_double_kind_name();
  struct Entry {
    const char *name;
    const char *ty;
  };
  static const Entry entries[] = {
      {"__isnan", "f64"},      {"__isnanf", "f32"},       {"__isnanl", ld},
      {"__isinf", "f64"},      {"__isinff", "f32"},       {"__isinfl", ld},
      {"__finite", "f64"},     {"__finitef", "f32"},      {"__finitel", ld},
      {"__signbit", "f64"},    {"__signbitf", "f32"},     {"__signbitl", ld},
      {"__fpclassify", "f64"}, {"__fpclassifyf", "f32"},  {"__fpclassifyl", ld},
  };
  for (const auto &entry : entries) {
    if (emitted_extern_syms.count(entry.name)) continue;
    emitted_extern_syms.emplace(entry.name, true);
    std::fprintf(f_out, ".extern @%s sig=(%s) -> i32\n", entry.name, entry.ty);
  }
}

// Runtime support for lowered builtins: `__builtin_alloca` is a
// malloc'd block list drained at every return.
void emit_builtin_support_externs() {
  static const struct {
    const char *name;
    const char *sig;
  } entries[] = {
      {"malloc", "sig=(i64) -> ptr(void)"},
      {"free", "sig=(ptr(void)) -> void"},
      {"hypot", "sig=(f64, f64) -> f64"},
  };
  for (const auto &entry : entries) {
    if (emitted_extern_syms.count(entry.name)) continue;
    emitted_extern_syms.emplace(entry.name, true);
    std::fprintf(f_out, ".extern @%s %s\n", entry.name, entry.sig);
  }
}

// Itanium C++ EH entry points provided by libstdc++/libgcc. Declared
// unconditionally: the declarations are cheap and a body may need any
// of them once the front end keeps try/throw structured.
void emit_eh_runtime_externs() {
  static const struct {
    const char *name;
    const char *sig;
  } entries[] = {
      {"__cxa_allocate_exception", "sig=(i64) -> ptr(void)"},
      {"__cxa_throw", "sig=(ptr(void), ptr(void), ptr(void)) -> void"},
      {"__cxa_begin_catch", "sig=(ptr(void)) -> ptr(void)"},
      {"__cxa_end_catch", "sig=() -> void"},
      {"__cxa_rethrow", "sig=() -> void"},
      {"__gxx_personality_v0", "sig=() -> i32"},
  };
  for (const auto &entry : entries) {
    if (emitted_extern_syms.count(entry.name)) continue;
    emitted_extern_syms.emplace(entry.name, true);
    std::fprintf(f_out, ".extern @%s %s\n", entry.name, entry.sig);
  }
}

void emit_func_def(a_routine_ptr rout, a_scope_ptr scope) {
  current_entity = "function " + global_name_for_routine(rout);
  // Special member functions (sfk_constructor/destructor/...) are
  // ordinary routines after lowering: their bodies contain the full
  // D0/D1/D2, C1/C2 and copy/move lowering, so nothing is filtered
  // here. A destructor's constructor_inits list still identifies the
  // epilogue member/base destructions and their `this`-relative
  // locations.
  FuncEmitter em;
  em.func_scope = scope;
  em.func_rout = rout;
  if (rout->special_kind == (a_special_function_kind)sfk_destructor) {
    // Destructor epilogue entries come from the constructor-init list
    // and have no IL location. Record `this`-relative offsets before
    // seeding the cleanup state.
    for (a_constructor_init_ptr ci = scope->variant.routine.constructor_inits;
         ci != NULL; ci = ci->next) {
      a_dynamic_init_ptr di = ci->initializer;
      if (di == NULL &&
          ci->kind == (a_constructor_init_kind)cik_field &&
          ci->variant.field != NULL) {
        di = ci->variant.field->initializer;
      }
      if (di == NULL) continue;
      FuncEmitter::CtorCleanupLoc loc;
      if (ci->kind == (a_constructor_init_kind)cik_field) {
        loc.offset = ci->variant.field->offset;
        loc.type = ci->variant.field->type;
      } else if (ci->kind == (a_constructor_init_kind)cik_direct_base_class) {
        loc.offset = ci->variant.base_class->offset;
        loc.type = ci->variant.base_class->type;
        loc.is_virtual = ci->variant.base_class->is_virtual;
      } else if (ci->kind ==
                 (a_constructor_init_kind)cik_virtual_base_class) {
        loc.type = ci->variant.base_class->type;
        loc.is_virtual = true;
      } else {
        continue;
      }
      em.ctor_cleanup_locs[di] = loc;
    }
    // A destructor's member subobjects are still alive when its body
    // starts; seed the epilogue destruction list so a throwing call in
    // the body unwinds through them.
    if (scope->lifetime != NULL) {
      em.set_cleanup_state(scope->lifetime->destructions);
    }
  }
  // Collect the function-wide exception type table and whether a
  // landing pad/personality are needed before printing the `.func`
  // line (the personality is a declaration attribute).
  em.scan_eh_statement(scope->assoc_block);
  em.scan_label_cleanup_depths(scope->assoc_block, 0);
  em.finalize_eh_types();
  // The function scope's local static variable init entries: their
  // constants are in this function's memory region and must be
  // consumed while it is resident.
  for (a_local_static_variable_init_ptr lsvi =
           scope->local_static_variable_inits;
       lsvi != NULL; lsvi = lsvi->next) {
    em.local_static_inits.emplace(lsvi->variable, lsvi);
  }
  for (a_variable_ptr param = scope->variant.routine.parameters;
       param != NULL; param = param->next) {
    em.params.push_back(param);
  }
  std::string attrs;
  if (rout->storage_class == (a_storage_class)sc_static) attrs += " local";
  if (rout->is_inline) attrs += " inline";
  // Inline definitions and vague-linkage entities (template and
  // implicit special-member instantiations) are weak, like g++, so
  // several TUs can carry the same body.
  bool weak = rout->is_inline && rout->storage_class != (a_storage_class)sc_static;
  if (rout->use_comdat) weak = true;
  // The COMDAT flag does not survive the IL round trip for every
  // instantiation; EDG's own rule is the same: a defined, non-static,
  // non-specialized template function is vague linkage.
  if (rout->is_template_function && !rout->is_specialized &&
      rout->storage_class == (a_storage_class)sc_unspecified) {
    weak = true;
  }
  if (weak) attrs += " weak";
  std::string sig;
  emit_routine_sig(rout, &sig);
  // The personality is a `.func` attribute, but whether an invoke is
  // emitted is only known after the body walk (EDG's cleanup-state
  // chain can hide try regions the statement scan never visits).
  // Buffer the body, then print the header with the right attribute.
  FILE *outer_out = f_out;
  BodyBuffer body;
  f_out = body.open();
  if (f_out == NULL) {
    f_out = outer_out;
    unsupported("cannot buffer function body");
  }
  if (!em.params.empty()) {
    std::fprintf(f_out, ".params ");
    for (size_t i = 0; i < em.params.size(); i++) {
      if (i > 0) std::fprintf(f_out, ", ");
      std::fprintf(f_out, "%%%zu:%s", i, ty_name(em.params[i]->type).c_str());
    }
    std::fprintf(f_out, "\n");
    // Entry-block parameter values occupy %0..%n-1.
    em.next_value = (int)em.params.size();
  }
  // -O0-style spill: every parameter gets a writable slot; scalar
  // params store, aggregate params (whose value is the address of the
  // caller's copy) are memcpy'd so the callee owns its storage.
  for (size_t i = 0; i < em.params.size(); i++) {
    a_variable_ptr param = em.params[i];
    a_type_ptr pty = skip_typerefs(param->type);
    Val pv = em.val((int)i, param->type);
    Val slot = em.alloca(pty);
    em.slots.emplace(param, slot.n);
    if (type_is_aggregate(pty)) {
      em.memcpy_bytes(slot, pv, (unsigned long long)pty->size);
    } else {
      em.store(slot, pv);
    }
  }
  em.walk_statement(scope->assoc_block);
  if (!em.terminated) {
    a_type_ptr ret_ty = skip_typerefs(rout->type)->variant.routine.return_type;
    em.emit_alloca_drain();
    if (skip_typerefs(ret_ty)->kind == (a_type_kind)tk_void) {
      em.emit("ret");
    } else {
      em.emit("ret undef");
    }
  }
  body.close();
  f_out = outer_out;
  bool eh = em.saw_try || em.emitted_invoke;
  std::fprintf(f_out, ".func @%s%s %s%s\n",
               global_name_for_routine(rout).c_str(),
               attrs.c_str(), sig.c_str(),
               eh ? " personality=@__gxx_personality_v0" : "");
  if (body.size != 0) std::fwrite(body.data, 1, body.size, f_out);
}

void flush_pending_strings() {
  for (const std::string &line : pending_string_lines) {
    std::fprintf(f_out, "%s\n", line.c_str());
  }
  pending_string_lines.clear();
}

// Variables reachable through a static initializer's address constants
// (recursively through aggregates and address-of-constant). These are
// the data-definition ordering dependencies: the MIR parser resolves
// `reloc @sym` in `.global init=` against symbols declared earlier in
// the file, so a referenced global's definition line must precede the
// referencing one.
void scan_const_var_deps(a_constant_ptr con, std::vector<a_variable_ptr> &deps) {
  if (con == NULL) return;
  switch (con->kind) {
    case ck_aggregate:
      for (a_constant_ptr elem = con->variant.aggregate.first_constant;
           elem != NULL; elem = elem->next) {
        scan_const_var_deps(elem, deps);
      }
      break;
    case ck_address:
      if (con->variant.address.kind == (an_address_base_kind)abk_variable) {
        deps.push_back(con->variant.address.variant.variable);
      } else if (con->variant.address.kind ==
                 (an_address_base_kind)abk_constant) {
        scan_const_var_deps(con->variant.address.variant.constant, deps);
      }
      break;
    case ck_init_repeat:
      scan_const_var_deps(con->variant.init_repeat.constant, deps);
      break;
    case ck_designator:
      scan_const_var_deps(con->next, deps);
      break;
    case ck_template_param:
      if (con->variant.template_param.kind ==
          (a_template_param_constant_kind)tpck_dependent_constant) {
        scan_const_var_deps(con->variant.template_param.variant.constant,
                            deps);
      }
      break;
    default:
      break;
  }
}

bool var_is_emitted_data(a_variable_ptr var) {
  if (ignore_variable_in_back_end(var)) return false;
  if (!needed_flag_is_set(&var->source_corresp)) return false;
  return true;
}

void mir_gen_be() {
  // EDG runs one process over several translation units, so every
  // per-TU table must start empty: its pointers name the previous TU's
  // freed IL, and stale symbol sets would suppress declarations the
  // new output file needs.
  anon_counter = 0;
  string_globals.clear();
  pending_string_lines.clear();
  pending_module_lines.clear();
  declared_globals.clear();
  emitted_extern_syms.clear();
  var_global_names.clear();

  // With IL_SHOULD_BE_WRITTEN_TO_FILE (this configuration), fe_wrapup
  // wrote the IL out and freed it; read it back exactly like
  // c_gen_be's back_end does. skip_il_read means it never left memory.
#if IL_SHOULD_BE_WRITTEN_TO_FILE
  primary_source_file_name = NULL;
  if (!skip_il_read) {
    il_read(f_il_output);
  }
  primary_source_file_name = il_header.primary_source_file->file_name;
#endif
  const char *path = gen_c_file_name;
  if (path == NULL) path = "out.mir";
  f_out = std::fopen(path, "w");
  if (f_out == NULL) {
    std::fprintf(stderr, "glcc mir_gen_be: cannot open output file '%s'\n",
                 path);
    std::exit(3);
  }
  a_scope_ptr scope = il_header.primary_scope;
  primary_scope = scope;
  routines_by_symbol.clear();
  // This TU's __tls_init routine (target of the _ZTH<n> alias routines
  // below), if EDG created one.
  std::string tls_init_name;
  for (a_routine_ptr rout = scope->routines; rout != NULL; rout = rout->next) {
    if (rout->is_tls_init_routine) {
      tls_init_name = routine_symbol_name(rout);
      break;
    }
  }
  // Interfaces to routines not defined in this TU.
  for (a_routine_ptr rout = scope->routines; rout != NULL; rout = rout->next) {
    if (ignore_routine_in_back_end(rout) || rout->superseded_external) continue;
    if (!needed_flag_is_set(&rout->source_corresp)) continue;
    // Special member functions declared but not defined in this TU are
    // emitted like any other extern interface; their definitions, when
    // they exist, are emitted by the body walk.
    if (rout->function_def_number == NULL_function_def_number) {
      if (rout->source_corresp.name != NULL &&
          builtin_intercepted(rout->source_corresp.name)) {
        continue;
      }
      // A thread_local init alias for a variable defined in this TU is
      // defined here (as a call to __tls_init); one for a variable
      // defined elsewhere stays a (weak) extern reference.
      if (rout->is_tls_init_alias &&
          rout->storage_class != (a_storage_class)sc_extern) {
        emit_tls_init_alias_routine(rout, tls_init_name);
      } else {
        emit_extern_routine(rout);
      }
    }
  }
  emit_eh_runtime_externs();
  emit_fp_class_externs();
  emit_builtin_support_externs();
  // String literals referenced from function bodies, hoisted ahead of
  // the bodies so names resolve in one pass.
  for (a_routine_ptr rout = scope->routines; rout != NULL; rout = rout->next) {
    if (ignore_routine_in_back_end(rout) || rout->superseded_external) continue;
    if (!needed_flag_is_set(&rout->source_corresp)) continue;
    if (rout->function_def_number == NULL_function_def_number) continue;
    a_memory_region_number region = mem_region_for_routine(rout);
    if (region == NULL_region_number) continue;
    if (mem_region_table[region] == NULL) read_memory_region(region);
    scan_stmt_strings(scope_for_routine(rout)->assoc_block);
  }
  // String literals reachable from static initializers, so their
  // .global lines precede every relocation that names them.
  for (a_variable_ptr var = scope->variables; var != NULL; var = var->next) {
    if (ignore_variable_in_back_end(var)) continue;
    if (!needed_flag_is_set(&var->source_corresp)) continue;
    if (var->init_kind == (an_init_kind)initk_static) {
      scan_const_strings(var->initializer.constant);
    } else if (var->init_kind == (an_init_kind)initk_dynamic) {
      a_dynamic_init_ptr dip = var->initializer.dynamic;
      if (dip != NULL &&
          dip->kind == (a_dynamic_init_kind)dik_constant) {
        scan_const_strings(dip->variant.constant.ptr);
      }
    }
  }
  flush_pending_strings();
  // Function bodies. The MIR parser resolves function-body lookups
  // (call, globaladdr, funcaddr) in its second pass, so bodies may
  // reference data defined later in the file -- but a data definition
  // that relocates to a local routine needs that routine's .func line
  // earlier, so bodies precede data definitions.
  for (a_routine_ptr rout = scope->routines; rout != NULL; rout = rout->next) {
    if (ignore_routine_in_back_end(rout) || rout->superseded_external) continue;
    if (!needed_flag_is_set(&rout->source_corresp)) continue;
    if (rout->function_def_number == NULL_function_def_number) continue;
    a_memory_region_number region = mem_region_for_routine(rout);
    if (region == NULL_region_number) continue;
    if (mem_region_table[region] == NULL) read_memory_region(region);
    emit_func_def(rout, scope_for_routine(rout));
  }
  // File-scope dynamic initializers run before main. With
  // SEPARATE_ROUTINES_FOR_FILE_SCOPE_DYNAMIC_INITS FALSE, lowering
  // gives them the cfront "munch" spelling __sti__<module_id>; wire
  // them into the .init_array section the object driver builds from
  // .init entries.
  for (a_routine_ptr rout = scope->routines; rout != NULL; rout = rout->next) {
    const char *name = rout->source_corresp.name;
    bool init_routine = rout->is_initialization_routine;
    bool munch_init =
        name != NULL &&
        (std::strncmp(name, "__sti__", 7) == 0 ||
         std::strncmp(name, "__std__", 7) == 0);
    if (rout->function_def_number != NULL_function_def_number &&
        (init_routine || munch_init)) {
      std::fprintf(f_out, ".init @%s\n", global_name_for_routine(rout).c_str());
    }
  }
  flush_pending_strings();
  // Data definitions. Extern declarations first (defined globals may
  // relocate to them), then defined globals in dependency order: a
  // .global init= reloc is resolved against symbols declared earlier
  // in the file, so referenced globals must precede their referers.
  for (a_variable_ptr var = scope->variables; var != NULL; var = var->next) {
    if (!var_is_emitted_data(var)) continue;
    if (var->storage_class != (a_storage_class)sc_extern) continue;
    emit_variable(var);
  }
  std::vector<a_variable_ptr> defined_vars;
  for (a_variable_ptr var = scope->variables; var != NULL; var = var->next) {
    if (!var_is_emitted_data(var)) continue;
    if (var->storage_class == (a_storage_class)sc_extern) continue;
    defined_vars.push_back(var);
  }
  {
    // Kahn-style emission: repeatedly emit definitions whose
    // referenced globals are all declared already. Variables that are
    // never emitted as data (extern, ignored) count as satisfied
    // dependencies.
    std::map<a_variable_ptr, bool> declared;
    for (a_variable_ptr var = scope->variables; var != NULL;
         var = var->next) {
      if (!var_is_emitted_data(var)) {
        declared.emplace(var, true);
        continue;
      }
      if (var->storage_class == (a_storage_class)sc_extern) {
        declared.emplace(var, true);
      }
    }
    std::vector<a_variable_ptr> deps;
    bool progress = true;
    size_t remaining = defined_vars.size();
    while (progress && remaining > 0) {
      progress = false;
      for (a_variable_ptr var : defined_vars) {
        if (declared.count(var)) continue;
        deps.clear();
        if (var->init_kind == (an_init_kind)initk_static) {
          scan_const_var_deps(var->initializer.constant, deps);
        } else if (var->init_kind == (an_init_kind)initk_dynamic) {
          a_dynamic_init_ptr dip = var->initializer.dynamic;
          if (dip != NULL &&
              dip->kind == (a_dynamic_init_kind)dik_constant) {
            scan_const_var_deps(dip->variant.constant.ptr, deps);
          }
        }
        bool ready = true;
        for (a_variable_ptr dep : deps) {
          if (!declared.count(dep)) {
            ready = false;
            break;
          }
        }
        if (!ready) continue;
        emit_variable(var);
        declared.emplace(var, true);
        progress = true;
        remaining--;
      }
    }
    if (remaining > 0) {
      // A cycle in static initializer references (e.g. void *p = &p)
      // cannot be ordered for the parser's single-pass reloc
      // resolution.
      for (a_variable_ptr var : defined_vars) {
        if (!declared.count(var)) {
          unsupported_f("cyclic static initializer reference involving '%s'",
                        var->source_corresp.name ? var->source_corresp.name
                                                 : "?");
        }
      }
      unsupported("cyclic static initializer reference");
    }
  }
  for (const std::string &line : pending_module_lines) {
    std::fprintf(f_out, "%s\n", line.c_str());
  }
  pending_module_lines.clear();
  std::fclose(f_out);
  f_out = NULL;
}

} // namespace

void back_end(void)
// Backend dispatcher: GLCPP_EDG_BACKEND=cgen selects the legacy
// generated-C back end (linked as c_gen_be_back_end); anything else
// takes the MIR path.
{
  const char *mode = std::getenv("GLCPP_EDG_BACKEND");
  if (mode != NULL && std::strcmp(mode, "cgen") == 0) {
    c_gen_be_back_end();
    return;
  }
  mir_gen_be();
}

void mir_gen_be_cleanup(void)
// Companion cleanup hook (parity with c_gen_be_cleanup): closes the
// output file if a compilation terminated before it was flushed.
{
  if (f_out != NULL) {
    std::fclose(f_out);
    f_out = NULL;
  }
}

END_EDG_NAMESPACE

