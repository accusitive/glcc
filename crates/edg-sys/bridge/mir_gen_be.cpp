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
#include "il_file.h"
#include "il_read.h"
#include "il_write.h"
#include "lower_il.h" // an_init_pos_descr / a_destructible_entity_descr

extern "C++" void c_gen_be_back_end(void);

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
  return kind == (a_type_kind)tk_struct || kind == (a_type_kind)tk_class ||
         kind == (a_type_kind)tk_union || kind == (a_type_kind)tk_array;
}

bool type_is_bool(a_type_ptr type) {
  return type->kind == (a_type_kind)tk_integer &&
         type->variant.integer.bool_type;
}

bool int_kind_is_signed(an_integer_kind kind) {
  switch (kind) {
    case ik_signed_char:
    case ik_short:
    case ik_int:
    case ik_long:
    case ik_long_long:
    case ik_int128:
      return TRUE;
    default:
      return FALSE;
  }
}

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

unsigned int_bits(a_type_ptr type) {
  type = skip_typerefs(type);
  if (type->kind == (a_type_kind)tk_integer) {
    if (type->variant.integer.bool_type) return 8;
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
  return int_kind_is_signed(type->variant.integer.int_kind);
}

const char *float_kind_name(a_float_kind kind) {
  switch (kind) {
    case fk_float:
    case fk_std_float32:
      return "f32";
    case fk_double:
    case fk_std_float64:
      return "f64";
    case fk_long_double:
      // Long double is x87 80-bit extended on x86 and IEEE binary128
      // elsewhere (aarch64, riscv64); the configuration macro follows
      // the same split the cc build uses.
#if FP_LONG_DOUBLE_IS_BINARY128
      return "f128";
#else
      return "f80";
#endif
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
    case fk_float:
    case fk_std_float32:
      return 4;
    case fk_double:
    case fk_std_float64:
      return 8;
    case fk_long_double:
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
// erased struct pointer (needing byte-offset arithmetic instead of a
// gep step).
bool base_pointee_erased(a_type_ptr base_il) {
  a_type_ptr ty = skip_typerefs(base_il);
  return ty->kind == (a_type_kind)tk_pointer &&
         pointee_is_struct(ty->variant.pointer.type);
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
         kind == (a_type_kind)tk_void || kind == (a_type_kind)tk_routine;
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
// caller walks from the list head, so this also locates the run.
unsigned bit_field_pos(a_type_ptr cls, a_field_ptr field, BitFieldUnit *unit) {
  a_field_ptr f = cls->variant.class_struct_union.field_list;
  for (; f != NULL;) {
    if (f->is_bit_field) {
      bit_field_unit(&f, unit);
      if (unit->run_end == NULL || field < unit->run_end) {
        return (unsigned)((field->offset - unit->off) * 8 +
                          field->offset_bit_remainder);
      }
    } else {
      if (f == field) {
        unsupported("bit_field_pos on a non-bit-field member");
      }
      f = f->next;
    }
  }
  unsupported("bit-field member not found in class layout");
}

// Index of `field` in the MIR field list spelled by ty_name: one entry
// per non-bit-field member, one per bit-field storage unit.
int mir_field_index(a_type_ptr cls, a_field_ptr field) {
  int index = 0;
  a_field_ptr f = cls->variant.class_struct_union.field_list;
  for (; f != NULL;) {
    if (f->is_bit_field) {
      BitFieldUnit unit;
      bit_field_unit(&f, &unit);
      if (field >= unit.run_begin &&
          (unit.run_end == NULL || field < unit.run_end)) {
        return index;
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
      return "i" + std::to_string(int_prim_bits(type->variant.integer.int_kind));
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

std::string entity_name(a_source_correspondence *corresp, const char *kind_desc) {
  if (corresp->name != NULL && corresp->name[0] != '\0') {
    return std::string(corresp->name);
  }
  unsupported_f("%s without a name", kind_desc);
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
  if (bits > 64) unsupported("integer constant wider than 64 bits");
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

std::string float_bits_text(a_float_kind kind, unsigned __int128 bits) {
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
  // The internal float value holds the host representation, which on
  // x86-64 is the IEEE bit pattern for f32/f64 and the 16-byte x87
  // extended carrier for f80 -- exactly the MIR carrier.
  unsigned __int128 bits = 0;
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

// Dense aggregate init: one element per array element / struct field
// (bit-field runs collapse into their storage unit, matching ty_name),
// `zeroinit` for elements the constant does not cover.
std::string aggregate_const_text(a_constant_ptr con) {
  a_type_ptr type = skip_typerefs(con->type);
  std::vector<a_constant_ptr> elems;
  for (a_constant_ptr elem = con->variant.aggregate.first_constant; elem != NULL;
       elem = elem->next) {
    if (elem->kind == (a_constant_repr_kind)ck_designator ||
        elem->kind == (a_constant_repr_kind)ck_init_repeat) {
      unsupported("designated/repeat aggregate initializers");
    }
    elems.push_back(elem);
  }
  std::string s = "[";
  if (type->kind == (a_type_kind)tk_array) {
    unsigned long long count =
        (unsigned long long)type->variant.array.variant.number_of_elements;
    for (unsigned long long i = 0; i < count; i++) {
      if (i > 0) s += ", ";
      s += i < elems.size() ? const_init_text(elems[i]) : "zeroinit";
    }
  } else {
    unsigned long long elem_idx = 0;
    bool first = true;
    for (a_field_ptr f = type->variant.class_struct_union.field_list;
         f != NULL;) {
      if (!first) s += ", ";
      first = false;
      if (f->is_bit_field) {
        BitFieldUnit unit;
        bit_field_unit(&f, &unit);
        unsigned __int128 merged = 0;
        for (a_field_ptr m = unit.run_begin; m != unit.run_end;
             m = m->next, elem_idx++) {
          if (elem_idx >= elems.size() || elems[elem_idx] == NULL) continue;
          unsigned __int128 mask =
              m->bit_size >= 64
                  ? ~(unsigned __int128)0
                  : (((unsigned __int128)1 << m->bit_size) - 1);
          unsigned __int128 value =
              (unsigned __int128)(unsigned long long)int_const_text_value(
                  elems[elem_idx]);
          merged |= (value & mask)
                    << ((m->offset - unit.off) * 8 + m->offset_bit_remainder);
        }
        s += std::to_string((unsigned long long)merged);
        continue;
      }
      s += elem_idx < elems.size() ? const_init_text(elems[elem_idx])
                                   : "zeroinit";
      elem_idx++;
      f = f->next;
    }
  }
  s += "]";
  return s;
}

std::string string_global_name(a_constant_ptr con);

std::string address_const_text(a_constant_ptr con) {
  // Relocation initializer: `reloc @sym` optionally followed by a byte
  // offset, `+<n>`, with no intervening whitespace (see
  // docs/edg-mir-backend.md "Format amendments").
  std::string sym;
  if (con->variant.address.kind == (an_address_base_kind)abk_variable) {
    a_variable_ptr var = con->variant.address.variant.variable;
    sym = "@" + entity_name(&var->source_corresp, "variable");
  } else if (con->variant.address.kind == (an_address_base_kind)abk_routine) {
    sym = "@" + entity_name(&con->variant.address.variant.routine->source_corresp,
                            "routine");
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
      return aggregate_const_text(con);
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
  // Vague-linkage entities (vtables, typeinfo, inline static data) are
  // emitted in every TU that needs them and must be link-once.
  if (var->comdat_group != NULL) attrs += " weak";
  if (var->alignment > 1) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), " align=%llu",
                  (unsigned long long)var->alignment);
    attrs += buf;
  }
  return attrs;
}

// Compiler builtins the back end models itself (never a symbol). The
// clz/ctz family is prefix-matched: suffixes g/l/ll pick the generic
// or long variants, all modeled the same way.
// libstdc++'s <cmath> forwards std::isnan & co. to these builtins; they
// are lowered to glibc's per-width classification entry points.
bool fp_class_builtin(const std::string &name) {
  return name == "__builtin_isnan" || name == "__builtin_isinf" ||
         name == "__builtin_isinf_sign" || name == "__builtin_isfinite" ||
         name == "__builtin_isnormal" || name == "__builtin_signbit" ||
         name == "__builtin_fpclassify";
}

bool builtin_intercepted(const std::string &name) {
  if (name == "__builtin_is_constant_evaluated" ||
      name == "__builtin_expect" || name == "__builtin_unreachable" ||
      name == "__builtin_constant_p") {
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
  std::string name = entity_name(&rout->source_corresp, "routine");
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
      "fmax", "fmaxf", "hypot", "hypotf", "sinh", "sinhf", "cosh",
      "coshf", "tanh", "tanhf",
      "abs", "labs", "llabs", NULL};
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
    case chk_char16_t: elem_kind = ik_unsigned_short; elem_bytes = 2; break;
    // wchar_t is signed int on the Linux targets, char32_t is uint32_t;
    // both occupy four bytes and no target distinguishes them in layout.
    case chk_wchar_t: elem_kind = ik_int; elem_bytes = 4; break;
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
  pair[1].kind = (a_type_kind)tk_array;
  pair[1].variant.array.element_type = &pair[0];
  pair[1].variant.array.variant.number_of_elements =
      (a_targ_size_t)count;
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
  // One process-lifetime type per MIR float kind.
  struct Entry {
    a_float_kind kind;
    a_type ty;
  };
  static Entry entries[4] = {};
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
  unsigned __int128 float_bits = 0;
  const char *misc = NULL; // "undef" / "zeroinit" / "null"
};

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
    // Active lifetime-scope depth when the guarded statement started:
    // unwinding to a handler in this try destroys everything above it.
    size_t lifetime_base = 0;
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

  Val float_const_bits(a_float_kind kind, unsigned __int128 bits) {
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
    if (bits > 64) unsupported("integer constant wider than 64 bits");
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
    out->is_signed = il_int_signed(field->type);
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
        unsigned __int128 mask = (((unsigned __int128)1 << bf.width) - 1);
        ensure_open();
        int n = new_value();
        emit("%%%d:i64 = and %s, %lld", n, opnd(v).c_str(),
             (long long)mask);
        v = val(n, &i64t);
      }
    }
    return convert(v, &i64t, result_ty);
  }

  // Replaces the field's bits with `value` (read-modify-write).
  void bitfield_store(const BitRef &bf, Val value, a_type_ptr value_ty) {
    a_type i64t = synth_int_type(64, TRUE);
    unsigned __int128 mask =
        bf.width >= 64 ? ~(unsigned __int128)0
                       : (((unsigned __int128)1 << bf.width) - 1);
    Val old = convert(load(bf.unit, bf.unit_ty), bf.unit_ty, &i64t);
    Val v = convert(value, value_ty, &i64t);
    if (bf.width < 64) {
      ensure_open();
      int n = new_value();
      emit("%%%d:i64 = and %s, %lld", n, opnd(v).c_str(), (long long)mask);
      v = val(n, &i64t);
    }
    unsigned __int128 field_mask = mask << bf.bit;
    ensure_open();
    int c = new_value();
    emit("%%%d:i64 = and %s, %lld", c, opnd(old).c_str(),
         (long long)~field_mask);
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

  Val load(Val addr, a_type_ptr type) {
    ensure_open();
    int n = new_value();
    emit("%%%d:%s = load %%%d", n, ty_name(type).c_str(), addr.n);
    return val(n, type);
  }

  void store(Val addr, Val value) {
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
    ensure_open();
    emit("memcpy %%%d, %%%d, len=%llu", dst.n, src.n, len);
  }

  Val gep(Val base, a_type_ptr elem_ty, const std::string &steps) {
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
                                       ty_name(var->type));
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
          init = const_init_text(var->initializer.constant);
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
  void emit_try_block(a_statement_ptr stmt);
  void emit_eh_dispatch(EhScope *scope);
  void emit_throw(an_expr_node_ptr expr);
  std::string typeinfo_symbol(a_variable_ptr typeinfo_var);
  void ensure_typeinfo_decl(a_variable_ptr typeinfo_var);
  bool has_pending_cleanup();
  void set_cleanup_state(a_dynamic_init_ptr ptr);
  void emit_cleanup_to(size_t base);
  Val destruction_address(a_dynamic_init_ptr dip);
  bool eh_invoke_active();
  int new_invoke_lpad(int *exn, int *sel);
  void emit_pad_dispatch(int lpad, int exn, int sel);
  void store_const_into(Val addr, a_constant_ptr con, a_type_ptr type);
  // Value of an address constant (relocation) as an expression
  // operand: the address of the referenced entity plus the constant's
  // byte offset.
  Val address_const_value(a_constant_ptr con);
  int label_block(a_label_ptr label);
};

// Compile-time conversion of a constant operand: the MIR text format
// has no constant instructions, so casts of constants must fold.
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
  if (to->kind == (a_type_kind)tk_float) {
    unsigned fb = float_kind_bytes(from->variant.float_kind);
    unsigned tb = float_kind_bytes(to->variant.float_kind);
    if (fb == tb) {
      v.ty = to;
      return v;
    }
    long double ld;
    if (fb == 4) {
      float f;
      std::memcpy(&f, &v.float_bits, 4);
      ld = f;
    } else if (fb == 8) {
      double d;
      std::memcpy(&d, &v.float_bits, 8);
      ld = d;
    } else {
      std::memcpy(&ld, &v.float_bits, 16);
    }
    if (tb == 4) {
      float f = (float)ld;
      unsigned __int128 bits = 0;
      std::memcpy(&bits, &f, 4);
      return float_const_bits(to->variant.float_kind, bits);
    }
    if (tb == 8) {
      double d = (double)ld;
      unsigned __int128 bits = 0;
      std::memcpy(&bits, &d, 8);
      return float_const_bits(to->variant.float_kind, bits);
    }
    unsigned __int128 bits = 0;
    std::memcpy(&bits, &ld, 16);
    return float_const_bits(to->variant.float_kind, bits);
  }
  if (to->kind == (a_type_kind)tk_integer) {
    long double ld;
    unsigned fb = float_kind_bytes(from->variant.float_kind);
    if (fb == 4) {
      float f;
      std::memcpy(&f, &v.float_bits, 4);
      ld = f;
    } else if (fb == 8) {
      double d;
      std::memcpy(&d, &v.float_bits, 8);
      ld = d;
    } else {
      std::memcpy(&ld, &v.float_bits, 16);
    }
    long long result = il_int_signed(to) ? (long long)ld
                                         : (long long)(unsigned long long)ld;
    return const_int_val(result, to);
  }
  unsupported_f("constant conversion %s -> %s", ty_name(from).c_str(),
                ty_name(to).c_str());
}

Val FuncEmitter::double_const_to(a_type_ptr to, double d) {
  a_float_kind kind = skip_typerefs(to)->variant.float_kind;
  unsigned __int128 bits = 0;
  if (kind == (a_float_kind)fk_float ||
      kind == (a_float_kind)fk_std_float32) {
    float f = (float)d;
    std::memcpy(&bits, &f, 4);
  } else if (kind == (a_float_kind)fk_double ||
             kind == (a_float_kind)fk_std_float64) {
    std::memcpy(&bits, &d, 8);
  } else {
    long double ld = (long double)d;
    std::memcpy(&bits, &ld, 16);
  }
  return float_const_bits(kind, bits);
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

// Binary arithmetic/comparison op dispatch, with the signedness taken
// from the IL operand type. Mixed-width operands (lowering hands back
// widened temporaries) compute in the wider width, then narrow to the
// result; MIR requires equal operand widths.
Val FuncEmitter::binop(an_expr_operator_kind op, Val a, Val b,
                       a_type_ptr result_ty, a_type_ptr operand_ty) {
  a_type_ptr ta = skip_typerefs(a.ty);
  a_type_ptr tb = skip_typerefs(b.ty);
  a_type_ptr res = skip_typerefs(result_ty);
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
          return val(ptr.n, synth_ptr_il_type(skip_typerefs(expr->type)));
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
          a_type_ptr base_ty = skip_typerefs(op1->type);
          Val idx = eval(op1->next);
          bool idx_int_const = idx.const_kind == Val::IntC;
          bool idx_const_nonneg = idx_int_const && idx.int_val >= 0;
          if (base_ty->kind == (a_type_kind)tk_array) {
            Val base = place(op1);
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
            Val base = eval(op1);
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
              base_pointee_erased(op1->type)
                  ? skip_typerefs(base_ty->variant.pointer.type)->size
                  : skip_typerefs(expr->type)->size;
          Val base = base_ty->kind == (a_type_kind)tk_array ? place(op1)
                                                            : eval(op1);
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
          unsigned __int128 bits = 0;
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
      // Scalar prvalue: load. Aggregate prvalue: the loaded
      // aggregate-typed value is the address of a copy.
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
      return load(var_storage(var), expr->type);
    }
    case enk_routine:
      return call_addr(expr->variant.routine.ptr);
    case enk_object_lifetime:
      // A temporary lifetime bound around a subexpression. The wrapped
      // expression carries the code; destructor cleanups on unwind are
      // emitted from the enclosing scope's lifetime information.
      return eval(expr->variant.object_lifetime.expr);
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
    case eok_negate: {
      Val a = eval(op1);
      a_type_ptr ty = skip_typerefs(result_ty);
      const char *name =
          ty->kind == (a_type_kind)tk_float ? "fneg" : "neg";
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
      // their address-typed value).
      Val ptr = eval(op1);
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
    case eok_subscript: {
      Val addr = place(expr);
      if (expr->is_lvalue || expr->is_xvalue) return addr;
      return load(addr, result_ty);
    }
    case eok_array_to_pointer:
      return place(expr);
    case eok_assign: {
      BitRef bf;
      if (bitfield_ref(op1, &bf)) {
        Val src = eval(op2);
        bitfield_store(bf, src, op2->type);
        return src;
      }
      Val dst = place(op1);
      Val src = eval(op2);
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
      BitRef bf;
      bool bitfield = bitfield_ref(op1, &bf);
      Val dst = bitfield ? bf.unit : place(op1);
      Val old = bitfield ? bitfield_load(bf, op1->type) : load(dst, op1->type);
      Val rhs = eval(op2);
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
      Val base = eval(op1);
      Val idx = eval(op2);
      return pointer_arith(op, base, idx, result_ty);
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
    case eok_question: {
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
      if (has_value) {
        tv = convert(tv, op2->type, result_ty);
        store_or_copy(slot, tv, result_ty);
      }
      emit_br(b_end);
      start_block(b_else);
      Val ev = eval_rvalue(op3);
      if (has_value) {
        ev = convert(ev, op3->type, result_ty);
        store_or_copy(slot, ev, result_ty);
      }
      emit_br(b_end);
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
  bool defined = rout->function_def_number != NULL_function_def_number;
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
  Val one = int_const(up ? 1 : -1, ty);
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
// and matches <math.h>'s own implementation. The long-double entry is
// f80 on x86 and f128 elsewhere, like the C front end's long double.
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
  switch (x_ty->variant.float_kind) {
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
    argv.push_back(by_reference ? eval(a) : eval_rvalue(a));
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
        canonical ? canonical_lpad_clauses() : ".lpad [cleanup]";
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
    if (fp_class_builtin(name)) {
      return emit_fp_class(name, args, result_ty);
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
    bool defined = rout->function_def_number != NULL_function_def_number;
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
  // Indirect call through a function pointer.
  Val fp = eval(selector);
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
  for (a_param_type_ptr param = extra->param_type_list; param != NULL;
       param = param->next) {
    if (!first) sig += ", ";
    first = FALSE;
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
      unsigned __int128 bits = 0;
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
      for (a_targ_size_t i = 0; i < con->variant.string.length; i++) {
        Val byte_addr = gep(addr, elem_ty, std::to_string((unsigned long long)i));
        Val byte = int_const((unsigned char)con->variant.string.value[i],
                             elem_ty);
        store(byte_addr, byte);
      }
      return;
    }
    case ck_aggregate: {
      std::vector<a_constant_ptr> elems;
      for (a_constant_ptr elem = con->variant.aggregate.first_constant;
           elem != NULL; elem = elem->next) {
        elems.push_back(elem);
      }
      if (ty->kind == (a_type_kind)tk_array) {
        a_type_ptr elem_ty = ty->variant.array.element_type;
        a_targ_size_t count = ty->variant.array.variant.number_of_elements;
        for (a_targ_size_t i = 0; i < count; i++) {
          Val elem_addr =
              gep(addr, elem_ty, std::to_string((unsigned long long)i));
          store_const_into(elem_addr, i < elems.size() ? elems[i] : NULL,
                           elem_ty);
        }
        return;
      }
      if (ty->kind == (a_type_kind)tk_struct ||
          ty->kind == (a_type_kind)tk_class ||
          ty->kind == (a_type_kind)tk_union) {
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
              if (i >= elems.size() || elems[i] == NULL) continue;
              if (elems[i]->kind != (a_constant_repr_kind)ck_integer) {
                unsupported("non-integer bit-field constant initializer");
              }
              BitRef bf;
              bf.unit = unit_addr;
              bf.bit = (unsigned)((m->offset - unit.off) * 8 +
                                  m->offset_bit_remainder);
              bf.width = m->bit_size;
              bf.is_signed = il_int_signed(m->type);
              bf.unit_ty = unit_ty;
              bitfield_store(bf,
                             const_int_val(
                                 (long long)int_const_text_value(elems[i]),
                                 m->type),
                             m->type);
            }
            continue;
          }
          Val field_addr = gep(addr, f->type,
                               "field " + std::to_string(mir_field_index(ty, f)));
          store_const_into(field_addr, i < elems.size() ? elems[i] : NULL,
                           f->type);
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
// the clause order the canonical landing pad spells; the `.lpad` clause
// list of every other landing pad is `[cleanup]`, so the parser/ehframe
// see each catch type exactly once.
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

// Clause list of the canonical landing pad: every catch type in the
// function, then catch-all (if any), then a cleanup action. The
// personality enters that pad for any exception that reaches a call
// site; per-site dispatch below decides whether a handler is actually
// active at that invoke.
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

  scope->lifetime_base = lifetime_scopes.size();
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

// Address of the object whose destruction entry is `dip`.
Val FuncEmitter::destruction_address(a_dynamic_init_ptr dip) {
  if (dip->variable != NULL) return var_storage(dip->variable);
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
  for (a_dynamic_init_ptr d : active_destructions) {
    if (d->destructor != NULL && has_destruction_location(d)) return true;
  }
  return false;
}

void FuncEmitter::emit_cleanup_to(size_t base) {
  if (base > lifetime_scopes.size()) base = lifetime_scopes.size();
  std::map<an_object_lifetime_ptr, bool> allowed;
  for (size_t i = base; i < lifetime_scopes.size(); i++) {
    if (lifetime_scopes[i]->lifetime != NULL) {
      allowed.emplace(lifetime_scopes[i]->lifetime, true);
    }
  }
  for (a_dynamic_init_ptr d : active_destructions) {
    if (d->lifetime != NULL && !allowed.count(d->lifetime)) {
      // The state chain runs innermost-first; everything past the
      // handler boundary belongs to an enclosing scope.
      break;
    }
    if (d->destructor == NULL || !has_destruction_location(d)) continue;
    Val addr = destruction_address(d);
    a_routine_ptr dtor = d->destructor;
    // The same complete-object case as in call_emit: never call the
    // subobject destructor without its VTT argument.
    if (a_routine_ptr complete = complete_destructor_for(dtor, 1)) {
      dtor = complete;
    }
    bool defined =
        dtor->function_def_number != NULL_function_def_number;
    std::string name = routine_symbol_name(dtor);
    ensure_open();
    ++invoke_suppress;
    int result = new_value();
    emit("%%%d:ptr(void) = %s @%s ptr(void) %%%d", result,
         defined ? "call" : "call.ext", name.c_str(), addr.n);
    --invoke_suppress;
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
      canonical ? canonical_lpad_clauses() : ".lpad [cleanup]";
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
    emit_cleanup_to(target != NULL ? target->lifetime_base : 0);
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
  if (ti == NULL) {
    unsupported_f("throw type %s has no typeinfo", ty_name(tsp->type).c_str());
  }
  ensure_typeinfo_decl(ti);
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
       typeinfo_symbol(ti).c_str());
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
      walk_statements(stmt->variant.block.statements);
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
      int default_block = -1;
      std::vector<a_statement_ptr> stack;
      stack.push_back(stmt->variant.switch_stmt.body_statement);
      while (!stack.empty()) {
        a_statement_ptr s = stack.back();
        stack.pop_back();
        for (; s != NULL; s = s->next) {
          if (s->kind == (a_statement_kind)stmk_switch_case) {
            a_switch_case_entry_ptr scep = s->variant.switch_case.extra_info;
            if (scep->range_end != NULL) {
              unsupported("GNU case range in switch");
            }
            int b = new_block();
            case_blocks.emplace(s, b);
            if (scep->case_value == NULL) {
              default_block = b;
            } else {
              cases.emplace_back(
                  std::strtoll(int_const_text(scep->case_value).c_str(),
                               NULL, 10),
                  b);
            }
          } else if (s->kind == (a_statement_kind)stmk_block) {
            stack.push_back(s->variant.block.statements);
          }
        }
      }
      bool has_explicit_default = default_block >= 0;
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
        if (target >= 0) {
          emit_br(target);
        } else {
          int b_skip = new_block();
          emit_br(b_skip);
          walk_statement(stmt->variant.switch_stmt.body_statement);
          start_block(b_skip);
          break;
        }
      } else {
        if (!has_explicit_default) default_block = new_block();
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
        // A switch without an explicit default gets an empty
        // unreachable default block so every label has a terminator.
        if (!has_explicit_default) {
          start_block(default_block);
          emit("unreachable");
          terminated = true;
        }
      }
      walk_statement(stmt->variant.switch_stmt.body_statement);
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
          emit_alloca_drain();
          emit("ret %s", opnd(v).c_str());
        } else {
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
          emit_alloca_drain();
          emit("ret undef");
        } else {
          emit_alloca_drain();
          emit("ret");
        }
      }
      terminated = true;
      break;
    }
    case stmk_goto:
      emit_br(label_block(stmt->variant.label.ptr));
      break;
    case stmk_label:
      start_block(label_block(stmt->variant.label.ptr));
      break;
    case stmk_empty:
      break;
    case stmk_decl:
      // Locals are declared from the block's associated scope (see
      // declare_block_locals); the statement itself carries nothing.
      break;
    case stmk_try_block:
      emit_try_block(stmt);
      break;
    case stmk_asm:
      unsupported("inline asm statement");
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
                   entity_name(&var->source_corresp, "variable").c_str());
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
  if (var->is_thread_local) {
    unsupported_f("thread_local variable '%s'", name.c_str());
  }
  std::string ty = ty_name(var->type);
  if (var->storage_class == (a_storage_class)sc_extern) {
    if (!declared_globals.count(name)) {
      declared_globals.emplace(name, true);
      std::fprintf(f_out, ".dataextern @%s ty=%s\n", name.c_str(),
                   ty.c_str());
    }
    return;
  }
  std::string init = "zeroinit";
  switch (var->init_kind) {
    case initk_static:
      init = const_init_text(var->initializer.constant);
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
        init = const_init_text(dip->variant.constant.ptr);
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
  std::fprintf(f_out, ".extern @%s %s\n", sym.c_str(), sig.c_str());
}

// Per-width floating-point classification entry points exported by
// glibc (libm/libc), reached from libstdc++'s <cmath> builtins.
void emit_fp_class_externs() {
#if FP_LONG_DOUBLE_IS_BINARY128
  const char *ld = "f128";
#else
  const char *ld = "f80";
#endif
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
  current_entity = "function " + std::string(entity_name(&rout->source_corresp, "routine"));
  // Special member functions (sfk_constructor/destructor/...) are
  // ordinary routines after lowering: their bodies contain the full
  // D0/D1/D2, C1/C2 and copy/move lowering, so nothing is filtered
  // here. The scope's residual constructor_inits list is bookkeeping
  // only -- lower_ctor_init/lower_dtor_init already expanded every
  // entry into the body statements -- so it is ignored.
  FuncEmitter em;
  em.func_scope = scope;
  em.func_rout = rout;
  // Collect the function-wide exception type table and whether a
  // landing pad/personality are needed before printing the `.func`
  // line (the personality is a declaration attribute).
  em.scan_eh_statement(scope->assoc_block);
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
  char *body = NULL;
  size_t body_len = 0;
  f_out = open_memstream(&body, &body_len);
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
  std::fclose(f_out);
  f_out = outer_out;
  bool eh = em.saw_try || em.emitted_invoke;
  std::fprintf(f_out, ".func @%s%s %s%s\n",
               entity_name(&rout->source_corresp, "routine").c_str(),
               attrs.c_str(), sig.c_str(),
               eh ? " personality=@__gxx_personality_v0" : "");
  if (body_len != 0) std::fwrite(body, 1, body_len, f_out);
  std::free(body);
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
      emit_extern_routine(rout);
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
    if (name != NULL && rout->function_def_number != NULL_function_def_number &&
        (std::strncmp(name, "__sti__", 7) == 0 ||
         std::strncmp(name, "__std__", 7) == 0)) {
      std::fprintf(f_out, ".init @%s\n", name);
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

