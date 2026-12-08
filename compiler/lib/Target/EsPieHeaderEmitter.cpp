//===- EsPieHeaderEmitter.cpp - kernel declarations as C ------------------===//
//
// Prints the C header for the kernels: one declaration per func.func, read
// from the kernel builders' IR before the pipeline runs. By the time the
// assembly is printed, every argument is a bare `!esppie.ar`; here they are
// still tensors, so each declaration can say which buffer is written and
// what shape each one has.
//
// Output, for one kernel:
//
//   /* ee_dwconv9_t25_c512
//    *   input   float[1][25][512]
//    *   filter  float[9][512]
//    *   output  float[1][25][512]   written
//    */
//   void ee_dwconv9_t25_c512(const float *input, const float *filter, float *output)
//       EE_KERNEL_ATTRIBUTES;
//
//===----------------------------------------------------------------------===//

#include "EsPie/EsPieHeaderEmitter.h"

#include "EsPie/EsPieDialect.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"

#include <optional>
#include <string>

using namespace mlir;

/// The argument the kernel writes: the one its returned tensor was built
/// from. In destination-passing style, the result is the output argument
/// with slices inserted into it (tensor.insert_slice) or computed into it
/// (a linalg op's init), so following each op's destination leads back to
/// it.
static std::optional<unsigned> writtenArgument(func::FuncOp function) {
  auto returnOp = cast<func::ReturnOp>(function.getBody().front().getTerminator());
  if (returnOp.getNumOperands() != 1) {
    return std::nullopt;
  }
  Value value = returnOp.getOperand(0);
  while (auto result = dyn_cast<OpResult>(value)) {
    auto destinationStyle = dyn_cast<DestinationStyleOpInterface>(result.getOwner());
    if (!destinationStyle) {
      break;
    }
    value = destinationStyle.getTiedOpOperand(result)->get();
  }
  auto argument = dyn_cast<BlockArgument>(value);
  if (!argument) {
    return std::nullopt;
  }
  return argument.getArgNumber();
}

/// The C name of argument `index`: the builder's esppie.name, or argN.
static std::string argumentName(func::FuncOp function, unsigned index) {
  if (auto name = function.getArgAttrOfType<StringAttr>(index, esppie::argumentNameAttribute)) {
    return name.str();
  }
  return "arg" + std::to_string(index);
}

/// The C type of a buffer's elements: float, int8_t or int32_t, or nothing
/// for any other element type.
static std::optional<std::string> elementTypeName(Type elementType) {
  if (elementType.isF32()) {
    return std::string("float");
  }
  if (elementType.isInteger(8)) {
    return std::string("int8_t");
  }
  if (elementType.isInteger(32)) {
    return std::string("int32_t");
  }
  return std::nullopt;
}

/// `float[1][25][512]` for tensor<1x25x512xf32>.
static std::string arrayType(RankedTensorType type) {
  std::string text = *elementTypeName(type.getElementType());
  for (int64_t size : type.getShape()) {
    text += "[" + std::to_string(size) + "]";
  }
  return text;
}

/// Whether `function` was built in esppie: its arguments are registers
/// already, rather than tensors.
static bool isBuiltInEsPie(func::FuncOp function) {
  for (Type type : function.getArgumentTypes()) {
    if (isa<esppie::AddressRegisterType>(type)) {
      return true;
    }
  }
  return false;
}

/// Prints the comment and declaration of a kernel built in esppie, from the
/// C type and description each argument carries.
static LogicalResult emitEsPieDeclaration(func::FuncOp function, llvm::raw_ostream &os) {
  SmallVector<std::string> names, types, descriptions;
  size_t nameWidth = 7;
  for (unsigned index = 0; index < function.getNumArguments(); ++index) {
    auto type = function.getArgAttrOfType<StringAttr>(index, esppie::argumentCTypeAttribute);
    auto description =
        function.getArgAttrOfType<StringAttr>(index, esppie::argumentDescriptionAttribute);
    if (!type || !description) {
      return function.emitError("can't declare argument ")
             << index << ": a kernel built in esppie gives each argument "
             << esppie::argumentCTypeAttribute << " and " << esppie::argumentDescriptionAttribute;
    }
    names.push_back(argumentName(function, index));
    types.push_back(type.str());
    descriptions.push_back(description.str());
    nameWidth = std::max(nameWidth, names.back().size());
  }

  StringRef name = function.getSymName();
  os << "/* " << name << "\n";
  for (unsigned index = 0; index < function.getNumArguments(); ++index) {
    os << " *   " << llvm::left_justify(names[index], nameWidth) << " " << descriptions[index]
       << "\n";
  }
  os << " */\n";

  os << "void " << name << "(";
  for (unsigned index = 0; index < function.getNumArguments(); ++index) {
    if (index > 0) {
      os << ", ";
    }
    // "float *" + "data" reads "float *data"; "uint32_t" + "count" needs the space.
    os << types[index] << (StringRef(types[index]).ends_with("*") ? "" : " ") << names[index];
  }
  os << ")\n    EE_KERNEL_ATTRIBUTES;\n\n";
  return success();
}

/// Prints one kernel's comment and declaration.
static LogicalResult emitDeclaration(func::FuncOp function, llvm::raw_ostream &os) {
  if (isBuiltInEsPie(function)) {
    return emitEsPieDeclaration(function, os);
  }
  std::optional<unsigned> written = writtenArgument(function);
  if (!written) {
    return function.emitError(
        "can't declare this kernel: it must return one tensor, built from one of its arguments"
    );
  }

  SmallVector<std::string> names;
  // The comment lines up the types after the longest name, at least 7
  // characters in.
  size_t nameWidth = 7;
  for (unsigned index = 0; index < function.getNumArguments(); ++index) {
    auto type = dyn_cast<RankedTensorType>(function.getArgumentTypes()[index]);
    if (!type || !type.hasStaticShape() || !elementTypeName(type.getElementType())) {
      return function.emitError("can't declare argument ")
             << index << ": only static tensors of f32, i8 or i32 become C buffers";
    }
    names.push_back(argumentName(function, index));
    nameWidth = std::max(nameWidth, names.back().size());
  }

  StringRef name = function.getSymName();
  os << "/* " << name << "\n";
  for (unsigned index = 0; index < function.getNumArguments(); ++index) {
    auto type = cast<RankedTensorType>(function.getArgumentTypes()[index]);
    os << " *   " << llvm::left_justify(names[index], nameWidth) << " " << arrayType(type)
       << (index == *written ? "   written" : "") << "\n";
  }
  os << " */\n";

  os << "void " << name << "(";
  for (unsigned index = 0; index < function.getNumArguments(); ++index) {
    if (index > 0) {
      os << ", ";
    }
    auto type = cast<RankedTensorType>(function.getArgumentTypes()[index]);
    os << (index == *written ? "" : "const ") << *elementTypeName(type.getElementType()) << " *"
       << names[index];
  }
  os << ")\n    EE_KERNEL_ATTRIBUTES;\n\n";
  return success();
}

LogicalResult mlir::esppie::emitHeader(ModuleOp module, llvm::raw_ostream &os) {
  os << "/* Generated by ee-kernelgen --emit=header. Do not edit.\n"
        " *\n"
        " * The kernels defined in the assembly from ee-kernelgen --emit=asm. Each\n"
        " * takes dense, row-major buffers in the shapes below, all 16-byte aligned\n"
        " * (the PIE loads and stores ignore the low 4 bits of an address), and runs\n"
        " * on one core.\n"
        " *\n"
        " * Define EE_KERNEL_ATTRIBUTES before including this to add attributes to\n"
        " * every declaration, e.g. __attribute__((weak)) to have a kernel that\n"
        " * isn't linked come out NULL.\n"
        " */\n"
        "#ifndef EE_KERNELS_H\n"
        "#define EE_KERNELS_H\n\n"
        "#include <stdint.h>\n\n"
        "#ifndef EE_KERNEL_ATTRIBUTES\n"
        "#define EE_KERNEL_ATTRIBUTES\n"
        "#endif\n\n";
  for (auto function : module.getOps<func::FuncOp>()) {
    if (failed(emitDeclaration(function, os))) {
      return failure();
    }
  }
  os << "#endif /* EE_KERNELS_H */\n";
  return success();
}
