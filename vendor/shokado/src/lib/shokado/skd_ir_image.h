#ifndef SKD_IR_IMAGE_H
#define SKD_IR_IMAGE_H

#include "skd_common.h"

SKD_EXTERN_C_BEGIN

// Saving and loading of a module as one flat image. Pointers are turned into offsets when saving.
// On load the base address of the image is added back to each, in place: the module is made of the
// bytes given, which are aligned to 16 and outlive it. Images are only meant for the same build on
// the same kind of machine.

typedef struct SKDIRModule SKDIRModule;
typedef struct SKDStream   SKDStream;

SKD_API SKDStatus skd_ir_image_write(const SKDIRModule* module, SKDStream* stream, SKDContext* ctx);
SKD_API SKDStatus skd_ir_image_read(SKDIRModule* module, SKDString bytes, SKDContext* ctx);

SKD_EXTERN_C_END

#endif
