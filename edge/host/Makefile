# Host builds of the C library, for checking on the Mac. Nothing here runs on a board.
#
#   make -C edge/host MODEL_DIR=/path/to/dir/with/gpe_model.h harness bench
#   ./harness sizes
#   ./harness time:compiled instances.f32 20     # host timing: a sanity check, not a device result
#   ./bench                                       # the firmware's benchmark logic, host hooks
CC ?= clang
MODEL_DIR ?= ../firmware/generated
CFLAGS ?= -std=c99 -O2 -Wall -Wextra -pedantic
LIB = ../c/gpe_core.c ../c/gpe_shap.c ../c/gpe_axp.c
INC = -I../c -I../firmware/common -I$(MODEL_DIR)

harness: harness.c $(LIB)
	$(CC) $(CFLAGS) $(INC) -DGPE_MODEL_HEADER='"gpe_model.h"' $^ -o $@

bench: bench_host.c ../firmware/common/bench.c $(LIB)
	$(CC) $(CFLAGS) $(INC) -DGPE_MODEL_HEADER='"gpe_model.h"' $^ -o $@

clean:
	rm -f harness bench
