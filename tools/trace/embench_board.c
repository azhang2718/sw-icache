/* Minimal Embench "board" support for running under qemu-user. */
#include "support.h"
void initialise_board(void) {}
void __attribute__((noinline)) start_trigger(void) {}
void __attribute__((noinline)) stop_trigger(void) {}
