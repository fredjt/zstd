/*
 * gpu_server_proto.h - forwarder.
 *
 * The protocol header moved next to the library (G43 Phase 2b : the zstd
 * library itself became a client of the daemon, so the wire protocol is a
 * library-level contract) : lib/compress/zstd_gpu_server_proto.h holds the
 * definition. This forwarder keeps the daemon's and the tools'
 * `#include "gpu_server_proto.h"` unchanged.
 */

#include "../lib/compress/zstd_gpu_server_proto.h"
