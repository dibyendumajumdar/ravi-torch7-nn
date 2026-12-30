#ifndef TH_GENERIC_FILE
#define TH_GENERIC_FILE "generic/linear_upsampling.c"
#else

static inline accreal THNN_(linear_upsampling_compute_scale)(
                          int inputSize, int outputSize, bool align_corners) {
  if (outputSize > 1) {
    return align_corners ? (accreal) (inputSize - 1) / (outputSize - 1)
                         : (accreal) inputSize / outputSize;
  } else {
    return 0;
  }
}

static inline accreal THNN_(linear_upsampling_compute_source_index)(
                          accreal scale, int dst_index, bool align_corners) {
  if (align_corners) {
    return scale * dst_index;
  } else {
    accreal src_idx = scale * (dst_index + 0.5) - 0.5;
    return src_idx < 0 ? 0 : src_idx;
  }
}


#endif

