#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// 192x108 grayscale conversion, Farneback, morphology, and workspace-backed feature extraction.
int vc_serving_gray(const uint8_t *rgba, uint8_t *gray);
int vc_serving_flow(const uint8_t *before, const uint8_t *after, int flight, float *flow);
int vc_serving_open(const uint8_t *active, uint8_t *opened);

void *vc_serving_workspace_create(void);
void vc_serving_workspace_destroy(void *ws);
int vc_serving_extract_court_flow(void *ws, const uint8_t * const *frames8, double *out82);
int vc_serving_extract_flight(void *ws, const uint8_t * const *frames9, double *out155);
#ifdef __cplusplus
}
#endif
