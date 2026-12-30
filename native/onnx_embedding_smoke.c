#include <onnxruntime_c_api.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(api, status) do { if ((status) != NULL) { fprintf(stderr, "ORT: %s\n", (api)->GetErrorMessage(status)); (api)->ReleaseStatus(status); return 1; } } while (0)

int main(int argc, char **argv) {
  if (argc != 2) { fprintf(stderr, "usage: %s model.onnx\n", argv[0]); return 2; }
  const OrtApi *api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
  OrtEnv *env = NULL; OrtSessionOptions *opts = NULL; OrtSession *session = NULL; OrtMemoryInfo *mem = NULL;
  OrtValue *ids = NULL, *mask = NULL, *types = NULL, *out = NULL; OrtStatus *s;
  s = api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "blood-embedding-smoke", &env); CHECK(api, s);
  s = api->CreateSessionOptions(&opts); CHECK(api, s);
  s = api->SetIntraOpNumThreads(opts, 1); CHECK(api, s);
  s = api->SetInterOpNumThreads(opts, 1); CHECK(api, s);
  s = api->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL); CHECK(api, s);
  s = api->CreateSession(env, argv[1], opts, &session); CHECK(api, s);
  s = api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem); CHECK(api, s);
  const int64_t shape[2] = {1, 8};
  int64_t input_ids[8] = {101, 7592, 2088, 999, 102, 0, 0, 0};
  int64_t attention[8] = {1, 1, 1, 1, 1, 0, 0, 0};
  int64_t token_types[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  s = api->CreateTensorWithDataAsOrtValue(mem, input_ids, sizeof(input_ids), shape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &ids); CHECK(api, s);
  s = api->CreateTensorWithDataAsOrtValue(mem, attention, sizeof(attention), shape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &mask); CHECK(api, s);
  s = api->CreateTensorWithDataAsOrtValue(mem, token_types, sizeof(token_types), shape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &types); CHECK(api, s);
  const char *input_names[3] = {"input_ids", "attention_mask", "token_type_ids"};
  const char *output_names[1] = {"last_hidden_state"};
  const OrtValue *inputs[3] = {ids, mask, types};
  s = api->Run(session, NULL, input_names, inputs, 3, output_names, 1, &out); CHECK(api, s);
  float *hidden = NULL; s = api->GetTensorMutableData(out, (void **)&hidden); CHECK(api, s);
  float embedding[384] = {0.0f};
  for (int token = 0; token < 8; ++token) if (attention[token]) for (int dim = 0; dim < 384; ++dim) embedding[dim] += hidden[token * 384 + dim] / 5.0f;
  double norm = 0.0; for (int dim = 0; dim < 384; ++dim) norm += (double)embedding[dim] * embedding[dim];
  norm = sqrt(norm); for (int dim = 0; dim < 384; ++dim) embedding[dim] = (float)(embedding[dim] / norm);
  double normalized_norm = 0.0; for (int dim = 0; dim < 384; ++dim) normalized_norm += (double)embedding[dim] * embedding[dim];
  printf("embedding_dim=384 mean_tokens=5 pre_norm=%.9f post_norm=%.9f first=%+.9f second=%+.9f\n", norm, sqrt(normalized_norm), embedding[0], embedding[1]);
  api->ReleaseValue(out); api->ReleaseValue(ids); api->ReleaseValue(mask); api->ReleaseValue(types); api->ReleaseMemoryInfo(mem);
  api->ReleaseSession(session); api->ReleaseSessionOptions(opts); api->ReleaseEnv(env); return 0;
}
