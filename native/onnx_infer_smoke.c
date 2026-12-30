#include <onnxruntime_c_api.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(api, status) do { if ((status) != NULL) { fprintf(stderr, "ORT: %s\n", (api)->GetErrorMessage(status)); (api)->ReleaseStatus(status); return 1; } } while (0)

int main(int argc, char **argv) {
  if (argc != 2) { fprintf(stderr, "usage: %s model.onnx\n", argv[0]); return 2; }
  const OrtApi *api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
  OrtEnv *env = NULL; OrtSessionOptions *opts = NULL; OrtSession *session = NULL;
  OrtMemoryInfo *mem = NULL; OrtValue *ids = NULL, *mask = NULL, *types = NULL, *out = NULL;
  OrtStatus *s = api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "blood-infer-smoke", &env);
  CHECK(api, s);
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
  for (int run = 0; run < 3; ++run) {
    s = api->Run(session, NULL, input_names, inputs, 3, output_names, 1, &out); CHECK(api, s);
    OrtTensorTypeAndShapeInfo *info = NULL; size_t dims = 0; int64_t *shape_out = NULL;
    s = api->GetTensorTypeAndShape(out, &info); CHECK(api, s);
    s = api->GetDimensionsCount(info, &dims); CHECK(api, s);
    shape_out = calloc(dims, sizeof(*shape_out)); if (!shape_out) return 3;
    s = api->GetDimensions(info, shape_out, dims); CHECK(api, s);
    const float *data = NULL; s = api->GetTensorMutableData(out, (void **)&data); CHECK(api, s);
    printf("run=%d dims=%zu shape=", run + 1, dims);
    for (size_t i = 0; i < dims; ++i) printf("%s%lld", i ? "x" : "", (long long)shape_out[i]);
    printf(" first=%+.8f\n", data[0]);
    free(shape_out); api->ReleaseTensorTypeAndShapeInfo(info); api->ReleaseValue(out); out = NULL;
  }
  api->ReleaseValue(ids); api->ReleaseValue(mask); api->ReleaseValue(types); api->ReleaseMemoryInfo(mem);
  api->ReleaseSession(session); api->ReleaseSessionOptions(opts); api->ReleaseEnv(env); return 0;
}
