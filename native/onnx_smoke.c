#include <onnxruntime_c_api.h>
#include <stdio.h>
int main(int argc, char **argv) {
  if (argc != 2) { fprintf(stderr, "usage: %s model.onnx\n", argv[0]); return 2; }
  const OrtApi *api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
  OrtEnv *env = NULL; OrtSessionOptions *opts = NULL; OrtSession *session = NULL; OrtAllocator *allocator = NULL;
  OrtStatus *s = api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "blood-smoke", &env);
  if (s) { fprintf(stderr, "CreateEnv: %s\n", api->GetErrorMessage(s)); api->ReleaseStatus(s); return 1; }
  s = api->CreateSessionOptions(&opts); if (s) goto fail;
  s = api->SetIntraOpNumThreads(opts, 1); if (s) goto fail;
  s = api->SetInterOpNumThreads(opts, 1); if (s) goto fail;
  s = api->CreateSession(env, argv[1], opts, &session); if (s) goto fail;
  s = api->GetAllocatorWithDefaultOptions(&allocator); if (s) goto fail;
  size_t n = 0; s = api->SessionGetInputCount(session, &n); if (s) goto fail;
  printf("inputs=%zu\n", n);
  for (size_t i=0; i<n; ++i) { char *name=NULL; s=api->SessionGetInputName(session,i,allocator,&name); if(s)goto fail; printf("input[%zu]=%s\n",i,name); allocator->Free(allocator,name); }
  api->ReleaseSession(session); api->ReleaseSessionOptions(opts); api->ReleaseEnv(env); return 0;
fail:
  fprintf(stderr, "ORT: %s\n", api->GetErrorMessage(s)); api->ReleaseStatus(s);
  if(session)api->ReleaseSession(session); if(opts)api->ReleaseSessionOptions(opts); if(env)api->ReleaseEnv(env); return 1;
}
