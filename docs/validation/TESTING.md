# Offline regression tests

Install the project test dependencies and make the optional model dependencies
available in the test environment. From the repository root, run:

```bash
bash scripts/validate_local.sh
```

The launcher performs syntax compilation and runs the `uni`, VAP and shared
infrastructure tests. The direct commands below assume `source scripts/env.sh`
has been run and `$PYTHON` points at the test environment. Its default `TORCH_COMPILE_DISABLE=1` avoids requiring a
compiler for the offline suite. Individual suites can also be run directly:

```bash
"$PYTHON" -m pytest tests/uni tests/vap tests/test_unified_infrastructure.py -q
"$PYTHON" -m pytest tests/test_training_adapter_registry.py -q
"$PYTHON" -m pytest tests/test_mfu_common.py -q
```

For the vendored streaming data backend:

```bash
TMPDIR=/tmp PYTHONPATH=third_party/x2robot_dataset_v2 \
  "$PYTHON" -m pytest third_party/x2robot_dataset_v2/tests/streaming -q
```

Tests marked as integration tests can require external services and deployment
credentials. Supply those only at runtime. `JFS_CACHE_GROUP` is required when
constructing the real JuiceFS client. The unit tests use a fake client and do
not contact a service.

The text-tower tests use a local Qwen3 tokenizer, looked up under
`models/Qwen3-1.7B` by default. Set `WALLX_QWEN_TOKENIZER` to its installed
location; a missing tokenizer leaves those tests skipped rather than passed.

The multi-worker tests transfer tensors through Python multiprocessing. Use a
short local `TMPDIR` on filesystems that support Unix-domain sockets; a network
filesystem without that support can otherwise leave the workers waiting.

Record the command, source revision, dependency versions, exit code and raw
output for each run. A skipped test is not a passed test, and a tiny test does
not replace distributed numerical or checkpoint-resume validation.
