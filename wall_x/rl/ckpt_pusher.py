"""CkptPusher — sync R 策略 HTTP 客户端.

rank 0 trainer 进程持有; weight_version 计数器持久化到文件 (跨重启单调递增).
"""

import os
import random
import time
import requests


class CkptPushFailed(Exception):
    """ckpt push 失败 max_retries 次后 raise; trainer 上报 metric + 继续 train_loop."""


class CkptPusher:
    def __init__(
        self,
        endpoint_url: str,
        persistence_path: str,
        max_retries: int = 5,
        backoff_base_seconds: float = 1.0,
        request_timeout_seconds: float = 30.0,
    ):
        self.endpoint_url = endpoint_url
        self.persistence_path = persistence_path
        self.max_retries = max_retries
        self.backoff_base = backoff_base_seconds
        self.request_timeout = request_timeout_seconds
        self._weight_version: int = self._load_or_init_counter()

    def _load_or_init_counter(self) -> int:
        if os.path.exists(self.persistence_path):
            with open(self.persistence_path) as f:
                return int(f.read().strip())
        return 0

    def _persist_counter(self):
        os.makedirs(os.path.dirname(self.persistence_path) or ".", exist_ok=True)
        tmp = self.persistence_path + ".tmp"
        with open(tmp, "w") as f:
            f.write(str(self._weight_version))
        os.replace(tmp, self.persistence_path)

    def push_blocking(self, body: bytes, headers: dict) -> None:
        """sync push: 429 时指数退避 + jitter; 失败 max_retries 次 raise CkptPushFailed.

        version 增 1 + 持久化 仅在 send 成功后才发生; 失败时 _weight_version 不变.
        """
        new_version = self._weight_version + 1
        send_headers = {**headers, "X-Weight-Version": str(new_version)}

        for retry_n in range(self.max_retries):
            try:
                resp = requests.post(
                    self.endpoint_url,
                    data=body,
                    headers=send_headers,
                    timeout=self.request_timeout,
                )
                if resp.status_code == 200:
                    self._weight_version = new_version
                    self._persist_counter()
                    return
                if resp.status_code == 429:
                    backoff = self.backoff_base * (2**retry_n) + random.uniform(0, 0.1)
                    time.sleep(backoff)
                    continue
                # 其它非 200 / 非 429 状态: fail-fast
                raise CkptPushFailed(
                    f"push failed status={resp.status_code} body={resp.text!r}"
                )
            except requests.RequestException as e:
                backoff = self.backoff_base * (2**retry_n) + random.uniform(0, 0.1)
                time.sleep(backoff)
                if retry_n == self.max_retries - 1:
                    raise CkptPushFailed(
                        f"push failed after {self.max_retries} retries: {e}"
                    ) from e

        raise CkptPushFailed(f"push 429 exhausted {self.max_retries} retries")
