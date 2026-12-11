"""X2RobotFrameDecoder -- seek+decode random access to video frames."""

from __future__ import annotations

import json
import logging
import os
import time
from collections import OrderedDict
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using %.3f", name, raw, default)
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using %d", name, raw, default)
        return default


class X2RobotFrameDecoder:
    """Thin abstraction over video decoding backends.

    Supports **av** (default), **torchcodec**, and **decord**.  Each call
    opens the file, seeks to the requested frames, decodes, and closes.

    The optional decoder cache currently applies to torchcodec decoder
    objects only.  AV and decord still use one open/close cycle per call.
    """

    BACKENDS = ("av", "torchcodec", "decord")

    def __init__(
        self,
        backend: str = "av",
        device: str = "cpu",
        cache_size: int | None = None,
    ) -> None:
        if backend not in self.BACKENDS:
            raise ValueError(
                f"Unknown backend {backend!r}. Choose from {self.BACKENDS}"
            )
        self.backend = backend
        self.device = device
        if cache_size is None:
            cache_size = _env_int("X2ROBOT_VIDEO_DECODER_CACHE_SIZE", 0)
        self.cache_size = max(0, int(cache_size))
        self._torchcodec_decoder_cache: OrderedDict[str, object] = OrderedDict()
        self.slow_decode_warn_s = _env_float("X2ROBOT_SLOW_VIDEO_DECODE_WARN_S", 2.0)
        self._slow_decode_warn_max = _env_int("X2ROBOT_SLOW_IO_WARN_MAX", 200)
        self._slow_decode_warn_count = 0
        self.av_sequential_span_max = _env_int("X2ROBOT_AV_SEQUENTIAL_SPAN_MAX", 128)
        # Clustered decode (see ``_decode_av``): when a request's total span
        # exceeds ``av_sequential_span_max`` but it still contains dense runs
        # (e.g. a sparse history lattice plus a contiguous window), sorted
        # indices are split into clusters wherever two neighbours are more
        # than this many frames apart; each cluster costs one seek and one
        # sequential scan. ~one h264 GOP by default: scanning a gap shorter
        # than a GOP is cheaper than seeking back to its keyframe. 0 disables
        # clustering (per-frame seeks for every wide request).
        self.av_sequential_gap_max = _env_int("X2ROBOT_AV_SEQUENTIAL_GAP_MAX", 32)
        self._last_decode_profile: dict = {}

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        # Decoder objects are process-local and generally not picklable.  DataLoader
        # workers should lazily repopulate the cache after fork/spawn.
        state["_torchcodec_decoder_cache"] = OrderedDict()
        return state

    def clear_cache(self) -> None:
        self._torchcodec_decoder_cache.clear()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def decode_frames(
        self,
        video_path: str,
        frame_indices: List[int],
    ) -> List[np.ndarray]:
        """Decode specific frames from *video_path*.

        Returns a list of numpy arrays in HWC / RGB uint8 layout,
        one per requested index.
        """
        if not frame_indices:
            return []

        t0 = time.perf_counter()
        self._last_decode_profile = {}
        if self.backend == "torchcodec":
            frames = self._decode_torchcodec(video_path, frame_indices)
        elif self.backend == "av":
            frames = self._decode_av(video_path, frame_indices)
        else:
            frames = self._decode_decord(video_path, frame_indices)
        duration_s = time.perf_counter() - t0
        self._maybe_warn_slow_decode(video_path, frame_indices, duration_s)
        self._maybe_write_decode_profile(video_path, frame_indices, duration_s)
        return frames

    def _maybe_write_decode_profile(
        self,
        video_path: str,
        frame_indices: List[int],
        duration_s: float,
    ) -> None:
        profile_dir = os.environ.get("X2ROBOT_DECODE_PROFILE_JSONL_DIR")
        if not profile_dir:
            return
        threshold_s = _env_float("X2ROBOT_DECODE_PROFILE_THRESHOLD_S", 0.0)
        if threshold_s > 0.0 and duration_s < threshold_s:
            return
        try:
            worker_id = 0
            try:
                from torch.utils.data import get_worker_info

                worker_info = get_worker_info()
                if worker_info is not None:
                    worker_id = int(worker_info.id)
            except Exception:
                worker_id = -1

            os.makedirs(profile_dir, exist_ok=True)
            frame_min = int(min(frame_indices))
            frame_max = int(max(frame_indices))
            record = {
                "event": "decode_done",
                "ts": time.time(),
                "pid": os.getpid(),
                "worker_id": worker_id,
                "duration_s": duration_s,
                "backend": self.backend,
                "device": self.device,
                "requested_frames": len(frame_indices),
                "frame_min": frame_min,
                "frame_max": frame_max,
                "frame_span": frame_max - frame_min,
                "video_path": video_path,
                "backend_profile": self._last_decode_profile,
            }
            log_path = os.path.join(
                profile_dir,
                f"decode_worker_{worker_id}_pid_{os.getpid()}.jsonl",
            )
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _maybe_warn_slow_decode(
        self,
        video_path: str,
        frame_indices: List[int],
        duration_s: float,
    ) -> None:
        threshold_s = self.slow_decode_warn_s
        if threshold_s <= 0.0 or duration_s < threshold_s:
            return
        if self._slow_decode_warn_count >= self._slow_decode_warn_max:
            return
        self._slow_decode_warn_count += 1

        frame_min = int(min(frame_indices))
        frame_max = int(max(frame_indices))
        gop_meta_path = f"{video_path}.gop30.meta.json"
        gop_meta: dict = {}
        if os.path.isfile(gop_meta_path):
            try:
                with open(gop_meta_path) as f:
                    gop_meta = json.load(f)
            except (OSError, json.JSONDecodeError):
                gop_meta = {"meta_read_error": True}

        logger.warning(
            "Slow video random-access decode: duration=%.3fs threshold=%.3fs "
            "backend=%s device=%s requested_frames=%d frame_min=%d frame_max=%d "
            "frame_span=%d video_path=%s gop30_meta_path=%s gop30_meta=%s "
            "backend_profile=%s hint=check decoder open/index time, storage "
            "tail latency, and whether the video is keyframe-friendly",
            duration_s,
            threshold_s,
            self.backend,
            self.device,
            len(frame_indices),
            frame_min,
            frame_max,
            frame_max - frame_min,
            video_path,
            gop_meta_path if os.path.exists(gop_meta_path) else "<missing>",
            gop_meta,
            self._last_decode_profile,
        )

    def get_frame_count(self, video_path: str) -> int:
        """Return the total number of frames in *video_path*."""
        if self.backend == "torchcodec":
            from torchcodec.decoders import VideoDecoder

            decoder = VideoDecoder(video_path, device=self.device)
            n = decoder.metadata.num_frames
            del decoder
            return n
        elif self.backend == "av":
            import av

            container = av.open(video_path)
            try:
                stream = container.streams.video[0]
                n = stream.frames
                if n == 0:
                    # Fallback: count by decoding (some containers lack frame count)
                    n = sum(1 for _ in container.decode(video=0))
                return n
            finally:
                container.close()
        else:
            import decord

            vr = decord.VideoReader(video_path, num_threads=1)
            n = len(vr)
            del vr
            return n

    # ------------------------------------------------------------------
    # Private backends
    # ------------------------------------------------------------------

    _OOB_WARN_MAX = 20
    # Max frames a video may fall short of its JSON before decode raises
    # (env-overridable: X2ROBOT_OOB_CLAMP_MAX_FRAMES). 12 raw frames covers
    # the observed tail-GOP truncations; anything larger is treated as a
    # corrupt/mismatched episode.
    _OOB_CLAMP_MAX_FRAMES = int(os.environ.get("X2ROBOT_OOB_CLAMP_MAX_FRAMES", "12"))

    def _clamp_oob_indices(
        self,
        frame_indices: List[int],
        num_frames: Optional[int],
        video_path: str,
    ) -> List[int]:
        """Clamp out-of-range indices to the last real frame.

        Some episodes' mp4 is shorter than the JSON-declared length (often a
        single trailing frame, sometimes per-camera). The episode metadata
        derives from the JSON, so boundary windows can request an index one
        past the end. Clamping repeats the final frame -- the same semantics
        fixed_window already applies at episode boundaries.
        """
        if not num_frames or num_frames <= 0 or not frame_indices:
            return frame_indices
        max_idx = num_frames - 1
        req_max = max(frame_indices)
        if req_max <= max_idx:
            return frame_indices
        # Bounded tolerance: a small tail truncation (encoder dropping the
        # final GOP) is clamped; a large metadata/mp4 mismatch is data
        # pathology -- raise so it lands in the bad-sample report + retry
        # instead of silently training on a frozen last frame with actions
        # from the full-length JSON.
        overrun = req_max - max_idx
        if overrun > self._OOB_CLAMP_MAX_FRAMES:
            raise ValueError(
                f"decode indices out of range: requested max {req_max} but "
                f"{video_path} has {num_frames} frames (overrun {overrun} > "
                f"{self._OOB_CLAMP_MAX_FRAMES}); video/annotation mismatch "
                f"too large to clamp"
            )
        count = getattr(self, "_oob_warn_count", 0)
        if count < self._OOB_WARN_MAX:
            self._oob_warn_count = count + 1
            logger.warning(
                "decode indices out of range: requested max %d but %s has "
                "%d frames; clamping to last frame (video shorter than "
                "episode metadata)",
                req_max,
                video_path,
                num_frames,
            )
        return [min(i, max_idx) for i in frame_indices]

    def _decode_torchcodec(
        self, video_path: str, frame_indices: List[int]
    ) -> List[np.ndarray]:
        t_import = time.perf_counter()
        import_s = time.perf_counter() - t_import

        t0 = time.perf_counter()
        decoder, cache_hit = self._get_torchcodec_decoder(video_path)
        open_s = time.perf_counter() - t0
        frame_indices = self._clamp_oob_indices(
            frame_indices,
            getattr(getattr(decoder, "metadata", None), "num_frames", None),
            video_path,
        )
        t1 = time.perf_counter()
        batch = decoder.get_frames_at(frame_indices).data  # (N, C, H, W)
        get_s = time.perf_counter() - t1
        t2 = time.perf_counter()
        frames = batch.permute(0, 2, 3, 1).cpu().numpy()  # (N, H, W, C)
        numpy_s = time.perf_counter() - t2
        if self.cache_size <= 0:
            del decoder
        self._last_decode_profile = {
            "import_s": round(import_s, 6),
            "open_s": round(open_s, 6),
            "get_frames_s": round(get_s, 6),
            "to_numpy_s": round(numpy_s, 6),
            "cache_hit": cache_hit,
            "cache_size": self.cache_size,
        }
        return [frames[i] for i in range(len(frame_indices))]

    def _new_torchcodec_decoder(self, video_path: str):
        from torchcodec.decoders import VideoDecoder

        return VideoDecoder(video_path, device=self.device)

    def _get_torchcodec_decoder(self, video_path: str):
        if self.cache_size <= 0:
            return self._new_torchcodec_decoder(video_path), False

        cache = self._torchcodec_decoder_cache
        decoder = cache.pop(video_path, None)
        if decoder is not None:
            cache[video_path] = decoder
            return decoder, True

        decoder = self._new_torchcodec_decoder(video_path)
        cache[video_path] = decoder
        while len(cache) > self.cache_size:
            _, old_decoder = cache.popitem(last=False)
            del old_decoder
        return decoder, False

    def _decode_av(self, video_path: str, frame_indices: List[int]) -> List[np.ndarray]:
        t_import = time.perf_counter()
        import av

        import_s = time.perf_counter() - t_import

        t0 = time.perf_counter()
        container = av.open(video_path)
        open_s = time.perf_counter() - t0
        seek_decode_s = 0.0
        try:
            stream = container.streams.video[0]
            frame_indices = self._clamp_oob_indices(
                frame_indices, int(getattr(stream, "frames", 0) or 0), video_path
            )
            # SLICE threading is safer than AUTO in multi-worker DataLoader
            # (AUTO can use frame-level threading which contends with the GIL)
            stream.codec_context.thread_type = "SLICE"
            # Pin decode threads to 1: PyAV/FFmpeg's auto thread pool sizing
            # (decoder + libswscale) causes heavy kernel-time thread churn
            # under many concurrent DataLoader workers.
            stream.codec_context.thread_count = 1

            time_base = stream.time_base
            fps = float(stream.average_rate or stream.guessed_rate or 30)

            collected: dict = {}

            # Sort indices so we can seek forward through the file
            sorted_indices = sorted(set(frame_indices))
            frame_span = sorted_indices[-1] - sorted_indices[0]
            seek_count = 0
            decoded_frames_scanned = 0

            if (
                len(sorted_indices) > 1
                and self.av_sequential_span_max > 0
                and frame_span <= self.av_sequential_span_max
            ):
                target_set = set(sorted_indices)
                target_min = sorted_indices[0]
                target_max = sorted_indices[-1]
                target_pts = int(target_min / fps / time_base)
                t_seek = time.perf_counter()
                container.seek(target_pts, stream=stream, backward=True)
                seek_count = 1
                for frame in container.decode(video=0):
                    decoded_frames_scanned += 1
                    if frame.pts is None:
                        continue
                    frame_idx = round(float(frame.pts * time_base) * fps)
                    if frame_idx in target_set:
                        collected[frame_idx] = frame.reformat(format="rgb24").to_ndarray()
                        if len(collected) == len(sorted_indices):
                            break
                    if frame_idx > target_max:
                        break
                seek_decode_s += time.perf_counter() - t_seek
                missing = [idx for idx in sorted_indices if idx not in collected]
                if missing:
                    # Stream exhausted without finding frame -- decode last
                    # available frame to avoid KeyError below.  This should
                    # only happen for out-of-range indices.
                    raise RuntimeError(
                        f"av: could not decode frame {missing[0]} " f"from {video_path}"
                    )
                mode = "sequential_window"
            elif self._has_dense_cluster(
                clusters := self._cluster_sorted_indices(sorted_indices)
            ):
                # Neither one scan (span too wide) nor N seeks (some frames
                # are neighbours): one seek per cluster, scanning inside it.
                for cluster in clusters:
                    target_set = set(cluster)
                    target_max = cluster[-1]
                    target_pts = int(cluster[0] / fps / time_base)
                    t_seek = time.perf_counter()
                    container.seek(target_pts, stream=stream, backward=True)
                    seek_count += 1
                    found = 0
                    for frame in container.decode(video=0):
                        decoded_frames_scanned += 1
                        if frame.pts is None:
                            continue
                        frame_idx = round(float(frame.pts * time_base) * fps)
                        if frame_idx in target_set:
                            collected[frame_idx] = frame.reformat(format="rgb24").to_ndarray()
                            found += 1
                            if found == len(cluster):
                                break
                        if frame_idx > target_max:
                            break
                    seek_decode_s += time.perf_counter() - t_seek
                    missing = [idx for idx in cluster if idx not in collected]
                    if missing:
                        raise RuntimeError(
                            f"av: could not decode frame {missing[0]} "
                            f"from {video_path}"
                        )
                mode = "clustered_sequential"
            else:
                for target_idx in sorted_indices:
                    # Seek to the nearest keyframe before the target
                    target_pts = int(target_idx / fps / time_base)
                    t_seek = time.perf_counter()
                    container.seek(target_pts, stream=stream, backward=True)
                    seek_count += 1

                    # Decode forward from the keyframe to the target frame
                    for frame in container.decode(video=0):
                        decoded_frames_scanned += 1
                        if frame.pts is None:
                            continue
                        frame_idx = round(float(frame.pts * time_base) * fps)
                        if frame_idx >= target_idx:
                            collected[target_idx] = frame.reformat(format="rgb24").to_ndarray()
                            break
                    else:
                        # Stream exhausted without finding frame -- decode last
                        # available frame to avoid KeyError below.  This should
                        # only happen for out-of-range indices.
                        raise RuntimeError(
                            f"av: could not decode frame {target_idx} "
                            f"from {video_path}"
                        )
                    seek_decode_s += time.perf_counter() - t_seek
                mode = "per_frame_seek"
        finally:
            container.close()

        self._last_decode_profile = {
            "import_s": round(import_s, 6),
            "open_s": round(open_s, 6),
            "seek_decode_s": round(seek_decode_s, 6),
            "unique_requested_frames": len(sorted_indices),
            "frame_span": frame_span,
            "mode": mode,
            "seek_count": seek_count,
            "decoded_frames_scanned": decoded_frames_scanned,
        }
        return [collected[i] for i in frame_indices]

    def _cluster_sorted_indices(self, sorted_indices: List[int]) -> List[List[int]]:
        """Split ascending unique indices into runs whose neighbours are at
        most ``av_sequential_gap_max`` frames apart (one cluster per index
        when clustering is disabled)."""
        # X2ROBOT_AV_SEQUENTIAL_SPAN_MAX stays the master switch for ANY
        # sequential scanning (0 disables it, and no scan may bridge a gap
        # wider than it), so the effective gap is capped by it.
        gap_max = min(self.av_sequential_gap_max, self.av_sequential_span_max)
        if gap_max <= 0:
            return [[idx] for idx in sorted_indices]
        clusters: List[List[int]] = []
        for idx in sorted_indices:
            if clusters and idx - clusters[-1][-1] <= gap_max:
                clusters[-1].append(idx)
            else:
                clusters.append([idx])
        return clusters

    @staticmethod
    def _has_dense_cluster(clusters: List[List[int]]) -> bool:
        return any(len(cluster) > 1 for cluster in clusters)

    def _decode_decord(
        self, video_path: str, frame_indices: List[int]
    ) -> List[np.ndarray]:
        t_import = time.perf_counter()
        import decord

        import_s = time.perf_counter() - t_import

        decord.bridge.set_bridge("native")
        t0 = time.perf_counter()
        vr = decord.VideoReader(video_path, num_threads=1)
        open_s = time.perf_counter() - t0
        frame_indices = self._clamp_oob_indices(frame_indices, len(vr), video_path)
        t1 = time.perf_counter()
        batch = vr.get_batch(frame_indices).asnumpy()  # (N, H, W, C)
        get_s = time.perf_counter() - t1
        del vr
        self._last_decode_profile = {
            "import_s": round(import_s, 6),
            "open_s": round(open_s, 6),
            "get_batch_s": round(get_s, 6),
        }
        return [batch[i] for i in range(len(frame_indices))]
