"""RejectFilter -- reject invalid training units before sampling.

Formerly ``ReportFilter``. Renamed to reflect its broader role: rejecting
bad data based on read-only quality records.

The filter never modifies any data file. Checks short-circuit where possible
(cheaper checks run first). For chunked multimodal JSONL episodes, the filter
can also reject individual sample indices inside the chunk.

Checks (in evaluation order):

1. **report.json blocklist** — episode name listed under one of
   ``invalid_keys`` in ``<topic>/report.json`` (data-side, read-only).
2. **dirty_episodes_files** — episode listed in any external blocklist
   JSON. Format per file: ``{topic_path: [episode_name, ...]}``.
3. **multimodal consistency** — optionally verify JSONL multimodal sample
   image refs, exact ``<image>`` token counts, and image path readability.
4. **required camera mp4 existence** — every cam in
   ``episode.cam_mapping`` must have an existing ``<cam>.mp4``. A
   non-empty file next to the episode wins. ``episode.video_root`` is
   used only when that local file is missing or empty.
5. **metadata frame alignment** — every cam mp4's container
   ``nb_frames`` metadata, when present, must be within
   ``alignment_tolerance`` of ``episode.length``. This is a fast
   fail-fast check and does not decode the video.
6. **precise frame alignment** — optionally, every cam mp4's actual
   frame count must also match. Backend selectable via
   ``frame_alignment_backend``: ``"ffprobe"`` (default; decoded
   ``nb_read_frames`` via ``-count_frames``, most expensive) or
   ``"torchcodec"`` (v1 ``check_mode`` parity: metadata scan via
   ``VideoDecoder.metadata.num_frames`` — accurate without decoding
   pixels, no subprocess timeout).

The class-level :attr:`filter_type` is ``"reject"``; ``"report"`` stays
registered as an alias so configs serialized before the rename still
resolve.  YAML accepts both ``type: reject`` (preferred) and
``type: report`` (legacy alias).

NOTE: chains containing this filter rebuild their caches once on upgrade:
the rename changes the *legacy* full-filter-chain key
(``compute_filter_sensitive_key``), and reject params now also enter the
*primary* key via :meth:`RejectFilter.cache_key_params` (previously the
whitelist dropped them, so behavior-affecting check changes silently kept
hitting stale caches).
"""

from __future__ import annotations

import fcntl
import gzip
import hashlib
import json
import logging
import os
import re
import stat
import time
import warnings
from collections import OrderedDict
from functools import lru_cache
from typing import (
    Any,
    Dict,
    FrozenSet,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from ..common.cam_video import resolve_cam_mp4, usable_mp4
from ..common.constants import _MULTIMODAL_DATASET_NAMES
from ..common.episode import Episode
from ..utils.multimodal_schema import iter_multimodal_text_values
from ._ffprobe import (
    FFprobeError, FFprobeNotFoundError, probe_frame_count, probe_metadata_frame_count,
)
from ._torchcodec_probe import TorchcodecProbeError, probe_frame_count_torchcodec, probe_frame_count_header
from .base_filter import BaseFilter, FilterResult

logger = logging.getLogger(__name__)


# Process-level dedup set for the rename deprecation warning.
# Each unique legacy name (e.g. "ReportFilter", "type:report") emits at
# most one FutureWarning per process — visible in production but not
# spammy. Set ``X2_SUPPRESS_RENAME_WARNINGS=1`` to silence.
_LEGACY_NAMES_WARNED: Set[str] = set()
_IMAGE_ACCESS_CACHE_MAX = 65536
_DEFAULT_MM_REPORT_MAX_RECORDS_PER_TOPIC = 10_000
_DEFAULT_MM_REPORT_MAX_RECORDS_PER_REASON_PER_TOPIC = 1_000


def _warn_legacy_name(name: str) -> None:
    if os.environ.get("X2_SUPPRESS_RENAME_WARNINGS") == "1":
        return
    if name in _LEGACY_NAMES_WARNED:
        return
    _LEGACY_NAMES_WARNED.add(name)
    warnings.warn(
        f"`{name}` is deprecated; use `RejectFilter` (Python) / "
        f"`type: reject` (YAML) instead. Precise decoded-frame alignment "
        f"checks are opt-in via `check_frame_alignment=True`; metadata "
        f"frame alignment remains enabled by default.",
        FutureWarning,
        # 4 frames: warnings.warn → _warn_legacy_name → RejectFilter.__init__
        # → (ReportFilter.__init__ super-call | _legacy_report_factory)
        # → caller. Points at the user's call site.
        stacklevel=4,
    )


def _coerce_non_negative_int(value: Any, default: int) -> int:
    try:
        out = int(value)
    except (TypeError, ValueError):
        return default
    return max(0, out)


class RejectFilter(BaseFilter):
    """Quality reject filter (formerly ``ReportFilter``).

    See module docstring for the full list of checks. Returning ``[]``
    from :meth:`apply` signals that the episode should be skipped.

    Parameters
    ----------
    invalid_keys :
        Set of ``report.json`` keys that mark an episode as invalid.
        Defaults to :attr:`DEFAULT_INVALID_KEYS`.
    dirty_episodes_files :
        List of paths to external blocklist JSON files. Each file maps
        ``topic_path → [episode_name, ...]``. Loaded once at
        construction; missing files are warned but not fatal.
    require_cams :
        If True (default), every cam listed in ``episode.cam_mapping``
        must have a corresponding ``<cam>.mp4`` next to the episode
        directory. Episodes missing any required mp4 are rejected.
    check_frame_alignment :
        If True, precisely count each cam mp4's decoded frames with ffprobe
        ``-count_frames`` and verify that ``nb_read_frames`` is within
        ``alignment_tolerance`` of ``episode.length``. Default False because
        this requires scanning video streams and is expensive at cache scale.
    check_metadata_frame_alignment :
        If True, quickly compare each cam mp4's container ``nb_frames``
        metadata against ``episode.length``. Missing metadata is ignored,
        because some valid containers do not expose this field. Default True.
    alignment_tolerance :
        Allowed absolute frame difference. Default 0 (strict equality).
    frame_alignment_backend :
        Frame counter used by ``check_frame_alignment``. ``"ffprobe"``
        (default) decodes with ``ffprobe -count_frames``; ``"torchcodec"``
        replicates x2robot_dataset v1 ``check_mode`` byte-for-byte
        (``VideoDecoder(path, device="cpu").metadata.num_frames`` — exact
        scan, no pixel decode, no subprocess timeout).  Measured on the same
        CPFS mp4: ~0.44s vs ~33.5s for ffprobe (~1/76 the cost).
        Enters the cache key only when non-default, so pre-existing reject
        chains keep their keys.
    alignment_report_path :
        Path to a jsonl file where mismatch records are appended
        (multi-process safe via ``flock``). ``None`` (default) disables
        report writing — the check still runs and rejects on mismatch.
    multimodal :
        Optional nested multimodal checks. Supported schema::

            {"consistency": {
                "enabled": true,
                "allow_blank_image_as_qa": true,
                "require_image_token_match": true,
                "check_image_access": true,
                "report": {
                    "path": "reports/bad_multimodal_samples.jsonl",
                    "summary_path": "reports/bad_multimodal_samples.summary.jsonl",
                },
            }}

        Image access checks use ``open`` + ``fstat`` and do not decode images.
    """

    filter_type = "reject"
    guarantees_sorted_unique_output = True

    @classmethod
    def cache_key_params(cls, params):
        """Cache identity: ALL ``to_config()`` params.

        Rejection decides which episodes exist in the cached payload, so
        every behavior-affecting check must miss old caches when it changes.
        ``to_config`` already curates exactly that set: raw
        ``dirty_episodes_files`` paths are replaced by content fingerprints
        (``dirty_files``) and side-effect/ephemeral state is stripped -- so
        the full params dict IS the intended cache identity.

        Historical note: the pre-protocol whitelist silently dropped reject
        entries from the primary key, so e.g. swapping the dirty-episodes
        file contents kept hitting stale caches; declaring the params here
        fixes that (at the cost of a one-time rebuild for chains with a
        reject filter).
        """
        result = dict(params)
        if result.get('online_real_robot_qc'):
            from ..common.real_robot_qc import POLICY_VERSION
            result['online_qc_policy_version'] = POLICY_VERSION
        return result

    DEFAULT_INVALID_KEYS: FrozenSet[str] = frozenset(
        {
            "vague_sample",
            "out_of_3_sigma",
            "gripper_fast_oscillations",
            "select_low_quality",
            "select_not_standard",
        }
    )

    def __init__(
        self,
        invalid_keys: Optional[Set[str]] = None,
        dirty_episodes_files: Optional[Sequence[str]] = None,
        require_cams: bool = True,
        check_frame_alignment: bool = False,
        check_metadata_frame_alignment: bool = True,
        alignment_tolerance: int = 0,
        frame_alignment_backend: str = "ffprobe",
        alignment_report_path: Optional[str] = None,
        multimodal: Optional[Mapping[str, Any]] = None,
        reject_episode_name_regex: Optional[Sequence[str]] = None,
        admission_snapshot: Optional[Mapping[str, str]] = None,
        online_real_robot_qc: bool = False,
        *,
        _legacy_name: Optional[str] = None,
    ) -> None:
        # Internal: legacy-name entry points (ReportFilter subclass,
        # YAML "type: report" factory) inject this kwarg so we can emit
        # a single, dedup'd FutureWarning per process. End users should
        # never set this directly.
        if _legacy_name is not None:
            _warn_legacy_name(_legacy_name)

        self.invalid_keys: FrozenSet[str] = (
            frozenset(invalid_keys) if invalid_keys else self.DEFAULT_INVALID_KEYS
        )
        self.dirty_episodes_files: Tuple[str, ...] = tuple(dirty_episodes_files or ())
        self.admission_snapshot = dict(admission_snapshot) if admission_snapshot else None
        self.online_real_robot_qc = bool(online_real_robot_qc)
        if self.online_real_robot_qc and self.admission_snapshot:
            raise ValueError('Choose online report QC or admission_snapshot, not both')
        if self.admission_snapshot is not None:
            if set(self.admission_snapshot) != {"path", "sha256", "data_root"}:
                raise ValueError("admission_snapshot requires path, sha256 and data_root")
            from ..common.admission_snapshot import connection
            connection(self.admission_snapshot["path"], self.admission_snapshot["sha256"], os.getpid())
        self.require_cams: bool = bool(require_cams)
        self.check_frame_alignment: bool = bool(check_frame_alignment)
        self.check_metadata_frame_alignment: bool = bool(check_metadata_frame_alignment)
        self.alignment_tolerance: int = int(alignment_tolerance)
        if frame_alignment_backend not in ("ffprobe", "torchcodec", "header"):
            raise ValueError(
                "frame_alignment_backend must be 'ffprobe', 'torchcodec' or "
                f"'header', got {frame_alignment_backend!r}"
            )
        self.frame_alignment_backend: str = frame_alignment_backend
        self.alignment_report_path: Optional[str] = alignment_report_path
        self.multimodal: Dict[str, Any] = self._normalise_multimodal_config(multimodal)

        # Load dirty list once. Stored as frozenset[(topic, name)] for O(1) lookup.
        self._dirty_set: FrozenSet[Tuple[str, str]] = self._load_dirty_files(
            self.dirty_episodes_files
        )
        # Episode-NAME rejection by regex (re.search on the episode dir name),
        # e.g. ``["@TAKE_OVER_MODE@"]`` to drop takeover-mode recordings at
        # discovery without an offline blocklist. Part of the cache key.
        if isinstance(reject_episode_name_regex, str):
            reject_episode_name_regex = [reject_episode_name_regex]
        self.reject_episode_name_regex: Tuple[str, ...] = tuple(
            str(p) for p in (reject_episode_name_regex or ())
        )
        self._name_patterns = tuple(
            re.compile(p) for p in self.reject_episode_name_regex
        )
        self._image_access_cache: OrderedDict[str, Optional[Dict[str, Any]]] = (
            OrderedDict()
        )
        self._defer_multimodal_report_flush = False
        self._multimodal_report_records: List[Dict[str, Any]] = []
        self._multimodal_report_total = 0
        self._multimodal_report_reason_counts: Dict[str, int] = {}
        self._multimodal_report_record_reason_counts: Dict[str, int] = {}

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def apply_meta(
        self,
        episode: Episode,
        frame_indices: Optional[FilterResult] = None,
    ) -> FilterResult:
        """Phase-A method: blacklist / dirty list / camera file existence /
        container-header frame alignment (all KB-sized reads).

        - ``episode.length<=0`` = frame-count-unknown sentinel (no metadata
          json in streaming phase A): skip the header alignment — rather
          miss a reject and leave it to B than reject wrongly.
        - The input passes through unchanged, no frame list materialised:
          under the sentinel range(0,0)=[] would read as a reject to
          screen; materialisation belongs to apply_data.
        - require_cams assumes the directory is visible: under mount jitter
          a silently False isfile would reject forever with zero retries;
          an invisible directory passes, left to the full chain with its
          retry budget."""
        snapshot_scoped = False
        if self.admission_snapshot is not None:
            from ..common.admission_snapshot import admitted, in_scope
            cfg = self.admission_snapshot
            if not admitted(cfg["path"], cfg["sha256"], cfg["data_root"], episode.path,
                            "real_robot/" in episode.task_name, os.getpid()):
                return []
            snapshot_scoped = in_scope(cfg["path"], cfg["sha256"], cfg["data_root"],
                                       episode.path, os.getpid())

        # The source-cluster snapshot is authoritative for its real-robot
        # topics; a remote stale/missing report must not redefine their QC.
        if not snapshot_scoped and self._rejected_by_report_json(episode):
            return []

        if self._rejected_by_dirty_list(episode):
            return []

        if self._rejected_by_name(episode):
            return []

        if (self.require_cams and os.path.isdir(episode.path)
                and self._missing_required_cams(episode)):
            return []

        # length<=0 (frame-count-unknown sentinel) skips: the only
        # difference from before the split is "an indexed episode with bad
        # metadata length<=0" — the old code rejected it as nb_frames vs 0
        # mismatch, now phase B / later stages catch it
        # on record)
        if self.check_metadata_frame_alignment and episode.length > 0:
            mismatch = self._check_metadata_frame_alignment(episode)
            if mismatch is not None:
                self._append_alignment_report(episode, mismatch)
                return []

        return frame_indices

    def apply_data(
        self,
        episode: Episode,
        frame_indices: Optional[FilterResult] = None,
    ) -> FilterResult:
        """Phase-B method: per-sample multimodal consistency (reads jsonl) +
        frame alignment (probes the mp4).

        The checks are an independent conjunction; evaluation order does not
        change the verdict.  Visible differences from before the split: the
        reject reason text may differ, and an episode failing both
        multimodal and header alignment logs one extra alignment report."""
        if frame_indices is None:
            frame_indices = list(range(episode.st_frame, episode.ed_frame))

        if self._multimodal_consistency_enabled() and self._is_multimodal_episode(
            episode
        ):
            frame_indices = self._filter_multimodal_consistency(episode, frame_indices)
            if not self._defer_multimodal_report_flush:
                self.flush_multimodal_consistency_reports()
            if not frame_indices:
                return []

        if self.check_frame_alignment:
            mismatch = self._check_frame_alignment(episode)
            if mismatch is not None:
                self._append_alignment_report(episode, mismatch)
                return []

        return frame_indices

    def to_config(self) -> dict:
        """Cache-key serialisation.

        Cache invalidates when behavior-affecting checks change. Metadata
        frame alignment is enabled by default; precise decoded-frame
        alignment remains opt-in because ``ffprobe -count_frames`` is too
        expensive for large cache warmups.

        Sensitivity rules:

        * ``dirty_episodes_files`` (raw paths) is replaced by a per-file
          content fingerprint (sha256 prefix + line count) so cache
          invalidates when file *contents* change, not when paths are
          merely reordered.
        * ``alignment_report_path`` is excluded — the report
          destination is a side-effect target and shouldn't influence
          cache identity.
        """
        result: dict = super().to_config()
        params = result.setdefault("params", {})

        # Strip raw paths and internal/ephemeral state.
        params.pop("dirty_episodes_files", None)
        params.pop("alignment_report_path", None)
        params.pop("_dirty_set", None)
        params.pop("_image_access_cache", None)
        params.pop("_name_patterns", None)
        if self.admission_snapshot is None:
            params.pop("admission_snapshot", None)
        if not self.online_real_robot_qc:
            params.pop("online_real_robot_qc", None)
        # Only emitted when set so pre-existing reject chains keep their keys.
        if not params.get("reject_episode_name_regex"):
            params.pop("reject_episode_name_regex", None)
        else:
            params["reject_episode_name_regex"] = list(
                params["reject_episode_name_regex"]
            )

        # Emit the alignment backend only when non-default: pre-existing
        # reject chains (all ffprobe) keep their cache keys unchanged.
        if params.get("frame_alignment_backend", "ffprobe") == "ffprobe":
            params.pop("frame_alignment_backend", None)

        mm_cfg = self._multimodal_cache_config()
        if mm_cfg:
            params["multimodal"] = mm_cfg
        else:
            params.pop("multimodal", None)

        # Replace dirty paths with content fingerprints (only present
        # when the user actually configured a list).
        if self.dirty_episodes_files:
            params["dirty_files"] = self._dirty_files_fingerprint()

        if not params:
            result.pop("params", None)
        return result

    # ------------------------------------------------------------------ #
    # Multimodal consistency config
    # ------------------------------------------------------------------ #

    @staticmethod
    def _normalise_multimodal_config(
        multimodal: Optional[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        cfg = dict(multimodal or {})
        consistency = dict(cfg.get("consistency") or {})
        report_cfg = dict(consistency.get("report") or {})
        legacy_report_path = consistency.get("report_path")
        report_path = report_cfg.get("path", legacy_report_path)
        summary_path = report_cfg.get("summary_path")
        report_enabled = report_cfg.get("enabled")
        if report_enabled is None:
            report_enabled = bool(report_path or summary_path)
        return {
            "consistency": {
                "enabled": bool(consistency.get("enabled", False)),
                "allow_blank_image_as_qa": bool(
                    consistency.get("allow_blank_image_as_qa", True)
                ),
                "require_image_token_match": bool(
                    consistency.get("require_image_token_match", True)
                ),
                "check_image_access": bool(consistency.get("check_image_access", True)),
                "report_path": consistency.get("report_path"),
                "report": {
                    "enabled": bool(report_enabled),
                    "path": report_path,
                    "summary_path": summary_path,
                    "max_records_per_topic": _coerce_non_negative_int(
                        report_cfg.get(
                            "max_records_per_topic",
                            _DEFAULT_MM_REPORT_MAX_RECORDS_PER_TOPIC,
                        ),
                        _DEFAULT_MM_REPORT_MAX_RECORDS_PER_TOPIC,
                    ),
                    "max_records_per_reason_per_topic": _coerce_non_negative_int(
                        report_cfg.get(
                            "max_records_per_reason_per_topic",
                            _DEFAULT_MM_REPORT_MAX_RECORDS_PER_REASON_PER_TOPIC,
                        ),
                        _DEFAULT_MM_REPORT_MAX_RECORDS_PER_REASON_PER_TOPIC,
                    ),
                },
            }
        }

    def _multimodal_cache_config(self) -> Dict[str, Any]:
        consistency = dict(self.multimodal.get("consistency") or {})
        if not consistency.get("enabled", False):
            return {}
        consistency.pop("report_path", None)
        consistency.pop("report", None)
        return {"consistency": consistency}

    def _multimodal_consistency_enabled(self) -> bool:
        consistency = self.multimodal.get("consistency") or {}
        return bool(consistency.get("enabled", False))

    @staticmethod
    def _is_multimodal_episode(episode: Episode) -> bool:
        source_type = getattr(episode, "source_type", None)
        if source_type:
            return source_type == "multimodal"
        return episode.episode_type in _MULTIMODAL_DATASET_NAMES

    @staticmethod
    def _is_indexed_jsonl_episode(episode: Episode) -> bool:
        path = episode.path
        if os.path.isdir(path):
            root = path
            jsonl_path = os.path.join(root, "data.jsonl")
        else:
            jsonl_path = path
            root = os.path.dirname(os.path.abspath(path))
        return (
            os.path.isfile(jsonl_path)
            and os.path.isfile(os.path.join(root, "data.index"))
            and os.path.isfile(os.path.join(root, "manifest.json"))
        )

    def _filter_multimodal_consistency(
        self,
        episode: Episode,
        frame_indices: FilterResult,
    ) -> FilterResult:
        if not self._is_indexed_jsonl_episode(episode):
            logger.debug(
                "RejectFilter: multimodal consistency only supports indexed JSONL; "
                "passing through %s",
                episode.path,
            )
            return frame_indices

        from x2robot_dataset_v2.readers.multimodal_jsonl_reader import (
            load_indexed_jsonl_items,
        )

        keep: FilterResult = []
        local_to_sample = {
            local_idx: (episode.st_index or 0) + local_idx
            for local_idx in frame_indices
        }
        try:
            items, load_errors = load_indexed_jsonl_items(
                episode.path, local_to_sample.values()
            )
        except Exception as exc:
            items = {}
            load_errors = {sample_idx: exc for sample_idx in local_to_sample.values()}

        for local_idx in frame_indices:
            sample_idx = local_to_sample[local_idx]
            load_error = load_errors.get(sample_idx)
            if load_error is not None:
                error = {
                    "reason": "jsonl_load_error",
                    "jsonl_path": episode.path,
                    "sample_idx": sample_idx,
                    "local_idx": local_idx,
                    "error": f"{type(load_error).__name__}: {load_error}",
                }
            else:
                error = self._check_multimodal_item(
                    episode, local_idx, sample_idx, items.get(sample_idx)
                )
            if error is None:
                keep.append(local_idx)
            else:
                self._record_multimodal_consistency_report(error)
        return keep

    def _check_multimodal_sample(
        self,
        episode: Episode,
        local_idx: int,
        sample_idx: int,
    ) -> Optional[Dict[str, Any]]:
        from x2robot_dataset_v2.readers.multimodal_jsonl_reader import (
            load_indexed_jsonl_item,
        )

        try:
            item = load_indexed_jsonl_item(episode.path, sample_idx)
        except Exception as exc:
            return {
                "reason": "jsonl_load_error",
                "jsonl_path": episode.path,
                "sample_idx": sample_idx,
                "local_idx": local_idx,
                "error": f"{type(exc).__name__}: {exc}",
            }

        return self._check_multimodal_item(episode, local_idx, sample_idx, item)

    def _check_multimodal_item(
        self,
        episode: Episode,
        local_idx: int,
        sample_idx: int,
        item: Any,
    ) -> Optional[Dict[str, Any]]:

        if not isinstance(item, Mapping):
            return {
                "reason": "invalid_jsonl_item_type",
                "jsonl_path": episode.path,
                "sample_idx": sample_idx,
                "local_idx": local_idx,
                "episode_type": episode.episode_type,
                "source_type": getattr(episode, "source_type", "multimodal"),
                "item_type": type(item).__name__,
            }

        image_refs, image_error = self._normalise_multimodal_image_refs(
            item.get("image")
        )
        image_token_count = self._count_multimodal_image_tokens(item)

        if image_error is not None:
            return self._multimodal_error_record(
                episode,
                item,
                local_idx,
                sample_idx,
                image_refs=image_refs,
                image_token_count=image_token_count,
                error=image_error,
            )

        consistency = self.multimodal.get("consistency") or {}
        if consistency.get("require_image_token_match", True):
            # Zero <image> tokens with images present is the special-question-
            # token convention (e.g. <caption_question> / <next_action_question>):
            # the raw text carries no <image>, and the multimodal text processor
            # injects exactly len(image_refs) placeholders downstream. Don't treat
            # that as a mismatch -- but still reject a genuine N!=M (>0 tokens that
            # disagree with the image count).
            if image_token_count != 0 and len(image_refs) != image_token_count:
                return self._multimodal_error_record(
                    episode,
                    item,
                    local_idx,
                    sample_idx,
                    image_refs=image_refs,
                    image_token_count=image_token_count,
                    error={
                        "reason": "image_token_count_mismatch",
                        "image_ref_count": len(image_refs),
                        "image_token_count": image_token_count,
                    },
                )

        if consistency.get("check_image_access", True):
            for image_ref in image_refs:
                access_error = self._check_jsonl_image_access(image_ref, episode.path)
                if access_error is not None:
                    return self._multimodal_error_record(
                        episode,
                        item,
                        local_idx,
                        sample_idx,
                        image_refs=image_refs,
                        image_token_count=image_token_count,
                        error={**access_error, "image_ref": image_ref},
                    )

        return None

    def _normalise_multimodal_image_refs(
        self,
        image_field: Any,
    ) -> Tuple[List[str], Optional[Dict[str, Any]]]:
        consistency = self.multimodal.get("consistency") or {}
        allow_blank = bool(consistency.get("allow_blank_image_as_qa", True))

        if image_field is None:
            return [], None
        if isinstance(image_field, str):
            raw_refs = [image_field]
        elif isinstance(image_field, list):
            raw_refs = image_field
        else:
            return [], {
                "reason": "invalid_image_field_type",
                "image_field_type": type(image_field).__name__,
            }

        refs: List[str] = []
        for pos, ref in enumerate(raw_refs):
            if ref is None:
                if allow_blank:
                    continue
                return refs, {
                    "reason": "blank_image_ref_not_allowed",
                    "image_ref_position": pos,
                }
            if not isinstance(ref, str):
                return refs, {
                    "reason": "invalid_image_ref_type",
                    "image_ref_position": pos,
                    "image_ref_type": type(ref).__name__,
                }
            stripped = ref.strip()
            if not stripped:
                if allow_blank:
                    continue
                return refs, {
                    "reason": "blank_image_ref_not_allowed",
                    "image_ref_position": pos,
                }
            refs.append(stripped)
        return refs, None

    @staticmethod
    def _count_multimodal_image_tokens(item: Mapping[str, Any]) -> int:
        total = 0
        for text in _iter_multimodal_text_values(item):
            total += text.count("<image>")
        return total

    def _check_jsonl_image_access(
        self,
        image_ref: str,
        jsonl_path: str,
    ) -> Optional[Dict[str, Any]]:
        from x2robot_dataset_v2.readers.multimodal_jsonl_reader import (
            resolve_jsonl_image_path,
        )

        image_path = resolve_jsonl_image_path(image_ref, jsonl_path)
        cached = self._image_access_cache.get(image_path)
        if image_path in self._image_access_cache:
            self._image_access_cache.move_to_end(image_path)
            return dict(cached) if cached is not None else None

        error = self._probe_image_access(image_path)
        self._image_access_cache[image_path] = dict(error) if error else None
        if len(self._image_access_cache) > _IMAGE_ACCESS_CACHE_MAX:
            self._image_access_cache.popitem(last=False)
        return error

    @staticmethod
    def _probe_image_access(image_path: str) -> Optional[Dict[str, Any]]:
        fd: Optional[int] = None
        try:
            flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
            fd = os.open(image_path, flags)
        except FileNotFoundError:
            return {"reason": "image_missing", "image_path": image_path}
        except PermissionError as exc:
            return {
                "reason": "image_permission_denied",
                "image_path": image_path,
                "error": str(exc),
            }
        except OSError as exc:
            return {
                "reason": "image_open_error",
                "image_path": image_path,
                "error": f"{type(exc).__name__}: {exc}",
            }

        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                return {"reason": "image_not_regular_file", "image_path": image_path}
        except OSError as exc:
            return {
                "reason": "image_stat_error",
                "image_path": image_path,
                "error": f"{type(exc).__name__}: {exc}",
            }
        finally:
            if fd is not None:
                os.close(fd)
        return None

    @staticmethod
    def _multimodal_error_record(
        episode: Episode,
        item: Mapping[str, Any],
        local_idx: int,
        sample_idx: int,
        *,
        image_refs: List[str],
        image_token_count: int,
        error: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            "jsonl_path": episode.path,
            "sample_idx": sample_idx,
            "local_idx": local_idx,
            "episode_type": episode.episode_type,
            "source_type": getattr(episode, "source_type", "multimodal"),
            "image": item.get("image"),
            "image_refs": image_refs,
            "image_ref_count": len(image_refs),
            "image_token_count": image_token_count,
            "text_snippet": _multimodal_text_snippet(item),
            **error,
        }

    def set_multimodal_report_deferred(self, enabled: bool) -> None:
        self._defer_multimodal_report_flush = bool(enabled)

    def _multimodal_report_config(self) -> Dict[str, Any]:
        consistency = self.multimodal.get("consistency") or {}
        report = dict(consistency.get("report") or {})
        if not report:
            report = {"path": consistency.get("report_path")}
        return report

    def _multimodal_report_enabled(self) -> bool:
        report = self._multimodal_report_config()
        return bool(
            report.get("enabled") and (report.get("path") or report.get("summary_path"))
        )

    def _record_multimodal_consistency_report(self, record: Dict[str, Any]) -> None:
        if not self._multimodal_report_enabled():
            return

        reason = str(record.get("reason", "unknown"))
        self._multimodal_report_total += 1
        self._multimodal_report_reason_counts[reason] = (
            self._multimodal_report_reason_counts.get(reason, 0) + 1
        )
        self._store_multimodal_report_record({"ts": time.time(), **record})

    def _store_multimodal_report_record(self, record: Dict[str, Any]) -> None:
        report = self._multimodal_report_config()
        max_total = int(report.get("max_records_per_topic", 0) or 0)
        max_reason = int(report.get("max_records_per_reason_per_topic", 0) or 0)
        if max_total <= 0:
            return
        if len(self._multimodal_report_records) >= max_total:
            return

        reason = str(record.get("reason", "unknown"))
        if max_reason > 0:
            stored_for_reason = self._multimodal_report_record_reason_counts.get(
                reason, 0
            )
            if stored_for_reason >= max_reason:
                return
        self._multimodal_report_records.append(record)
        self._multimodal_report_record_reason_counts[reason] = (
            self._multimodal_report_record_reason_counts.get(reason, 0) + 1
        )

    def drain_multimodal_consistency_reports(self) -> Dict[str, Any]:
        if not self._multimodal_report_records and self._multimodal_report_total == 0:
            return {}

        payload = {
            "records": self._multimodal_report_records,
            "total": self._multimodal_report_total,
            "reason_counts": self._multimodal_report_reason_counts,
            "record_reason_counts": self._multimodal_report_record_reason_counts,
        }
        self._clear_multimodal_report_buffer()
        return payload

    def merge_multimodal_consistency_reports(self, payload: Mapping[str, Any]) -> None:
        if not payload:
            return
        self._multimodal_report_total += int(payload.get("total", 0) or 0)
        for reason, count in dict(payload.get("reason_counts") or {}).items():
            reason = str(reason)
            self._multimodal_report_reason_counts[reason] = (
                self._multimodal_report_reason_counts.get(reason, 0) + int(count or 0)
            )
        for record in payload.get("records") or []:
            if isinstance(record, Mapping):
                self._store_multimodal_report_record(dict(record))

    def flush_multimodal_consistency_reports(
        self,
        *,
        context: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if not self._multimodal_report_enabled():
            self._clear_multimodal_report_buffer()
            return

        report = self._multimodal_report_config()
        report_path = report.get("path") or self.multimodal.get("consistency", {}).get(
            "report_path"
        )
        summary_path = report.get("summary_path")
        records = list(self._multimodal_report_records)
        total = int(self._multimodal_report_total)
        reason_counts = dict(self._multimodal_report_reason_counts)
        stored = len(records)
        dropped = max(0, total - stored)

        try:
            if report_path and records:
                self._append_jsonl_reports(
                    report_path,
                    records,
                    warning_context="multimodal consistency report",
                )
            if summary_path and total:
                summary = {
                    "ts": time.time(),
                    "total_bad_samples": total,
                    "stored_records": stored,
                    "dropped_records": dropped,
                    "reason_counts": reason_counts,
                }
                if context:
                    summary.update(dict(context))
                self._append_jsonl_report(
                    summary_path,
                    summary,
                    warning_context="multimodal consistency summary",
                )
        finally:
            self._clear_multimodal_report_buffer()

    def _clear_multimodal_report_buffer(self) -> None:
        self._multimodal_report_records = []
        self._multimodal_report_total = 0
        self._multimodal_report_reason_counts = {}
        self._multimodal_report_record_reason_counts = {}

    # ------------------------------------------------------------------ #
    # Check 1: report.json blocklist
    # ------------------------------------------------------------------ #

    def _rejected_by_report_json(self, episode: Episode) -> bool:
        topic_dir = os.path.dirname(episode.path)
        report_path = os.path.join(topic_dir, "report.json")

        if self.online_real_robot_qc and "real_robot/" in episode.task_name:
            allowed = self._online_qc_names(report_path, os.getpid())
            return os.path.basename(episode.path) not in allowed

        if not os.path.isfile(report_path):
            return False

        try:
            with open(report_path, "r", encoding="utf-8") as f:
                report_data: dict = json.load(f)
        except (json.JSONDecodeError, OSError, ValueError) as exc:
            logger.warning(
                "RejectFilter: failed to read %s: %s -- treating as compliant",
                report_path,
                exc,
            )
            return False

        invalid_episodes: Set[str] = set()
        for key in self.invalid_keys:
            entries = report_data.get(key)
            if isinstance(entries, list):
                invalid_episodes.update(entries)

        episode_name = os.path.basename(episode.path)
        if episode_name in invalid_episodes:
            logger.debug("RejectFilter: %s rejected by report.json", episode.path)
            return True
        return False

    @staticmethod
    @lru_cache(maxsize=1024)
    def _online_qc_names(report_path, pid):
        # Reuse the existing topic report path. Cache only parsed admission
        # names, never shared database handles. Reports stay fixed per run.
        from ..common.real_robot_qc import classify_report
        try:
            with open(report_path, 'r', encoding='utf-8') as f:
                report = json.load(f)
            names, _, status = classify_report(report, allow_v3=True)
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            logger.warning('RejectFilter: online QC rejects topic %s: %s', report_path, exc)
            return frozenset()
        if status == 'legacy_qc_partial':
            logger.info('RejectFilter: v3 QC compatibility for %s: quality_unknown absent; '
                        '%d unflagged candidates, not verified QC passes', report_path, len(names))
        elif status != 'reviewed':
            logger.warning('RejectFilter: online QC rejects topic %s: %s', report_path, status)
        return frozenset(names)

    # ------------------------------------------------------------------ #
    # Check 2: dirty_episodes_files
    # ------------------------------------------------------------------ #

    @staticmethod
    def _load_dirty_files(
        files: Sequence[str],
    ) -> FrozenSet[Tuple[str, str]]:
        merged: Set[Tuple[str, str]] = set()
        for fp in files:
            if not os.path.isfile(fp):
                logger.warning("RejectFilter: dirty_episodes file not found: %s", fp)
                continue
            try:
                # a `.json.gz` blocklist (episode-level lists run to hundreds of MB
                # plain; the external resource bundle carries them gzipped)
                opener = gzip.open if fp.endswith(".gz") else open
                with opener(fp, "rt", encoding="utf-8") as f:
                    data = json.load(f)
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning(
                    "RejectFilter: failed to load dirty_episodes %s: %s", fp, exc
                )
                continue
            if not isinstance(data, dict):
                logger.warning("RejectFilter: dirty_episodes root must be dict: %s", fp)
                continue
            for topic, names in data.items():
                if isinstance(names, str):
                    merged.add((topic, names))
                elif isinstance(names, (list, tuple)):
                    for n in names:
                        merged.add((topic, str(n)))
        return frozenset(merged)

    def _rejected_by_dirty_list(self, episode: Episode) -> bool:
        if not self._dirty_set:
            return False
        topic = os.path.dirname(episode.path)
        name = os.path.basename(episode.path)
        if (topic, name) in self._dirty_set:
            logger.debug(
                "RejectFilter: %s rejected by dirty_episodes_files", episode.path
            )
            return True
        return False

    def _rejected_by_name(self, episode: Episode) -> bool:
        if not self._name_patterns:
            return False
        name = os.path.basename(episode.path)
        for pattern in self._name_patterns:
            if pattern.search(name):
                logger.debug(
                    "RejectFilter: %s rejected by reject_episode_name_regex %r",
                    episode.path,
                    pattern.pattern,
                )
                return True
        return False

    def _dirty_files_fingerprint(self) -> List[Dict[str, object]]:
        out: List[Dict[str, object]] = []
        for fp in sorted(self.dirty_episodes_files):
            if not os.path.isfile(fp):
                out.append({"path": fp, "missing": True})
                continue
            try:
                with open(fp, "rb") as f:
                    raw = f.read()
                sha = hashlib.sha256(raw).hexdigest()[:16]
                lines = raw.count(b"\n")
            except OSError:
                out.append({"path": fp, "unreadable": True})
                continue
            out.append({"path": fp, "sha256": sha, "lines": lines})
        return out

    # ------------------------------------------------------------------ #
    # Check 3: required camera mp4 existence
    # ------------------------------------------------------------------ #

    def _missing_required_cams(self, episode: Episode) -> bool:
        if not episode.cam_mapping:
            return False
        for cam_name in episode.cam_mapping.keys():
            mp4_path = resolve_cam_mp4(episode, cam_name)
            # same rule as the resolution: an empty file is missing too
            if not usable_mp4(mp4_path):
                logger.debug(
                    "RejectFilter: %s missing required mp4 %s",
                    episode.path,
                    mp4_path,
                )
                return True
        return False

    # ------------------------------------------------------------------ #
    # Check 4: frame alignment
    # ------------------------------------------------------------------ #

    def _check_metadata_frame_alignment(
        self, episode: Episode
    ) -> Optional[Dict[str, object]]:
        """Return a metadata mismatch or ``None`` when aligned/unknown.

        This is a lightweight guardrail for large cache warmups. It only uses
        container metadata (``nb_frames``), so it catches obvious bad episodes
        without decoding videos. If metadata is missing, the check fails open;
        callers that need full certainty should enable ``check_frame_alignment``
        for decoded frame counting.
        """
        if not episode.cam_mapping:
            return None

        expected = episode.length
        cam_frames: Dict[str, Optional[int]] = {}
        for cam_name in episode.cam_mapping.keys():
            mp4_path = resolve_cam_mp4(episode, cam_name)
            try:
                n = probe_metadata_frame_count(mp4_path)
            except FFprobeNotFoundError:
                raise
            except FFprobeError as exc:
                cam_frames[cam_name] = None
                logger.debug(
                    "RejectFilter: metadata frame count unavailable for %s: %s",
                    mp4_path,
                    exc,
                )
                continue

            cam_frames[cam_name] = n
            if abs(n - expected) > self.alignment_tolerance:
                return {
                    "reason": "frame_metadata_mismatch",
                    "expected": expected,
                    "cam_frames": cam_frames,
                    "tolerance": self.alignment_tolerance,
                }

        return None

    def _check_frame_alignment(self, episode: Episode) -> Optional[Dict[str, object]]:
        """Return a mismatch description (dict) or ``None`` when aligned."""
        if not episode.cam_mapping:
            return None
        expected = episode.length
        if self.frame_alignment_backend == "header":
            # cheap container-header count (no decode); reliable for CFR
            # sources (native x2robot verified). Falls to probe_error ->
            # reject if the header lacks a count (VFR/header-less).
            probe, probe_error = probe_frame_count_header, TorchcodecProbeError
        elif self.frame_alignment_backend == "torchcodec":
            probe, probe_error = probe_frame_count_torchcodec, TorchcodecProbeError
        else:
            probe, probe_error = probe_frame_count, FFprobeError
        cam_frames: Dict[str, Optional[int]] = {}
        for cam_name in episode.cam_mapping.keys():
            mp4_path = resolve_cam_mp4(episode, cam_name)
            try:
                n = probe(mp4_path)
            except probe_error as exc:
                cam_frames[cam_name] = None
                return {
                    "reason": "probe_error",
                    "expected": expected,
                    "cam_frames": cam_frames,
                    "error_cam": cam_name,
                    "error": str(exc),
                }
            cam_frames[cam_name] = n
            if abs(n - expected) > self.alignment_tolerance:
                return {
                    "reason": "frame_mismatch",
                    "expected": expected,
                    "cam_frames": cam_frames,
                    "tolerance": self.alignment_tolerance,
                }
        return None

    def _append_alignment_report(
        self, episode: Episode, mismatch: Dict[str, object]
    ) -> None:
        if not self.alignment_report_path:
            return
        record = {
            "ts": time.time(),
            "path": episode.path,
            "length": episode.length,
            **mismatch,
        }
        self._append_jsonl_report(
            self.alignment_report_path,
            record,
            warning_context="alignment report",
        )

    @staticmethod
    def _append_jsonl_report(
        path: str,
        record: Dict[str, Any],
        *,
        warning_context: str,
    ) -> None:
        RejectFilter._append_jsonl_reports(
            path,
            [record],
            warning_context=warning_context,
        )

    @staticmethod
    def _append_jsonl_reports(
        path: str,
        records: Sequence[Dict[str, Any]],
        *,
        warning_context: str,
    ) -> None:
        if not records:
            return
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        try:
            with open(path, "a", encoding="utf-8") as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                try:
                    for record in records:
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                finally:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        except OSError as exc:
            logger.warning(
                "RejectFilter: failed to write %s %s: %s",
                warning_context,
                path,
                exc,
            )


def _iter_multimodal_text_values(item: Mapping[str, Any]) -> List[str]:
    return iter_multimodal_text_values(item)


def _multimodal_text_snippet(item: Mapping[str, Any], limit: int = 512) -> str:
    text = "\n".join(_iter_multimodal_text_values(item))
    text = text.replace("\n", "\\n")
    if len(text) > limit:
        return text[:limit] + "..."
    return text
