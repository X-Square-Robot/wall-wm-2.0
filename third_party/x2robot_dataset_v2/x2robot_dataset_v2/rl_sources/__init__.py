"""RL data source: discover and read episodes for trainer ingestion.

Provides:
    RLDataSource    Episode discovery via HTTP + episode reading from a local
                    shared filesystem; emits a ConsistencyVerdict per episode
                    so the trainer can skip episodes whose metadata is
                    incompatible with the loaded models.
    RawEpisode      A decoded episode (frames, proprio, actions, reward, done)
                    ready for trainer-side encoding.
    EpisodeMetainfo Metadata returned by the data service per episode.
    ConsistencyVerdict / MarkConsumedResult  Result types for RLDataSource methods.
"""

from x2robot_dataset_v2.rl_sources.rl_data_source import (
    OfflineEpisodeDataSource,
    RLDataSource,
    RLDataSourceError,
)
from x2robot_dataset_v2.rl_sources.types import (
    ConsistencyVerdict,
    EpisodeMetainfo,
    MarkConsumedResult,
    RawEpisode,
)

__all__ = [
    "RLDataSource",
    "OfflineEpisodeDataSource",
    "RLDataSourceError",
    "RawEpisode",
    "EpisodeMetainfo",
    "ConsistencyVerdict",
    "MarkConsumedResult",
]
