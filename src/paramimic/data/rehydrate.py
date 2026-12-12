"""Build a portable training bundle from the published AMASS clip annotations."""

from collections import defaultdict

import torch

from paramimic.geometry.skeleton import Skeleton
from paramimic.tasks import get_task

from .amass import encode_recording
from .bundle import write_bundle
from .io import read_jsonl, relative_source


def recording_path(amass_root, relative_path):
    """Locate a recording in the published AMASS layout or an unpacked subdirectory."""
    path = relative_source(amass_root, relative_path)
    if path.is_file():
        return path
    for prefix in ("Transitions_mocap/mazen_c3d/", "TCD_handMocap/ExperimentDatabase/"):
        if relative_path.startswith(prefix):
            return relative_source(amass_root, relative_path.split("/", 1)[1])
    return path


def rehydrate(annotations, amass_root, skeleton_path, templates_path, output):
    """Encode each recording once per mirror setting and export its listed crops."""
    clips = read_amass_crops(annotations, amass_root, skeleton_path)
    return write_bundle(output, templates_path, clips)


@torch.no_grad()
def read_amass_crops(annotations, amass_root, skeleton_path):
    episodes = read_jsonl(annotations)
    recordings = defaultdict(list)
    for episode_index, episode in enumerate(episodes):
        recordings[episode["source"], bool(episode.get("mirror", False))].append(
            episode_index
        )

    skeleton = Skeleton(skeleton_path)
    for (source, mirror), episode_indices in recordings.items():
        features = encode_recording(
            recording_path(amass_root, source), skeleton, mirror
        )
        for episode_index in episode_indices:
            episode = episodes[episode_index]
            start, stop = episode["start_frame"], episode["stop_frame"]
            if not 0 <= start < stop <= len(features):
                raise ValueError(
                    f"{source}: frames [{start}, {stop}) are outside the recording"
                )
            clip = features[start:stop]
            task = get_task(episode["task"])
            positions = skeleton(torch.from_numpy(clip)[None])
            quantity = task.measure_positions(positions).reshape(task.dimensions)
            normalized_episode = {
                **episode,
                "mirror": mirror,
                "source_dataset": "amass",
            }
            yield episode_index, normalized_episode, clip, quantity.numpy()
