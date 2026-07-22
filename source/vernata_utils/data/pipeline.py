# Copyright (c) 2026 Robotics and AI Institute LLC dba RAI Institute. All rights reserved.
import collections
import re
import tarfile
from collections import deque
from itertools import groupby, islice
from typing import Any, Callable, Generator, Iterable, Iterator, Optional, Set

from webdataset.filters import pipelinefilter
from webdataset.handlers import reraise_exception
from webdataset.tariterators import group_by_keys, meta_prefix, meta_suffix, url_opener


def _filter_unique(data, unique_func: Callable, num_samples: int | None = None):
    """
    Filter the data in the stream to yield only unique items based on a unique function.

    Args:
        data: Iterator to filter.
        unique_func: Function to determine uniqueness.

    Yields:
        Unique items from the input iterator.
    """
    seen = set()
    for sample in data:
        # break if we have seen enough samples
        if num_samples is not None and len(seen) >= num_samples:
            break
        # get the unique key for the sample and check if it has been seen
        key = unique_func(sample)
        if key not in seen:
            seen.add(key)
            yield sample


filter_unique = pipelinefilter(_filter_unique)


def _combine_samples(
    prepared_stream: Iterator[dict[str, Any]],
    combine_fn: Callable,
    num_samples: int,
) -> Iterator[dict[str, Any]]:
    """
    Consumes a prepared (flattened) data stream, groups it into windows of
    `num_samples`, and applies a combination function to each window.

    This version uses a deque to correctly handle window realignment
    at scene boundaries.

    Args:
        prepared_stream: An iterator yielding the flattened, window-ready data.
        combine_fn: The function to apply to each list of samples (window).
        num_samples: The number of samples to group into a window.

    Yields:
        The result of applying combine_fn to each window.
    """
    # Use a deque as a sliding window buffer.
    # This allows us to discard samples from the front when a
    # scene boundary is detected, effectively realigning the window.
    buffer = deque(maxlen=num_samples)

    for sample in prepared_stream:
        buffer.append(sample)

        # Only process when the buffer is full
        if len(buffer) == num_samples:
            # We have a full window, create a snapshot to inspect it
            window_tuple = tuple(buffer)

            uids = [s["uid"] for s in window_tuple]
            scenes = [s["scene"] for s in window_tuple]
            reference_scene = scenes[0]

            if not all(scene == reference_scene for scene in scenes):
                # ---- VERY IMPORTANT ----
                # This happens when the window spans a shard boundary
                # Since the dataset (if preprocessed a certain way) looks like this
                # p0, p1, p2, p15, p16, p17, p30, p31, p32, ...
                # what can happen is that if the amount of frames in that shard is [((num_frames - 1) % 15) < 2]
                # then we will get a boundary crossing like this:
                # example: end of shard 1: ..., p45, p46
                #          start of shard 2: q0, q1, q2, q15, q16, q17, ...
                # the next window will be: p45, p46, q0
                # which is invalid since they are from different scenes, and is rightfully discarded!
                # HOWEVER: now lets look at the next window:
                # [q1, q2, q15] <---- THIS IS A PROBLEM!! (the time jump)
                # we also need to fix this

                # --- FIX ---
                # As you correctly diagnosed, we must realign the window.
                # We find how many samples belonged to the *first* scene
                # and discard exactly that many from the *front* of the buffer.
                num_first_scene = sum(1 for scene in scenes if scene == reference_scene)

                # Discard `num_first_scene` samples from the left.
                # e.g., buffer was [p45, p46, q0]. num_first_scene = 2.
                # We popleft() twice.
                for _ in range(num_first_scene):
                    buffer.popleft()

                # The buffer now contains [q0].
                # The outer loop will append q1, then q2,
                # and the *next* window to be processed will be [q0, q1, q2].
                # This solves the problem.

            else:
                # All scenes match, this is a valid window
                combined_sample = combine_fn(list(window_tuple))
                yield combined_sample

                # Clear the buffer to start collecting the next full window
                buffer.clear()


combine_samples = pipelinefilter(_combine_samples)


# From webdataset.tariterators
# The current tarfile_samples only allows (via select_files) filtering based on
# the filename, but we want filtering based on url and filename
def custom_tar_file_iterator(
    fileobj: tarfile.TarFile,
    url: str,
    skip_meta: Optional[str] = r"__[^/]*__($|/)",
    handler: Callable[[Exception], bool] = reraise_exception,
    # This is the key change (takes a tuple of (url, filename) instead of just filename)
    select_files: Optional[Callable[[tuple[str, str]], bool]] = None,
    rename_files: Optional[Callable[[str], str]] = None,
) -> Iterator[dict[str, Any]]:
    """Iterate over tar file, yielding filename, content pairs for the given tar stream.

    Args:
        fileobj: The tar file stream.
        url: The URL associated with the tar file (for context in selection).
        skip_meta: Regexp for keys that are skipped entirely.
        handler: Exception handler.
        select_files: Predicate for selecting files.
        rename_files: Function to rename files.

    Yields:
        A stream of samples.
    """
    stream = tarfile.open(fileobj=fileobj, mode="r|*")
    for tarinfo in stream:
        fname = tarinfo.name
        try:
            if not tarinfo.isreg():
                continue
            if fname is None:
                continue
            if (
                "/" not in fname
                and fname.startswith(meta_prefix)
                and fname.endswith(meta_suffix)
            ):
                # skipping metadata for now
                continue
            if skip_meta is not None and re.match(skip_meta, fname):
                continue
            if rename_files:
                fname = rename_files(fname)
            if select_files is not None and not select_files(url, fname):
                continue
            data = stream.extractfile(tarinfo).read()
            result = dict(fname=fname, data=data)
            yield result
            stream.members = []
        except Exception as exn:
            if hasattr(exn, "args") and len(exn.args) > 0:
                exn.args = (str(exn.args[0]) + " @ " + str(fileobj),) + exn.args[1:]
            if handler(exn):
                continue
            else:
                break
    del stream


def custom_tar_file_expander(
    data: Iterable[dict[str, Any]],
    handler: Callable[[Exception], bool] = reraise_exception,
    select_files: Optional[Callable[[tuple[str, str]], bool]] = None,
    rename_files: Optional[Callable[[str], str]] = None,
    eof_value: Optional[Any] = {},
) -> Iterator[dict[str, Any]]:
    """Expand tar files.

    Args:
        data: Iterator over opened tar file streams.
        handler: Exception handler.
        select_files: Select files from tarfiles by name (permits skipping files).
        rename_files: Function to rename files.
        eof_value: Value to yield at the end of each shard.

    Yields:
        A stream of samples.
    """
    for source in data:
        url = source["url"]
        local_path = source.get("local_path")
        try:
            assert isinstance(source, dict)
            assert "stream" in source
            for sample in custom_tar_file_iterator(
                source["stream"],
                url=url,
                handler=handler,
                select_files=select_files,
                rename_files=rename_files,
            ):
                assert (
                    isinstance(sample, dict) and "data" in sample and "fname" in sample
                )
                sample["__url__"] = url
                if local_path is not None:
                    sample["__local_path__"] = local_path
                yield sample
            # we yield an EOF marker at the end of each shard so that
            # samples from different shards don't get mixed up
            if eof_value is not None:
                yield eof_value
        except Exception as exn:
            exn.args = exn.args + (source.get("stream"), source.get("url"))
            if handler(exn):
                continue
            else:
                break


def custom_tarfile_samples(
    src: Iterable[dict[str, Any]],
    handler: Callable[[Exception], bool] = reraise_exception,
    select_files: Optional[Callable[[tuple[str, str]], bool]] = None,
    rename_files: Optional[Callable[[str], str]] = None,
) -> Iterable[dict[str, Any]]:
    """Generate samples from a stream of tar files.

    Args:
        src: Stream of tar files.
        handler: Exception handler.
        select_files: Function that selects files to be included.
        rename_files: Function to rename files.

    Returns:
        Stream of samples.
    """
    streams = url_opener(src, handler=handler)
    files = custom_tar_file_expander(
        streams, handler=handler, select_files=select_files, rename_files=rename_files
    )
    samples = group_by_keys(files, handler=handler)
    return samples


# Re-implementing tarfile_samples with the custom version
# The custom version allows filtering based on both url and filename, not just filename
custom_tarfile_to_samples = pipelinefilter(custom_tarfile_samples)


def _prepare_windowed_stream(data_stream, num_samples, stride, dilation):
    """
    Transforms a data stream for downstream windowing.

    This generator yields a flattened stream of data. A downstream consumer
    that reads 'num_samples' items at a time will receive correctly
    strided and dilated windows.

    Args:
        data_stream: An iterable or generator of data.
        num_samples (int): The number of samples in each window.
        stride (int): The step size to advance between windows in the source stream.
        dilation (int): The gap between samples within a window (1 = no gap).

    Yields:
        Items from the data_stream, arranged and duplicated for windowing.
    """
    if not all(x > 0 for x in [num_samples, stride, dilation]):
        raise ValueError("num_samples, stride, and dilation must be positive.")

    # Calculate the total span of one window in the original stream.
    # For example, 3 samples with dilation 2 needs items at indices 0, 2, 4,
    # so we need to hold 5 items (indices 0 through 4) in our buffer.
    window_span = (num_samples - 1) * dilation + 1

    # Create an iterator and a deque to act as an efficient sliding buffer.
    it = iter(data_stream)
    buffer = collections.deque()

    # --- Initial Buffer Fill ---
    # Try to fill the buffer with enough items for the very first window.
    try:
        for _ in range(window_span):
            buffer.append(next(it))
    except StopIteration:
        # The stream has fewer items than a single window span requires.
        return

    # --- Main Loop to Yield Windows and Slide ---
    while True:
        # Yield the items for the current window from the buffer
        # according to the dilation factor.
        for i in range(num_samples):
            yield buffer[i * dilation]

        # Slide the window forward by 'stride' by removing items from
        # the left and adding new items to the right of the buffer.
        try:
            for _ in range(stride):
                buffer.popleft()
                buffer.append(next(it))
        except StopIteration:
            # The input stream is exhausted; we can't slide forward
            # anymore, so we stop.
            break


prepare_windowed_stream = pipelinefilter(_prepare_windowed_stream)


def _subsample(data, subsample_fraction: float):
    """
    Perform systematic subsampling on a data stream.

    This filter yields every N-th item from the input stream, where N is
    determined by the subsample_fraction. For a large, well-shuffled dataset,
    this approximates a random subsample.

    Args:
        data: The input iterator (data stream).
        subsample_fraction: The fraction of items to keep (between 0 and 1).

    Yields:
        Subsampled items from the input iterator.
    """
    # Ensure the fraction is valid to avoid division by zero
    if not (0 < subsample_fraction <= 1):
        raise ValueError(
            "subsample_fraction must be between 0 (exclusive) and 1 (inclusive)."
        )

    subsample_every_n = int(1 / subsample_fraction)

    for i, sample in enumerate(data, start=1):
        if i % subsample_every_n == 0:
            yield sample


subsample = pipelinefilter(_subsample)
