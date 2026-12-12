"""Decode each track once per window, then resample its source-clock PCM in one block."""
from dataclasses import dataclass
from math import gcd
from time import perf_counter

import av
import numpy as np

from .media import RATE, US


def timed(profile, name, fn, *args, **kwargs):
    if profile is None:
        return fn(*args, **kwargs)
    since = perf_counter()
    try:
        return fn(*args, **kwargs)
    finally:
        row = profile.setdefault(name, {"count": 0, "seconds": 0.0})
        row["count"] += 1
        row["seconds"] += perf_counter() - since


def nearest(numerator, denominator):
    quotient, remainder = divmod(numerator, denominator)
    twice = 2 * remainder
    return quotient + int(twice > denominator or (twice == denominator and quotient % 2))


def frame_sample(frame, rate, origin):
    clock = frame.time_base
    ticks = frame.pts * clock.numerator
    if not origin:
        return nearest(ticks * rate, clock.denominator)
    return nearest((ticks * US - origin * clock.denominator) * rate, clock.denominator * US)


def mono(frame):
    data = frame.to_ndarray()
    channels = len(frame.layout.channels)
    if channels > 2:
        converted = av.AudioResampler(format="fltp", layout="mono", rate=frame.sample_rate)
        frames = converted.resample(frame)
        if len(frames) != 1 or frames[0].samples != frame.samples:
            raise ValueError("Unsupported input audio layout conversion")
        return frames[0].to_ndarray()[0]
    shaped = data.reshape(channels, -1) if frame.format.is_planar else data.reshape(-1, channels).T
    signal = shaped.mean(axis=0, dtype=np.float32) if channels > 1 else shaped[0].astype(np.float32, copy=False)
    if data.dtype.kind == "u":
        return (signal - 128) / 128
    if data.dtype.kind == "i":
        return signal / (1 << (8 * data.dtype.itemsize - 1))
    return signal


@dataclass
class ClockTrack:
    rate: int
    origin: int
    start: int
    end: int
    tolerance: int
    profile: dict | None = None

    def __post_init__(self):
        self.first_output = nearest(self.start * RATE, US)
        self.count = nearest((self.end - self.start) * RATE, US)
        # Anchor the filter phase to the absolute sample lattice at every checkpoint.
        quantum = self.rate // gcd(self.rate, RATE)
        pad = ((self.rate // 20 + quantum - 1) // quantum) * quantum
        self.first = self.first_output * self.rate // (RATE * quantum) * quantum - pad
        last = (self.first_output + self.count) * self.rate // RATE + pad + quantum
        self.pcm = timed(self.profile, "pcm_allocate", np.zeros, last - self.first, dtype=np.float32)
        self.valid = timed(self.profile, "mask_allocate", np.zeros, last - self.first, dtype=bool)
        self.next_sample = None
        self.gaps = {}
        self.overlap_samples = 0

    def add(self, frame):
        at = timed(self.profile, "clock_convert", frame_sample, frame, self.rate, self.origin)
        if self.next_sample is not None:
            gap = at - self.next_sample
            if abs(gap) <= self.tolerance:
                at = self.next_sample
            elif gap > 0:
                self.gaps[gap] = self.gaps.get(gap, 0) + 1
            else:
                self.overlap_samples -= gap
        self.next_sample = at + frame.samples
        a = max(self.first, at)
        b = min(self.first + len(self.pcm), self.next_sample)
        if a < b:
            samples = timed(self.profile, "pcm_convert", mono, frame)
            if len(samples) != frame.samples:
                raise ValueError("Decoded PCM length does not match source frame")
            timed(self.profile, "sample_place", self.place, a, b, at, samples)

    def place(self, a, b, at, samples):
        self.pcm[a-self.first:b-self.first] = samples[a-at:b-at]
        self.valid[a-self.first:b-self.first] = True

    def output(self):
        if self.rate == RATE:
            result = self.pcm
        elif self.valid.any():
            frame = av.AudioFrame.from_ndarray(self.pcm[None], format="fltp", layout="mono")
            frame.sample_rate = self.rate
            converter = timed(self.profile, "resampler_create", av.AudioResampler,
                              format="fltp", layout="mono", rate=RATE)
            frames = timed(self.profile, "block_resample", converter.resample, frame)
            frames += timed(self.profile, "resampler_flush", converter.resample, None)
            result = np.concatenate([f.to_ndarray()[0] for f in frames])
        else:
            return np.zeros(self.count, dtype=np.float32), np.zeros(self.count, dtype=bool)
        offset = self.first_output - self.first * RATE // self.rate
        output = result[offset:offset+self.count].copy()
        positions = np.arange(self.first_output, self.first_output + self.count, dtype=np.int64)
        positions = (2 * positions * self.rate + RATE) // (2 * RATE) - self.first
        valid = self.valid[positions]
        if len(output) != self.count:
            raise ValueError("Resampler yielded an incomplete output window")
        output[~valid] = 0
        return output, valid


def audio_windows(asset, start, end, stream_ids, profile=None):
    """Shared native-rate demux with one resampler per output track and window."""
    if not stream_ids:
        return {}
    with timed(profile, "container_open", av.open, asset.path) as container:
        streams = [container.streams[i] for i in stream_ids]
        states = {}
        for stream in streams:
            rate = stream.codec_context.sample_rate
            # Exact sample clocks use zero tolerance. Coarse container clocks
            # may round packet PTS by up to two ticks across adjacent frames.
            clock = stream.time_base
            ticks = clock.numerator * rate
            tolerance = nearest(2 * ticks, clock.denominator) if ticks > clock.denominator else 0
            states[stream.index] = ClockTrack(rate, asset.origin, start, end, tolerance, profile)
        if start > US:
            timed(profile, "container_seek", container.seek, start-US+asset.origin, backward=True)
        pending = set(states)
        packets = iter(container.demux(streams))
        while pending:
            packet = timed(profile, "packet_next", next, packets, None)
            if packet is None:
                break
            index = packet.stream.index
            if index not in pending:
                continue
            track = states[index]
            for frame in timed(profile, "packet_decode", packet.decode):
                if frame.pts is None or not frame.time_base:
                    continue
                if frame.sample_rate != track.rate:
                    raise ValueError("Audio sample rate changes inside source window")
                if frame.pts * float(frame.time_base) * US - asset.origin >= end + 100_000:
                    pending.discard(index)
                    break
                track.add(frame)
        if profile is not None:
            profile["gaps"] = {i: state.gaps for i, state in states.items()}
            profile["overlap_samples"] = {i: state.overlap_samples for i, state in states.items()}
        return {i: state.output() for i, state in states.items()}
