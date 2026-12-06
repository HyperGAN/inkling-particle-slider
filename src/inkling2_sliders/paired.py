"""Cycle28 native Inkling training, FULL resume and RAW inference factories."""
from dataclasses import replace
import json
from pathlib import Path

import torch
from torch import nn
from particle_sliders.adapter_attachment import atomic_attachment
from particle_sliders.anima_v2 import (
    PG_SOURCE_PROFILE, PG_VERSION, PROFILE, PRESET, SIGMA, RESPONSE_SCALE, Cycle28Projection, PairedFormCritic, geometry,
    initialize_fresh, pair_condition, shared_particles,
)
from particle_sliders.anima_v2_game import AnimaV2Game
from particle_sliders.audio import ARLastHiddenResponseAdapter, AudioRow
from particle_sliders.field_critic import seed_initialization_rng
from particle_sliders.inference import InferenceBackend, InferenceBinding, native_identity
from particle_sliders.lifecycle import Binding, _check_packet, read_packet
from particle_sliders.response import ResponseBackend, TRAINING as FULL_SCHEMA

from . import slider as historical
from .paired_runtime import Runtime, attention_targets, source_sha

BACKEND = "inkling2_mini_v2"
PROTOCOL = "inkling2-three-pass-cycle28-final-token-v1"



class Slider(historical.Slider):
    @atomic_attachment("model")
    def __init__(self, model):
        nn.Module.__init__(self)
        self.names = attention_targets(model)
        hosts = [model.get_submodule(name) for name in self.names]
        if not hosts or len(set(hosts)) != len(hosts) or any(
            type(host) is not nn.Linear or getattr(host, "_inkling_slider", None) is not None
            for host in hosts
        ):
            raise ValueError("expected distinct unbound Inkling attention projections")
        self.particles = shared_particles(device=hosts[0].weight.device)
        self.projections = nn.ModuleDict()
        self._attached = []
        for name, host in zip(self.names, hosts, strict=True):
            key = name.replace(".", "_")
            projection = Cycle28Projection(key, host, self.particles)
            self.projections[key] = projection
            object.__setattr__(host, "_inkling_slider", self)
            self._attached.append((host, projection))


class NativeResponse(historical.NativeResponse):
    def __init__(self, runtime):
        self.runtime = runtime
        self.initialization = None
        slider = Slider(runtime.model.model)
        try:
            ARLastHiddenResponseAdapter.__init__(
                self, runtime.model.model, slider, model_identity=runtime.identity,
                pg_source_profile=PG_SOURCE_PROFILE, penalty_input_domain="continuous",
                checkpoint_modules=runtime.model.model.layers,
            )
        except BaseException:
            slider.close()
            raise

    def metadata(self):
        return dict(super().metadata(), protocol=PROTOCOL, geometry=geometry(), targets=self.slider.names)

    def close(self):
        try:
            self.close_checkpointing()
        finally:
            self.slider.close()


def _rows(native, pairs):
    encode = native.runtime.encode
    return [native.prepare(AudioRow(encode(row["neutral"]), encode(row["positive"]))) for row in pairs]


def prepare_rows(runtime, rows):
    native = NativeResponse(runtime)
    try:
        return _rows(native, rows)
    finally:
        native.close()


def _prepare(options, *, cohort, receipt, resident, prepared):
    runtime = resident or Runtime(options["model_dir"], options["device"], options["storage"])
    if (not isinstance(runtime, Runtime) or runtime.path != Path(options["model_dir"]).resolve()
            or runtime.device != torch.device(options["device"]) or runtime.storage != options["storage"]):
        raise ValueError("runtime differs from the paired Inkling model, device or storage")
    with torch.random.fork_rng(devices=[runtime.device.index]):
        seed_initialization_rng(options["seed"], [runtime.device.index])
        native = NativeResponse(runtime)
        try:
            rows = prepared
            if rows is None:
                rows = _rows(native, json.loads(Path(options["training_file"]).read_text()))
            conditions = pair_condition(torch.cat([row.target for row in rows]), torch.cat([row.neutral for row in rows]))
            critic = PairedFormCritic(historical.WIDTH).to(runtime.device)
            native.initialization = receipt if receipt is not None else initialize_fresh(
                native.slider, critic, seed=options["seed"], cohort_id=cohort,
                source_identity=dict(implementation=source_sha(), formulation=PROFILE),
                particles=native.particles,
            )
            game = AnimaV2Game(
                native, rows, critic, conditions=conditions, particles=native.particles,
                preset=PRESET, optimizer_dense_profile="recipe", sigma=SIGMA, response_scale=RESPONSE_SCALE,
                response_domain="continuous_vector", penalty_input_domain="continuous", pg_source_profile=PG_SOURCE_PROFILE,
                total_steps=options["steps"], seed=options["seed"], batch_size=options["batch"],
                recipe_overrides=options["rates"],
            )
            spec = INFERENCE.specification(native, model_identity=runtime.identity, protocol=PROTOCOL,
                                           configuration={"fresh_initialization": native.initialization})
            return Binding(game, native.close, inference=spec, response=native.response)
        except BaseException:
            native.close()
            raise


def _validate_inference(options, spec):
    if set(options) != {"model_dir", "device"} or spec.identity["protocol"] != PROTOCOL:
        raise ValueError("expected paired-form Inkling RAW and an explicit model path and device")
    if set(spec.configuration) != {"fresh_initialization"}:
        raise ValueError("missing paired-form initialization provenance")


def _prepare_inference(options, spec):
    runtime = Runtime(options["model_dir"], options["device"], spec.identity["model"]["storage"])
    native = NativeResponse(runtime)
    native.initialization = spec.configuration["fresh_initialization"]
    return InferenceBinding(native.network, native_identity(native, model_identity=runtime.identity, protocol=PROTOCOL),
                            native.close, response=native.response, render=native.render)


TRAINING = ResponseBackend(
    BACKEND, replace(historical.RESPONSE_CAPABILITIES, pg_version=PG_VERSION, pg_source_profile=PG_SOURCE_PROFILE),
    _prepare, historical._validate, preflight=historical._preflight,
)
INFERENCE = InferenceBackend(BACKEND, historical.TEXT_CAPABILITIES, _prepare_inference, _validate_inference)


def open_training(config, *, resume=None, resident=None, prepared=None):
    packet = read_packet(resume) if resume is not None else None
    receipt = None
    if packet is not None:
        for path in Path(resume).parent.glob("quarter-*.json"):
            if json.loads(path.read_text())["integrity"] != "pass":
                raise ValueError("candidate has a recorded native integrity stop")
        _check_packet(packet)
        if packet["schema"] != FULL_SCHEMA or packet["manifest"]["config"] != config.as_dict():
            raise ValueError("resume requires an exact FULL training packet")
        receipt = packet["payload"]["game"]["config"]["backend"]["fresh_initialization"]
        if (receipt["cohort_id"] != config.cohort or receipt["completed_steps"] != 0
                or receipt["source_identity"] != dict(implementation=source_sha(), formulation=PROFILE)):
            raise ValueError("FULL initialization identity differs")
    session = TRAINING.open(config, operation="resume" if packet else "train", cohort=config.cohort,
                            receipt=receipt, resident=resident, prepared=prepared)
    if packet is not None:
        try:
            session.restore(packet)
        except BaseException:
            session.close()
            raise
    return session
