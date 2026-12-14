"""Current training entry points.

Native RAWs fingerprint the complete slider, paired and bullet source files,
including their original version checks. Keep those readers byte-identical.
"""
from copy import deepcopy
from dataclasses import replace
from importlib.metadata import version
import json
from math import isfinite
from pathlib import Path

import torch
from particle_sliders.lifecycle import _check_packet, read_packet
from particle_sliders.response import TRAINING as FULL_SCHEMA
from particle_sliders.weight_policy import require_no_weight_ema

from . import bullet, paired, slider
from .native import STORAGE_PROFILES, file_sha, source_sha


def _validate(options):
    expected = {
        "model_dir", "device", "training_file", "training_sha256", "steps", "seed", "batch", "rates",
        "ema_decay", "storage",
    }
    if set(options) != expected:
        raise ValueError("Inkling training requires exact model, device, data, budget, rates and EMA fields")
    require_no_weight_ema(options["ema_decay"])
    for package in ("particle-sliders-core", "particlegan"):
        if version(package) != "0.18.1":
            raise ValueError(f"install the reviewed {package} 0.18.1")
    device = torch.device(options["device"])
    if device.type != "cuda" or device.index is None:
        raise ValueError("production training requires explicit CUDA placement")
    if options["storage"] not in STORAGE_PROFILES:
        raise ValueError("unknown expert storage profile")
    rates = options["rates"]
    if set(rates) != {"lr", "d_lr_mult", "prior_lr_mult"} or any(
        type(rate) not in (int, float) or not isfinite(rate) or rate <= 0 for rate in rates.values()
    ):
        raise ValueError("all three exact ParticleGAN rate options must be finite positive numbers")
    if file_sha(options["training_file"]) != options["training_sha256"]:
        raise ValueError("training prompt file differs from the frozen cohort")


def _validate_bullet(options):
    scale = options.get("response_scale")
    if type(scale) not in (int, float) or not 0 < scale <= 100:
        raise ValueError("finite measured native response scale required")
    _validate({k: v for k, v in options.items() if k != "response_scale"})


def _paired_preflight(options, request, staged):
    if staged.get("formulation") not in paired.PROFILES:
        raise ValueError("unknown paired Inkling formulation")
    slider._preflight(options, request, {k: v for k, v in staged.items() if k != "formulation"})


ATTENTION = replace(slider.TRAINING, validate=_validate)
PAIRED = replace(paired.TRAINING, validate=_validate, preflight=_paired_preflight)
BULLET = replace(bullet.TRAINING, validate=_validate_bullet)
_BACKENDS = {factory.name: factory for factory in (ATTENTION, PAIRED, BULLET)}


def _resume(config, path, factory, formulation):
    packet = read_packet(path)
    for marker in Path(path).parent.glob("quarter-*.json"):
        if json.loads(marker.read_text())["integrity"] != "pass":
            raise ValueError("candidate has a recorded native integrity stop")
    _check_packet(packet)
    if packet["schema"] != FULL_SCHEMA or packet["manifest"]["config"] != config.as_dict():
        raise ValueError("resume requires an exact FULL training packet")
    previous = packet["payload"]["game"]["config"]["backend"]
    receipt = deepcopy(previous["fresh_initialization"])
    if factory is BULLET:
        if previous["protocol"] != bullet.PROTOCOL:
            raise ValueError("saved checkpoint uses a different response")
    else:
        if factory is PAIRED:
            recorded = receipt["source_identity"].get("formulation")
            if recorded not in paired.PROFILES or (formulation is not None and formulation != recorded):
                raise ValueError("FULL formulation differs from the requested formulation")
            formulation = recorded
            source = dict(implementation=paired.source_sha(), formulation=formulation)
        else:
            source = dict(implementation=source_sha(), policy=slider.POLICY)
        if (receipt["cohort_id"] != config.cohort or receipt["completed_steps"] != 0
                or receipt["source_identity"] != source):
            raise ValueError("FULL initialization identity differs")
    return packet, receipt, formulation


def open_training(config, *, resume=None, resident=None, prepared=None, formulation=None):
    """Open a fresh native fit or restore the exact FULL and its recorded formulation."""
    factory = _BACKENDS.get(config.backend)
    if factory is None:
        raise ValueError("unknown Inkling training backend")
    if formulation is not None and (factory is not PAIRED or formulation not in paired.PROFILES):
        raise ValueError("unknown paired Inkling formulation")
    packet = receipt = None
    if resume is not None:
        packet, receipt, formulation = _resume(config, resume, factory, formulation)
    staged = dict(cohort=config.cohort, receipt=receipt, resident=resident, prepared=prepared)
    if factory is PAIRED:
        staged["formulation"] = formulation or paired.PROFILE
    session = factory.open(config, operation="resume" if packet is not None else "train", **staged)
    if packet is not None:
        try:
            session.restore(packet)
        except BaseException:
            session.close()
            raise
    return session
