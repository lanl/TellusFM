import random 
import numpy as np
import torch 
import re
from tellusfm.helper_functions import build_sample_metadata

mat_h5_type = {
               'steel': 'steel',
               'pbx': 'pbx',
               'al': 'aluminum',
               'shale': 'shale',
               'tungsten': 'tungsten',
               # materials added by the fine-tuning tasks (link-table keys use either spelling)
               'ti': 'titanium',
               'titanium': 'titanium',
               'concrete': 'concrete',
           }


def _flip_pair(data, target, mode):
    """Random mirror augmentation of an (H, W, 1) input / target pair (training only).

    mode "full"  : one of {mirror columns, mirror rows, both, none}, each with probability 1/4.
    mode "legacy": reproduces the DI_fractures ``new_material`` branch. There the "horizontal flip" used
                   ``torch.flip(dims=[-1])``, which for an (H, W, 1) tensor flips the size-1 channel axis (a no-op),
                   and the "vertical" and "both" flips both used ``dims=[-2]``/``[-2, -1]``, i.e. they mirror the
                   columns. Net effect: the columns are mirrored with probability 1/2.
    """
    choice = random.choice([0, 1, 2, 3])
    if mode == "legacy":
        dims = {0: [], 1: [1], 2: [1], 3: []}[choice]
    else:
        dims = {0: [1], 1: [0], 2: [0, 1], 3: []}[choice]
    if dims:
        data, target = torch.flip(data, dims=dims), torch.flip(target, dims=dims)
    return data, target

_SNAPSHOT = re.compile(r"fracture at time = ([\d.eE+\-]+)$")


def _get_dataset(frac_data, idx, name):
    """Dataset ``name`` of a simulation, stored either as "<name>" or as "model <idx> <name>"."""
    try:
        return frac_data[name]
    except (KeyError, IndexError):
        return frac_data[f"model {idx} {name}"]


def _closest_snapshot(frac_data, target_time):
    """Name of the stored "fracture at time = <t>" snapshot whose time is closest to ``target_time``."""
    names, times = [], []
    for key in frac_data.keys():
        m = _SNAPSHOT.search(key)
        if m:
            names.append(key)
            times.append(float(m.group(1)))
    if not names:
        raise KeyError("no 'fracture at time = <t>' snapshots found in this simulation")
    return names[int(np.argmin(np.abs(np.array(times) - target_time)))]


def _parse_phase_key(fracture_key):
    match = re.match(r"link_(\w+)_([a-z]+)_([a-z]+)_(\d+)", fracture_key)
    if not match:
        raise ValueError(f"Could not parse phase-field fracture key: {fracture_key}")
    material, direction, bc, idx = match.groups()
    return mat_h5_type[material], direction, bc, idx


def _within_failure_time_limit(self, fracture_key):
    """True if the simulation's break time is <= the q3 of its material / loading in ttf_stats_file.

    Materials or loadings that are not in the statistics file are accepted.
    """
    if not self.ttf_stats:
        return True
    material, _, bc, idx = _parse_phase_key(fracture_key)
    q3 = self.ttf_stats.get(material, {}).get(bc, {}).get("q3")
    if q3 is None:
        return True
    frac_data = self._get_hdf5_file("PHASE")[fracture_key]
    return float(_get_dataset(frac_data, idx, "break time")[()]) <= q3


def _next_within_failure_time_limit(self, fracture_key):
    """Walk forward through the simulation list (wrapping around) until a simulation passes the q3 filter.

    This is what the DI_fractures ``time_pred`` branch does (``idx_kai += 1``).
    """
    keys = self.simulation_list
    start = keys.index(fracture_key)
    for step in range(len(keys)):
        key = keys[(start + step) % len(keys)]
        if self._within_failure_time_limit(key):
            return key
    raise RuntimeError("no simulation passes the time-to-failure filter (ttf_stats_file)")


def _load_phase_field(self):
    method_label = 'phase-field method'
    validation_sample = getattr(self, "_active_validation_sample", None)
    time_mode = self.phase_target == "time_fraction"
    if validation_sample is None:
        fracture_key = random.choice(self.simulation_list)
    else:
        fracture_key = validation_sample["fracture_key"]
    if time_mode:
        fracture_key = self._next_within_failure_time_limit(fracture_key)

    match = re.match(r"link_(\w+)_([a-z]+)_([a-z]+)_(\d+)", fracture_key)

    if match:
        material, direction, bc, idx = match.groups()
    else:
        raise ValueError(f"Could not parse phase-field fracture key: {fracture_key}")
    
    material = mat_h5_type[material]
    hdf5_file = self._get_hdf5_file("PHASE")
    frac_data=hdf5_file[fracture_key]

    try:
        data = np.expand_dims(np.array(frac_data[f"fracture initial"][:]), axis=-1)
    except (KeyError, IndexError):
        data = np.expand_dims(np.array(frac_data[f"model {idx} fracture initial"][:]), axis=-1)
    data = torch.tensor(data, dtype=torch.float32)

    pct = None
    if time_mode:
        # target = the stored snapshot closest to pct % of the break time
        pct = validation_sample["pct"] if validation_sample is not None else random.choice(self.phase_pct_train)
        break_time = float(_get_dataset(frac_data, idx, "break time")[()])
        target = np.expand_dims(np.array(frac_data[_closest_snapshot(frac_data, break_time * pct / 100)][:]), axis=-1)
    else:
        try:
            target = np.expand_dims(np.array(frac_data[f"fracture final"][:]), axis=-1)
        except (KeyError, IndexError):
            target = np.expand_dims(np.array(frac_data[f"model {idx} fracture final"][:]), axis=-1)
    target = torch.tensor(target, dtype=torch.float32)

    time_to_failure = [[[0.0]]]
    time_to_failure=torch.tensor(time_to_failure, dtype=torch.float32)

    requested_orientation = None
    if validation_sample is not None:
        requested_orientation = validation_sample.get("test_bc")

    if requested_orientation is not None:
        orientation = requested_orientation
    elif bc == "z":
        #print("Validation sample: ", validation_sample)
        if validation_sample is None:
            orientation = random.choice(["vertical", "horizontal"])
        else:
            orientations = ["vertical", "horizontal"]
            orientation = orientations[validation_sample["variant_index"] % len(orientations)]
    else:
        orientation = "combined"


    source_orientation = direction if direction in {"vertical", "horizontal"} else orientation
    if bc == "z" and orientation in {"vertical", "horizontal"} and orientation != source_orientation:
        data = data.transpose(0, 1)
        target = target.transpose(0, 1)

    if validation_sample is None and self.phase_flip_augmentation != "none":
        data, target = _flip_pair(data, target, self.phase_flip_augmentation)

    metadata = build_sample_metadata(
        dataset_key="phase_field",
        method_label=method_label,
        orientation=orientation,
        mat=material,
        bc=bc,
        is_unstructured=False,
        fracture_key=fracture_key,
        sample_index=idx,
        source_orientation=source_orientation,
    )
    if time_mode:
        metadata.update(pct=pct, embedding_suffix=f"_{pct}")
    if validation_sample is not None:
        metadata.update(
            validation_index=validation_sample["validation_index"],
            validation_sample_index=validation_sample["sample_index"],
            validation_variant_index=validation_sample["variant_index"],
        )

    return data, target, time_to_failure, metadata
