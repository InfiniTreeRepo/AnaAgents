"""Per-benchmark MEASUREMENT declarations for the cooperative method."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_REPO = Path(__file__).resolve().parents[3]
_NET = _REPO / "layout-aware/eval_engines/ngspice/ngspice_inputs/netlist"

CONVERSIONS: Dict[str, Callable[[float], float]] = {
    "identity":   lambda v: v,
    "abs":        lambda v: abs(v),
    "x1e3":       lambda v: v * 1e3,
    "x1e6":       lambda v: v * 1e6,
    "neg20log10": lambda v: -20.0 * math.log10(max(float(v), 1e-12)),
}


@dataclass
class SpecLink:
    """One block-local measurement of a top-level spec."""
    local_metric: str
    spec: str
    conversion: str = "identity"
    rel_err: Optional[float] = None
    grade: str = "UNVALIDATED"
    usable: bool = False
    note: str = ""


@dataclass
class Profile:
    benchmark: str
    chain: List[str]
    block_decks: Dict[str, Path]
    injection: Dict[str, Optional[Tuple[str, Optional[str]]]]
    produces: Dict[str, Optional[Tuple[str, str]]]
    spec_links: List[SpecLink]
    unreliable_interfaces: Dict[str, str] = field(default_factory=dict)
    system_level_specs: Dict[str, str] = field(default_factory=dict)
    quantity_aliases: Dict[str, str] = field(default_factory=dict)
    edges: List[Tuple[str, str]] = field(default_factory=list)
    restricted_blocks: Dict[str, str] = field(default_factory=dict)
    joint_context: Dict[str, List[str]] = field(default_factory=dict)
    observable_not_negotiable: Dict[str, str] = field(default_factory=dict)
    param_rename: Dict[str, Dict[str, str]] = field(default_factory=dict)

    def _owner(self, link: SpecLink) -> Optional[str]:
        return getattr(link, "_block", None)

    def spec_to_local(self, block: str) -> Dict[str, Tuple[str, str]]:
        return {l.spec: (l.local_metric, l.conversion)
                for l in self.spec_links
                if l.usable and self._owner(l) == block}

    def boundaries(self) -> List[Tuple[str, str]]:
        """(producer, consumer) pairs."""
        if self.edges:
            return [(a, b) for a, b in self.edges]
        return [(self.chain[i], self.chain[i + 1])
                for i in range(len(self.chain) - 1)]

    def producer_of(self, consumer: str) -> Optional[str]:
        for a, b in self.boundaries():
            if b == consumer:
                return a
        return None

    def produces_faithfully(self, block: str) -> bool:
        """Does THIS block's local evaluator reproduce its own output?"""
        return block not in self.unreliable_interfaces

def _link(block: str, local_metric: str, spec: str, conversion: str,
          rel_err: Optional[float], note: str = "") -> SpecLink:
    grade = ("UNVALIDATED" if rel_err is None else
             "USABLE" if rel_err <= 0.10 else
             "APPROXIMATE" if rel_err <= 0.25 else "UNRELIABLE")
    l = SpecLink(local_metric, spec, conversion, rel_err, grade,
                 usable=grade in ("USABLE", "APPROXIMATE"), note=note)
    setattr(l, "_block", block)
    return l


_AFE_DECKS = {b: _NET / f"afe_chain/blocks/{b}_tt.cir"
              for b in ("lna", "pga1", "pga2", "filt", "comp")}

AFE = Profile(
    benchmark="afe_chain",
    chain=["lna", "pga1", "pga2", "filt", "comp"],
    block_decks=_AFE_DECKS,
    injection={"lna": None,
               "pga1": ("z_in_amp", "_iface_pp_o1"),
               "pga2": ("z_in_amp", "_iface_pp_o2"),
               "filt": ("z_in_amp", "_iface_pp_o3"),
               "comp": ("z_in_amp", "_iface_pp_out")},
    produces={"lna":  ("out_pp", "_iface_pp_o1"),
              "pga1": ("out_pp", "_iface_pp_o2"),
              "pga2": ("out_pp", "_iface_pp_o3"),
              "filt": ("out_pp", "_iface_pp_out"),
              "comp": None},
    spec_links=[
        _link("lna",  "noise_uV",      "noise_lna_uV_max",  "identity", None),
        _link("pga2", "swing_V",       "swing_pga2_V_min",  "identity", None),
        _link("filt", "atten_dB",      "atten_filt_dB_min", "identity", None),
        _link("comp", "t_decision_ns", "t_decision_ns_max", "identity", None),
        _link("comp", "vmargin_V",     "vmargin_V_min",     "identity", None),
    ],
    quantity_aliases={"pp": "out_pp", "swing": "out_pp",
                      "cm": "out_cm", "common": "out_cm"},
)
for _l in AFE.spec_links:
    _l.usable = True
    _l.grade = "GRADED_AT_RUNTIME"


BGR = Profile(
    benchmark="bgr_ldo_sar",
    chain=["bandgap", "ldo", "refgen", "cdac", "comparator"],
    block_decks={
        "bandgap":    _NET / "bgr_ldo_cascade/blocks/bandgap_tt.cir",
        "ldo":        _NET / "bgr_ldo_cascade/blocks/ldo_tt.cir",
        "refgen":     _NET / "sar3block/blocks/refgen_tt.cir",
        "cdac":       _NET / "sar3block/blocks/cdac_tt.cir",
        "comparator": _NET / "sar3block/blocks/comparator_tt.cir",
    },
    injection={
        "bandgap":    None,
        "ldo":        ("Vref_ideal", None),
        "refgen":     ("vddh",       "_iface_vreg"),
        "cdac":       None,
        "comparator": ("vresidue",   "_iface_residue"),
    },
    produces={
        "bandgap":    None,
        "ldo":        ("vreg",  "_iface_vreg"),
        "refgen":     ("refss", "_iface_vref"),
        "cdac":       ("res",   "_iface_residue"),
        "comparator": None,
    },
    spec_links=[
        _link("bandgap", "linereg", "line_reg_mV_max",  "x1e3",       0.0523),
        _link("bandgap", "psrr",    "psrr_1kHz_dB_min", "neg20log10", 0.0282),
        _link("bandgap", "tstart",  "tstartup_ms_max",  "x1e3",       0.0023),
        _link("ldo",     "loadreg", "load_reg_mV_max",  "x1e3",       0.0065),
        _link("ldo",     "linereg", "line_reg_mV_max",  "x1e3",       0.9887,
              "ldo alone does not see the bandgap's supply sweep"),
        _link("ldo",     "psrr",    "psrr_1kHz_dB_min", "neg20log10", 0.8933,
              "ldo alone, uninstrumented input reference"),
        _link("refgen",  "ref",     "vref_dev_max",     "abs",        0.7099),
        _link("cdac",    "dnl",     "dnl_residue_max",  "abs",        0.6782),
        _link("comparator", "dec",  "t_decision_max",   "abs",        0.9734),
        _link("comparator", "mar",  "vmargin_diff_min", "abs",        0.3885),
    ],
    unreliable_interfaces={
        "refgen": "refss vs _iface_vref: 0.19266 vs 0.400257, rel err 0.519 "
                  "-- the sar3block refgen deck is built for a 0.71 V reference "
                  "while the assembled chain delivers 0.40 V",
        "cdac":   "res vs _iface_residue: 0.68297 vs 0.305671, rel err 0.552 "
                  "-- follows from the refgen mismatch above",
    },
    system_level_specs={
        "pavg_max": "total-circuit power; each block deck measures only its own "
                    "(bandgap 1.46e-4, refgen 6.1e-7, cdac 2.3e-5, comp 1.2e-5 W) "
                    "-- a part cannot equal the whole",
        "t_settle_max": "whole-conversion settling, not one block's",
        "t_decision_max": "measured across the assembled comparator in its real "
                          "loading; the block-alone decision time is 8.4e-11 s "
                          "against 3.16e-9 s assembled",
        "vref_dev_max": "deviation against the system reference, which the "
                        "block-alone deck does not have",
        "vreg_sar_dev_mV_max": "deviation of the regulated rail as seen by the "
                               "SAR, i.e. defined by the downstream load",
    },
)

PROFILES: Dict[str, Profile] = {"afe_chain": AFE, "bgr_ldo_sar": BGR}


def profile_for(benchmark: str) -> Profile:
    p = PROFILES.get(benchmark)
    if p is None:
        raise KeyError(
            f"no cooperative-method profile for benchmark {benchmark!r}. "
            f"A profile requires block-alone decks plus assembled `_iface_*` "
            f"instrumentation, and every declaration must be falsified by "
            f"measurement first (see scripts/validate_bgr_block_map.py). "
            f"Available: {sorted(PROFILES)}")
    return p


def summary(p: Profile) -> Dict[str, Any]:
    """What the report needs to state about this benchmark's usable surface."""
    usable = [l for l in p.spec_links if l.usable]
    rejected = [l for l in p.spec_links
                if not l.usable and l.rel_err is not None]
    ifaces: Dict[str, str] = {}
    for b in p.chain:
        inj = p.injection.get(b)
        if inj is None:
            ifaces[b] = "no incoming condition (source block or structural only)"
            continue
        param, akey = inj
        if akey is None:
            ifaces[b] = f"UNINSTRUMENTED ({param}: no assembled observable)"
            continue
        producer = p.producer_of(b)
        if producer in p.unreliable_interfaces:
            ifaces[b] = (f"UNRELIABLE (producer {producer} fails interface "
                         f"equivalence)")
        else:
            ifaces[b] = f"usable ({param} <- {akey}, from {producer})"
    return {
        "benchmark": p.benchmark,
        "chain": p.chain,
        "n_spec_links_usable": len(usable),
        "usable_spec_links": [
            {"block": getattr(l, "_block", None), "local": l.local_metric,
             "spec": l.spec, "conversion": l.conversion,
             "rel_err": l.rel_err, "grade": l.grade} for l in usable],
        "rejected_spec_links": [
            {"block": getattr(l, "_block", None), "local": l.local_metric,
             "spec": l.spec, "rel_err": l.rel_err, "grade": l.grade,
             "note": l.note} for l in rejected],
        "interface_status_per_consumer": ifaces,
        "unreliable_interfaces": p.unreliable_interfaces,
        "system_level_specs": p.system_level_specs,
    }


_CHANNEL_DECK = _NET / "refdac_big/blocks/dac_channel_tt.cir"

REFDAC = Profile(
    benchmark="refdac_big",
    chain=["reference", "shared_bias", "channel_a", "channel_b", "channel_c"],
    block_decks={"channel_a": _CHANNEL_DECK,
                 "channel_b": _CHANNEL_DECK,
                 "channel_c": _CHANNEL_DECK},
    injection={
        "reference":  None,
        "shared_bias": None,
        "channel_a": ("vref_ideal", "_iface_vref"),
        "channel_b": ("vref_ideal", "_iface_vref"),
        "channel_c": ("vref_ideal", "_iface_vref"),
    },
    produces={
        "reference":  ("vref", "_iface_vref"),
        "shared_bias": ("gcasc", "_iface_gcasc"),
        "channel_a": ("inl_lsb", "_iface_inl_a"),
        "channel_b": ("inl_lsb", "_iface_inl_b"),
        "channel_c": ("inl_lsb", "_iface_inl_c"),
    },
    spec_links=[
        _link("channel_a", "span_mV", "span_mV_min",   "identity", 0.0429),
        _link("channel_a", "vout_fs", "vout_fs_V_min", "identity", 0.0568),
        _link("channel_a", "dnl_lsb", "dnl_lsb_max",   "identity", 0.8244,
              "tracks well where DNL is large (err 0.006 at r_load near-hi) but "
              "the local deck is optimistic where it becomes small: 0.0011 "
              "local against 0.0064 for this channel in the assembled circuit"),
        _link("channel_a", "inl_lsb", "inl_lsb_max",   "identity", 0.8837,
              "same pattern: err 0.0016 where INL is large, but 0.0195 local "
              "against 0.1677 assembled where it is small -- the block-alone "
              "deck does not see the other channels loading the shared vref"),
        _link("channel_b", "span_mV", "span_mV_min",   "identity", 0.0429),
        _link("channel_b", "vout_fs", "vout_fs_V_min", "identity", 0.0568),
        _link("channel_b", "dnl_lsb", "dnl_lsb_max",   "identity", 0.8244,
              "as channel_a -- identical deck and structurally identical params"),
        _link("channel_b", "inl_lsb", "inl_lsb_max",   "identity", 0.8837,
              "as channel_a"),
        _link("channel_c", "span_mV", "span_mV_min",   "identity", 0.0429),
        _link("channel_c", "vout_fs", "vout_fs_V_min", "identity", 0.0568),
        _link("channel_c", "dnl_lsb", "dnl_lsb_max",   "identity", 0.8244,
              "as channel_a"),
        _link("channel_c", "inl_lsb", "inl_lsb_max",   "identity", 0.8837,
              "as channel_a"),
        _link("reference", "vref_mV", "vref_mV_min", "identity", 0.0),
        _link("reference", "vref_mV", "vref_mV_max", "identity", 0.0),
        _link("reference", "line_mV", "line_mV_max", "identity", 0.0),
        _link("reference", "psrr_dB", "psrr_dB_min", "identity", 0.0),
        _link("reference", "tstart_us", "tstart_us_max", "identity", 0.0),
        _link("shared_bias", "inl_lsb_max", "inl_lsb_max", "identity", 0.0),
        _link("shared_bias", "dnl_lsb_max", "dnl_lsb_max", "identity", 0.0),
        _link("shared_bias", "match_mV_max", "match_mV_max", "identity", 0.0),
        _link("shared_bias", "pwr_uW_max", "pwr_uW_max", "identity", 0.0),
    ],
    edges=[("reference", "channel_a"),
           ("reference", "channel_b"),
           ("reference", "channel_c"),
           ("shared_bias", "channel_a"),
           ("shared_bias", "channel_b"),
           ("shared_bias", "channel_c")],
    restricted_blocks={
        "reference": "no standalone testbench exists; evaluated through the "
                     "assembled simulator with only the 11 reference-owned "
                     "parameters varied and all 27 channel parameters frozen at "
                     "the valid full-circuit operating point, charged at the "
                     "full assembled AES price",
        "shared_bias": "no standalone testbench exists either; the shared "
                       "cascode-bias branch and the shared top-rail resistor "
                       "only exist inside the composed deck, so the block is "
                       "evaluated through the assembled simulator with only "
                       "its own six parameters varied, at the full assembled "
                       "AES price",
    },
    joint_context={
        "reference": ["channel_a", "channel_b", "channel_c"],
        "shared_bias": ["channel_a", "channel_b", "channel_c"],
    },
    system_level_specs={
        "pwr_uW_max": "total supply current at full code for the WHOLE circuit; "
                      "one channel measures 762 uW against an assembled 2402 uW "
                      "for reference + three channels, so a part cannot equal "
                      "the whole",
        "match_mV_max": "channel-to-channel span MATCH -- defined across "
                        "channels, so no single channel can measure it",
    },
    param_rename={
        ch: {f"{stem}{suf}": stem
             for stem in ("w_cs", "l_cs", "w_cas", "l_cas", "w_sw", "l_sw",
                          "w_bias", "r_ref", "r_load")}
        for ch, suf in (("channel_a", "A"), ("channel_b", "B"),
                        ("channel_c", "C"))
    },
    observable_not_negotiable={
        "_iface_nbias_a": "a channel's own post-r_ref bias, not a reference-side "
                          "capability",
        "_iface_nbias_b": "as above",
        "_iface_nbias_c": "as above",
    },
)

REFDAC_EXTRA_INJECTION: Dict[str, List[Tuple[str, str]]] = {
    "channel_a": [("gcasc_ideal", "_iface_gcasc")],
    "channel_b": [("gcasc_ideal", "_iface_gcasc")],
    "channel_c": [("gcasc_ideal", "_iface_gcasc")],
}

PROFILES["refdac_big"] = REFDAC


COOP_OWNERSHIP: Dict[str, Dict[str, List[str]]] = {
    "refdac_big": {
        "shared_bias": ["r_casc", "w_ch", "l_ch", "w_cl", "l_cl", "r_top"],
    },
}


def apply_coop_ownership(benchmark: str,
                         block_params: Dict[str, List[str]],
                         canonical: Sequence[str] = ()
                         ) -> Dict[str, Any]:
    """Add the cooperative-only blocks and check full, unique coverage."""
    bp = {b: list(ps) for b, ps in (block_params or {}).items()}
    added = COOP_OWNERSHIP.get(benchmark) or {}
    for b, ps in added.items():
        if b in bp:
            raise ValueError(f"{benchmark}: block {b!r} already exists; the "
                             f"cooperative ownership map may only ADD blocks")
        bp[b] = list(ps)
    owned: Dict[str, str] = {}
    dup: List[str] = []
    for b, ps in bp.items():
        for p in ps:
            if p in owned:
                dup.append(p)
            owned[p] = b
    canon = list(canonical or ())
    unowned = [p for p in canon if p not in owned]
    extra = [p for p in owned if canon and p not in canon]
    if dup:
        raise ValueError(f"{benchmark}: parameters owned twice: {sorted(set(dup))}")
    if canon and (unowned or extra):
        raise ValueError(
            f"{benchmark}: cooperative ownership does not cover the canonical "
            f"parameter set exactly (unowned={unowned}, not-canonical={extra})")
    return {"block_params": bp, "added_blocks": sorted(added),
            "canonical_dim": len(canon), "owned_dim": len(owned),
            "unowned": unowned, "duplicates": sorted(set(dup)),
            "dims": {b: len(ps) for b, ps in bp.items()}}
