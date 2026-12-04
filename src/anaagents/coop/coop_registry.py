"""Explicit registry of metrics, interfaces and specs per benchmark."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_COL = re.compile(
    r"^\*\s*col\s*(\d+)\s*:\s*(\w+)\s*(.*?)\s*\[\s*([^\]]+?)\s*\]\s*$", re.I)
_WRDATA = re.compile(r"^\s*wrdata\s+\S+\s+(.*)$", re.I)


def M(name, block, description, unit, direction, local_key,
      intrinsic_requirement=None, depends_on_boundary=(),
      recompute=None, role="performance", derived_from=(),
      measured_by="deck_column") -> Dict[str, Any]:
    """One block-local metric."""
    return {"name": name, "block": block, "description": description,
            "unit": unit, "direction": direction, "local_key": local_key,
            "intrinsic_requirement": intrinsic_requirement,
            "depends_on_boundary": list(depends_on_boundary),
            "recompute": recompute, "role": role,
            "measured_by": measured_by,
            "derived_from": list(derived_from)}


def I(quantity, producer, consumer, unit, assembled_key=None,
      producer_local_key=None, consumer_inject_param=None, note="") -> Dict[str, Any]:
    """One interface quantity."""
    return {"quantity": quantity, "producer": producer, "consumer": consumer,
            "unit": unit, "assembled_key": assembled_key,
            "producer_local_key": producer_local_key,
            "consumer_inject_param": consumer_inject_param, "note": note}


BGR_METRICS: List[Dict[str, Any]] = [
    M("bandgap.vref", "bandgap",
      "steady V(vref) of the bandgap core; this node IS the outgoing bgr_ref "
      "interface quantity", "V", None, "vref", role="interface_observable"),
    M("bandgap.line_reg", "bandgap",
      "|Vref(VDD=1.62V) - Vref(VDD=1.98V)| on the bandgap output",
      "mV", "max", "linereg"),
    M("bandgap.psrr", "bandgap",
      "|V(vref)/V(vdd)| at 1 kHz; a linear magnitude, so SMALLER is better "
      "rejection", "linear ratio", "max", "psrr"),
    M("bandgap.startup", "bandgap",
      "V(vref) reaches 0.95*Vref_steady from 0", "ms", "max", "tstart"),

    M("ldo.line_reg", "ldo", "|Vreg(VDD=1.62V) - Vreg(VDD=1.98V)|",
      "mV", "max", "linereg"),
    M("ldo.load_reg", "ldo", "|Vreg(IL_min) - Vreg(IL_max)|",
      "mV", "max", "loadreg"),
    M("ldo.psrr", "ldo",
      "|V(vreg)/V(vdd)| at 1 kHz; linear, SMALLER is better rejection",
      "linear ratio", "max", "psrr"),
    M("ldo.startup", "ldo", "V(vreg) reaches 0.95*Vreg_steady from 0",
      "ms", "max", "tstart"),

    M("refgen.reference_accuracy", "refgen",
      "|vref_ss - target|, where the target is mid-rail of the INCOMING "
      "supply; the deck's own literal 0.71 is legacy and the deck says so",
      "V", "max", "ref", depends_on_boundary=("vreg",),
      recompute="abs(refss - 0.5 * vreg_in)"),
    M("refgen.settling", "refgen",
      "time v(vref) reaches 0.99*vref_ss from 0", "s", "max", "set"),
    M("refgen.power", "refgen", "average supply power of the refgen alone",
      "W", "max", "pwr"),

    M("cdac.dnl", "cdac",
      "|residue_step - ideal_step| where ideal_step = vref/2 at the INCOMING "
      "reference; the deck's own literal 0.355 is legacy and the deck says so",
      "V", "max", "dnl", depends_on_boundary=("vref",),
      recompute="abs(res - 0.5 * vref_in)"),
    M("cdac.settling", "cdac",
      "bit-trial to top plate within 1% of its post value", "s", "max", "set"),
    M("cdac.power", "cdac",
      "average supply power of the CDAC switches alone", "W", "max", "pwr"),
    M("cdac.measured_vref", "cdac",
      "the vref the cdac deck actually runs at; with the coop adapted deck "
      "this reads back the INJECTED value and is how the injection is checked",
      "V", None, "vrf", role="interface_observable"),

    M("comparator.decision_delay", "comparator",
      "clk rise to preamp |bp-bn| crossing 0.9 V", "s", "max", "dec"),
    M("comparator.margin", "comparator",
      "|bp-bn| at 0.5 ns after the clk edge", "V", "min", "mar"),
    M("comparator.power", "comparator",
      "average supply power of the comparator alone", "W", "max", "pwr"),
    M("comparator.input_cap", "comparator",
      "input capacitance seen at inp", "F", "max", "cin"),
]

BGR_INTERFACES: List[Dict[str, Any]] = [
    I("bgr_ref", "bandgap", "ldo", "V", assembled_key=None,
      producer_local_key=None, consumer_inject_param="Vref_ideal",
      note=("the assembled deck measures v(bgr_ref) at "
            "bgr_ldo_sar_tt.cir:360 but does not export it, so no measured "
            "value can be injected into the LDO deck")),
    I("vreg", "ldo", "refgen", "V", assembled_key="_iface_vreg",
      producer_local_key="vreg", consumer_inject_param="vddh"),
    I("vreg", "ldo", "cdac", "V", assembled_key="_iface_vreg",
      producer_local_key="vreg", consumer_inject_param="vddh",
      note="the deck header calls vreg the SAR slice's only supply rail"),
    I("vreg", "ldo", "comparator", "V", assembled_key="_iface_vreg",
      producer_local_key="vreg", consumer_inject_param="vddh"),
    I("vref", "refgen", "cdac", "V", assembled_key="_iface_vref",
      producer_local_key="refss", consumer_inject_param="vref_ext",
      note=("the cdac deck GENERATES its own vref (`Xref_src` at :80) and its "
            "`vref_ideal` param is dead, so the coop adapted deck disconnects "
            "that one driver and adds `Vvref_ext vref 0 dc {vref_ext}`. "
            "VERIFIED by simulation: injecting 0.36 / 0.400257 / 0.44 moves "
            "the measured vrf to exactly those values and moves res to "
            "0.348189 / 0.370617 / 0.381279. Trade-off: the node is stiff, so "
            "the CDAC no longer loads the refgen.")),
    I("vref", "refgen", "comparator", "V", assembled_key="_iface_vref",
      producer_local_key="refss", consumer_inject_param="vref_ideal"),
    I("residue", "cdac", "comparator", "V", assembled_key="_iface_residue",
      producer_local_key="res", consumer_inject_param="vresidue",
      note=("the assembled key is a STEP SIZE while the comparator's "
            "`vresidue` is an absolute node level -- same unit, different "
            "semantics")),
]

BGR_ADAPTED_PARAMS: Dict[str, Dict[str, Any]] = {
    "cdac": {"params": ["vref_ext"],
             "internal_drivers": {"vref": "Xref_src"}},
}

REFDAC_METRICS: List[Dict[str, Any]] = [
    M("reference.vref", "reference",
      "the reference voltage the three channels receive; the produced "
      "interface quantity. The restricted assembled evaluator strips the "
      "`_iface_` prefix, so the key is `vref` and the unit is volts -- the "
      "scored vref specs are in mV and are a different key.", "V", None,
      "vref", role="interface_observable",
      measured_by="restricted_assembled"),
    M("reference.line_reg", "reference",
      "reference shift across the supply corner, from the assembled deck's "
      "refmeas.csv", "mV", "max", "line_mV_max",
      measured_by="restricted_assembled"),
    M("reference.psrr", "reference",
      "reference supply rejection, already in dB in the deck (higher better)",
      "dB", "min", "psrr_dB_min", measured_by="restricted_assembled"),
    M("reference.startup", "reference",
      "time for the reference to settle after power-up", "us", "max",
      "tstart_us_max", measured_by="restricted_assembled"),

    M("shared_bias.gcasc", "shared_bias",
      "the shared cascode gate v(ncc) (~1.41 V) that every channel's cascode "
      "device sits on; the produced interface quantity of this block", "V",
      None, "gcasc", role="interface_observable",
      measured_by="restricted_assembled"),
    M("shared_bias.inl", "shared_bias",
      "worst endpoint INL across the channels, as scored on the assembled "
      "circuit; the cascode operating point this block sets is what moves it",
      "LSB", "max", "inl_lsb_max", measured_by="restricted_assembled"),
    M("shared_bias.dnl", "shared_bias",
      "worst endpoint DNL across the channels, as scored on the assembled "
      "circuit", "LSB", "max", "dnl_lsb_max",
      measured_by="restricted_assembled"),
    M("shared_bias.match", "shared_bias",
      "channel-to-channel span match. Defined ACROSS channels, so no channel "
      "can measure it -- but the shared rail r_top (vtop = VDD - Itot*r_top) "
      "and the shared cascode gate are exactly the two things that make the "
      "three channels agree or disagree, and this block owns both", "mV",
      "max", "match_mV_max", measured_by="restricted_assembled"),
    M("shared_bias.power", "shared_bias",
      "total supply power of the whole circuit, which this block moves through "
      "the shared bias branch current and the rail drop", "uW", "max",
      "pwr_uW_max", measured_by="restricted_assembled"),

    *[m for b in ("channel_a", "channel_b", "channel_c") for m in (
        M(f"{b}.span", b,
          "code-0 to full-scale output swing of this channel, reduced from the "
          "256-code sweep", "mV", "min", "span_mV",
          measured_by="sweep_reduction", derived_from=("vo",)),
        M(f"{b}.vout_fs", b,
          "this channel's output at full scale; the compliance limit", "V",
          "min", "vout_fs", measured_by="sweep_reduction",
          derived_from=("vo",)),
        M(f"{b}.inl", b,
          "worst endpoint INL over the sweep, in LSB", "LSB", "max",
          "inl_lsb", measured_by="sweep_reduction", derived_from=("vo",)),
        M(f"{b}.dnl", b,
          "worst endpoint DNL over the sweep, in LSB", "LSB", "max",
          "dnl_lsb", measured_by="sweep_reduction", derived_from=("vo",)),
        M(f"{b}.power", b,
          "this channel's own supply power at full code -- a PART of the "
          "circuit's power, never the whole (762 uW alone against 2402 uW "
          "assembled), so it is a local performance figure only", "uW", "max",
          "pwr_uW", measured_by="sweep_reduction", derived_from=("ii",)),
    )],
]

REFDAC_INTERFACES: List[Dict[str, Any]] = [
    I("vref", "reference", c, "V", assembled_key="_iface_vref",
      producer_local_key="vref", consumer_inject_param="vref_ideal",
      note=("the shared reference rail. All three channels load the SAME node, "
            "so a capability the reference shows to one channel is the same "
            "one it shows to the others -- the three edges are not "
            "independent."))
    for c in ("channel_a", "channel_b", "channel_c")
] + [
    I("gcasc", "shared_bias", c, "V", assembled_key="_iface_gcasc",
      producer_local_key="gcasc", consumer_inject_param="gcasc_ideal",
      note=("the shared cascode gate v(ncc). One node, three consumers, like "
            "vref: a capability shown to one channel is the same one shown to "
            "the others."))
    for c in ("channel_a", "channel_b", "channel_c")
]

REFDAC_ADAPTED_PARAMS: Dict[str, Dict[str, Any]] = {}


_AFE_COMMON = ("gain_db", "bw_kHz", "pavg_uW")
AFE_METRICS: List[Dict[str, Any]] = [
    M("lna.gain", "lna", "midband small-signal voltage gain |v(o)/v(sig)|",
      "dB", "min", "gain_db"),
    M("lna.bandwidth", "lna", "LNA -3 dB bandwidth", "kHz", "min", "bw_kHz"),
    M("lna.noise", "lna",
      "input-referred integrated noise over the passband", "uVrms", "max",
      "noise_uV"),
    M("lna.power", "lna", "LNA static supply power -- a PART of the chain's "
      "power budget, never the whole", "uW", "max", "pavg_uW"),
    M("lna.out_pp", "lna",
      "peak-to-peak output swing; the quantity pga1 receives", "V", None,
      "out_pp", role="interface_observable"),
    M("lna.out_cm", "lna", "output common-mode level; operating-point context",
      "V", None, "out_cm", role="interface_observable"),

    M("pga1.gain", "pga1", "midband small-signal voltage gain", "dB", "min",
      "gain_db"),
    M("pga1.bandwidth", "pga1", "PGA1 -3 dB bandwidth", "kHz", "min", "bw_kHz"),
    M("pga1.power", "pga1", "PGA1 static supply power", "uW", "max", "pavg_uW"),
    M("pga1.out_pp", "pga1", "peak-to-peak output; pga2's input", "V", None,
      "out_pp", role="interface_observable"),
    M("pga1.out_cm", "pga1", "output common-mode level", "V", None, "out_cm",
      role="interface_observable"),

    M("pga2.gain", "pga2", "midband small-signal voltage gain", "dB", "min",
      "gain_db"),
    M("pga2.bandwidth", "pga2", "PGA2 -3 dB bandwidth", "kHz", "min", "bw_kHz"),
    M("pga2.swing", "pga2",
      "large-signal output peak-to-peak excursion", "V", "min", "swing_V"),
    M("pga2.power", "pga2", "PGA2 static supply power", "uW", "max", "pavg_uW"),
    M("pga2.out_pp", "pga2", "peak-to-peak output; filt's input", "V", None,
      "out_pp", role="interface_observable"),
    M("pga2.out_cm", "pga2", "output common-mode level", "V", None, "out_cm",
      role="interface_observable"),

    M("filt.gain", "filt", "midband small-signal voltage gain", "dB", "min",
      "gain_db"),
    M("filt.bandwidth", "filt", "FILTER -3 dB cutoff", "kHz", "min", "bw_kHz"),
    M("filt.attenuation", "filt",
      "midband gain minus the gain at the 1 MHz stopband probe", "dB", "min",
      "atten_dB"),
    M("filt.power", "filt", "FILTER static supply power", "uW", "max",
      "pavg_uW"),
    M("filt.out_pp", "filt", "peak-to-peak output; comp's input", "V", None,
      "out_pp", role="interface_observable"),
    M("filt.out_cm", "filt", "output common-mode level", "V", None, "out_cm",
      role="interface_observable"),

    M("comp.decision_time", "comp",
      "clk edge to |bp-bn| >= 0.2 V", "ns", "max", "t_decision_ns"),
    M("comp.margin", "comp",
      "peak |bp-bn| the regeneration develops", "V", "min", "vmargin_V"),
    M("comp.power", "comp",
      "comparator quiescent supply power (~0, it is dynamic)", "uW", "max",
      "pavg_uW"),
    M("comp.in_pp", "comp", "peak-to-peak input the comparator receives", "V",
      None, "in_pp", role="interface_observable"),
    M("comp.in_cm", "comp", "input common-mode level", "V", None, "in_cm",
      role="interface_observable"),
]

AFE_INTERFACES: List[Dict[str, Any]] = [
    I("out_pp", "lna", "pga1", "V", assembled_key="_iface_pp_o1",
      producer_local_key="out_pp", consumer_inject_param=None,
      note=("LNA output drives PGA1; a pure cascade, one consumer per edge. "
            "pga1's deck hardcodes a 20 mV PWL stimulus and declares no "
            "amplitude parameter, so this edge is producer-observable only")),
    I("out_pp", "pga1", "pga2", "V", assembled_key="_iface_pp_o2",
      producer_local_key="out_pp", consumer_inject_param=None,
      note="pga2's deck hardcodes its stimulus; producer-observable only"),
    I("out_pp", "pga2", "filt", "V", assembled_key="_iface_pp_o3",
      producer_local_key="out_pp", consumer_inject_param=None,
      note="filt's deck hardcodes its stimulus; producer-observable only"),
    I("out_pp", "filt", "comp", "V", assembled_key="_iface_pp_out",
      producer_local_key="out_pp", consumer_inject_param=None,
      note=("comp DOES have an injection path but it is the pair "
            "obase / osat (a base plus a saturated level), not an amplitude; "
            "the coop adapted-deck path sets one parameter to the raw value, "
            "so injecting here would be numerically wrong")),
]

AFE_ADAPTED_PARAMS: Dict[str, Dict[str, Any]] = {}


REGISTRY: Dict[str, Dict[str, Any]] = {
    "bgr_ldo_sar": {"metrics": BGR_METRICS, "interfaces": BGR_INTERFACES,
                    "adapted": BGR_ADAPTED_PARAMS},
    "afe_chain": {"metrics": AFE_METRICS, "interfaces": AFE_INTERFACES,
                  "adapted": AFE_ADAPTED_PARAMS},
    "refdac_big": {"metrics": REFDAC_METRICS,
                   "interfaces": REFDAC_INTERFACES,
                   "adapted": REFDAC_ADAPTED_PARAMS},
}


def adapted_params(benchmark: str) -> Dict[str, List[str]]:
    reg = REGISTRY.get(benchmark) or {}
    return {b: list(v.get("params") or [])
            for b, v in (reg.get("adapted") or {}).items()}


def internal_drivers(benchmark: str) -> Dict[str, Dict[str, str]]:
    """block -> {node: the instance that generates it and must be cut}."""
    reg = REGISTRY.get(benchmark) or {}
    return {b: dict(v.get("internal_drivers") or {})
            for b, v in (reg.get("adapted") or {}).items()}


def _deck_facts(deck: Path) -> Dict[str, Any]:
    text = Path(deck).read_text()
    cols: Dict[int, Dict[str, str]] = {}
    vec: List[str] = []
    params: set = set()
    for ln in text.splitlines():
        s = ln.strip()
        m = _COL.match(s)
        if m:
            cols[int(m.group(1))] = {"label": m.group(2).strip(),
                                     "unit": m.group(4).strip()}
            continue
        m = _WRDATA.match(ln)
        if m and not vec:
            vec = [t.lower() for t in m.group(1).split()]
        if s.lower().startswith(".param"):
            params |= {t.split("=")[0] for t in s.split()[1:] if "=" in t}
    keys = {}
    for i, v in enumerate(vec):
        keys[v[3:] if v.startswith("_v_") else v] = {
            "wrdata_key": v, "column": 2 * i + 1, **(cols.get(2 * i + 1) or {})}
    try:
        from anaagents.coop.local_eval import columns_from_deck, BASE_COLUMNS
        blk = Path(deck).stem.replace("_tt", "")
        for name, col in columns_from_deck(
                Path(deck), BASE_COLUMNS.get(blk, {})).items():
            keys.setdefault(name, {"wrdata_key": None, "column": col,
                                   **(cols.get(col) or {})})
    except Exception:
        pass
    return {"keys": keys, "params": sorted(params)}


def verify(benchmark: str, block_decks: Dict[str, Path],
           adapted_params: Optional[Dict[str, Sequence[str]]] = None,
           restricted_blocks: Optional[Sequence[str]] = None,
           assembled_keys: Optional[Sequence[str]] = None,
           ) -> Dict[str, Any]:
    """Check the declarations against the decks."""
    reg = REGISTRY.get(benchmark)
    if reg is None:
        return {"benchmark": benchmark, "ok": False, "metrics": [],
                "interfaces": [], "errors": [{"kind": "NO_REGISTRY",
                "detail": (f"no explicit registry for {benchmark!r}; one must "
                           f"be written and verified first")}]}
    facts = {b: _deck_facts(d) for b, d in block_decks.items() if d}
    for b, extra in (adapted_params or {}).items():
        if b in facts:
            facts[b]["params"] = sorted(set(facts[b]["params"]) | set(extra))
            facts[b]["adapted_params"] = sorted(extra)
    errors: List[Dict[str, Any]] = []

    from anaagents.coop.local_eval import SWEEP_REDUCTION_KEYS
    metrics = []
    for m in reg["metrics"]:
        f = facts.get(m["block"], {"keys": {}, "params": []})
        mode = m.get("measured_by", "deck_column")
        seen = f["keys"].get(m["local_key"])
        if mode == "sweep_reduction":
            missing_src = [c for c in (m.get("derived_from") or [])
                           if c not in f["keys"]]
            ok = (m["local_key"] in SWEEP_REDUCTION_KEYS) and not missing_src
            row = {**m, "verified": ok, "deck_column": None,
                   "deck_label": None, "deck_unit": None,
                   "derived_from_columns": {c: f["keys"].get(c, {}).get("column")
                                            for c in (m.get("derived_from") or [])}}
            if not ok:
                errors.append(
                    {"kind": "MISSING_LOCAL_KEY", "metric": m["name"],
                     "local_key": m["local_key"],
                     "detail": (f"sweep reduction: "
                                + (f"columns {missing_src} absent, deck exports "
                                   f"{sorted(f['keys'])}" if missing_src else
                                   f"{m['local_key']!r} is not one of the keys "
                                   f"SweepBlockEvaluator emits "
                                   f"({sorted(SWEEP_REDUCTION_KEYS)})"))})
            metrics.append(row)
            continue
        if mode == "restricted_assembled":
            ak = set(assembled_keys or ())
            is_r = m["block"] in (restricted_blocks or ())
            key_ok = (not ak) or (m["local_key"] in ak)
            ok = is_r and key_ok
            row = {**m, "verified": ok, "deck_column": None,
                   "deck_label": None, "deck_unit": None,
                   "assembled_key_present": key_ok}
            if not is_r:
                errors.append(
                    {"kind": "NOT_RESTRICTED", "metric": m["name"],
                     "detail": (f"declared measured_by=restricted_assembled but "
                                f"{m['block']!r} is not in the profile's "
                                f"restricted_blocks {sorted(restricted_blocks or ())}")})
            elif not key_ok:
                errors.append(
                    {"kind": "MISSING_ASSEMBLED_KEY", "metric": m["name"],
                     "local_key": m["local_key"],
                     "detail": (f"the assembled path exposes {sorted(ak)}")})
            metrics.append(row)
            continue
        row = {**m, "verified": bool(seen),
               "deck_column": (seen or {}).get("column"),
               "deck_label": (seen or {}).get("label"),
               "deck_unit": (seen or {}).get("unit")}
        if not seen:
            errors.append({"kind": "MISSING_LOCAL_KEY", "metric": m["name"],
                           "local_key": m["local_key"],
                           "detail": f"deck exports {sorted(f['keys'])}"})
        elif seen.get("unit") and m["unit"] and \
                seen["unit"].lower() != m["unit"].lower():
            errors.append({"kind": "UNIT_MISMATCH", "metric": m["name"],
                           "declared": m["unit"], "deck": seen["unit"]})
        metrics.append(row)

    interfaces = []
    for f in reg["interfaces"]:
        pf = facts.get(f["producer"], {"keys": {}, "params": []})
        cf = facts.get(f["consumer"], {"keys": {}, "params": []})
        p_restricted = f["producer"] in (restricted_blocks or ())
        p_ok = f["producer_local_key"] is None or \
            f["producer_local_key"] in pf["keys"] or \
            (p_restricted and ((not assembled_keys)
                               or f["producer_local_key"] in set(assembled_keys)))
        c_ok = f["consumer_inject_param"] is None or \
            f["consumer_inject_param"] in cf["params"]
        if f["producer_local_key"] and not p_ok:
            errors.append({"kind": "MISSING_LOCAL_KEY",
                           "interface": f"{f['producer']}->{f['consumer']}",
                           "local_key": f["producer_local_key"],
                           "detail": (f"producer deck exports "
                                      f"{sorted(pf['keys'])}"
                                      + ("; producer is restricted and the "
                                         "assembled path exposes "
                                         f"{sorted(assembled_keys or ())}"
                                         if p_restricted else ""))})
        if f["consumer_inject_param"] and not c_ok:
            errors.append({"kind": "MISSING_PARAM",
                           "interface": f"{f['producer']}->{f['consumer']}",
                           "param": f["consumer_inject_param"],
                           "detail": "not a .param of the consumer deck"})
        interfaces.append({**f, "producer_key_verified": p_ok,
                           "consumer_param_verified": c_ok})

    by_block: Dict[str, Dict[str, Any]] = {}
    for b in block_decks:
        by_block[b] = {
            "local_metrics": [m for m in metrics if m["block"] == b],
            "incoming": [i for i in interfaces if i["consumer"] == b],
            "outgoing": [i for i in interfaces if i["producer"] == b],
        }
    return {"benchmark": benchmark, "ok": not errors, "errors": errors,
            "metrics": metrics, "interfaces": interfaces, "by_block": by_block,
            "counts": {
                "metrics": len(metrics),
                "verified": sum(1 for m in metrics if m["verified"]),
                "with_intrinsic_requirement": sum(
                    1 for m in metrics if m["intrinsic_requirement"] is not None),
                "interfaces": len(interfaces),
                "distinct_interface_quantities": len(
                    {i["quantity"] for i in interfaces})},
            "rule": ("metrics and interfaces are declared and verified against "
                     "the decks. A local metric is NOT paired with a scored "
                     "spec; the scored specs are a separate global list.")}


def candidates(verified: Dict[str, Any], blocks: Sequence[str]
               ) -> List[Dict[str, Any]]:
    """What a Coordinator may choose from, for those blocks."""
    return [m for m in verified["metrics"]
            if m["block"] in blocks and m["verified"]]


def resolve(verified: Dict[str, Any], name: str,
            blocks: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Resolve a name WITHIN a coalition scope first."""
    if not name:
        return {"status": "NOT_MEASURED", "metric": None, "matches": []}
    n = str(name).strip().lower()
    pool = [m for m in verified["metrics"]
            if blocks is None or m["block"] in blocks]
    exact = [m for m in pool if m["name"].lower() == n]
    if exact:
        return {"status": "OK", "metric": exact[0], "matches": exact}
    loose = [m for m in pool
             if n in (m["name"].split(".")[-1].lower(),
                      m["local_key"].lower(), f"_v_{m['local_key']}".lower())]
    if len(loose) == 1:
        return {"status": "OK", "metric": loose[0], "matches": loose}
    if len(loose) > 1:
        return {"status": "AMBIGUOUS_METRIC", "metric": None, "matches": loose}
    outside = [m for m in verified["metrics"]
               if n in (m["name"].lower(), m["name"].split(".")[-1].lower(),
                        m["local_key"].lower())]
    if outside and blocks is not None:
        return {"status": "METRIC_NOT_IN_COALITION", "metric": None,
                "matches": outside}
    return {"status": "NOT_MEASURED", "metric": None, "matches": []}


_COALITION_PREFIX = re.compile(r"^\s*(?:the\s+)?(?:coalition|group|team|"
                               r"partition)\s*[:\-=]?\s*", re.I)
_SPLIT_BLOCKS = re.compile(r"\s*(?:\+|,|/|&|\band\b)\s*", re.I)


def normalize_coalition_key(group: Any, labels: Sequence[str] = (),
                            known_blocks: Sequence[str] = ()
                            ) -> Dict[str, Any]:
    """Map a Coordinator's coalition key onto THIS round's partition label."""
    raw = str(group or "")
    s = _COALITION_PREFIX.sub("", raw).strip().strip("[](){}\"' ").strip()
    parts = [p for p in (q.strip() for q in _SPLIT_BLOCKS.split(s)) if p]
    low = [p.lower() for p in parts]
    for lbl in labels or ():
        members = [b for b in str(lbl).split("+") if b]
        if {b.lower() for b in members} == set(low) and len(members) == len(low):
            return {"status": "OK", "label": str(lbl), "blocks": members,
                    "raw": raw, "renamed": str(lbl) != raw}
    kb = {str(b).lower(): str(b) for b in (known_blocks or ())}
    if low and all(p in kb for p in low):
        return {"status": "NOT_A_COALITION",
                "label": "+".join(kb[p] for p in low),
                "blocks": [kb[p] for p in low], "raw": raw, "renamed": True}
    if not labels and not known_blocks:
        return {"status": "OK", "label": "+".join(parts), "blocks": parts,
                "raw": raw, "renamed": "+".join(parts) != raw}
    return {"status": "UNKNOWN_COALITION", "label": None, "blocks": parts,
            "raw": raw, "renamed": False}


def validate_selection(verified: Dict[str, Any],
                       selection: Dict[str, Any],
                       labels: Sequence[str] = ()) -> Dict[str, Any]:
    """The Coordinator selects existing metrics; it may not invent or target."""
    active: Dict[str, List[Dict[str, Any]]] = {}
    rejected: List[Dict[str, Any]] = []
    all_blocks = sorted({m["block"] for m in verified.get("metrics") or ()})
    for group, wanted in selection.items():
        norm = normalize_coalition_key(group, labels, all_blocks)
        if norm["status"] != "OK":
            rejected.append({
                "coalition": group, "requested": None,
                "rule": norm["status"],
                "normalized_to": norm["label"],
                "reason": (
                    f"{group!r} normalises to {norm['blocks']}, which is not a "
                    f"coalition of this round's partition {list(labels)}"
                    if norm["status"] == "NOT_A_COALITION" else
                    f"{group!r} normalises to {norm['blocks']}; no such "
                    f"block(s). Known blocks: {all_blocks}")})
            continue
        key, blocks = norm["label"], norm["blocks"]
        rows = []
        for item in (wanted or []):
            nm = item.get("metric") if isinstance(item, dict) else str(item)
            given = item.get("threshold") if isinstance(item, dict) else None
            faults = []
            if given is not None:
                faults.append({
                    "rule": "SUPPLIED_TARGET", "supplied": given,
                    "reason": ("a Coordinator chooses WHICH metric matters, "
                               "never its target. A target comes from the "
                               "metric's intrinsic requirement or from an "
                               "interface negotiation.")})
            r = resolve(verified, nm, blocks)
            if r["status"] != "OK":
                faults.append({
                    "rule": r["status"],
                    "matches": [m["name"] for m in r["matches"]],
                    "reason": (
                        f"{nm!r} matches {[m['name'] for m in r['matches']]} "
                        f"inside {blocks}; name it in full"
                        if r["status"] == "AMBIGUOUS_METRIC" else
                        f"{nm!r} resolves to {[m['name'] for m in r['matches']]}, "
                        f"outside this coalition {blocks}"
                        if r["status"] == "METRIC_NOT_IN_COALITION" else
                        f"{nm!r} is not a measured metric of {blocks}; "
                        f"measurable: "
                        f"{[c['name'] for c in candidates(verified, blocks)]}")})
            if faults:
                for f in faults:
                    rejected.append({"coalition": group,
                                     "normalized_to": key,
                                     "requested": nm, **f})
                continue
            m = r["metric"]
            rows.append({**m, "coalition": key,
                         "requested_as": group,
                         "objective_use": objective_use(m, None),
                         "selection_reason": (item.get("reason")
                                              if isinstance(item, dict) else "")})
        active[key] = rows
    return {"active": active, "rejected": rejected, "passed": not rejected}


def objective_use(metric: Dict[str, Any],
                  negotiated_contract: Optional[Dict[str, Any]] = None
                  ) -> Dict[str, Any]:
    """How a SELECTED metric enters the Local BO."""
    if negotiated_contract is not None:
        return {"use": "constraint", "source": "negotiated_external_contract",
                "low": negotiated_contract.get("low"),
                "high": negotiated_contract.get("high"),
                "detail": ("the coalition promised this interface range, so it "
                           "is scored on delivering it")}
    if metric.get("intrinsic_requirement") is not None:
        return {"use": "constraint", "source": "intrinsic_requirement",
                "threshold": metric["intrinsic_requirement"],
                "direction": metric["direction"],
                "detail": "the block's own stated design requirement"}
    if metric.get("direction") in ("min", "max"):
        return {"use": "performance_objective", "source": "direction_only",
                "direction": metric["direction"],
                "detail": ("no threshold exists, so the metric is pushed in its "
                           "declared direction. This is an ACTIVE objective "
                           "term, not a missing condition.")}
    return {"use": "observable_only", "source": "no_direction",
            "detail": ("no direction is declared, so this is reported as "
                       "context and not optimised")}
