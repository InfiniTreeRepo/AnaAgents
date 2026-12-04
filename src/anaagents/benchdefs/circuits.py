"""Shared circuit metadata for the Phase-1 screening study (one source of truth)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import yaml

REPO = Path(__file__).resolve().parents[3]
YAML_DIR = REPO / "layout-aware/eval_engines/ngspice/ngspice_inputs/yaml_files"

CIRCUITS = {
    "bgr_ldo": (
        "bgr_ldo_cascade_sky130.yaml", 2,
        "Bandgap reference (BGR) cascaded into a low-dropout regulator (LDO), "
        "Sky130 1.8 V. BGR core devices MP_CORE (PMOS core), MN_CORE (NMOS core), "
        "MP_SU/MN_SU (startup), R1/R2 set the PTAT ratio. LDO: error-amp "
        "transistors M1/M3/M5, large PMOS pass device 'pass' (multiplicity "
        "M_pass), feedback RFB/CFB, load cap CL, bias Vb.",
    ),
    "sar": (
        "sar3block_sky130.yaml", 3,
        "SAR ADC, 3 sub-blocks. refgen: self-biased reference wp_ref_mirr / "
        "wn_ref_in (decoupled by c_ref). CDAC: binary-weighted caps c_unit / "
        "c_msb with bottom-plate switches wn_sw / wp_sw. comparator: preamp "
        "wp_pre_pre / wn_pre_diff (input pair) / wn_pre_tail (tail) / wp_pre_load "
        "(load) + dynamic latch wn_latch.",
    ),
    "ctdsm": (
        "ctdsm_sky130.yaml", 4,
        "Continuous-time delta-sigma modulator, 4 sub-blocks. Gm: 5T OTA with "
        "input pair wn_gm_in (length l_gm_in), active load wp_gm_load, tail "
        "wn_gm_tail. integrator: 5T OTA wn_int_in / wp_int_load + active-RC r_int "
        "/ c_int. quantizer: StrongARM comparator wn_q_diff (input pair) / "
        "wn_q_tail (tail) / wp_q_load (load). DAC: current-steering unit cell "
        "wn_dac_unit / wn_dac_sw.",
    ),
    "pll": (
        "pll5block_sky130.yaml", 5,
        "Charge-pump PLL, 5 sub-blocks. PFD: w_pfd_n / w_pfd_out. CP: self-biased "
        "charge pump w_cp_mirr (mirror) / w_cp_sw (switch) / w_cp_bias (bias). "
        "VCO: current-starved 3-stage ring w_vco_inv / w_vco_out / w_vco_starve. "
        "divider: TSPC w_fd_p / w_fd_n. loop filter: passive RC lf_r1 / lf_c1 / "
        "lf_c2.",
    ),
    "bgr_ldo_sar": (
        "bgr_ldo_sar_sky130.yaml", 5,
        "Power-and-conversion chain, 5 sub-blocks (BGR -> LDO -> SAR slice), "
        "Sky130. The LDO output vreg (~1.1 V) is the SAR slice's ONLY supply "
        "and the source of its conversion reference vref (regenerated from "
        "vreg). BGR: core MP_CORE/MN_CORE, startup MP_SU/MN_SU (incl. NEW "
        "W_MN_SU / M_MP_SU), R1/R2 PTAT ratio. LDO: error amp M1/M3/M5, pass "
        "device (M_pass), RFB/CFB/CL, bias Vb. refgen: wp_ref_mirr / wn_ref_in "
        "/ c_ref (+ NEW lengths l_ref_p / l_ref_n). CDAC: c_unit / c_msb + "
        "switches wn_sw / wp_sw (+ NEW l_sw_n / l_sw_p). comparator: preamp + "
        "latch + buffers (5 inherited widths + 12 NEW geometry DOFs).",
    ),
    "afe_chain": (
        "afe_chain_sky130.yaml", 5,
        "Sensor-readout analog-front-end (AFE) signal chain, 5 sub-blocks "
        "(LNA -> PGA1 -> PGA2 -> FILTER -> comparator/slicer), Sky130 1.8 V, "
        "feed-forward. Each amp stage is a capacitively-coupled self-biased "
        "inverter (PMOS wp/lp, NMOS wn/ln, multiplicities mp/mn, feedback "
        "resistor rf, input coupling cap cc). LNA: low-noise input stage. "
        "PGA1/PGA2: programmable-gain stages. FILTER: inverter gain + active-RC "
        "low-pass (rlpf/clpf) setting the band edge. COMPARATOR: StrongARM "
        "slicer (load wp_load_c, input pair wn_diff_c, tail wn_tail_c, lengths "
        "l_diff_c/l_load_c, multiplicity m_diff_c) driven by a capacitive "
        "divider (cc_comp) from the chain output.",
    ),
    "csdac": (
        "csdac_sky130.yaml", 1,
        "8-bit binary-weighted cascoded current-steering DAC, Sky130 1.8 V, "
        "single sized block. Eight binary-weighted NMOS current cells (unit "
        "device replicated m=1,2,...,128), each cascoded (cascode gate bias "
        "vcasc) and steered onto a shared output node pulled up through r_load; "
        "a diode-connected mirror (w_bias) with reference resistor r_ref sets "
        "the unit current. Sized knobs: current-source w_cs/l_cs, cascode "
        "w_cas/l_cas, switch w_sw/l_sw, mirror w_bias, r_ref, r_load, vcasc. "
        "Static-linearity specs (INL/DNL) are set by the current-cell output "
        "resistance in TT.",
    ),
    "rr2dac": (
        "rr2dac_sky130.yaml", 1,
        "6-bit voltage-mode R-2R ladder DAC, Sky130 1.8 V, single sized block. "
        "Six CMOS bit-driver inverters pull the bottom of a 2R rung to vdd "
        "(bit=1) or gnd (bit=0); a series-R/shunt-2R ladder (r_ser) does the "
        "binary weighting; the output drives a FIXED load r_load. Sized knobs: "
        "ladder r_ser, MSB-group driver widths w_swp_m/w_swn_m, LSB-group "
        "widths w_swp_l/w_swn_l, shared driver length l_sw. Static-linearity "
        "specs (INL/DNL) are set by the code-dependent CMOS driver on-resistance "
        "in TT.",
    ),
    "betaref": (
        "betaref_sky130.yaml", 1,
        "Self-biased beta-multiplier (constant-gm) MOS voltage reference, "
        "Sky130 1.8 V, single sized block. A PMOS mirror (w_p/l_p) closes a loop "
        "over an NMOS pair (w_n1 diode, w_n2 degenerated by r_s) held live by a "
        "startup resistor r_start; a third mirror leg w_p3 drives a diode-"
        "connected NMOS load (w_out/l_out) to make vref = its Vgs, decoupled by "
        "c_out. Coupled specs span DC (vref accuracy band, line sensitivity), "
        "AC (PSRR at 1 kHz), transient (cold-start settling) and power; r_start "
        "and c_out trade startup speed against line sensitivity/PSRR.",
    ),
    "refdac_big": (
        "refdac_big_sky130.yaml", 6,
        "Large composed reference + 3-channel current-steering DAC subsystem, "
        "Sky130 1.8 V, 6 sub-blocks (44 params sized jointly). betaref: "
        "beta-multiplier reference (w_n1/w_n2/l_n NMOS pair, w_p/l_p PMOS mirror, "
        "w_p3 output mirror, r_s degeneration, w_out/l_out diode load, c_out, "
        "r_start) -> vref. shared cascode-bias net: r_casc + stacked diodes "
        "w_ch/l_ch/w_cl/l_cl -> gcasc. Three DAC channels A/B/C, each an 8-bit "
        "binary-weighted cascoded current-steering array (w_cs/l_cs current "
        "source, w_cas/l_cas cascode, w_sw/l_sw switch, w_bias local mirror, "
        "r_ref sets unit current from the shared vref, r_load sets span). Shared "
        "top-rail load r_top couples the channels. The reference sets every "
        "channel's span/INL/compliance; channel span matching is a joint spec.",
    ),
    "multirail": (
        "multirail_sky130.yaml", 4,
        "Multi-rail power subsystem (sky130_cw_ip port), 4 sub-blocks. "
        "bandgap: PNP pair (N_Q2), resistor ladder L_RA/L_RB/L_RPTAT, "
        "folded-cascode amp M_AMP_*, comp cap M_CBG -> vbg ~1.2 V. bias: beta "
        "multiplier (W_MPB/L_MPB/W_MNB/L_MNB/L_RBIAS) + vbg-buffered tap "
        "ladder (W_MSRC/L_MSRC/L_RL_TOP/L_RL_MID/L_RL_BOT) + ibp mirrors "
        "M_IBP_A/M_IBP_D. rail_a: regulator to avdd 1.5 V (M_EA_A/M_MIR_A/"
        "W_PASS_A/L_PASS_A/M_PASS_A/M_CC_A/L_RFB1_A/L_RFB2_A/CL_A). rail_d: "
        "same regulator type to dvdd 1.2 V (matching *_D params).",
    ),
}


def _unit_for(param: str) -> str:
    """Infer the SI unit of a param from its name (precedence matters: loop-filter `lf_r*`/`lf_c*` start with 'l' but are R/C, not lengths)."""
    p = param
    if p.startswith(("M_", "N_", "mp_", "mn_", "m_diff")):
        return "x (integer device multiplicity)"
    if p == "Vb":
        return "V"
    if p == "RFB" or p.startswith(("r_", "lf_r", "R", "rf_", "rlpf")):
        return "ohm"
    if p in ("CFB", "CL") or p.startswith(("c_", "lf_c", "C", "cc_", "clpf")):
        return "F"
    if p.startswith(("W_", "L_", "w_", "l_", "wp", "wn", "lp_", "ln_")):
        return "um"
    return ""


def load_circuit(key: str) -> Dict:
    """Return {key, name, n_blocks, topology, pdk, params, target_specs, units}."""
    fname, n, topo = CIRCUITS[key]
    with open(YAML_DIR / fname) as f:
        y = yaml.load(f, Loader=yaml.UnsafeLoader)
    params: Dict[str, Tuple[float, float]] = {
        k: (float(v[0]), float(v[1])) for k, v in y["params"].items()
    }
    specs: Dict[str, Tuple[float, float]] = {
        k: (float(v[0]), float(v[1])) for k, v in y["target_specs"].items()
    }
    units = {k: _unit_for(k) for k in params}
    return {
        "key": key, "name": fname.replace(".yaml", ""), "n_blocks": n,
        "topology": topo, "pdk": "Sky130 1.8 V",
        "params": params, "target_specs": specs, "units": units,
    }
