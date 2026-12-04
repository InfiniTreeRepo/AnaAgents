"""AI agent team for hierarchical analog bound proposal (zero-shot, no training)."""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]

MODEL = os.environ.get("ANAAGENTS_LLM_MODEL", "opus")

BLOCKS = {
    "bgr_ldo": {
        "bandgap": {
            "params": ["W_MP_CORE", "L_MP_CORE", "W_MN_CORE", "L_MN_CORE", "W_MP_SU",
                       "L_MP_SU", "L_MN_SU", "L_R1", "L_R2", "M_MP_CORE", "M_MN_CORE"],
            "role": "Bandgap reference core. Devices MP_CORE/MN_CORE (complementary core), "
                    "MP_SU/MN_SU (startup, OFF in steady state), R1/R2 set the PTAT ratio. "
                    "OUTPUTS Vref ~1.08 V to the LDO.",
        },
        "ldo": {
            "params": ["W_M1", "L_M1", "W_M3", "L_M3", "W_M5", "L_M5", "W_pass", "L_pass",
                       "M_pass", "Vb", "RFB", "CFB", "CL"],
            "role": "Low-dropout regulator. Error-amp transistors M1/M3/M5, large PMOS pass "
                    "device 'pass' (multiplicity M_pass), feedback RFB/CFB, load cap CL, bias "
                    "Vb. CONSUMES Vref from the bandgap; regulates Vreg ~1.1 V.",
        },
        "interfaces": [
            "bandgap.Vref (~1.08 V) is the LDO's reference input; LDO output Vreg ~1.1 V.",
            "Cascade PSRR @1kHz is BANDGAP-dominated: the BGR's DC line-reg propagates into "
            "the LDO reference, so a perfect LDO alone cannot fix cascade PSRR.",
            "Startup time depends on both blocks (BGR settling + LDO loop).",
        ],
    },
    "sar": {
        "refgen": {
            "params": ["wp_ref_mirr", "wn_ref_in", "c_ref"],
            "role": "Self-biased reference generator. Devices ref_mirr (PMOS mirror), ref_in "
                    "(NMOS), decoupled by c_ref. OUTPUTS vref ~0.71 V.",
        },
        "cdac": {
            "params": ["c_unit", "c_msb", "wn_sw", "wp_sw"],
            "role": "Binary-weighted capacitor DAC (c_unit, c_msb) with transmission-gate "
                    "bottom-plate switches (sw). CONSUMES vref; OUTPUTS a residue step onto "
                    "the comparator input.",
        },
        "comparator": {
            "params": ["wp_pre_pre", "wn_pre_diff", "wn_pre_tail", "wp_pre_load", "wn_latch"],
            "role": "Preamp (pre_diff input pair, pre_tail tail, pre_load load) + dynamic "
                    "latch (latch). CONSUMES the CDAC residue + vref; decides the bit.",
        },
        "interfaces": [
            "refgen.vref (~0.71 V) feeds BOTH the CDAC common-mode and the comparator.",
            "CDAC residue step must exceed the comparator input-referred offset/noise to "
            "resolve the bit (decision margin).",
            "Comparator speed (t_decision) and CDAC settle (t_settle) trade against power.",
        ],
    },
    "ctdsm": {
        "gm": {
            "params": ["wn_gm_in", "l_gm_in", "wp_gm_load", "wn_gm_tail"],
            "role": "Front-end 5T transconductor (input pair gm_in with channel length "
                    "l_gm_in, active load gm_load, tail gm_tail). Sets the loop's front-end "
                    "gain. OUTPUTS to the integrator.",
        },
        "integrator": {
            "params": ["wn_int_in", "wp_int_load", "r_int", "c_int"],
            "role": "Active-RC integrator: a 2nd 5T OTA (int_in, int_load) + R/C (r_int, "
                    "c_int) = the loop filter. CONSUMES the gm output; integrates the error.",
        },
        "quantizer": {
            "params": ["wn_q_diff", "wn_q_tail", "wp_q_load"],
            "role": "StrongARM 1-bit quantizer (input pair q_diff, tail q_tail, load q_load). "
                    "CONSUMES the integrator output; decides the bit (speed vs margin).",
        },
        "dac": {
            "params": ["wn_dac_unit", "wn_dac_sw"],
            "role": "Current-steering 1-bit feedback DAC unit cell (dac_unit, dac_sw). "
                    "FEEDS BACK the bit to the integrator summing node, closing the loop.",
        },
        "interfaces": [
            "Signal chain: gm -> integrator -> quantizer -> DAC -> back to integrator input.",
            "Loop-gain budget is shared by gm + integrator; DAC feedback step must match the "
            "integrator's input scale (dac_step).",
            "Quantizer decision delay vs total power is a cross-block trade.",
        ],
    },
    "pll": {
        "pfd": {
            "params": ["w_pfd_n", "w_pfd_out"],
            "role": "Phase-frequency detector. OUTPUTS UP/DN pulses to the charge pump.",
        },
        "cp": {
            "params": ["w_cp_mirr", "w_cp_sw", "w_cp_bias"],
            "role": "Self-biased charge pump (mirror, switch, bias). CONSUMES PFD UP/DN; "
                    "drives current Icp into the loop filter. Icp sets loop bandwidth.",
        },
        "vco": {
            "params": ["w_vco_inv", "w_vco_out", "w_vco_starve"],
            "role": "Current-starved 3-stage ring VCO (inv, out, starve). CONSUMES the loop-"
                    "filter control voltage; OUTPUTS the oscillation (freq, amplitude).",
        },
        "divider": {
            "params": ["w_fd_p", "w_fd_n"],
            "role": "TSPC divide-by stages (fd_p, fd_n). Divides the VCO output back to the "
                    "PFD reference comparison.",
        },
        "loop_filter": {
            "params": ["lf_r1", "lf_c1", "lf_c2"],
            "role": "2nd-order passive RC loop filter (r1, c1, c2) between CP and VCO control. "
                    "Sets loop stability (phase margin) with Icp and VCO gain.",
        },
        "interfaces": [
            "Closed loop: PFD -> CP -> loop_filter -> VCO control -> divider -> PFD.",
            "Loop stability couples CP current Icp, loop-filter R/C, and VCO gain Kvco "
            "(no single block owns phase margin).",
            "VCO amplitude and PFD/CP phase imbalance are cross-block.",
        ],
    },
    "bgr_ldo_sar": {
        "bandgap": {
            "params": ["W_MP_CORE", "L_MP_CORE", "W_MN_CORE", "L_MN_CORE", "W_MP_SU",
                       "L_MP_SU", "L_MN_SU", "L_R1", "L_R2", "M_MP_CORE", "M_MN_CORE",
                       "W_MN_SU", "M_MP_SU"],
            "role": "Bandgap reference core. Devices MP_CORE/MN_CORE (complementary core), "
                    "MP_SU/MN_SU (startup, OFF in steady state; width W_MN_SU and injector "
                    "multiplicity M_MP_SU are sizable), R1/R2 set the PTAT ratio. "
                    "OUTPUTS Vref ~1.08 V to the LDO.",
        },
        "ldo": {
            "params": ["W_M1", "L_M1", "W_M3", "L_M3", "W_M5", "L_M5", "W_pass", "L_pass",
                       "M_pass", "Vb", "RFB", "CFB", "CL"],
            "role": "Low-dropout regulator. Error-amp transistors M1/M3/M5, large PMOS pass "
                    "device 'pass' (multiplicity M_pass), feedback RFB/CFB, load cap CL, bias "
                    "Vb. CONSUMES Vref from the bandgap; regulates Vreg ~1.1 V, which is the "
                    "SAR slice's ONLY supply rail.",
        },
        "refgen": {
            "params": ["wp_ref_mirr", "wn_ref_in", "c_ref", "l_ref_p", "l_ref_n"],
            "role": "Self-biased reference generator POWERED FROM Vreg. Devices ref_mirr "
                    "(PMOS diode, length l_ref_p), ref_in (NMOS diode, length l_ref_n), "
                    "decoupled by c_ref. OUTPUTS vref ~0.5*Vreg to CDAC + comparator.",
        },
        "cdac": {
            "params": ["c_unit", "c_msb", "wn_sw", "wp_sw", "l_sw_n", "l_sw_p"],
            "role": "Binary-weighted capacitor DAC (c_unit, c_msb) with transmission-gate "
                    "bottom-plate switches (widths wn_sw/wp_sw, lengths l_sw_n/l_sw_p), "
                    "rails wired to Vreg. CONSUMES vref; OUTPUTS the residue step onto the "
                    "comparator input.",
        },
        "comparator": {
            "params": ["wp_pre_pre", "wn_pre_diff", "wn_pre_tail", "wp_pre_load", "wn_latch",
                       "wp_pre_xc", "l_pre_pre", "l_pre_diff", "l_pre_tail", "l_pre_load",
                       "wn_pre_nlatch", "wp_latch", "l_latch", "wp_buf1", "wn_buf1",
                       "wp_buf2", "wn_buf2"],
            "role": "Preamp (pre_diff input pair, pre_tail tail, pre_load load, pre_pre "
                    "precharge, pre_xc cross-coupled pair, pre_nlatch NMOS latch legs; all "
                    "lengths sizable) + NOR latch (wp_latch/wn_latch, l_latch) + output "
                    "buffers (wp_buf1/2, wn_buf1/2), ALL powered from Vreg ~1.1 V (not "
                    "1.8 V). CONSUMES the CDAC residue + vref; decides the bit.",
        },
        "interfaces": [
            "LDO output Vreg (~1.1 V) is the SAR slice's ONLY supply: refgen, CDAC "
            "switches, preamp, buffers and NOR latch all draw from Vreg, so SAR "
            "conversion activity genuinely loads the LDO (vreg_sar_dev).",
            "The SAR reference vref is REGENERATED from Vreg by the refgen divider "
            "(vref ~0.5*Vreg): both the SAR supply AND its threshold track the "
            "regulated rail.",
            "Chain PSRR @1kHz and line regulation are BANDGAP-dominated (BGR line "
            "sensitivity propagates through the LDO reference input).",
            "Comparator speed is rail-limited: at Vreg ~1.1 V the decision is ~50x "
            "slower than at an ideal 1.8 V rail; regulating Vreg low costs "
            "t_decision and vmargin.",
            "Startup time is additive: BGR settle + LDO loop; the SAR is inert "
            "until Vreg is up.",
        ],
    },
    "multirail": {
        "bandgap": {
            "params": ["W_BGP", "L_BGP", "M_BGP", "N_Q2", "L_RA", "L_RB", "L_RPTAT",
                       "M_AMP_IN", "M_AMP_TAIL", "M_AMP_OUT", "M_CBG"],
            "role": "Bandgap (PNP 1:N_Q2 pair, ladder resistors L_RA/L_RB, PTAT resistor "
                    "L_RPTAT, folded-cascode amp M_AMP_*, compensation cap multiplicity "
                    "M_CBG). OUTPUTS vbg ~1.20 V, the reference for BOTH rails via the "
                    "bias ladder.",
        },
        "bias": {
            "params": ["W_MPB", "L_MPB", "W_MNB", "L_MNB", "L_RBIAS",
                       "W_MSRC", "L_MSRC", "L_RL_TOP", "L_RL_MID", "L_RL_BOT",
                       "M_IBP_A", "M_IBP_D"],
            "role": "Bias block = beta-multiplier master current reference (MPB/MNB/RBIAS) "
                    "+ vbg-buffered tap ladder (MSRC source pfet, ladder segments "
                    "RL_TOP/RL_MID/RL_BOT setting taps vb_a ~0.75 V and vb_d ~0.60 V) + "
                    "error-amp bias mirrors M_IBP_A/M_IBP_D. CONSUMES vbg; OUTPUTS the "
                    "two rail references and both regulator bias currents.",
        },
        "rail_a": {
            "params": ["M_EA_A", "M_MIR_A", "W_PASS_A", "L_PASS_A", "M_PASS_A",
                       "M_CC_A", "L_RFB1_A", "L_RFB2_A", "CL_A"],
            "role": "Analog rail regulator: nfet diff pair (M_EA_A), pfet mirror "
                    "(M_MIR_A), pass array (W/L/M_PASS_A), Miller cap M_CC_A, internal "
                    "divider L_RFB1_A/L_RFB2_A, load cap CL_A. CONSUMES vb_a + ibp_a; "
                    "regulates avdd = 1.5 V (= 2 x vb_a with equal divider legs).",
        },
        "rail_d": {
            "params": ["M_EA_D", "M_MIR_D", "W_PASS_D", "L_PASS_D", "M_PASS_D",
                       "M_CC_D", "L_RFB1_D", "L_RFB2_D", "CL_D"],
            "role": "Digital rail regulator, same topology as rail_a with independent "
                    "sizing. CONSUMES vb_d + ibp_d; regulates dvdd = 1.2 V "
                    "(= 2 x vb_d with equal divider legs).",
        },
        "interfaces": [
            "vbg (~1.20 V) from the bandgap is buffered onto the bias tap ladder; "
            "BOTH rail references vb_a/vb_d derive from it, so bandgap error and "
            "supply noise propagate into BOTH rails (PSRR is a chain property).",
            "Rail output accuracy = ladder tap accuracy x divider ratio: vout_a "
            "= vb_a*(1+RFB2_A/RFB1_A), vout_d = vb_d*(1+RFB2_D/RFB1_D); retuning "
            "the ladder (bias) and the dividers (rails) must be coordinated.",
            "The system startup spec is the SLOWER rail's settling; total power "
            "pavg is the SUM of all four blocks (incl. the fixed 2x50uA min-load "
            "floor of 0.18 mW).",
        ],
    },
    "afe_chain": {
        "lna": {
            "params": ["wp_lna", "lp_lna", "wn_lna", "ln_lna", "mp_lna",
                       "mn_lna", "rf_lna", "cc_lna"],
            "role": "Low-noise input amplifier = capacitively-coupled self-biased "
                    "CMOS inverter (PMOS wp_lna/lp_lna, NMOS wn_lna/ln_lna, "
                    "multiplicities mp_lna/mn_lna, feedback resistor rf_lna sets "
                    "the self-bias, input coupling cap cc_lna). First stage sets "
                    "the chain's input-referred noise (Friis). OUTPUTS to PGA1.",
        },
        "pga1": {
            "params": ["wp_pga1", "lp_pga1", "wn_pga1", "ln_pga1", "mp_pga1",
                       "mn_pga1", "rf_pga1", "cc_pga1"],
            "role": "First programmable-gain inverter amp (same self-biased "
                    "topology). CONSUMES the LNA output (AC-coupled via cc_pga1); "
                    "contributes to total gain. OUTPUTS to PGA2.",
        },
        "pga2": {
            "params": ["wp_pga2", "lp_pga2", "wn_pga2", "ln_pga2", "mp_pga2",
                       "mn_pga2", "rf_pga2", "cc_pga2"],
            "role": "Second gain inverter amp. CONSUMES PGA1 output; contributes "
                    "to total gain and owns the large-signal output swing "
                    "(clipping proxy). OUTPUTS to the FILTER.",
        },
        "filt": {
            "params": ["wp_filt", "lp_filt", "wn_filt", "ln_filt", "mp_filt",
                       "mn_filt", "rf_filt", "cc_filt", "rlpf", "clpf"],
            "role": "Anti-alias FILTER = inverter gain stage + 1st-order active-RC "
                    "low-pass (series rlpf, shunt clpf). Sets the chain band edge: "
                    "its -3 dB is the binding (weakest-link) chain bandwidth and "
                    "its rolloff is the stopband attenuation. OUTPUTS to the "
                    "comparator.",
        },
        "comp": {
            "params": ["wp_load_c", "wn_diff_c", "wn_tail_c", "l_diff_c",
                       "l_load_c", "m_diff_c", "rf_comp", "cc_comp"],
            "role": "StrongARM comparator/slicer (precharge+regen PMOS wp_load_c, "
                    "input pair wn_diff_c/l_diff_c/m_diff_c, tail wn_tail_c). "
                    "Its input is a capacitive divider (cc_comp) from the chain "
                    "output that bounds the overdrive so the slicer stays in "
                    "range. Owns decision time and regeneration margin.",
        },
        "interfaces": [
            "Feed-forward only: each stage's output AC-couples into the next "
            "stage's input coupling cap; each stage self-biases its OWN operating "
            "point (feedback resistor), so the previous stage's DC level is "
            "blocked and every stage GAIN is a local, block-measurable quantity.",
            "Total chain gain is the SUM of the four amp-stage gains (dB); chain "
            "bandwidth is the weakest-link over the stages (the FILTER, slowest "
            "by design, is binding), and interstage loading lowers it slightly.",
            "The chain is driven to saturation for the slicer; the comparator "
            "cap-divider keeps its overdrive bounded and gain-independent once "
            "the chain saturates.",
            "End-to-end settling is a whole-chain (composed-only) property from "
            "all the stage poles + interstage loading; no single stage owns it.",
        ],
    },
    "refdac_big": {
        "reference": {
            "params": ["w_n1", "w_n2", "l_n", "w_p", "l_p", "w_p3", "r_s",
                       "w_out", "l_out", "c_out", "r_start"],
            "role": "Self-biased beta-multiplier (constant-gm) MOS voltage "
                    "reference. NMOS pair MN1/MN2 (widths w_n1/w_n2, K=w_n2/w_n1) "
                    "share length l_n; PMOS mirror MP1/MP2 (w_p/l_p); output "
                    "mirror leg MP3 (w_p3) copies the branch current into a "
                    "diode NMOS MNout (w_out/l_out) to set vref; source "
                    "degeneration r_s sets the branch current, startup resistor "
                    "r_start kicks the loop live, c_out decouples vref. OUTPUTS "
                    "vref ~0.72 V, the SHARED reference for all three DAC "
                    "channels. Owns the reference band (vref), line "
                    "sensitivity, PSRR@1kHz and cold-start settling.",
        },
        "channel_a": {
            "params": ["w_csA", "l_csA", "w_casA", "l_casA", "w_swA", "l_swA",
                       "w_biasA", "r_refA", "r_loadA"],
            "role": "8-bit binary-weighted cascoded current-steering DAC "
                    "channel A. Unit current source (w_csA/l_csA, long l_csA "
                    "for output resistance), cascode (w_casA/l_casA), steering "
                    "switch (w_swA/l_swA), local bias mirror w_biasA fed from "
                    "the SHARED vref through r_refA (sets the unit current "
                    "I_unit=(vref-Vgs)/r_refA), load r_loadA to the shared top "
                    "rail (sets full-scale span). CONSUMES vref + the shared "
                    "cascode gate gcasc; OUTPUTS an 8-bit staircase. Must meet "
                    "INL/DNL/span/compliance on its own.",
        },
        "channel_b": {
            "params": ["w_csB", "l_csB", "w_casB", "l_casB", "w_swB", "l_swB",
                       "w_biasB", "r_refB", "r_loadB"],
            "role": "8-bit binary-weighted cascoded current-steering DAC "
                    "channel B, same topology as channel A with independent "
                    "sizing (w_csB/l_csB current source, w_casB/l_casB cascode, "
                    "w_swB/l_swB switch, w_biasB/r_refB local mirror off the "
                    "shared vref, r_loadB to the shared top rail). Its "
                    "full-scale span must MATCH channels A and C.",
        },
        "channel_c": {
            "params": ["w_csC", "l_csC", "w_casC", "l_casC", "w_swC", "l_swC",
                       "w_biasC", "r_refC", "r_loadC"],
            "role": "8-bit binary-weighted cascoded current-steering DAC "
                    "channel C, same topology as channels A/B with independent "
                    "sizing (w_csC/l_csC current source, w_casC/l_casC cascode, "
                    "w_swC/l_swC switch, w_biasC/r_refC local mirror off the "
                    "shared vref, r_loadC to the shared top rail). Its "
                    "full-scale span must MATCH channels A and B.",
        },
        "interfaces": [
            "The betaref output vref (~0.72 V) is SHARED by all three channels: "
            "each channel's unit current I_unit=(vref-Vgs_bias)/r_refX, so the "
            "reference LEVEL sets every channel's full-scale span and, through "
            "headroom, its INL/compliance (one reference error moves all three "
            "channels together).",
            "A shared cascode-bias net (r_casc/w_ch/l_ch/w_cl/l_cl, NOT owned by "
            "any single block) makes the cascode gate gcasc every channel's "
            "cascode device uses; a shared top-rail load (r_top) couples the "
            "channels through the common supply IR drop. Both are tuned only on "
            "the composed deck (stage-2).",
            "Channel-to-channel full-scale span MATCH is a joint spec: the three "
            "channels' (w_cs,l_cs,w_bias,r_ref,r_load) must be coordinated so "
            "the spans agree; total supply power is the SUM of the reference and "
            "the three channels.",
        ],
    },
}


ARTIFACT_SCHEMA = """{
  "bounds": { "<param>": {"lo": <float>, "hi": <float>} },
  "operating_assumptions": { "<device>": {"region":"saturation|triode|subthreshold|cutoff",
     "Vdsat_V":<V>, "gm_over_Id":<1/V>, "target_Id_A":<A>, "role":"input_pair|current_mirror|tail|cascode|load|pass_device|switch|bias"} },
  "rationale": ["<basis>","<tradeoff>","<risk>"], "confidence": <0..1> }"""
