import numpy as np
import os
import scipy.interpolate as interp
import scipy.optimize as sciopt
import yaml
import importlib
import time
import math
import pdb

from eval_engines.ngspice.ngspice_wrapper_parallel import NgSpiceWrapper

def ldo_dc(output_path, file_name):
        try:
            dc_fname = os.path.join(output_path, file_name)
            LDO_testbench_dc = open(dc_fname, 'r')
            lines_dc = LDO_testbench_dc.readlines()
            Vin_dc = []                    
            Vout_dc = []
            for line in lines_dc:
                Vdc = line.split(' ')
                Vdc = [i for i in Vdc if i != '']
                Vin_dc.append(float(Vdc[0]))
                Vout_dc.append(float(Vdc[1]))             
            return Vin_dc, Vout_dc
        except:
            # AnaAgents fix: a failed/timed-out DC sim leaves ldo_tb_dc.txt missing or
            # malformed. The upstream code dropped into pdb.set_trace() here, which
            # hangs forever under non-interactive batch eval (no tty), wedging the
            # whole run. Return a dead-LDO sentinel (Vout=0 -> large dropout) so the
            # design scores as a hard spec failure and eval continues.
            print("Simulation errors, no .OP simulation results.")
            return [0.0] * 1000, [0.0] * 1000
def ldo_tran(output_path, file_name):
        # Transient analysis result parser
        try:
            tran_fname = os.path.join(output_path,file_name)
            ldo_tb_tran = open(tran_fname, 'r')
            lines_tran = ldo_tb_tran.readlines()
            time = []
            Vout_tran = []
            for line in lines_tran:
                line = line.split(' ')
                line = [i for i in line if i != '']
                time.append(float(line[0]))
                Vout_tran.append(float(line[1])) 
            
            return time, Vout_tran
        except:
                print("Simulation errors, no .TRAN simulation results.")

def ldo_ac(output_path, file_name):
        try:
            ac_fname = os.path.join(output_path, file_name)
            LDO_testbench_ac = open(ac_fname, 'r')  
            lines_ac = LDO_testbench_ac.readlines()   
            freq = []
            Vout_mag = []
            Vout_ph = []
            for line in lines_ac:
                Vac = line.split(' ')
                Vac = [i for i in Vac if i != '']
                freq.append(float(Vac[0]))
                Vout_mag.append(float(Vac[1]))
                Vout_ph.append(float(Vac[3]))
            return freq, Vout_mag, Vout_ph             
        except:
            print("Simulation errors, no .AC simulation results.")
            
def ldo_lr_power_vos(output_path, file_name):
    try:
        LR_Power_vos_fname = os.path.join(output_path, file_name)
        LDO_testbench_LR_Power_vos = open(LR_Power_vos_fname, 'r')
        lines_dc = LDO_testbench_LR_Power_vos.readlines()
        IL = []                    
        LDR = []
        Power_maxload = []
        Power_minload = []
        vos_maxload = []
        vos_minload = []
        for line in lines_dc:
            Vdc = line.split(' ')
            Vdc = [i for i in Vdc if i != '']
            IL.append(float(Vdc[0]))
            LDR.append(float(Vdc[1])) 
            Power_maxload.append(float(Vdc[3])) 
            Power_minload.append(float(Vdc[5])) 
            vos_maxload.append(float(Vdc[7]))
            vos_minload.append(float(Vdc[9]))    

        return IL, LDR, Power_maxload, Power_minload, vos_maxload, vos_minload
    except:
        print("Simulation errors, no .OP simulation results.")

def extract_tran_data(path):
    # time_points = []
    # raw_data = []
    vin_data = []
    vout_data = []
    time_data = []

    raw_tran_data =  np.genfromtxt(path, skip_header=1)
    time_data = raw_tran_data[:, 0]
    vin_data = raw_tran_data[:, 1]
    vout_data = raw_tran_data[:, 3]
    return time_data, vin_data, vout_data

def analyze_amplifier_performance(vinp, vout, time, d0):
    vinp = np.array(vinp)  # Convert list to NumPy array
    vout = np.array(vout)
    time = np.array(time)

    # Function to extract step parameters from input signal
    def get_step_parameters(vinp, time):
        dv = np.diff(vinp)  # Calculate the difference between consecutive elements
        t0 = time[np.where(dv > 0)[0][0]]  # Detect rising edge time
        t1 = time[np.where(dv < 0)[0][0]]  # Detect falling edge time
        v0 = np.median(vinp[time < t0])  # Initial value before the step
        v1 = np.median(vinp[(time > t0) & (time < t1)])  # Value during the step
        return v0, v1, t0, t1

    # Extract step parameters from the input sequence
    v0, v1, t0, t1 = get_step_parameters(vinp, time)

    # Check amplifier stability before the step occurs
    pre_step_data = vout[time < t0]  # Data before the step
    delta0 = (pre_step_data - v0) / v0  # Calculate the percentage difference
    d0_settle = np.mean(np.abs(delta0))  # Calculate the average absolute difference
    stable = not np.any(np.abs(delta0) > d0)  # Check if amplifier is stable

    # Function to find the first index where the signal has settled
    def find_settling_time_index(delta, d0):
        for i in range(len(delta)):
            if np.all(np.abs(delta[i:]) < d0):  # Check if all subsequent values are within the threshold
                return i
        return None

    
    
    def get_slope_and_settling_time(vout, time, v0, v1, start_t, end_t, d0, mode):
        # Select data within the specified time range
        idx = (time >= start_t) & (time <= end_t)
        vout_segment = vout[idx]
        time_segment = time[idx]
    
        # Calculate the slope (Slew Rate, SR)
        target_value = v0 + (v1 - v0) / 2  # The midpoint between v0 and v1
        idx_target = np.where(vout_segment >= target_value)[0][0] if np.any(vout_segment >= target_value) else None
    
        # Calculate settling time
        if mode == 'positive':
            delta = (vout_segment - v1) / v1  # Calculate the percentage deviation for the positive step
        else:
            delta = (vout_segment - v0) / v0  # Calculate the percentage deviation for the negative step
    
        # Find the first index where the signal settles (all subsequent deltas are below the threshold d0)
        idx_settle = find_settling_time_index(delta, d0)
        if idx_settle is None:
            settling_time = np.nan  # If the signal does not settle, return NaN
            d_settle = np.mean(np.abs(delta))  # Calculate the mean deviation
        else:
            settling_time = time_segment[idx_settle] - start_t  # Calculate the settling time
            d_settle = np.mean(np.abs(delta[idx_settle:]))  # Calculate the mean deviation after settling
        
        SR=0.0
        return SR, settling_time, d_settle

    
    
    # Calculate the slope and settling time for the rising edge
    SR_p, settling_time_p, d1_settle = get_slope_and_settling_time(vout, time, v0, v1, t0, t1, d0, 'positive')

    # Calculate the slope and settling time for the falling edge
    SR_n, settling_time_n, d2_settle = get_slope_and_settling_time(vout, time, v0, v1, t1, np.max(time), d0, 'negative')

    # Return all calculated metrics including stability, slope, and settling times for both edges
    return d0_settle, d1_settle, d2_settle, stable, SR_p, settling_time_p, SR_n, settling_time_n



class CircuitClass(NgSpiceWrapper):
    def __init__(self, yaml_path, path, num_process=None, root_dir=None, design_netlists=None):
        super().__init__(yaml_path, path, num_process, root_dir, design_netlists)
        yaml_name = yaml_path.split('/')[-1].split('.')[0]
        self.comparator = True if 'comparator' in yaml_name else False
        # L1 BGR sub-block, silicon-vlsi self-biased CM topology
        # (BGR_DESIGN_SKY130nm).  Dedicated discriminator added separately from
        # `self.bgr` (the prior avsdbgp branch) so we avoid substring-dispatch
        # collisions with future YAMLs like `ldo_bgr_cascade_*`.  The bgr_sv
        # branch uses the SAME meas.csv (idx,val) wrdata format and the SAME
        # rescaling as the bgr branch, but is kept separately documented so
        # the two upstreams can evolve independently.
        self.bgr_sv = True if 'bgr_silicon_vlsi' in yaml_name else False
        # L1 multi-block benchmark: silicon-vlsi BGR driving the existing
        # PPAAS LDO.  Detected BEFORE the `self.ldo` substring check below
        # because the cascade YAML name ('bgr_ldo_cascade_*') contains the
        # 'ldo' substring; we want the cascade meas.csv parser, not the
        # LDO ldo_tb_*.txt parser.  Also kept distinct from `self.bgr_sv`
        # so the cascade and BGR-only block tests can evolve independently.
        self.bgr_ldo_cascade = True if 'bgr_ldo_cascade' in yaml_name else False
        # `bgr` check must precede the `ldo` substring check because the L1
        # cascade YAML ('bgr_ldo_cascade...') contains both substrings; we
        # want the BGR-style meas.csv parser, not the LDO ldo_tb_*.txt parser.
        # N=5 power-and-conversion chain: BGR -> LDO -> SAR slice (refgen +
        # CDAC + comparator), the SAR powered from the regulated rail vreg.
        # Detected by the 'bgr_ldo_sar' substring; the YAML name
        # ('bgr_ldo_sar_sky130') contains 'bgr' and 'ldo' but NOT
        # 'bgr_ldo_cascade' / 'sar3block' / 'sar_cascade', so the only extra
        # exclusions needed are in the bgr/ldo substring checks below.
        # Selects the 11-metric meas.csv parser (same wrdata (idx,val)
        # packing as sar3block; only the first row is read).
        self.bgr_ldo_sar = True if 'bgr_ldo_sar' in yaml_name else False
        self.bgr = (True if 'bgr' in yaml_name else False) and not (self.bgr_sv or self.bgr_ldo_cascade or self.bgr_ldo_sar)
        self.ldo = (True if 'ldo' in yaml_name else False) and not (self.bgr or self.bgr_sv or self.bgr_ldo_cascade or self.bgr_ldo_sar)
        # iic-jku SAR-ADC1 preamp + dynamic-latch cascade (single meas.csv row).
        # Detected BEFORE sar_cascade-style 4-metric parse: the N=3 composed
        # benchmark YAML name ('sar3block_*') would otherwise NOT match the
        # 'sar_cascade' substring, so dispatch is unambiguous; this flag selects
        # the 6-metric parser below.
        self.sar3block = True if 'sar3block' in yaml_name else False
        self.sar_cascade = (True if 'sar_cascade' in yaml_name else False) and not self.sar3block
        # N=4 CT delta-sigma modulator sub-block cascade (Gm + integrator +
        # quantizer + feedback DAC).  Detected by 'ctdsm' substring; selects the
        # 6-metric parser below (same wrdata (idx,val) packing as sar3block).
        self.ctdsm = True if 'ctdsm' in yaml_name else False
        # N=5 charge-pump PLL sub-block composed deck (PFD + CP + VCO + divider
        # + loop filter).  Detected by 'pll5block' substring; selects the
        # 5-metric parser below (same wrdata (idx,val) packing as sar3block).
        self.pll5block = True if 'pll5block' in yaml_name else False
        # N=4 multi-rail power subsystem (sky130_cw_ip port): bias master +
        # bandgap + bias distribution + two regulator rails (avdd 1.5 V,
        # dvdd 1.2 V).  Detected by 'multirail' substring ('multirail_sky130'
        # contains none of the other dispatch substrings); selects the
        # 9-metric parser below (same wrdata (idx,val) packing as sar3block).
        self.multirail = True if 'multirail' in yaml_name else False
        # N=5 sensor-readout AFE signal chain (LNA + PGA1 + PGA2 + FILTER +
        # comparator).  Detected by 'afe_chain' substring ('afe_chain_sky130'
        # contains none of the other dispatch substrings); selects the
        # 9-metric parser below (same wrdata (idx,val) packing as sar3block).
        self.afe_chain = True if 'afe_chain' in yaml_name else False
        # N=1 tight-precision data-converter benchmark: 8-bit binary-weighted
        # cascoded current-steering DAC.  Detected by 'csdac' substring
        # ('csdac_sky130' contains none of the other dispatch substrings);
        # selects the DAC static-linearity parser below, which reads a 256-code
        # (V,I) sweep from meas.csv and computes INL/DNL/span/compliance/power
        # in numpy.
        self.csdac = True if 'csdac' in yaml_name else False
        # N=1 tight-precision data-converter benchmark: 6-bit voltage-mode R-2R
        # ladder DAC.  Detected by 'rr2dac' substring ('rr2dac_sky130' contains
        # none of the other dispatch substrings); selects the same static-
        # linearity numpy parser as csdac but on the increasing R-2R staircase.
        self.rr2dac = True if 'rr2dac' in yaml_name else False
        # N=1 tight-precision REFERENCE benchmark: self-biased beta-multiplier
        # (constant-gm) voltage reference.  Detected by 'betaref' substring
        # ('betaref_sky130' contains none of the other dispatch substrings);
        # selects the multi-analysis parser below (DC line sweep + AC PSRR +
        # uic startup transient), 5 measured scalars packed as (idx,val) pairs.
        self.betaref = True if 'betaref' in yaml_name else False
        # N=6-block COMPOSED reference + multi-channel converter subsystem:
        # betaref voltage reference -> shared cascode-bias net -> three
        # current-steering DAC channels (A/B/C) -> shared top-rail load.
        # Detected by 'refdac_big' substring ('refdac_big_sky130' contains none
        # of the other dispatch substrings — not 'csdac'/'rr2dac'/'betaref').
        # Selects the composed parser below, which reads TWO output files
        # (meas.csv = 3-channel 256-code sweep, refmeas.csv = betaref scalars)
        # and computes 11 specs: per-channel worst-case INL/DNL/span/compliance,
        # channel span-match, total power, and the reference band/line/PSRR/
        # startup scalars.
        self.refdac_big = True if 'refdac_big' in yaml_name else False

    def translate_result(self, output_path):
        """
        :param output_path:
        :return
            result: dict(spec_kwds, spec_value)
        """
        
        if self.bgr_ldo_sar:
            # N=5 power-and-conversion chain: BGR -> LDO -> SAR slice.
            # meas.csv is wrdata-packed as ELEVEN (xvec, yvec) pairs; only the
            # first row is read (the AC plot replicates the scalars across its
            # scale).  Columns 1,3,5,7,9,11,13,15,17,19,21 hold:
            #   1: line_reg      (V)  |Vreg(VDD=1.98) - Vreg(VDD=1.62)|
            #   3: load_reg      (V)  |Vreg(IL_min) - Vreg(IL_max)|
            #   5: psrr_1kHz     (linear) |V(vreg)/V(vdd)| at 1 kHz (VDD ac=1)
            #   7: tstartup      (s)  V(vreg) -> 0.95*Vreg_steady from 0 V
            #   9: vreg_sar_dev  (V)  max |vreg - vreg_ref| during SAR burst
            #  11: vref_dev      (V)  |vref_ss - 0.5*vreg_ref|
            #  13: dnl_residue   (V)  |residue_step - 0.5*vref_ss| (conv1)
            #  15: t_settle      (s)  bit-trial -> CDAC top plate within 1%
            #  17: t_decision    (s)  clk edge -> |bp-bn| >= 0.5*vreg_ref
            #  19: vmargin       (V)  |bp-bn| 20 ns after the conv1 clk edge
            #  21: pavg          (W)  avg |i(VDD)|*1.8 over the burst window
            meas_path = os.path.join(output_path, 'meas.csv')
            # penalty defaults (missing meas.csv / failed sim -> hard fail on
            # every spec while keeping the PPAAS reward finite)
            line_reg   = 1.0
            load_reg   = 1.0
            psrr_lin   = 1.0     # ratio 1.0 -> 0 dB (worst-case PSRR)
            tstartup   = 4.2e-3
            vreg_dev   = 1.0
            vref_dev   = 0.9
            dnl        = 0.9
            t_settle   = 30e-9
            t_decision = 30e-9
            vmargin    = 0.0
            pavg       = 1e-2
            # AnaAgents interface-injection probe (cols 23,25 = vref_ss, vreg_ref):
            # the real reference/rail the SAR blocks run at in the composed
            # circuit. NaN default -> "not available" so the caller keeps the
            # block deck's idealized value rather than injecting a garbage one.
            iface_vref = float('nan')
            iface_vreg = float('nan')
            iface_residue = float('nan')
            iface_vreftrial = float('nan')
            iface_msbstep = float('nan')
            try:
                with open(meas_path, 'r') as fh:
                    line = fh.readline().strip()
                if line:
                    toks = line.split()
                    if len(toks) >= 22:
                        line_reg   = abs(float(toks[1]))
                        load_reg   = abs(float(toks[3]))
                        psrr_lin   = abs(float(toks[5]))
                        tstartup   = float(toks[7])
                        vreg_dev   = abs(float(toks[9]))
                        vref_dev   = abs(float(toks[11]))
                        dnl        = abs(float(toks[13]))
                        t_settle   = float(toks[15])
                        t_decision = float(toks[17])
                        vmargin    = abs(float(toks[19]))
                        pavg       = abs(float(toks[21]))
                    if len(toks) >= 26:
                        iface_vref = float(toks[23])
                        iface_vreg = float(toks[25])
                    # FIX 2: the deck's wrdata line writes 16 vectors (32
                    # tokens) and this parser stopped at 25, dropping the three
                    # that describe the DOWNSTREAM boundaries:
                    #   _v_ifres  (toks 27) = tran2.actual_step
                    #                         the CDAC residue step the
                    #                         comparator actually sees
                    #   _v_ifvrt  (toks 29) = tran2.vref_trial
                    #                         the trial reference the CDAC is
                    #                         driven from (refgen -> cdac)
                    #   _v_ifmsb  (toks 31) = vmsb_post - vmsb_pre
                    #                         the MSB-decision excursion at the
                    #                         comparator input
                    # Without them `refgen->cdac` and `cdac->comparator` had no
                    # assembled observable at all, so neither boundary could
                    # carry a number and the cooperative layer was blind past
                    # `ldo->refgen` -- which is the state in which bgr_ldo_sar
                    # sat at 10/11 with `vmargin_diff_min` failing.
                    if len(toks) >= 32:
                        iface_residue = float(toks[27])
                        iface_vreftrial = float(toks[29])
                        iface_msbstep = float(toks[31])
            except Exception:
                pass
            _defaults = dict(line_reg=1.0, load_reg=1.0, psrr_lin=1.0,
                             tstartup=4.2e-3, vreg_dev=1.0, vref_dev=0.9,
                             dnl=0.9, t_settle=30e-9, t_decision=30e-9,
                             vmargin=0.0, pavg=1e-2)
            _vals = dict(line_reg=line_reg, load_reg=load_reg,
                         psrr_lin=psrr_lin, tstartup=tstartup,
                         vreg_dev=vreg_dev, vref_dev=vref_dev, dnl=dnl,
                         t_settle=t_settle, t_decision=t_decision,
                         vmargin=vmargin, pavg=pavg)
            for _k, _v in _vals.items():
                if not np.isfinite(_v):
                    _vals[_k] = _defaults[_k]
            # Clamp linear PSRR away from zero so -20*log10 stays finite.
            if _vals['psrr_lin'] < 1e-12:
                _vals['psrr_lin'] = 1e-12
            spec = dict(
                line_reg_mV_max=_vals['line_reg'] * 1e3,
                load_reg_mV_max=_vals['load_reg'] * 1e3,
                psrr_1kHz_dB_min=-20.0 * np.log10(_vals['psrr_lin']),
                tstartup_ms_max=_vals['tstartup'] * 1e3,
                vreg_sar_dev_mV_max=_vals['vreg_dev'] * 1e3,
                vref_dev_max=_vals['vref_dev'],
                dnl_residue_max=_vals['dnl'],
                t_settle_max=_vals['t_settle'],
                t_decision_max=_vals['t_decision'],
                vmargin_diff_min=_vals['vmargin'],
                pavg_max=_vals['pavg'],
            )
            # Carry the measured interface out of band (underscore keys are not
            # scored specs; the AnaAgents evaluator reads them for stage-1 injection).
            spec['_iface_vref'] = iface_vref
            spec['_iface_vreg'] = iface_vreg
            # FIX 2: the two DOWNSTREAM boundaries, inert. Left ABSENT when the
            # measurement is non-finite rather than substituted with a
            # sentinel: fidelity must be able to tell "not measured" from "the
            # local deck disagrees", and a sentinel reads as the latter.
            if np.isfinite(iface_residue):
                spec['_iface_residue'] = iface_residue
            if np.isfinite(iface_vreftrial):
                spec['_iface_vref_trial'] = iface_vreftrial
            if np.isfinite(iface_msbstep):
                spec['_iface_msb_step'] = iface_msbstep
        elif self.afe_chain:
            # N=5 sensor-readout AFE signal chain.  meas.csv is wrdata-packed as
            # NINE (xvec, yvec) pairs; only the first row is read.  Columns
            # 1,3,5,7,9,11,13,15,17 hold:
            #   1: gain_total (dB)   chain midband voltage gain
            #   3: bw_total   (Hz)   chain -3 dB bandwidth
            #   5: atten_filt (dB)   filter stopband attenuation (midband-1 MHz)
            #   7: noise_lna  (V)    input-referred integrated noise (Friis)
            #   9: swing_pga2 (V)    PGA2 large-signal output swing
            #  11: settle     (s)    end-to-end settling of the output edge
            #  13: t_decision (s)    comparator decision delay
            #  15: vmargin    (V)    comparator regeneration margin
            #  17: pavg       (W)    whole-chain quiescent supply power
            meas_path = os.path.join(output_path, 'meas.csv')
            # penalty defaults (missing meas.csv / failed sim -> worst-case on
            # every spec while keeping the PPAAS reward finite)
            gain_total = 0.0      # dB   (fails *_min)
            bw_total   = 0.0      # Hz   (fails *_min)
            atten_filt = 0.0      # dB   (fails *_min)
            noise_lna  = 1.0      # V    (fails *_max)
            swing_pga2 = 0.0      # V    (fails *_min)
            settle     = 100e-6   # s    (fails *_max)
            t_decision = 30e-9    # s    (fails *_max)
            vmargin    = 0.0      # V    (fails *_min)
            pavg       = 1.0      # W    (fails *_max)
            try:
                with open(meas_path, 'r') as fh:
                    line = fh.readline().strip()
                if line:
                    toks = line.split()
                    if len(toks) >= 18:
                        gain_total = float(toks[1])
                        bw_total   = abs(float(toks[3]))
                        atten_filt = float(toks[5])
                        noise_lna  = abs(float(toks[7]))
                        swing_pga2 = abs(float(toks[9]))
                        settle     = abs(float(toks[11]))
                        t_decision = abs(float(toks[13]))
                        vmargin    = abs(float(toks[15]))
                        pavg       = abs(float(toks[17]))
            except Exception:
                pass
            _defaults = dict(gain_total=0.0, bw_total=0.0, atten_filt=0.0,
                             noise_lna=1.0, swing_pga2=0.0, settle=100e-6,
                             t_decision=30e-9, vmargin=0.0, pavg=1.0)
            _vals = dict(gain_total=gain_total, bw_total=bw_total,
                         atten_filt=atten_filt, noise_lna=noise_lna,
                         swing_pga2=swing_pga2, settle=settle,
                         t_decision=t_decision, vmargin=vmargin, pavg=pavg)
            for _k, _v in _vals.items():
                if not np.isfinite(_v):
                    _vals[_k] = _defaults[_k]
            spec = dict(
                gain_total_dB_min=_vals['gain_total'],
                bw_total_kHz_min=_vals['bw_total'] * 1e-3,
                atten_filt_dB_min=_vals['atten_filt'],
                noise_lna_uV_max=_vals['noise_lna'] * 1e6,
                swing_pga2_V_min=_vals['swing_pga2'],
                settle_us_max=_vals['settle'] * 1e6,
                t_decision_ns_max=_vals['t_decision'] * 1e9,
                vmargin_V_min=_vals['vmargin'],
                pavg_uW_max=_vals['pavg'] * 1e6,
            )
            # INERT interface observables. The deck's wrdata line writes 25
            # variables (50 tokens); the parse above reads toks[1..17] -- the
            # nine SCORED specs -- and dropped columns 19.. entirely. Those
            # columns are the per-boundary peak-to-peak and common-mode
            # measurements, already simulated on every evaluation, and they are
            # exactly what the fidelity stage declares. Without them every afe
            # block graded UNRELIABLE with local=None AND assembled=None (not
            # an accuracy failure -- both sides simply absent), Stage 3 accepted
            # 0 contracts, and the cooperation layer could not run at all:
            # reproduced on three independent runs.
            #
            # Restoring them is a PARSE of data already on disk: no new
            # simulation, no deck change, and the nine scored specs above are
            # untouched by construction. `_iface_*` keys are never scored --
            # ComposedEvaluator keys its specs off target_specs -- so this
            # cannot move any threshold or objective.
            _IFACE_TOK = {
                '_iface_pp_o1': 19, '_iface_cm_o1': 21,
                '_iface_pp_a2': 23, '_iface_cm_a2': 25,
                '_iface_pp_o2': 27, '_iface_cm_o2': 29,
                '_iface_pp_a3': 31, '_iface_cm_a3': 33,
                '_iface_pp_o3': 35, '_iface_cm_o3': 37,
                '_iface_pp_a4': 39, '_iface_cm_a4': 41,
                '_iface_pp_out': 43, '_iface_cm_out': 45,
                '_iface_pp_cin': 47, '_iface_cm_cin': 49,
            }
            try:
                with open(meas_path, 'r') as fh:
                    _iftoks = fh.readline().strip().split()
            except Exception:
                _iftoks = []
            for _k, _i in _IFACE_TOK.items():
                if _i < len(_iftoks):
                    try:
                        _v = float(_iftoks[_i])
                    except ValueError:
                        continue
                    # a non-finite interface reading is left ABSENT rather than
                    # substituted: fidelity must see "not measured", not a
                    # sentinel it would grade as a real disagreement.
                    if np.isfinite(_v):
                        spec[_k] = _v
        elif self.multirail:
            # N=4 multi-rail power subsystem (sky130_cw_ip port).  meas.csv is
            # wrdata-packed as NINE (xvec, yvec) pairs; only the first row is
            # read (the AC plot replicates the scalars across its scale).
            # Columns 1,3,5,7,9,11,13,15,17 hold:
            #   1: vout_a_err (V)      |V(avdd)_steady - 1.5|
            #   3: vout_d_err (V)      |V(dvdd)_steady - 1.2|
            #   5: load_reg_a (V)      |V(avdd)@IL_min - V(avdd)@IL_max|
            #   7: load_reg_d (V)      |V(dvdd)@IL_min - V(dvdd)@IL_max|
            #   9: psrr_a     (linear) |V(avdd)/V(vdd)| at 1 kHz (VDD ac=1)
            #  11: psrr_d     (linear) |V(dvdd)/V(vdd)| at 1 kHz
            #  13: tstartup   (s)      slower rail to 95% of its steady value
            #  15: vbg_dev    (V)      |V(vbg)_steady - 1.20|
            #  17: pavg       (W)      1.8 * |avg i(VDD)| in steady window
            meas_path = os.path.join(output_path, 'meas.csv')
            # penalty defaults (missing meas.csv / failed sim -> hard fail
            # on every spec while keeping the PPAAS reward finite)
            vout_a_err = 1.0
            vout_d_err = 1.0
            load_reg_a = 1.0
            load_reg_d = 1.0
            psrr_a_lin = 1.0     # ratio 1.0 -> 0 dB (worst-case PSRR)
            psrr_d_lin = 1.0
            tstartup   = 5e-3
            vbg_dev    = 1.0
            pavg       = 1e-2
            try:
                with open(meas_path, 'r') as fh:
                    line = fh.readline().strip()
                if line:
                    toks = line.split()
                    if len(toks) >= 18:
                        vout_a_err = abs(float(toks[1]))
                        vout_d_err = abs(float(toks[3]))
                        load_reg_a = abs(float(toks[5]))
                        load_reg_d = abs(float(toks[7]))
                        psrr_a_lin = abs(float(toks[9]))
                        psrr_d_lin = abs(float(toks[11]))
                        tstartup   = float(toks[13])
                        vbg_dev    = abs(float(toks[15]))
                        pavg       = abs(float(toks[17]))
            except Exception:
                pass
            _defaults = dict(vout_a_err=1.0, vout_d_err=1.0, load_reg_a=1.0,
                             load_reg_d=1.0, psrr_a_lin=1.0, psrr_d_lin=1.0,
                             tstartup=5e-3, vbg_dev=1.0, pavg=1e-2)
            _vals = dict(vout_a_err=vout_a_err, vout_d_err=vout_d_err,
                         load_reg_a=load_reg_a, load_reg_d=load_reg_d,
                         psrr_a_lin=psrr_a_lin, psrr_d_lin=psrr_d_lin,
                         tstartup=tstartup, vbg_dev=vbg_dev, pavg=pavg)
            for _k, _v in _vals.items():
                if not np.isfinite(_v):
                    _vals[_k] = _defaults[_k]
            # Clamp linear PSRR away from zero so -20*log10 stays finite.
            for _k in ('psrr_a_lin', 'psrr_d_lin'):
                if _vals[_k] < 1e-12:
                    _vals[_k] = 1e-12
            spec = dict(
                load_reg_a_mV_max=_vals['load_reg_a'] * 1e3,
                load_reg_d_mV_max=_vals['load_reg_d'] * 1e3,
                pavg_mW_max=_vals['pavg'] * 1e3,
                psrr_a_1kHz_dB_min=-20.0 * np.log10(_vals['psrr_a_lin']),
                psrr_d_1kHz_dB_min=-20.0 * np.log10(_vals['psrr_d_lin']),
                tstartup_ms_max=_vals['tstartup'] * 1e3,
                vbg_dev_mV_max=_vals['vbg_dev'] * 1e3,
                vout_a_err_mV_max=_vals['vout_a_err'] * 1e3,
                vout_d_err_mV_max=_vals['vout_d_err'] * 1e3,
            )
        elif self.pll5block:
            # N=5 charge-pump PLL sub-block composed deck (PFD + CP + VCO +
            # divider + loop filter).  meas.csv is wrdata-packed as FIVE
            # (xvec, yvec) pairs of length 1, so the row is
            # "0 freq_err 0 verr_dev 0 vco_amp 0 phase_imb 0 pavg".
            # Columns 1, 3, 5, 7, 9 carry the five scalars; idx cols ignored.
            # Penalty defaults match the netlist's failed-meas sentinels.
            meas_path = os.path.join(output_path, 'meas.csv')
            freq_err  = 1e9      # |f_div8 - f_ref|         (penalty: 1 GHz)
            verr_dev  = 0.9      # |VErr - vco_bias|        (penalty: 0.9 V)
            vco_amp   = 0.0      # VCO peak-to-peak swing   (penalty: 0 V)
            phase_imb = 1.8      # |up_avg - down_avg|      (penalty: 1.8 V)
            pavg      = 1e-3     # system power             (penalty: 1 mW)
            try:
                with open(meas_path, 'r') as fh:
                    line = fh.readline().strip()
                if line:
                    toks = line.split()
                    if len(toks) >= 10:
                        freq_err  = abs(float(toks[1]))
                        verr_dev  = abs(float(toks[3]))
                        vco_amp   = abs(float(toks[5]))
                        phase_imb = abs(float(toks[7]))
                        pavg      = abs(float(toks[9]))
            except Exception:
                pass
            _defaults = dict(freq_err=1e9, verr_dev=0.9, vco_amp=0.0,
                             phase_imb=1.8, pavg=1e-3)
            _vals = dict(freq_err=freq_err, verr_dev=verr_dev, vco_amp=vco_amp,
                         phase_imb=phase_imb, pavg=pavg)
            for _k, _v in _vals.items():
                if not np.isfinite(_v):
                    _vals[_k] = _defaults[_k]
            spec = dict(
                freq_err_max=_vals['freq_err'],
                verr_dev_max=_vals['verr_dev'],
                vco_amp_min=_vals['vco_amp'],
                phase_imb_max=_vals['phase_imb'],
                pavg_max=_vals['pavg'],
            )
        elif self.ctdsm:
            # N=4 CT delta-sigma cascade (Gm + integrator + quantizer + DAC).
            # meas.csv is wrdata-packed as SIX (xvec, yvec) pairs of length 1, so
            # the row is "0 gain_gm 0 int_slope 0 t_dec 0 vmargin 0 dac_step 0 pavg".
            # Columns 1, 3, 5, 7, 9, 11 carry the six scalars; idx cols ignored.
            # Penalty defaults match the netlist's failed-meas sentinels.
            meas_path = os.path.join(output_path, 'meas.csv')
            gain_gm   = 0.0      # Gm DC gain          (penalty: 0 V/V)
            int_slope = 0.0      # integrator slope    (penalty: 0 V/s)
            t_dec     = 10e-9    # quantizer delay     (penalty: 10 ns)
            vmargin   = 0.0      # quantizer margin    (penalty: 0 V)
            dac_step  = 0.0      # DAC feedback step   (penalty: 0 V)
            pavg      = 1e-3     # system power        (penalty: 1 mW)
            try:
                with open(meas_path, 'r') as fh:
                    line = fh.readline().strip()
                if line:
                    toks = line.split()
                    if len(toks) >= 12:
                        gain_gm   = abs(float(toks[1]))
                        int_slope = abs(float(toks[3]))
                        t_dec     = float(toks[5])
                        vmargin   = abs(float(toks[7]))
                        dac_step  = abs(float(toks[9]))
                        pavg      = abs(float(toks[11]))
            except Exception:
                pass
            # Sanitize NaN / inf -> penalty values so PPAAS reward stays finite.
            _defaults = dict(gain_gm=0.0, int_slope=0.0, t_dec=10e-9,
                             vmargin=0.0, dac_step=0.0, pavg=1e-3)
            _vals = dict(gain_gm=gain_gm, int_slope=int_slope, t_dec=t_dec,
                         vmargin=vmargin, dac_step=dac_step, pavg=pavg)
            for _k, _v in _vals.items():
                if not np.isfinite(_v):
                    _vals[_k] = _defaults[_k]
            spec = dict(
                gain_gm_min=_vals['gain_gm'],
                int_slope_min=_vals['int_slope'],
                t_dec_max=_vals['t_dec'],
                vmargin_q_min=_vals['vmargin'],
                dac_step_min=_vals['dac_step'],
                pavg_max=_vals['pavg'],
            )
        elif self.csdac:
            # N=1 tight-precision DAC: 8-bit binary-weighted cascoded current-
            # steering converter.  meas.csv holds a 256-row code sweep written by
            # the deck's op-loop via `wrdata meas.csv vo ii`, so each row is
            #   code  V(out)  code  i(VDD)
            # (columns 0/2 are the code-index scale, column 1 = V(out) at that
            # code, column 3 = supply current at that code).  Static-linearity
            # specs are computed here in numpy (endpoint-based INL/DNL), which is
            # far more robust than doing the linearity math in the ngspice deck.
            meas_path = os.path.join(output_path, 'meas.csv')
            # penalty defaults: worst-case on the failing side of every spec so a
            # dead / non-converged design scores as a hard failure but stays
            # finite (PPAAS reward and the SCBO objective never see NaN/inf).
            inl_lsb = 99.0     # max |INL|  (penalty: 99 LSB)
            dnl_lsb = 99.0     # max |DNL|  (penalty: 99 LSB)
            span_mV = 0.0      # full-scale span (penalty: 0 mV -> fails _min)
            vout_fs = 0.0      # output at full code (penalty: 0 V -> fails _min)
            pwr_uW  = 1e5      # full-scale supply power (penalty: 100 mW)
            try:
                vo = []
                ii = []
                with open(meas_path, 'r') as fh:
                    for line in fh:
                        toks = line.split()
                        if len(toks) >= 4:
                            vo.append(float(toks[1]))
                            ii.append(float(toks[3]))
                vo = np.asarray(vo, dtype=float)
                ii = np.asarray(ii, dtype=float)
                n = len(vo)
                span = float(vo[0] - vo[-1])          # output droops as code rises
                if n >= 4 and np.all(np.isfinite(vo)) and span > 1e-6:
                    lsb = span / (n - 1)
                    codes = np.arange(n)
                    v_ideal = vo[0] - codes * lsb     # endpoint-based ideal line
                    inl = (vo - v_ideal) / lsb
                    dnl = (-(np.diff(vo)) / lsb) - 1.0
                    inl_lsb = float(np.max(np.abs(inl)))
                    dnl_lsb = float(np.max(np.abs(dnl)))
                    span_mV = float(span * 1e3)
                    vout_fs = float(vo[-1])
                    pwr_uW  = float(abs(ii[-1]) * 1.8 * 1e6)
            except Exception:
                pass
            _defaults = dict(inl=99.0, dnl=99.0, span=0.0, vout=0.0, pwr=1e5)
            _vals = dict(inl=inl_lsb, dnl=dnl_lsb, span=span_mV,
                         vout=vout_fs, pwr=pwr_uW)
            for _k, _v in _vals.items():
                if not np.isfinite(_v):
                    _vals[_k] = _defaults[_k]
            spec = dict(
                inl_lsb_max=_vals['inl'],
                dnl_lsb_max=_vals['dnl'],
                span_mV_min=_vals['span'],
                vout_fs_V_min=_vals['vout'],
                pwr_uW_max=_vals['pwr'],
            )
        elif self.rr2dac:
            # N=1 tight-precision DAC: 6-bit voltage-mode R-2R ladder.  meas.csv
            # holds a 64-row code sweep written by the deck's op-loop via
            # `wrdata meas.csv vo ii`, so each row is
            #   code  V(out)  code  i(VDD)
            # (columns 0/2 = code-index scale, column 1 = V(out), column 3 =
            # supply current).  Unlike the current-steering csdac the R-2R output
            # RISES with code, so span = V(out)[last] - V(out)[0] and the ideal
            # line is anchored at V(out)[0].  Same robust endpoint INL/DNL math.
            meas_path = os.path.join(output_path, 'meas.csv')
            inl_lsb = 99.0     # penalty defaults (worst-case, finite)
            dnl_lsb = 99.0
            span_mV = 0.0
            vout_fs = 0.0
            pwr_uW  = 1e5
            try:
                vo = []
                ii = []
                with open(meas_path, 'r') as fh:
                    for line in fh:
                        toks = line.split()
                        if len(toks) >= 4:
                            vo.append(float(toks[1]))
                            ii.append(float(toks[3]))
                vo = np.asarray(vo, dtype=float)
                ii = np.asarray(ii, dtype=float)
                n = len(vo)
                span = float(vo[-1] - vo[0])          # output rises as code rises
                if n >= 4 and np.all(np.isfinite(vo)) and span > 1e-6:
                    lsb = span / (n - 1)
                    codes = np.arange(n)
                    v_ideal = vo[0] + codes * lsb     # endpoint-based ideal line
                    inl = (vo - v_ideal) / lsb
                    dnl = (np.diff(vo) / lsb) - 1.0
                    inl_lsb = float(np.max(np.abs(inl)))
                    dnl_lsb = float(np.max(np.abs(dnl)))
                    span_mV = float(span * 1e3)
                    vout_fs = float(vo[-1])
                    pwr_uW  = float(np.max(np.abs(ii)) * 1.8 * 1e6)
            except Exception:
                pass
            _defaults = dict(inl=99.0, dnl=99.0, span=0.0, vout=0.0, pwr=1e5)
            _vals = dict(inl=inl_lsb, dnl=dnl_lsb, span=span_mV,
                         vout=vout_fs, pwr=pwr_uW)
            for _k, _v in _vals.items():
                if not np.isfinite(_v):
                    _vals[_k] = _defaults[_k]
            spec = dict(
                inl_lsb_max=_vals['inl'],
                dnl_lsb_max=_vals['dnl'],
                span_mV_min=_vals['span'],
                vout_fs_V_min=_vals['vout'],
                pwr_uW_max=_vals['pwr'],
            )
        elif self.betaref:
            # N=1 tight-precision reference: self-biased beta-multiplier voltage
            # reference.  meas.csv is wrdata-packed as SIX (idx,val) pairs of
            # length 1; columns 1,3,5,7,9 carry the five scalars:
            #   1: vref_mV    (mV)  reference voltage at vdd = 1.8 V
            #   3: line_mV    (mV)  |vref(1.98) - vref(1.62)| line sensitivity
            #   5: psrr_dB    (dB)  supply->vref rejection at 1 kHz (higher=better)
            #   7: pwr_uW     (uW)  total supply power at vdd = 1.8 V
            #   9: tstart_us  (us)  cold-start settling of vref to 95% of final
            # The single vref scalar feeds BOTH the vref_mV_min and vref_mV_max
            # band specs.  Penalty defaults fail every spec on a dead sim.
            meas_path = os.path.join(output_path, 'meas.csv')
            vref_mV   = 0.0      # penalty: fails vref_mV_min (>= floor)
            vref_hi   = 9.9e4    # penalty vref for the _max spec (fails <= ceil)
            line_mV   = 9.9e4    # penalty: fails line_mV_max
            psrr_dB   = -9.9e3   # penalty: fails psrr_dB_min
            pwr_uW    = 9.9e5    # penalty: fails pwr_uW_max
            tstart_us = 9.9e3    # penalty: fails tstart_us_max
            ok = False
            try:
                with open(meas_path, 'r') as fh:
                    line = fh.readline().strip()
                if line:
                    toks = line.split()
                    if len(toks) >= 10:
                        vref_mV   = float(toks[1])
                        vref_hi   = float(toks[1])
                        line_mV   = abs(float(toks[3]))
                        psrr_dB   = float(toks[5])
                        pwr_uW    = abs(float(toks[7]))
                        tstart_us = abs(float(toks[9]))
                        ok = True
            except Exception:
                ok = False
            _defaults = dict(vref=0.0, vref_hi=9.9e4, line=9.9e4, psrr=-9.9e3,
                             pwr=9.9e5, tstart=9.9e3)
            _vals = dict(vref=vref_mV, vref_hi=vref_hi, line=line_mV,
                         psrr=psrr_dB, pwr=pwr_uW, tstart=tstart_us)
            for _k, _v in _vals.items():
                if not np.isfinite(_v):
                    _vals[_k] = _defaults[_k]
            spec = dict(
                vref_mV_min=_vals['vref'],
                vref_mV_max=_vals['vref_hi'],
                line_mV_max=_vals['line'],
                psrr_dB_min=_vals['psrr'],
                pwr_uW_max=_vals['pwr'],
                tstart_us_max=_vals['tstart'],
            )
        elif self.refdac_big:
            # N=6-block COMPOSED reference + 3-channel current-steering DAC.
            # Reads TWO files written by the deck into output_path:
            #   meas.csv    : 256-row parallel code sweep, wrdata-packed as FOUR
            #                 (idx,val) pairs per row -> cols 1,3,5 = V(outA/B/C)
            #                 at that code, col 7 = i(Vsup) at that code.
            #   refmeas.csv : ONE row, FOUR (idx,val) pairs -> cols 1,3,5,7 =
            #                 vref_mV, line_mV, psrr_dB, tstart_us.
            # Static linearity per channel is computed in numpy (endpoint INL/
            # DNL, span, full-scale compliance); the DAC specs are the WORST case
            # over the three channels, plus channel-to-channel span MATCH and the
            # composed total supply power (i(Vsup) at full code).  Penalty
            # defaults fail every spec on a dead / missing-file sim.
            meas_path = os.path.join(output_path, 'meas.csv')
            ref_path = os.path.join(output_path, 'refmeas.csv')
            # DAC penalty defaults (worst-case, finite)
            inl_lsb = 99.0
            dnl_lsb = 99.0
            span_mV = 0.0
            match_mV = 9.9e4
            vout_fs = 0.0
            pwr_uW = 1e5
            chan_iface = {}
            try:
                voA = []; voB = []; voC = []; ii = []
                with open(meas_path, 'r') as fh:
                    for line in fh:
                        toks = line.split()
                        if len(toks) >= 8:
                            voA.append(float(toks[1]))
                            voB.append(float(toks[3]))
                            voC.append(float(toks[5]))
                            ii.append(float(toks[7]))
                voA = np.asarray(voA, dtype=float)
                voB = np.asarray(voB, dtype=float)
                voC = np.asarray(voC, dtype=float)
                ii = np.asarray(ii, dtype=float)
                n = len(voA)

                def _chan_lin(vo):
                    # endpoint-based INL/DNL for a current-steering channel whose
                    # output DROOPS as the code rises (span = vo[0]-vo[-1]).
                    span = float(vo[0] - vo[-1])
                    if n < 4 or not np.all(np.isfinite(vo)) or span <= 1e-6:
                        return None
                    lsb = span / (n - 1)
                    codes = np.arange(n)
                    v_ideal = vo[0] - codes * lsb
                    inl = (vo - v_ideal) / lsb
                    dnl = (-(np.diff(vo)) / lsb) - 1.0
                    return (float(np.max(np.abs(inl))),
                            float(np.max(np.abs(dnl))),
                            span * 1e3, float(vo[-1]))

                rA = _chan_lin(voA); rB = _chan_lin(voB); rC = _chan_lin(voC)
                if rA is not None and rB is not None and rC is not None:
                    inls = [rA[0], rB[0], rC[0]]
                    dnls = [rA[1], rB[1], rC[1]]
                    spans = [rA[2], rB[2], rC[2]]
                    vfss = [rA[3], rB[3], rC[3]]
                    inl_lsb = float(max(inls))     # worst channel
                    dnl_lsb = float(max(dnls))     # worst channel
                    span_mV = float(min(spans))    # smallest channel span
                    # span mismatch.  Floor at 1e-3 mV (far below the ~4 mV LSB
                    # and the 25 mV pass threshold) so a PERFECTLY matched design
                    # -- three channels sized bit-identically give exactly-equal
                    # spans, match = 0.0 -- reads as ~0 and PASSES, instead of
                    # hitting the ComposedEvaluator exact-0.0 dead-measurement
                    # guard (which would sentinel a legitimate perfect match).
                    match_mV = max(float(max(spans) - min(spans)), 1e-3)
                    vout_fs = float(min(vfss))     # worst compliance
                    pwr_uW = float(abs(ii[-1]) * 1.8 * 1e6)  # total, full scale
                    # AnaAgents: keep the PER-CHANNEL linearity that the aggregation
                    # above throws away. The scored specs are extremal over the
                    # three channels (max INL, max DNL, min span, min
                    # compliance), so a single channel's local measurement can
                    # only ever equal the scored value when that channel happens
                    # to be the extremal one -- measured: shrinking channel A's
                    # w_cs improved its own INL 3.48 -> 0.0195 while the scored
                    # INL barely moved (4.33 -> 4.19), because B and C still set
                    # the maximum. Exposing each channel makes the fidelity of a
                    # channel's own evaluator checkable. Underscore keys are
                    # never scored.
                    for _ch, _r in (("a", rA), ("b", rB), ("c", rC)):
                        chan_iface["_iface_inl_" + _ch] = float(_r[0])
                        chan_iface["_iface_dnl_" + _ch] = float(_r[1])
                        chan_iface["_iface_span_mV_" + _ch] = float(_r[2])
                        chan_iface["_iface_vout_fs_" + _ch] = float(_r[3])
            except Exception:
                pass
            # betaref scalars from refmeas.csv
            vref_mV = 0.0        # penalty: fails vref_mV_min
            vref_hi = 9.9e4      # penalty: fails vref_mV_max
            line_mV = 9.9e4      # penalty: fails line_mV_max
            psrr_dB = -9.9e3     # penalty: fails psrr_dB_min
            tstart_us = 9.9e3    # penalty: fails tstart_us_max
            # AnaAgents interface observables, appended AFTER the four scored
            # vectors in refmeas.csv so cols 1/3/5/7 keep their meaning:
            #   col  9  = v(ncc)  -- the SECOND shared reference quantity
            #                        (gcasc; every channel's cascode gate)
            #   cols 11/13/15 = v(nbiasA/B/C) -- what each channel actually
            #                        receives after its own r_ref
            # Underscore keys are never scored. Verified inert: all 11 specs are
            # bit-identical before and after the deck instrumentation.
            iface_ref = {}
            try:
                with open(ref_path, 'r') as fh:
                    line = fh.readline().strip()
                if line:
                    toks = line.split()
                    if len(toks) >= 8:
                        vref_mV = float(toks[1])
                        vref_hi = float(toks[1])
                        line_mV = abs(float(toks[3]))
                        psrr_dB = float(toks[5])
                        tstart_us = abs(float(toks[7]))
                    if len(toks) >= 10:
                        iface_ref['_iface_gcasc'] = float(toks[9])
                    if len(toks) >= 16:
                        iface_ref['_iface_nbias_a'] = float(toks[11])
                        iface_ref['_iface_nbias_b'] = float(toks[13])
                        iface_ref['_iface_nbias_c'] = float(toks[15])
            except Exception:
                pass
            _defaults = dict(inl=99.0, dnl=99.0, span=0.0, match=9.9e4,
                             vout=0.0, pwr=1e5, vref=0.0, vref_hi=9.9e4,
                             line=9.9e4, psrr=-9.9e3, tstart=9.9e3)
            _vals = dict(inl=inl_lsb, dnl=dnl_lsb, span=span_mV, match=match_mV,
                         vout=vout_fs, pwr=pwr_uW, vref=vref_mV, vref_hi=vref_hi,
                         line=line_mV, psrr=psrr_dB, tstart=tstart_us)
            for _k, _v in _vals.items():
                if not np.isfinite(_v):
                    _vals[_k] = _defaults[_k]
            spec = dict(
                inl_lsb_max=_vals['inl'],
                dnl_lsb_max=_vals['dnl'],
                span_mV_min=_vals['span'],
                match_mV_max=_vals['match'],
                vout_fs_V_min=_vals['vout'],
                pwr_uW_max=_vals['pwr'],
                vref_mV_min=_vals['vref'],
                vref_mV_max=_vals['vref_hi'],
                line_mV_max=_vals['line'],
                psrr_dB_min=_vals['psrr'],
                tstart_us_max=_vals['tstart'],
            )
            # out-of-band interface observables (never scored)
            for _ik, _iv in iface_ref.items():
                spec[_ik] = _iv
            for _ik, _iv in chan_iface.items():
                spec[_ik] = _iv
            # the channel-side local deck takes `vref_ideal` in VOLTS while
            # refmeas reports millivolts; expose both so a declaration can use
            # whichever unit matches its own deck.
            spec['_iface_vref_mV'] = _vals['vref']
            spec['_iface_vref'] = _vals['vref'] * 1e-3
        elif self.sar3block:
            # N=3 SAR sub-block cascade (refgen + CDAC + comparator).  meas.csv
            # is wrdata-packed as SIX (xvec, yvec) pairs of length 1, so the row
            # is "0 t_decision 0 t_settle 0 vref_dev 0 dnl 0 vmargin 0 pavg".
            # Columns 1, 3, 5, 7, 9, 11 carry the six scalars; idx cols ignored.
            # Penalty defaults match the netlist's failed-meas sentinels.
            meas_path = os.path.join(output_path, 'meas.csv')
            t_decision = 30e-9   # comparator decision delay (penalty: 30 ns)
            t_settle   = 30e-9   # CDAC settle time          (penalty: 30 ns)
            vref_dev   = 0.9     # refgen accuracy           (penalty: 0.9 V)
            dnl        = 0.9     # CDAC DNL-proxy            (penalty: 0.9 V)
            vmargin    = 0.0     # comparator margin         (penalty: 0 V)
            pavg       = 1e-3    # system power              (penalty: 1 mW)
            try:
                with open(meas_path, 'r') as fh:
                    line = fh.readline().strip()
                if line:
                    toks = line.split()
                    if len(toks) >= 12:
                        t_decision = float(toks[1])
                        t_settle   = float(toks[3])
                        vref_dev   = abs(float(toks[5]))
                        dnl        = abs(float(toks[7]))
                        vmargin    = abs(float(toks[9]))
                        pavg       = abs(float(toks[11]))
            except Exception:
                pass
            # Sanitize NaN / inf -> penalty values so PPAAS reward stays finite.
            _defaults = dict(t_decision=30e-9, t_settle=30e-9, vref_dev=0.9,
                             dnl=0.9, vmargin=0.0, pavg=1e-3)
            _vals = dict(t_decision=t_decision, t_settle=t_settle,
                         vref_dev=vref_dev, dnl=dnl, vmargin=vmargin, pavg=pavg)
            for _k, _v in _vals.items():
                if not np.isfinite(_v):
                    _vals[_k] = _defaults[_k]
            spec = dict(
                t_decision_max=_vals['t_decision'],
                t_settle_max=_vals['t_settle'],
                vref_dev_max=_vals['vref_dev'],
                dnl_residue_max=_vals['dnl'],
                vmargin_diff_min=_vals['vmargin'],
                pavg_max=_vals['pavg'],
            )
        elif self.sar_cascade:
            # meas.csv is written by ngspice's wrdata as (xvec, yvec) pairs of
            # length 1, packing four scalar measurements with leading "0"
            # indices: "0 t_decision 0 t_preamp 0 vmargin 0 pavg".
            meas_path = os.path.join(output_path, 'meas.csv')
            t_decision = 10e-9   # penalty defaults if file missing / malformed
            t_preamp   = 10e-9
            vmargin    = 0.0
            pavg       = 1e-3
            try:
                with open(meas_path, 'r') as fh:
                    line = fh.readline().strip()
                if line:
                    toks = line.split()
                    if len(toks) >= 8:
                        t_decision = float(toks[1])
                        t_preamp   = float(toks[3])
                        vmargin    = abs(float(toks[5]))
                        pavg       = abs(float(toks[7]))
                    elif len(toks) >= 4:
                        # legacy plain-row format
                        t_decision = float(toks[0])
                        t_preamp   = float(toks[1])
                        vmargin    = abs(float(toks[2]))
                        pavg       = abs(float(toks[3]))
            except Exception:
                pass
            # Sanitize NaN / inf -> penalty values so PPAAS reward stays finite.
            for name, val in (('t_decision', t_decision), ('t_preamp', t_preamp),
                              ('vmargin', vmargin), ('pavg', pavg)):
                if not np.isfinite(val):
                    if name == 'vmargin':
                        val = 0.0
                    elif name in ('t_decision', 't_preamp'):
                        val = 10e-9
                    else:
                        val = 1e-3
                if name == 't_decision': t_decision = val
                elif name == 't_preamp': t_preamp = val
                elif name == 'vmargin':  vmargin   = val
                elif name == 'pavg':     pavg      = val
            spec = dict(
                t_decision_max=t_decision,
                t_preamp_max=t_preamp,
                vmargin_diff_min=vmargin,
                pavg_max=pavg,
            )
        elif self.bgr_ldo_cascade:
            # L1 multi-block cascade: silicon-vlsi BGR -> PPAAS LDO.
            # meas.csv schema: four (xvec, yvec) pairs of length 1 per row,
            # leading xvec ignored.  Columns 1, 3, 5, 7 hold:
            #   1: line_reg     (V)      |Vreg(VDD=1.62V) - Vreg(VDD=1.98V)|
            #   3: load_reg     (V)      |Vreg(IL_min) - Vreg(IL_max)|
            #   5: psrr_1kHz    (linear) |V(vreg)/V(vdd)| at 1 kHz, with
            #                            VDD AC=1 -> ngspice writes the raw
            #                            magnitude (no log).  Convert to
            #                            POSITIVE dB so YAML target_specs
            #                            use positive thresholds.
            #   7: tstartup     (s)      V(vreg) -> 0.95*Vreg_steady from 0 V
            meas_path = os.path.join(output_path, 'meas.csv')
            line_reg = 1.0      # penalty defaults (PPAAS reward stays finite)
            load_reg = 1.0
            psrr_lin = 1.0      # 1.0 ratio -> 0 dB (worst-case PSRR)
            tstartup = 5e-3
            try:
                with open(meas_path, 'r') as fh:
                    line = fh.readline().strip()
                if line:
                    toks = line.split()
                    if len(toks) >= 8:
                        line_reg = abs(float(toks[1]))
                        load_reg = abs(float(toks[3]))
                        psrr_lin = abs(float(toks[5]))
                        tstartup = float(toks[7])
            except Exception:
                pass
            for name, val in (('line_reg', line_reg), ('load_reg', load_reg),
                              ('psrr_lin', psrr_lin), ('tstartup', tstartup)):
                if not np.isfinite(val):
                    if name == 'line_reg': val = 1.0
                    elif name == 'load_reg': val = 1.0
                    elif name == 'psrr_lin': val = 1.0
                    elif name == 'tstartup': val = 5e-3
                if name == 'line_reg':   line_reg = val
                elif name == 'load_reg': load_reg = val
                elif name == 'psrr_lin': psrr_lin = val
                elif name == 'tstartup': tstartup = val
            # Clamp psrr_lin away from zero so -20*log10 is finite.
            if psrr_lin < 1e-12:
                psrr_lin = 1e-12
            spec = dict(
                line_reg_mV_max=line_reg * 1e3,        # mV
                load_reg_mV_max=load_reg * 1e3,        # mV
                psrr_1kHz_dB_min=-20.0 * np.log10(psrr_lin),  # positive dB
                tstartup_ms_max=tstartup * 1e3,        # ms
            )
        elif self.bgr_sv:
            # silicon-vlsi self-biased CM BGR (BGR_DESIGN_SKY130nm).
            # meas.csv (idx,val) wrdata schema is identical to the bgr branch:
            # five (xvec,yvec) pairs of length 1 per row, with leading xvec
            # ignored.  Columns 1, 3, 5, 7, 9 hold:
            #   1: vref      (V)   steady-state V(vref) at VDD=1.8V, T=27C
            #   3: iq        (A)   |i(VDD)| avg
            #   5: tstartup  (s)   95% rise time
            #   7: line_reg  (V)   |Vref @ 1.62V - Vref @ 1.98V|
            #   9: vref_dev  (V)   |vref - 1.08V|  (empirical nominal for
            #                       this LVT topology; NOT 1.2V)
            meas_path = os.path.join(output_path, 'meas.csv')
            vref     = 0.0
            iq       = 1e-3
            tstartup = 5e-3
            line_reg = 1.0
            vref_dev = 1.0
            try:
                with open(meas_path, 'r') as fh:
                    line = fh.readline().strip()
                if line:
                    toks = line.split()
                    if len(toks) >= 10:
                        vref     = float(toks[1])
                        iq       = abs(float(toks[3]))
                        tstartup = float(toks[5])
                        line_reg = abs(float(toks[7]))
                        vref_dev = abs(float(toks[9]))
            except Exception:
                pass
            for name, val in (('vref', vref), ('iq', iq),
                              ('tstartup', tstartup),
                              ('line_reg', line_reg),
                              ('vref_dev', vref_dev)):
                if not np.isfinite(val):
                    if name == 'vref':       val = 0.0
                    elif name == 'iq':       val = 1e-3
                    elif name == 'tstartup': val = 5e-3
                    elif name == 'line_reg': val = 1.0
                    elif name == 'vref_dev': val = 1.0
                if name == 'vref':       vref     = val
                elif name == 'iq':       iq       = val
                elif name == 'tstartup': tstartup = val
                elif name == 'line_reg': line_reg = val
                elif name == 'vref_dev': vref_dev = val
            spec = dict(
                vref_dev_max=vref_dev * 1e3,    # mV
                iq_uA_max=iq * 1e6,             # uA
                tstartup_ms_max=tstartup * 1e3, # ms
                line_reg_mV_max=line_reg * 1e3, # mV
            )
        elif self.bgr:
            # vsdip avsdbgp 3.3 V bandgap: meas.csv written by ngspice's wrdata
            # as five (xvec, yvec) pairs of length 1, with the leading xvec
            # being the tran plot's time vector.  Single relevant row is the
            # first one; we only need columns 1, 3, 5, 7, 9.
            # Format: "<t>  vref  <t>  iq  <t>  tstartup  <t>  line_reg  <t>  vref_dev"
            meas_path = os.path.join(output_path, 'meas.csv')
            vref     = 0.0      # penalty defaults (PPAAS reward stays finite)
            iq       = 1e-3
            tstartup = 5e-3
            line_reg = 1.0
            vref_dev = 1.0
            try:
                with open(meas_path, 'r') as fh:
                    line = fh.readline().strip()
                if line:
                    toks = line.split()
                    if len(toks) >= 10:
                        vref     = float(toks[1])
                        iq       = abs(float(toks[3]))
                        tstartup = float(toks[5])
                        line_reg = abs(float(toks[7]))
                        vref_dev = abs(float(toks[9]))
            except Exception:
                pass
            for name, val in (('vref', vref), ('iq', iq),
                              ('tstartup', tstartup),
                              ('line_reg', line_reg),
                              ('vref_dev', vref_dev)):
                if not np.isfinite(val):
                    if name == 'vref':       val = 0.0
                    elif name == 'iq':       val = 1e-3
                    elif name == 'tstartup': val = 5e-3
                    elif name == 'line_reg': val = 1.0
                    elif name == 'vref_dev': val = 1.0
                if name == 'vref':       vref     = val
                elif name == 'iq':       iq       = val
                elif name == 'tstartup': tstartup = val
                elif name == 'line_reg': line_reg = val
                elif name == 'vref_dev': vref_dev = val
            # Convert iq to micro-amps and tstartup to ms so YAML spec windows
            # use friendly scales.  vref_dev in mV.  line_reg in mV.
            spec = dict(
                vref_dev_max=vref_dev * 1e3,   # mV
                iq_uA_max=iq * 1e6,            # uA
                tstartup_ms_max=tstartup * 1e3,# ms
                line_reg_mV_max=line_reg * 1e3,# mV
            )
        elif self.comparator:
            noise_freq = 30e6
            delay, power = self.find_inoise(output_path, noise_freq)
            if np.isnan(power) or power < 0:
                power = 150
            else:
                power = power * 100.0
            if np.isnan(delay) or delay > 1000:
                delay = 1000
            spec = dict(
                power=power,
                delay=delay
            )
        elif self.ldo:
            self.Vdd=2.0
            self.PSRR_1kHz = 1e3 #  from DC to 1kHz
            self.PSRR_10kHz=1e4
            self.PSRR_1MHz=1e6
            self.dc_results = ldo_dc(output_path=output_path, file_name='ldo_tb_dc.txt') #todo
            idx = int(self.Vdd/0.01 - 1/0.01) # since I sweep Vdc from 1V - 3V to avoid some bad DC points 
            self.Vdrop =  abs(self.Vdd - self.dc_results[1][idx])
            
            # _, self.load_reg = ldo_tran(output_path=output_path, file_name='ldo_tb_load_reg.txt')
            # idx_1 = int(len(self.load_reg)/4)
            # idx_2 = len(self.load_reg) - 1
            # self.Vload_reg_delta = abs(self.load_reg[idx_2] - self.load_reg[idx_1])
            
            self.psrr_results_maxload = ldo_ac(output_path=output_path, file_name='ldo_tb_psrr_maxload.txt')
            freq = self.psrr_results_maxload[0]
            # @ 10 kHz
            idx_10kHz = int(10 * np.log10(self.PSRR_10kHz))
            # @ 1 MHz
            idx_1MHz = int(10 * np.log10(self.PSRR_1MHz))
            self.PSRR_maxload_worst_10kHz = max(self.psrr_results_maxload[1][:idx_10kHz]) # in linear scale
            self.PSRR_maxload_worst_1MHz = max(self.psrr_results_maxload[1][:idx_1MHz]) # in linear scale
            self.PSRR_maxload_worst_above_1MHz = max(self.psrr_results_maxload[1][idx_1MHz:]) # in linear scale
        
            ''' PSRR performance at min load current '''
            self.psrr_results_minload = ldo_ac(output_path=output_path, file_name='ldo_tb_psrr_minload.txt')
            freq = self.psrr_results_minload[0]

            # @ 10 kHz
            idx_10kHz = int(10 * np.log10(self.PSRR_10kHz))
            # @ 1 MHz
            idx_1MHz = int(10 * np.log10(self.PSRR_1MHz))
            self.PSRR_minload_worst_10kHz = max(self.psrr_results_minload[1][:idx_10kHz]) # in linear scale
            self.PSRR_minload_worst_1MHz = max(self.psrr_results_minload[1][:idx_1MHz]) # in linear scale
            self.PSRR_minload_worst_above_1MHz = max(self.psrr_results_minload[1][idx_1MHz:]) # in linear scale
    
            
            ''' Loop-gain phase margin at max load current'''
            self.loop_gain_results_maxload = ldo_ac(output_path=output_path, file_name='ldo_tb_loop_gain_maxload.txt')
            freq = self.loop_gain_results_maxload[0]
            self.loop_gain_mag_maxload = 20*np.log10(self.loop_gain_results_maxload[1])
            self.loop_gain_phase_maxload = self.loop_gain_results_maxload[2] # in degree
            if self.loop_gain_mag_maxload[0] < 0: # if DC gain is smaller than 0 dB
                self.phase_margin_maxload = 0 # phase margin becomes meaningless 
            else:  
                try:
                    idx = [i for i,j in enumerate(self.loop_gain_mag_maxload[:-1] * self.loop_gain_mag_maxload[1:]) if j<0][0]+1 
                    phase_margin_maxload = np.min(self.loop_gain_phase_maxload[:idx]) + 180
                except: # this rarely happens: unity gain is larger than the frequency sweep
                    idx = len(self.loop_gain_phase_maxload)
                    phase_margin_maxload = np.min(self.loop_gain_phase_maxload[:idx]) + 180
                if phase_margin_maxload > 180 or phase_margin_maxload < 0:
                    self.phase_margin_maxload = 0
                else:
                    self.phase_margin_maxload = phase_margin_maxload
            
            ''' Loop-gain phase margin at min load current'''
            self.loop_gain_results_minload = ldo_ac(output_path=output_path, file_name='ldo_tb_loop_gain_minload.txt')
            freq = self.loop_gain_results_minload[0]
            self.loop_gain_mag_minload = 20*np.log10(self.loop_gain_results_minload[1])
            self.loop_gain_phase_minload = self.loop_gain_results_minload[2] # in degree
            if self.loop_gain_mag_minload[0] < 0: # if DC gain is smaller than 0 dB
                self.phase_margin_minload = 0 # phase margin becomes meaningless 
            else:  
                try:
                    idx = [i for i,j in enumerate(self.loop_gain_mag_minload[:-1] * self.loop_gain_mag_minload[1:]) if j<0][0]+1 
                    phase_margin_minload = np.min(self.loop_gain_phase_minload[:idx]) + 180
                except: # this rarely happens: unity gain is larger than the frequency sweep
                    idx = len(self.loop_gain_phase_minload)
                    phase_margin_minload = np.min(self.loop_gain_phase_minload[:idx]) + 180
                if phase_margin_minload > 180 or phase_margin_minload < 0:
                    self.phase_margin_minload = 0
                else:
                    self.phase_margin_minload = phase_margin_minload
            # pdb.set_trace()
            return {
            'Vdrop': self.Vdrop*1e3,
            # 'Vload_reg_delta': self.Vload_reg_delta*1e3,
            'mPSRR_maxload_worst_10kHz': -20*np.log10(self.PSRR_maxload_worst_10kHz),
            'mPSRR_maxload_worst_1MHz': -20*np.log10(self.PSRR_maxload_worst_1MHz),
            'mPSRR_maxload_worst_above_1MHz': -20*np.log10(self.PSRR_maxload_worst_above_1MHz),
            
            'mPSRR_minload_worst_10kHz': -20*np.log10(self.PSRR_minload_worst_10kHz),
            'mPSRR_minload_worst_1MHz': -20*np.log10(self.PSRR_minload_worst_1MHz),
            'mPSRR_minload_worst_above_1MHz': -20*np.log10(self.PSRR_minload_worst_above_1MHz),
            
            'phm_maxload': self.phase_margin_maxload, 
            'phm_minload': self.phase_margin_minload
            }
            
        else:
            # use parse output here
            freq, vout,  ibias, dc_sweep_interval, dc_sweep_output = self.parse_output(output_path)
            # gain = self.find_ac_gain(vout)
            gain, max_swing, min_swing = self.find_dc_vals(dc_sweep_interval, dc_sweep_output)
            ugbw = self.find_ugbw(freq, vout)
            phm = self.find_phm(freq, vout)
            voltage_swing = np.abs(max_swing - min_swing)
            tran_path = os.path.join(output_path,"tran.csv")
            tran_meas = self.get_tran_stable_meas(tran_path)
            t_settle = tran_meas["settlingTime"]
            sr_settle = tran_meas["SR"]


            spec = dict(
                ugbw=ugbw,
                gain=gain,
                phm=phm,
                ibias=ibias,
                vswing=voltage_swing,
                t_settle=t_settle
                # max_swing=max_swing,
                # min_swing=min_swing,
            )
            
        return spec
    
    #comparator
    def find_inoise(self, output_path, noise_freq):
        noise_fname = os.path.join(output_path, "tran.csv")
        if not os.path.isfile(noise_fname):
            delay = 1000
            power = 150
        else:
            noise_raw_outputs = np.genfromtxt(noise_fname, skip_header=0)
            delay = noise_raw_outputs[1] / (1e-12)
            power = -1 * noise_raw_outputs[3] / (1e-12)
            if np.isnan(delay):
                delay = 1000
            if np.isnan(power):
                power = 150
        return delay, power
    
    
    #opamps
    #aggregate the opamp results
    def parse_output(self, output_path):

        ac_fname = os.path.join(output_path, 'ac.csv')
        dc_fname = os.path.join(output_path, 'dc.csv')
        dc_sweep_fname = os.path.join(output_path, 'dc_sweep.csv')
        

        if not os.path.isfile(ac_fname) or not os.path.isfile(dc_fname) or not os.path.isfile(dc_sweep_fname):
            print("ac/dc/dc_sweep file doesn't exist: %s" % output_path)

        ac_raw_outputs = np.genfromtxt(ac_fname, skip_header=1)
        dc_raw_outputs = np.genfromtxt(dc_fname, skip_header=1)
        dc_sweeep_raw_outputs = np.genfromtxt(dc_sweep_fname, skip_header=1)
        freq = ac_raw_outputs[:, 0]
        vout_real = ac_raw_outputs[:, 1]
        vout_imag = ac_raw_outputs[:, 2]
        vout = vout_real + 1j*vout_imag
        ibias = -dc_raw_outputs[1]
        dc_sweep_interval = dc_sweeep_raw_outputs[1:, 0] - dc_sweeep_raw_outputs[:-1, 0]
        dc_sweep_vout = dc_sweeep_raw_outputs[:, 1]

        return freq, vout, ibias, dc_sweep_interval, dc_sweep_vout
    
    def find_ac_gain (self, vout):
        return np.abs(vout)[0]
    
    def find_dc_vals(self, dc_sweep_interval, dc_sweep_output):
        output_interval = dc_sweep_output[1:] - dc_sweep_output[:-1]
        gains = output_interval/ dc_sweep_interval
        gain = np.max(np.abs(gains))
        gain_idx = np.argmax(np.abs(gains))
        gain_th = gain / np.sqrt(2)
        swing_range_idx = np.where(np.abs(gains) > gain_th)[0]
        if len(swing_range_idx) == 0:
            vcm = dc_sweep_output[gain_idx]
            return gain, vcm, vcm
        else:
            min_swing = dc_sweep_output[swing_range_idx[0]]
            max_swing = dc_sweep_output[swing_range_idx[-1]]
        return gain, max_swing, min_swing
        

    def find_ugbw(self, freq, vout):
        gain = np.abs(vout)
        ugbw, valid = self._get_best_crossing(freq, gain, val=1)
        if valid:
            return ugbw
        else:
            return freq[0]

    def find_phm(self, freq, vout):
        gain = np.abs(vout)
        phase = np.angle(vout, deg=False)
        phase = np.unwrap(phase) # unwrap the discontinuity
        phase = np.rad2deg(phase) # convert to degrees
        #
        # plt.subplot(211)
        # plt.plot(np.log10(freq[:200]), 20*np.log10(gain[:200]))
        # plt.subplot(212)
        # plt.plot(np.log10(freq[:200]), phase)

        phase_fun = interp.interp1d(freq, phase, kind='quadratic')
        ugbw, valid = self._get_best_crossing(freq, gain, val=1)
        if valid:
            if phase_fun(ugbw) > 0:
                return -180+phase_fun(ugbw)
            else:
                return 180 + phase_fun(ugbw)
        else:
            return -180

    def get_tran_stable_meas(self, path):
        meas = {}
        d0 = 0.01  # Settling threshold
        time_data, vin_data, vout_data = extract_tran_data(path)  # Extract transient data
        if time_data is None:
            return None

        # Analyze amplifier performance and extract stability and slope metrics
        d0_settle, d1_settle, d2_settle, stable, SR_p, settling_time_p, SR_n, settling_time_n = analyze_amplifier_performance(vin_data, vout_data, time_data, d0)
        # print(d0_settle, d1_settle, d2_settle, stable, SR_p, settling_time_p, SR_n, settling_time_n)

        # Take the absolute values of the settling and slope values
        d0_settle = abs(d0_settle)
        d1_settle = abs(d1_settle)
        d2_settle = abs(d2_settle)
        SR_n = abs(SR_n)
        SR_p = abs(SR_p)
        settlingTime_p = abs(settling_time_p)
        settlingTime_n = abs(settling_time_n)

        # Handle NaN values for d0_settle
        if math.isnan(d0_settle):
            d0_settle = 10  # Assign a penalty value if d0_settle is NaN

        # Handle NaN values for d1_settle and d2_settle
        if math.isnan(d1_settle) or math.isnan(d2_settle):
            if math.isnan(d1_settle):
                d0_settle += 10  # Apply penalty if d1_settle is NaN
            if math.isnan(d2_settle):
                d0_settle += 10  # Apply penalty if d2_settle is NaN
            d_settle = d0_settle
        else:
            d_settle = max(d0_settle, d1_settle, d2_settle)  # Take the maximum settling value

        # Handle NaN values for SR (Slew Rate)
        if math.isnan(SR_p) or math.isnan(SR_n):
            SR = -d_settle  # Assign penalty if SR is not available
        else:
            SR = min(SR_p, SR_n)  # Take the minimum SR value

        # Handle NaN values for settling times
        if math.isnan(settlingTime_p) or math.isnan(settlingTime_n):
            settlingTime = d_settle  # Assign penalty if settling time is NaN
        else:
            settlingTime = max(settlingTime_p, settlingTime_n)  # Take the maximum settling time

        # Store the calculated metrics in the `meas` dictionary
        meas['d_settle'] = d_settle
        meas['SR'] = SR
        meas['settlingTime'] = settlingTime
        # print(meas['settlingTime'])
        return meas

    def _get_best_crossing(cls, xvec, yvec, val):
        interp_fun = interp.InterpolatedUnivariateSpline(xvec, yvec)

        def fzero(x):
            return interp_fun(x) - val

        xstart, xstop = xvec[0], xvec[-1]
        try:
            return sciopt.brentq(fzero, xstart, xstop), True
        except ValueError:
            # avoid no solution
            # if abs(fzero(xstart)) < abs(fzero(xstop)):
            #     return xstart
            return xstop, False
    

class TwoStageMeasManager(object):

    def __init__(self, design_specs_fname):
        self.design_specs_fname = design_specs_fname
        with open(design_specs_fname, 'r') as f:
            self.ver_specs = yaml.load(f)

        self.spec_range = self.ver_specs['spec_range']
        self.params = self.ver_specs['params']

        self.params_vec = {}
        self.search_space_size = 1
        for key, value in self.params.items():
            if value is not None:
                # self.params_vec contains keys of the main parameters and the corresponding search vector for each
                self.params_vec[key] = np.arange(value[0], value[1], value[2]).tolist()
                self.search_space_size = self.search_space_size * len(self.params_vec[key])

        self.measurement_specs = self.ver_specs['measurement']
        root_dir = self.measurement_specs['root_dir'] + "_" + time.strftime("%d-%m-%Y_%H-%M-%S")
        num_process = self.measurement_specs['num_process']

        self.netlist_module_dict = {}
        for netlist_kwrd, netlist_val in self.measurement_specs['netlists'].items():
            netlist_module = importlib.import_module(netlist_val['wrapper_module'])
            netlist_cls = getattr(netlist_module, netlist_val['wrapper_class'])
            self.netlist_module_dict[netlist_kwrd] = netlist_cls(num_process=num_process,
                                                                 design_netlist=netlist_val['cir_path'],
                                                                 root_dir=root_dir)

    def evaluate(self, design):
        state_dict = dict()
        for i, key in enumerate(self.params_vec.keys()):
            state_dict[key] = self.params_vec[key][design[i]]
        state = [state_dict]
        dsn_names = [design.id]
        results = {}
        for netlist_name, netlist_module in self.netlist_module_dict.items():
            results[netlist_name] = netlist_module.run(state, dsn_names)

        specs_dict = self._get_specs(results)
        specs_dict['cost'] = self.cost_fun(specs_dict)
        return specs_dict

    def _get_specs(self, results_dict):
        fdbck = self.measurement_specs['tb_params']['feedback_factor']
        tot_err = self.measurement_specs['tb_params']['tot_err']

        ugbw_cur = results_dict['ol'][0][1]['ugbw']
        gain_cur = results_dict['ol'][0][1]['gain']
        phm_cur = results_dict['ol'][0][1]['phm']
        ibias_cur = results_dict['ol'][0][1]['Ibias']

        # common mode gain and cmrr
        cm_gain_cur = results_dict['cm'][0][1]['cm_gain']
        cmrr_cur = 20 * np.log10(gain_cur / cm_gain_cur)  # in db
        # power supply gain and psrr
        ps_gain_cur = results_dict['ps'][0][1]['ps_gain']
        psrr_cur = 20 * np.log10(gain_cur / ps_gain_cur)  # in db

        # transient settling time and offset calculation
        t = results_dict['tran'][0][1]['time']
        vout = results_dict['tran'][0][1]['vout']
        vin = results_dict['tran'][0][1]['vin']

        tset_cur = self.netlist_module_dict['tran'].get_tset(t, vout, vin, fdbck, tot_err=tot_err)
        offset_curr = abs(vout[0] - vin[0] / fdbck)

        specs_dict = dict(
            gain=gain_cur,
            ugbw=ugbw_cur,
            pm=phm_cur,
            ibias=ibias_cur,
            cmrr=cmrr_cur,
            psrr=psrr_cur,
            offset_sys=offset_curr,
            tset=tset_cur,
        )

        return specs_dict

    def compute_penalty(self, spec_nums, spec_kwrd):
        if type(spec_nums) is not list:
            spec_nums = [spec_nums]
        penalties = []
        for spec_num in spec_nums:
            penalty = 0
            spec_min, spec_max, w = self.spec_range[spec_kwrd]
            if spec_max is not None:
                if spec_num > spec_max:
                    # penalty += w*abs((spec_num - spec_max) / (spec_num + spec_max))
                    penalty += w * abs(spec_num - spec_max) / abs(spec_num)
            if spec_min is not None:
                if spec_num < spec_min:
                    # penalty += w*abs((spec_num - spec_min) / (spec_num + spec_min))
                    penalty += w * abs(spec_num - spec_min) / abs(spec_min)
            penalties.append(penalty)
        return penalties

    def cost_fun(self, specs_dict):
        """
        :param design: a list containing relative indices according to yaml file
        :param verbose:
        :return:
        """
        cost = 0
        for spec in self.spec_range.keys():
            penalty = self.compute_penalty(specs_dict[spec], spec)[0]
            cost += penalty

        return cost
