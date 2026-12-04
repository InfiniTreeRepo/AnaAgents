# Third-party components

| Component | Where | Source | License |
|---|---|---|---|
| SKY130 device models | `layout-aware/eval_engines/pdk/sky130A/` | [google/skywater-pdk](https://github.com/google/skywater-pdk) | Apache 2.0 ([text](third_party/licenses/SKY130_PDK_LICENSE.txt)) |
| PPAAS ngspice evaluation engine (`CircuitClass.py`, `ngspice_wrapper_parallel.py`), LDO netlist | `layout-aware/eval_engines/ngspice/` | PPAAS (Kim et al., ICCAD 2025), partly adapted from [AutoCkt](https://github.com/ksettaluri6/AutoCkt) | see note below |
| Bandgap reference netlist (bgr_ldo_sar) | `layout-aware/.../netlist/bgr_silicon_vlsi/` | [silicon-vlsi/BGR_DESIGN_SKY130nm](https://github.com/silicon-vlsi/BGR_DESIGN_SKY130nm) | no license declared upstream; see that directory's `NOTICE` |
| SAR comparator netlist (bgr_ldo_sar) | `layout-aware/.../netlist/sar_adc1/` | [iic-jku SKY130_SAR-ADC1](https://github.com/iic-jku/SKY130_SAR-ADC1) | Apache 2.0 (`LICENSE` in that directory) |

The `afe_chain` and `refdac_big` netlists, the reference generator and CDAC of
`bgr_ldo_sar`, and the composition of all three benchmarks are original to this
repository and covered by its Apache 2.0 license. Each benchmark directory's `NOTICE`
records how its netlist was built.

**PPAAS.** The PPAAS repository does not declare a license. Its two engine
files are included, with attribution to the PPAAS authors, so the benchmarks
run out of the box. They are modified for this repository: measurement parsers
for the benchmarks here were added, a timeout was put on each ngspice call, and
debugger breakpoints (`pdb.set_trace()`) that hang batch runs were disabled.
