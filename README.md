# momem — EM field simulator interface for TheSyDeKick

Method of Momentum EM simulation interface package for The System
Development Kit (TheSyDeKick). The entity provides one interface over four
EM field simulators; the simulator is selected with the `model` property,
and the simulation is driven the same way for all of them:

| `model` | Simulator | Type |
|---|---|---|
| `ads` | Keysight ADS Momentum | Commercial, through Virtuoso/AEL |
| `emx` | EMX | Commercial, through Virtuoso GDS extraction |
| `palace` | Palace (FEM) | Open source, through the setupEM/gds2palace workflow |
| `openems` | openEMS (FDTD) | Open source, through the PDK's openEMS workflow |

The entity extracts (or receives) the layout, drives the selected solver on
the frequency plan of the simulation command, and reads the Touchstone
result into `self.extracts.Members['net']` as a `scikit-rf` Network. The
simulation output always lands in the simulation folder of the parent
entity (simpath), and the final wrapper netlist (palace) is delivered into
the spice folder of the parent entity as `<entity name>.inc` (or
`.ngcir` for ngspice) - no manual renaming is needed.

No PDK is assumed: the entity makes no default assumptions about the PDK.
Every PDK-dependent input - the PDK folder, the solver stackup files, the
openEMS workflow folder, and the layer names and numbers in the port
definitions - must be given explicitly via the simulation command or an
environment variable; a missing input stops the simulation with an error.

## Usage

The entity is used from a TheSyDeKick testbench: set the simulator with
`model`, attach a `momem_simcmd` with the frequency plan and the
simulator-specific options, and call `run_momem()`. The result is a
`scikit-rf` Network in `self.extracts.Members['net']`.

```python
from momem import momem
from momem.momem_simcmd import momem_simcmd

class my_inductor(momem):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model = 'palace'          # 'ads', 'emx', 'palace' or 'openems'
        # The frequency plan follows the swpstart/swpstop/swpstep
        # convention of all simulators; impedance is the port reference.
        _ = momem_simcmd(self, impedance=50,
                         swpstart=1e9, swpstop=10e9, swpstep=0.09e9)

tb = my_inductor()
tb.run_momem()                          # simulate and read the results
sparams = tb.extracts.Members['net']    # scikit-rf Network of the run
```

Set `preserve_momemfiles=True` to keep all files of the simulation folder
(default: everything but the Touchstone result is removed after the run).

The simulators share the frequency plan and the port reference impedance;
each has its own layout source and its own options, all carried by
`momem_simcmd`.

## Simulator: palace

Palace (FEM) through the klayout_em_export/setupEM/gds2palace workflow.
Ports are placed automatically from the net labels of the layout
(in-plane ports get a drawn feed stub), PDK devices are replaced with EM
ports, and the run produces the Touchstone results and — on request — the
circuit wrapper netlist with the PDK device models.

```python
_ = momem_simcmd(self, impedance=50,
                 swpstart=1e9, swpstop=10e9, swpstep=0.09e9,
                 fsweeptype='linear',            # or 'log'
                 gdsfile='my_layout.gds',        # or extract from Virtuoso
                 stackup='pdk_FEM_stackup.xml',  # the FEM stackup XML of the PDK
                                                 # (as shipped with setupEM)
                 pins=['rf_in', 'rf_out'],       # EM ports from these net labels
                 pin_dirs=['-X', 'X'],           # X,-X,Y,-Y in-plane, Z,-Z via
                 margin=50.0, feed_gap=2.0,
                 circuit='ngspice',              # wrapper netlist: ngspice,
                 netlist_dir='')                 # vacask or spectre; default
                                                 # destination: <entitypath>/spice,
                                                 # delivered as <entity name>.inc
```

Requirements: the PDK in `$PDK_ROOT/$PDK` (open_pdks convention), the
klayout_em_export salt package (`KLAYOUT_EM_EXPORT_PLUGIN`, or
`$VIRTUOSO_DIR/.klayout/salt/klayout_em_export`), the FEM stackup XML
(simcmd `stackup` or `PALACE_STACKUP`), and the palace venv on the PATH
(`setupEM`, `gds2palace`, `run_palace`, `resultViewer`). The solver run
needs Linux. The layout GDS is a required input: give it in the simcmd
(`gdsfile`) or as the `gdsfile` attribute of the entity - no default is
assumed and nothing is extracted from Virtuoso.

## Simulator: openems

openEMS (FDTD) through the openEMS workflow modules of the PDK. The ports
are defined explicitly on the layer stack (the workflow has no net-label
port placement), and a 2-port run reports the differential inductor point
metrics (L, Q, R).

```python
_ = momem_simcmd(self, impedance=50,
                 swpstart=0, swpstop=10e9, swpstep=0.025e9,
                 gdsfile='my_layout.gds',
                 stackup='pdk_openems_stackup.xml',  # the openEMS stackup XML of the PDK
                 workflowdir='$PDK_ROOT/$PDK/libs.tech/openems/pdk_openems/workflow',
                 openems_ports=[
                     {'portnumber': 1, 'voltage': 1, 'port_Z0': 50,
                      'source_layernum': 1, 'from_layername': 'GND',
                      'to_layername': 'Metal1', 'direction': 'z'},
                     {'portnumber': 2, 'voltage': 1, 'port_Z0': 50,
                      'source_layernum': 2, 'from_layername': 'GND',
                      'to_layername': 'Metal1', 'direction': 'z'}],
                 margin=200,                      # FDTD boundary margin, um
                 cells_per_wavelength=20,
                 energy_limit=-50,
                 f_target=10e9)                   # frequency of the L/Q/R metrics
```

Requirements: the openEMS workflow folder of the PDK (simcmd `workflowdir`
or the `OPENEMS_WORKFLOW` environment variable - no default is assumed),
and the openEMS Python bindings importable in the Python of the run. The FDTD
excitation is Gaussian: an `fsweeptype='log'` request warns and samples
the range linearly. There is no wrapper netlist and no result viewer; the
Touchstone result is the deliverable.

## Simulators: ads and emx

The commercial simulators are driven through Virtuoso. ads links the OA
design and generates the simulation input files with an AEL script; emx
extracts the GDS with strmout and runs the `emx` command. Their options
carry in `momem_simcmd` as well — for emx e.g. `port_map`, `edge_width`,
`thickness`, `via_separation`, `quasistatic`, `parallel`; for ads
`edge_mesh`, `mesh_cells`, `TL_mesh_cells`.

Environment variables:

| Simulator | Required environment |
|---|---|
| ads | `VIRTUOSO_DIR`, `ADSSUBSTRATEFILE`, `EMSTATEFILE` |
| emx | `VIRTUOSO_DIR`, `EMX_PROC`, `TECHLIB`, `LAYERMAP_PATH` |
| palace | `PDK_ROOT`, `PDK`, `KLAYOUT_EM_EXPORT_PLUGIN` or `VIRTUOSO_DIR`, palace venv on PATH |
| openems | `OPENEMS_WORKFLOW` (or simcmd `workflowdir`), `OPENEMS_STACKUP` (or simcmd `stackup`), openEMS Python bindings |

The initial setup of the ads interface (the `emStateFile.xml` template) is
described in `doc/source/initial_setup_tutorial.rst`; build the
documentation with `./configure && make doc`.

## Simulation command parameters

`momem_simcmd` carries the options of all simulators; parameters of other
simulators are ignored. The common ones:

- `impedance` — port reference impedance in ohm (default 50)
- `swpstart`, `swpstop`, `swpstep` — the frequency sweep in Hz (or
  `swpvalues` for an explicit list; palace and openems degrade it to
  min..max with `len(swpvalues)` points)
- `gdsfile` — the layout to simulate; required for palace and openems
  (no default is assumed, nothing is extracted from Virtuoso)
- `stackup` — the solver stackup file (palace: the FEM XML, openems: the
  openEMS XML)
- `timeout` — seconds before the solver steps give up (default 3600)
- `preview` — openems: structure preview only; palace: mesh-only run

See the docstrings of `momem.momem_simcmd` and the simulator classes
(`momem/ads/ads.py`, `momem/emx/emx.py`, `momem/palace/palace.py`,
`momem/openems/openems.py`) for the full parameter reference.

## Contributions and acknowledgements

- Initially written by Veeti Lahtinen and Kaisa Ryynänen, 2021 (ads,
  interface), Veeti Lahtinen, 2024 (emx).
- Palace and openEMS interfaces initially written by Miikka Mäki
  (miikka.maki@aalto.fi), 2026.

