"""
========
openems_module
========

The openEMS (FDTD) backend of the momem entity's openems interface: the
gds2openEMS workflow modules (the pip package gds2openEMS) read the
stackup XML and the GDS, build the FDTD model from explicit port
definitions, excite every port in turn, and post-process the S-parameters
of all port pairs into a Touchstone file.
The point metrics of the run are general: the Z- and Y-parameter matrices
of the port set at `f_target` for any port count, and for one or two
ports the series device equivalent - L or C by the sign of the reactance
(inductor, capacitor or resonator alike), with the series R and the Q
factor.

On request (`circuit`) the module also writes the SPICE equivalent
circuit of the EM result (ngspice or vacask): the Y-parameters at
`f_target` synthesized into a self-contained subckt of primitive
elements, written next to the Touchstone result and delivered into the
spice folder of the entity under its name - the same delivery the Palace
interface gives its wrapper netlist.

The ports are explicit (`ports`, a list of the workflow's simulation_port
keyword arguments as dicts) - the openEMS workflow has no net-label port
placement and no PDK device replacement, and the Gaussian excitation
samples the frequency range linearly: the openems interface top level
warns about these when they are steered at this backend.

Direct usage (the momem openems interface is the normal entry point):

    from momem.openems.openems_module import openems_module
    sim = openems_module()          # the workflow modules come from the
    sim.gdsfile = 'my_layout.gds'   # gds2openEMS package (pip install gds2openEMS)
    sim.stackupfile = 'pdk_openems_stackup.xml'  # the openEMS stackup XML of the PDK
    sim.ports = [ {'portnumber': 1, 'voltage': 1, 'port_Z0': 50,
                   'source_layernum': 1, 'from_layername': 'GND',
                   'to_layername': 'Metal1', 'direction': 'z'}, ... ]
    # (layer names and numbers as defined by the openEMS stackup of the PDK)
    sim.fstart, sim.fstop, sim.numfreq = 0, 10e9, 401
    sim.run_sim()                       # -> sim.results, sim.em_metrics
    sim.circuit = 'ngspice'             # or 'vacask': the SPICE equivalent circuit
    sim.make_netlist()                  # -> sim.netlists, written next to the
                                        #    Touchstone and delivered into the
                                        #    spice folder as <netlist_name>.ngcir
                                        #    (.inc for vacask). The subckt has one
                                        #    pin per port (p<portnumber>), and its
                                        #    ground is the SPICE node 0:
                                        #    X1 <in> <out> <netlist_name>

Initially written by Miikka Mäki miikka.maki@aalto.fi, 2026.
Built on the openEMS solver (www.openems.de) and the gds2openEMS workflow
modules.
"""

import os
import re
import sys

_THESDKROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                            '..', '..', '..', 'thesdk'))
for _candidate in (_THESDKROOT,
                   os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                 '..', '..', 'thesdk'))):
    if os.path.isdir(_candidate) and _candidate not in sys.path:
        sys.path.append(_candidate)

from thesdk import *

import numpy as np

# Circuit simulators of the equivalent-circuit netlist (make_netlist)
SPICE_SIMULATORS = ("ngspice", "vacask")

# Element-value floors of the equivalent-circuit synthesis: an admittance
# or impedance part below the floor is a numerical zero - an open shunt or
# a plain series connection - not an element
SHUNT_FLOOR = 1e-15     # siemens
SERIES_FLOOR = 1e-15    # ohm


class openems_module(thesdk):
    '''openEMS FDTD simulation of a layout: explicit ports on the layer
    stack, a Gaussian excitation on a linear frequency grid, Touchstone
    output, the point metrics of the port set (Z/Y matrices, and for one
    or two ports the series device equivalent) and the SPICE equivalent
    circuit of the result on request.'''

    def __init__(self, *arg):
        self.print_log(type='I', msg='Initializing %s' % (__name__))
        self.proplist = []              # Properties that can be propagated from parent
        self.IOS = Bundle()
        self.IOS.Members['Z'] = IO()    # Results of the simulation
        self.model = 'py'               # Can be set externally, but is not propagated
        self.par = False                # By default, no parallel processing
        self.queue = []                 # By default, no parallel processing

        # -- setup --
        self.gdsfile = ''        # The layout to simulate (GDS)
        self.cell = ''           # Top cell (default: the only top cell)
        self.stackupfile = ''    # The openEMS stackup XML of the PDK
        self.ports = []          # Explicit port definitions (dicts, see the module
                                 # docstring), in portnumber order
        self.outdir = ''         # Where the results go (default: simulations/)
        self.margin = 200        # Simulation boundary margin around the layout, um
        self.unit = 1e-6
        self.merge_polygon_size = 1.0
        self.preprocess = False  # Merge nearby polygons when reading the GDS
        self.reciprocity = False  # Assume a symmetric 2-port: only the first port
                                  # is excited, S12 := S21 and S22 := S11 (about
                                  # half the run time; a warning is logged)
        self._workflow_version = ''  # gds2openEMS package version of the run
                                     # (log line and em_result)

        # -- frequency sweep (Gaussian excitation on a linear grid) --
        self.fstart = 0
        self.fstop = 10e9
        self.numfreq = 401
        self.fsweeptype = 'linear'   # only linear: a log sweep warns and runs linear

        # -- FDTD mesh and solver --
        self.boundaries = ['PEC', 'PEC', 'PEC', 'PEC', 'PEC', 'PEC']
        self.cells_per_wavelength = 20
        self.energy_limit = -50
        self.refined_cellsize = 1.0
        self.preview = False           # Structure preview only, no solver run
        self.postprocess_only = False  # Post-process existing data, no solver run
        self.timeout = 3600.0

        # -- post-processing --
        self.point_metrics = 'auto'   # 'none', 'z' or 'auto' ('inductor' is the
                                      # legacy alias of 'auto'): the Z/Y matrices
                                      # at f_target for any port count, and for
                                      # one or two ports the series device
                                      # equivalent (L or C, R, Q)
        self.f_target = 10e9          # Frequency of the point metrics, Hz

        # -- equivalent circuit (make_netlist) --
        self.circuit = ''             # ngspice or vacask ('': no netlist)
        self.netlist_dir = ''         # Destination folder of the netlist copy
                                      # (default: the nearest spice folder above
                                      # the simulation folder)
        self.netlist_name = ''        # Basename of the delivered netlist copy,
                                      # without the extension (default:
                                      # model_basename)

        # -- results --
        self.model_basename = 'em_model'
        self.sim_path = ''            # Simulation folder (default: <outdir>/<model_basename>)
        self.results = []             # Touchstone files of the run
        self.netlists = []            # Netlist files make_netlist wrote next to the result
        self.em_metrics = {}          # The point metrics (Z/Y at f_target, plus the
                                      # 1-2 port device equivalent)
        self.em_result = {}           # Raw info of the run (paths, ports)
        self._log_warned = False      # The log-sweep warning, once per instance

        if len(arg) >= 1:
            parent = arg[0]
            self.copy_propval(parent, self.proplist)
            self.parent = parent

        self.init()

    def init(self):
        pass  # Currently nothing to add

    # Alternative property names
    @property
    def gds_filename(self):
        """Alias of `gdsfile`."""
        return self.gdsfile

    @gds_filename.setter
    def gds_filename(self, value):
        self.gdsfile = value

    @property
    def preview_only(self):
        """Alias of `preview`."""
        return self.preview

    @preview_only.setter
    def preview_only(self, value):
        self.preview = value

    @property
    def inductor_metrics(self):
        """Boolean alias of `point_metrics`: True reads as 'auto',
        False as 'none'."""
        return self._metrics_mode() != 'none'

    @inductor_metrics.setter
    def inductor_metrics(self, value):
        self.point_metrics = 'auto' if value else 'none'

    # ------------------------------------------------------------ imports --

    def _workflow(self):
        """(openEMS class, workflow modules) of the gds2openEMS package: the
        stackup and GDS readers, the simulation setup and the S-parameter
        utilities of the openEMS workflow. The imports are deferred to the
        run, so the entity imports without openEMS installed."""
        try:
            import gds2openEMS
        except ImportError as error:
            raise ImportError(
                "the gds2openEMS package is needed (pip install gds2openEMS): "
                f"{error}") from None
        try:
            from openEMS import openEMS
        except ImportError as error:
            raise ImportError(f"the openEMS Python bindings are needed: {error}") from None
        version = getattr(gds2openEMS, '__version__', '')
        self._workflow_version = 'gds2openEMS' + (f' {version}' if version else '')
        self.print_log(type='I', msg=f"openEMS workflow modules: {self._workflow_version}")
        return dict(openEMS=openEMS,
                    stackup_reader=gds2openEMS.stackup_reader,
                    gds_reader=gds2openEMS.gds_reader,
                    utilities=gds2openEMS.utilities,
                    simulation_setup=gds2openEMS.simulation_setup,
                    meshlines=gds2openEMS.util_meshlines)

    # --------------------------------------------------------------- ports --

    def _sorted_ports(self):
        """The port definitions in portnumber order."""
        def number(definition):
            try:
                return int(definition['portnumber'])
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"a port definition without an integer 'portnumber': "
                                 f"{definition}") from None
        return sorted(self.ports, key=number)

    def _simulation_ports(self, simulation_setup):
        """The workflow's all_simulation_ports object from the `ports`
        definitions (dicts, see the module docstring). A run without ports
        is an error: it would simulate nothing."""
        if not self.ports:
            raise ValueError("no ports - define self.ports (a list of dicts with "
                             "portnumber, voltage, port_Z0, source_layernum, "
                             "from_layername, to_layername, direction)")
        simulation_ports = simulation_setup.all_simulation_ports()
        for definition in self._sorted_ports():
            simulation_ports.add_port(simulation_setup.simulation_port(**definition))
        return simulation_ports

    # --------------------------------------------------------- make setup --

    def make_em_setup(self):
        '''Validate the inputs of run_sim and prepare the simulation folder.
        There is no solver model file on this side: the ports, the stackup
        and the GDS are read inside the run. A log sweep request warns and
        runs linear (the FDTD excitation is Gaussian).

        Returns
        -------
        dict
            The resolved paths and the port count.
        '''
        if not (self.gdsfile and os.path.isfile(os.path.expanduser(self.gdsfile))):
            raise FileNotFoundError(f"no such layout: {self.gdsfile!r} - set self.gdsfile")
        if not (self.stackupfile and os.path.isfile(os.path.expanduser(self.stackupfile))):
            raise FileNotFoundError(
                f"no such stackup: {self.stackupfile!r} - set self.stackupfile "
                "(the openEMS stackup XML of the PDK)")
        if not self.ports:
            raise ValueError("no ports - define self.ports (a list of dicts with "
                             "portnumber, voltage, port_Z0, source_layernum, "
                             "from_layername, to_layername, direction)")
        if self.fsweeptype not in ('linear', 'log'):
            raise ValueError(f"fsweeptype {self.fsweeptype!r} is not one of linear, log")
        if self.point_metrics not in ('none', 'z', 'auto', 'inductor'):
            raise ValueError(f"point_metrics {self.point_metrics!r} is not one of "
                             "none, z, auto")
        if self.reciprocity and len(self.ports) != 2:
            raise ValueError(
                f"reciprocity assumes a symmetric 2-port (got {len(self.ports)} ports)")
        if self.fsweeptype == 'log' and not self._log_warned:
            self._log_warned = True
            self.print_log(type='W', msg="openEMS excites with a Gaussian pulse and "
                                         "samples the range linearly: the log sweep "
                                         "runs as linear")
        self.sim_path = os.path.abspath(os.path.expanduser(
            self.sim_path or os.path.join(self.outdir or 'simulations',
                                          self.model_basename)))
        os.makedirs(self.sim_path, exist_ok=True)
        self.em_result = {'gds': os.path.abspath(os.path.expanduser(self.gdsfile)),
                          'stackup': os.path.abspath(os.path.expanduser(self.stackupfile)),
                          'nports': len(self.ports),
                          'sim_path': self.sim_path}
        self.print_log(type='I', msg=f"openEMS setup: {len(self.ports)} ports, "
                                     f"{self.fstart:g} .. {self.fstop:g} Hz, "
                                     f"{self.numfreq} points, point metrics: "
                                     f"{self._metrics_mode()}\n  results in {self.sim_path}")
        return self.em_result

    # ------------------------------------------------------------- run --

    def run_sim(self, timeout=None):
        '''Simulate the layout with openEMS: read the stackup and the GDS,
        size the FDTD mesh from the wavelength at `fstop` in dielectric and
        the cells per wavelength, excite every port in turn
        (util_simulation_setup) - only the first port when `reciprocity`
        assumes a symmetric 2-port - then post-process: the S-parameters of
        all port pairs into a Touchstone file, and the point metrics at
        `f_target` - the Z/Y matrices of the port set, and for one or two
        ports the series device equivalent (L or C, R, Q).
        Sets `results` (the Touchstone files) and `em_metrics`.

        Parameters
        ----------
        timeout : float
            Reserved for the solver steps (default: the `timeout` property).

        Returns
        -------
        dict
            Paths and results of the run: the simulation folder, the
            Touchstone files, and the point metrics.
        '''
        timeout = timeout or self.timeout
        tools = self._workflow()
        self.make_em_setup()
        stackup_reader = tools['stackup_reader']
        gds_reader = tools['gds_reader']
        simulation_setup = tools['simulation_setup']
        util_meshlines = tools['meshlines']

        simulation_ports = self._simulation_ports(simulation_setup)
        numbers = [int(definition['portnumber']) for definition in self._sorted_ports()]

        # get technology stackup data
        materials_list, dielectrics_list, metals_list = stackup_reader.read_substrate(
            os.path.expanduser(self.stackupfile))
        # get list of layers from technology
        layernumbers = metals_list.getlayernumbers()
        layernumbers.extend(simulation_ports.portlayers)

        # read geometries from GDSII, only purpose 0
        gds_kwargs = dict(purposelist=[0], metals_list=metals_list,
                          preprocess=self.preprocess,
                          merge_polygon_size=self.merge_polygon_size)
        if self.cell:
            gds_kwargs['cellname'] = self.cell
        allpolygons = gds_reader.read_gds(os.path.expanduser(self.gdsfile),
                                          layernumbers, **gds_kwargs)

        # calculate maximum cellsize from wavelength in dielectric
        wavelength_air = 3e8 / self.fstop / self.unit
        max_cellsize = wavelength_air / (np.sqrt(materials_list.eps_max)
                                         * self.cells_per_wavelength)

        FDTD = tools['openEMS'](EndCriteria=np.exp(self.energy_limit / 10 * np.log(10)))
        FDTD.SetGaussExcite((self.fstart + self.fstop) / 2, (self.fstop - self.fstart) / 2)
        FDTD.SetBoundaryCond(self.boundaries)

        # create a simulation per excited port, return value is a list of data
        # paths, one for each excitation
        zero_voltage = [int(definition['portnumber']) for definition in self._sorted_ports()
                        if float(definition.get('voltage', 1)) == 0]
        if zero_voltage:
            raise ValueError(
                f"port(s) {zero_voltage} have voltage=0: they are not excited, and "
                "the S-parameters of a never-excited port do not exist - give "
                "every port a non-zero voltage")
        active = [definition for definition in self._sorted_ports()
                  if float(definition.get('voltage', 1)) != 0]
        if self.reciprocity:
            self.print_log(type='W', msg=
                "reciprocity: assuming a symmetric 2-port - only port "
                f"{numbers[0]} is excited, S12 := S21 and S22 := S11. This is only "
                "valid when the two ports really are equivalent (mirrored geometry, "
                "same metal and reference impedance, no asymmetric fill or "
                "neighbours).")
            active = active[:1]    # the second half of the runs is skipped
        data_paths = []
        for definition in active:
            excite_ports = [int(definition['portnumber'])]
            FDTD = simulation_setup.setupSimulation(
                excite_ports, simulation_ports, FDTD, materials_list,
                dielectrics_list, metals_list, allpolygons, max_cellsize,
                self.refined_cellsize, self.margin, self.unit,
                xy_mesh_function=util_meshlines.create_xy_mesh_from_polygons)
            data_paths.append(simulation_setup.runSimulation(
                excite_ports, FDTD, self.sim_path, self.model_basename,
                self.preview, self.postprocess_only))
        self.em_result = dict(self.em_result, data_paths=data_paths,
                              excited_ports=[int(d['portnumber']) for d in active],
                              workflow=self._workflow_version,
                              reciprocity=bool(self.reciprocity))

        if self.preview or self.postprocess_only:
            self.print_log(type='I', msg="preview/postprocess-only run: no "
                                         "S-parameters computed")
            data = {'sim_path': self.sim_path, 'results': self.results,
                    'metrics': self.em_metrics}
            self.IOS.Members['Z'].Data = data
            return data

        # ------------------ data evaluation ------------------
        self.print_log(type='I', msg="Begin data evaluation")
        f = np.linspace(self.fstart, self.fstop, self.numfreq)

        # S-parameters of every port pair: S[i][j] = response i, excitation j
        # (the row is the response port, the column the excitation)
        if self.reciprocity:
            # one excitation only: the first port's column is measured, and
            # the matrix is completed by the assumption warned about above -
            # S12 := S21 (reciprocity) and S22 := S11 (equivalent ports)
            S = np.empty((len(numbers), len(numbers), len(f)), dtype=complex)
            for row, response in enumerate(numbers):
                S[row, 0, :] = tools['utilities'].calculate_Sij(
                    response, numbers[0], f, self.sim_path, simulation_ports)
            S[0, 1, :] = S[1, 0, :]
            S[1, 1, :] = S[0, 0, :]
        else:
            S = np.array([[tools['utilities'].calculate_Sij(response, excitation, f,
                                                            self.sim_path, simulation_ports)
                           for excitation in numbers] for response in numbers])
        if numbers != list(range(1, len(numbers) + 1)):
            self.print_log(type='W', msg=f"port numbers {numbers} are not 1..{len(numbers)}: "
                                         "the Touchstone file assumes the order they are "
                                         "written in")
        snp_name = os.path.join(self.sim_path,
                                self.model_basename + f".s{len(numbers)}p")
        # the reference impedances of the ports - one value when they are the
        # same, one per port (Touchstone 2.0 with a [Reference] line) when
        # they differ; older workflow copies write one value for all ports
        get_reference_impedance = getattr(simulation_ports,
                                          'get_reference_impedance', None)
        if get_reference_impedance is None:
            tools['utilities'].write_snp(S, f, snp_name)
        else:
            tools['utilities'].write_snp(S, f, snp_name,
                                         z0=get_reference_impedance())
        self.results = [snp_name]
        self.print_log(type='I', msg="S-parameters:\n  " + "\n  ".join(self.results))

        # the point metrics of the run: the Z/Y matrices of the port set, and
        # for one or two ports the series device equivalent
        self.em_metrics = {}
        if self._metrics_mode() != 'none':
            z0s = [float(definition.get('port_Z0', 50.0))
                   for definition in self._sorted_ports()]
            self._point_metrics(S, f, numbers, z0s)

        data = {'sim_path': self.sim_path, 'results': self.results,
                'metrics': self.em_metrics, 'data_paths': data_paths}
        self.IOS.Members['Z'].Data = data
        return data

    def _metrics_mode(self):
        """The normalized `point_metrics` mode: 'none', 'z' or 'auto'
        ('inductor' is the legacy alias of 'auto')."""
        return 'auto' if self.point_metrics == 'inductor' else self.point_metrics

    def _target_index(self, f, what):
        """The sweep index of `f_target`: the first point at or above it, or -
        with a warning - the last point when `f_target` is above `fstop`."""
        f = np.asarray(f, dtype=float)
        above = np.flatnonzero(f >= self.f_target)
        if above.size:
            return int(above[0])
        self.print_log(type='W', msg=f"f_target {self.f_target:g} Hz is above fstop "
                                     f"{float(f[-1]):g} Hz - {what} use the last "
                                     "sweep point")
        return int(f.size - 1)

    @staticmethod
    def _z_from_s(S, z0):
        """The Z-parameters of the port set from its S-parameters: the
        generalized conversion, valid for any port count and per-port
        reference impedances - Z = Z0^(1/2) (I + S) (I - S)^-1 Z0^(1/2)
        (rows and columns of S in the order of `z0`)."""
        S = np.asarray(S, dtype=complex)
        n = S.shape[0]
        eye = np.eye(n, dtype=complex)
        root = np.sqrt(np.asarray(z0, dtype=float))
        outer = np.outer(root, root)
        Z = np.empty_like(S)
        for k in range(S.shape[2]):
            try:
                core = np.linalg.solve(eye - S[:, :, k], eye + S[:, :, k])
            except np.linalg.LinAlgError:
                # a singular (I - S), an ideal open: least squares instead
                core = np.linalg.pinv(eye - S[:, :, k]) @ (eye + S[:, :, k])
            Z[:, :, k] = outer * core
        return Z

    def _point_metrics(self, S, f, numbers, z0s):
        """The point metrics of the run at `f_target` (the first sweep point
        at or above it): the Z- and Y-parameter matrices of the port set for
        any port count ('z' and 'auto'), and for one or two ports ('auto')
        the series device equivalent of the (differential-mode) port
        impedance - L or C by the sign of the reactance, with the series R
        and the Q factor, the values at the first sweep points (the 'DC'
        keys) and the peak Q. The Q factor is |Im(Z)|/Re(Z) - positive for
        an inductive and a capacitive device alike."""
        f = np.asarray(f, dtype=float)
        Zf = self._z_from_s(S, z0s)
        findex = self._target_index(f, 'the point metrics')
        n = len(numbers)
        Z = Zf[:, :, findex]
        try:
            Y = np.linalg.inv(Z)
        except np.linalg.LinAlgError:
            self.print_log(type='W', msg="the Z matrix is singular at the target "
                                         "frequency - no Y-parameter metrics")
            Y = None
        self.em_metrics = {'frequency': float(f[findex])}
        self.em_metrics['Z'] = {int(numbers[a]): {int(numbers[b]): complex(Z[a, b])
                                                  for b in range(n)}
                                for a in range(n)}
        if Y is not None:
            self.em_metrics['Y'] = {int(numbers[a]): {int(numbers[b]): complex(Y[a, b])
                                                      for b in range(n)}
                                    for a in range(n)}
        if self._metrics_mode() != 'auto' or n > 2:
            if self._metrics_mode() == 'auto':
                self.print_log(type='I', msg=f"the device equivalent runs with one or "
                                             f"two ports (got {n}) - the Z/Y matrices "
                                             "are the point metrics")
            return

        omega = 2.0 * np.pi * f
        if n == 1:
            zdevice = Zf[0, 0, :]
            mode_name = 'Input'
        else:
            zdevice = Zf[0, 0, :] - Zf[0, 1, :] - Zf[1, 0, :] + Zf[1, 1, :]
            mode_name = 'Differential-mode'
        resistance = zdevice.real
        reactance = zdevice.imag
        inductive = reactance[findex] >= 0
        metrics = self.em_metrics
        index1 = 1 if f.size > 1 else 0
        with np.errstate(divide='ignore', invalid='ignore'):
            metrics['Q'] = float(np.abs(reactance[findex]) / resistance[findex])
            if inductive:
                metrics['L'] = float(reactance[findex] / omega[findex])
                metrics['L_dc'] = float(reactance[index1] / omega[index1])
            else:
                metrics['C'] = float(-1.0 / (omega[findex] * reactance[findex]))
                metrics['C_dc'] = float(-1.0 / (omega[index1] * reactance[index1]))
            q_all = np.abs(reactance) / resistance
        metrics['R'] = float(resistance[findex])
        metrics['R_dc'] = float(resistance[0])
        finite = q_all[~np.isnan(q_all)]
        metrics['Q_peak'] = float(finite.max()) if finite.size else float('nan')

        kind = 'inductor' if inductive else 'capacitor'
        if inductive:
            value_rows = (f"series L  [nH] : {metrics['L'] * 1e9:.3f}",
                          f"L_DC      [nH] : {metrics['L_dc'] * 1e9:.3f}")
        else:
            value_rows = (f"series C  [pF] : {metrics['C'] * 1e12:.3f}",
                          f"C_DC      [pF] : {metrics['C_dc'] * 1e12:.3f}")
        self.print_log(type='I', msg=f"\n{mode_name} {kind} parameters\n" +
                       "\n".join((f"frequency [GHz]: {f[findex] / 1e9:.3f}",
                                  value_rows[0],
                                  f"series R  [Ohm]: {metrics['R']:.3f}",
                                  f"Q factor       : {metrics['Q']:.2f}",
                                  "----------------------",
                                  value_rows[1],
                                  f"R_DC      [Ohm]: {metrics['R_dc']:.3f}",
                                  f"peak Q         : {metrics['Q_peak']:.2f}")))

    # ---------------------------------------------------------- make_netlist --

    def make_netlist(self, simulator=None):
        '''The SPICE equivalent circuit of the EM result: the Y-parameters of
        the Touchstone at `f_target` synthesized into a self-contained subckt
        of primitive elements. One or two ports give a passive network - the
        shunt input admittances and the series transfer impedance of the
        pi model; more ports a general admittance network - the shunt
        admittances plus voltage- and current-controlled sources for the
        transfer admittances. The circuit is exact at `f_target`: the
        broadband behaviour stays in the Touchstone result.
        The netlist is written next to the result, and the main netlist is
        copied into the destination folder (`netlist_dir`; default: the
        nearest spice folder above the simulation folder) as
        <netlist_name>.ngcir for ngspice, <netlist_name>.inc for vacask -
        `netlist_name` names the delivered copy (the parent entity of the
        simulator interface sets it), and defaults to `model_basename`. The
        copy's top-level subckt is renamed to `netlist_name`, so the file the
        testbench includes instantiates the cell it names. The port reference
        impedances come from the `ports` definitions when their number
        matches the result (the Touchstone option line carries a single R
        for all ports, the ports of a run can differ), else from the result
        file. The subckt has one pin per port, named p<portnumber> in
        portnumber order; the ground return of the single-ended ports - the
        GND layer of the run - is the SPICE global ground (node 0), so a
        2-port result gives .subckt <name> p1 p2 and instantiates as
        X1 <in> <out> <name>.

        Parameters
        ----------
        simulator : str
            'ngspice' or 'vacask' (default: the `circuit` property).

        Returns
        -------
        list
            The netlist files written next to the result.
        '''
        simulator = str(simulator or self.circuit or '').lower()
        if simulator not in SPICE_SIMULATORS:
            raise ValueError(f"simulator {simulator!r} is not one of "
                             f"{', '.join(SPICE_SIMULATORS)} (give it, or set self.circuit)")
        snp = self._netlist_result()
        try:
            import skrf as rf
        except ImportError as error:
            raise ImportError(f"scikit-rf is needed to read the Touchstone result: "
                              f"{error}") from None
        network = rf.Network(os.path.abspath(os.path.expanduser(snp)))
        f = np.asarray(network.f, dtype=float)
        if not f.size:
            raise ValueError(f"no frequency points in {snp}")
        n = network.s.shape[1]
        findex = self._target_index(f, 'the equivalent circuit')
        s_point = np.asarray(network.s[findex], dtype=complex)
        z0, from_definitions = self._reference_impedances(network, findex)
        omega = 2.0 * np.pi * float(f[findex])
        if omega <= 0.0:
            raise ValueError("the equivalent circuit needs a design frequency above "
                             f"zero (got {f[findex]:g} Hz) - set self.f_target above 0")
        y = self._y_from_s(s_point, z0)

        numbers = [int(d['portnumber']) for d in self._sorted_ports()] \
            if len(self.ports) == n else list(range(1, n + 1))
        # one pin per port, in portnumber order; the ground return of the
        # single-ended ports (the GND layer of the run) is the SPICE global
        # ground, node 0 - the subckt has no separate ground pin
        pins = [f"p{number}" for number in numbers]
        gnd = "0"
        stem = os.path.splitext(os.path.basename(snp))[0]
        subckt = f"{stem}_{simulator}"

        comment = "*" if simulator == "ngspice" else "//"
        counter = {}

        def name_of(letter):
            counter[letter] = counter.get(letter, 0) + 1
            return f"{letter}{counter[letter]}"

        def value_of(value):
            return f"{value:.6e}"

        header = [f"{comment} SPICE equivalent circuit of the openEMS EM model",
                  f"{comment} source: {os.path.basename(snp)} ({n} ports)",
                  f"{comment} design frequency: {f[findex] / 1e9:.6g} GHz "
                  f"(sweep point {findex + 1} of {f.size}) - exact at this "
                  "frequency, broadband behaviour in the Touchstone result",
                  f"{comment} port reference impedances [Ohm]: "
                  + ", ".join(f"{z:g}" for z in z0)
                  + ("" if from_definitions else " (from the result file)")]
        for index, pin in enumerate(pins):
            port = f" (portnumber {numbers[index]} of the run)" \
                if from_definitions else ""
            header.append(f"{comment} pin {pin}: result port {index + 1}{port}")
        header.append(f"{comment} ground: the SPICE global ground (node 0) - the "
                      "GND layer the ports of the run are referenced to")
        header.append(f"{comment} Y-parameters at the design frequency [S]:")
        for a in range(n):
            for b in range(n):
                header.append(f"{comment}   Y{a + 1}{b + 1} = {y[a, b].real:+.6e} "
                              f"{y[a, b].imag:+.6e}j")

        notes = []
        body = []
        if n == 1:
            # the input admittance as a shunt branch
            self._write_shunt(body, name_of, value_of, pins[0], gnd, y[0, 0],
                              omega, notes)
        elif n == 2:
            # the pi model: the shunt input admittances Y11 + Y12 and
            # Y22 + Y12, and the series transfer impedance -1/Y12
            if abs(y[0, 1]) < SHUNT_FLOOR:
                notes.append("the transfer admittance Y12 is numerically zero: "
                             "the ports are isolated - the series branch is "
                             "left open")
            else:
                self._write_series(body, name_of, value_of, pins[0], pins[1],
                                   -1.0 / y[0, 1], omega, notes)
            self._write_shunt(body, name_of, value_of, pins[0], gnd,
                              y[0, 0] + y[0, 1], omega, notes)
            self._write_shunt(body, name_of, value_of, pins[1], gnd,
                              y[1, 1] + y[0, 1], omega, notes)
        else:
            # the general admittance network: a shunt branch per port, and the
            # transfer admittances as controlled sources - a VCCS for the
            # conductance part, and for the susceptance part a CCCS sensing
            # the current of a buffered 1 F capacitor of the controlling port
            # (the capacitor current is j*omega*V, so the gain B/omega gives
            # the j*B*V transadmittance)
            for b in range(n):
                if any(abs(y[a, b].imag) > SHUNT_FLOOR
                       for a in range(n) if a != b):
                    sense, mid = f"sense{b + 1}", f"scap{b + 1}"
                    body.append(f"E{name_of('E')} {sense} {gnd} {pins[b]} {gnd} 1")
                    body.append(f"C{name_of('C')} {sense} {mid} 1")
                    source = f"V{name_of('V')}"
                    body.append(f"{source} {mid} {gnd} 0")
                    for a in range(n):
                        if a != b and abs(y[a, b].imag) > SHUNT_FLOOR:
                            body.append(f"F{name_of('F')} {pins[a]} {gnd} {source} "
                                        f"{value_of(y[a, b].imag / omega)}")
            for a in range(n):
                self._write_shunt(body, name_of, value_of, pins[a], gnd,
                                  y[a, a], omega, notes)
            for a in range(n):
                for b in range(n):
                    if a != b and abs(y[a, b].real) > SHUNT_FLOOR:
                        body.append(f"G{name_of('G')} {pins[a]} {gnd} {pins[b]} {gnd} "
                                    f"{value_of(y[a, b].real)}")
            off_diagonal = ~np.eye(n, dtype=bool)
            if (y[off_diagonal].real < -SHUNT_FLOOR).any():
                notes.append("a negative transfer conductance: the synthesized "
                             "network is not passive at the design frequency")

        lines = header + [f"{comment} note: {note}" for note in notes] + \
            ["", f".subckt {subckt} {' '.join(pins)}"] + body + [f".ends {subckt}"]
        netlist = os.path.join(os.path.dirname(os.path.abspath(snp)),
                               f"{subckt}.cir")
        with open(netlist, "w", encoding="utf-8") as out:
            out.write("\n".join(lines) + "\n")
        self.netlists = [netlist]
        message = f"equivalent circuit ({simulator}) from {os.path.basename(snp)}:\n  {netlist}"
        for note in notes:
            message += f"\n  note: {note}"
        self.print_log(type='I', msg=message)
        self._copy_netlist_to_spice(simulator, netlist, subckt)
        return self.netlists

    def _netlist_result(self):
        """The Touchstone result for make_netlist: the first file of `results`
        (the run of this instance), else the newest Touchstone in the
        simulation folder."""
        for snp in self.results:
            if snp and os.path.isfile(os.path.expanduser(snp)):
                return snp
        folder = os.path.abspath(os.path.expanduser(self.sim_path)) \
            if self.sim_path else ''
        found = []
        if folder and os.path.isdir(folder):
            for name in os.listdir(folder):
                if re.search(r"\.s\d+p$", name):
                    found.append((os.path.getmtime(os.path.join(folder, name)),
                                  os.path.join(folder, name)))
        if found:
            return max(found)[1]
        raise FileNotFoundError(
            f"no Touchstone result under {self.sim_path or '(no simulation folder)'} "
            "- run_sim first (or set self.sim_path / self.results)")

    def _reference_impedances(self, network, findex):
        """(impedances per port, from the `ports` definitions) of the result:
        the `port_Z0` of the definitions when their number matches the port
        count of the result - the Touchstone option line carries a single R
        for all ports, the ports of a run can differ - else what the result
        file carries."""
        n = network.s.shape[1]
        if len(self.ports) == n:
            return [float(definition.get('port_Z0', 50.0))
                    for definition in self._sorted_ports()], True
        return [float(np.real(z)) for z in np.asarray(network.z0)[findex]], False

    @staticmethod
    def _y_from_s(s, z0):
        """The Y-parameters of the port set from its S-parameters: the
        generalized conversion, valid for any port count and per-port
        reference impedances - Y = Z0^(-1/2) (I - S) (I + S)^-1 Z0^(-1/2)
        ((I - S) and (I + S)^-1 commute, both are rational in S)."""
        s = np.asarray(s, dtype=complex)
        n = s.shape[0]
        eye = np.eye(n, dtype=complex)
        root = 1.0 / np.sqrt(np.asarray(z0, dtype=float))
        try:
            core = np.linalg.solve(eye + s, eye - s)
        except np.linalg.LinAlgError:
            # a singular (I + S), an ideal short: least squares instead
            core = np.linalg.pinv(eye + s) @ (eye - s)
        return root[:, None] * core * root[None, :]

    def _write_shunt(self, lines, name_of, value_of, node, gnd, y, omega, notes):
        """Append the elements realizing a shunt admittance y = G + jB between
        `node` and `gnd`: a resistor of 1/G, and a capacitor (B > 0) or an
        inductor (B < 0) of the susceptance. Parts below SHUNT_FLOOR are
        numerical zeros and are left out."""
        if abs(y.real) > SHUNT_FLOOR:
            if y.real < 0:
                notes.append(f"negative shunt conductance at {node} ({y.real:+.3e} S): "
                             "written as a negative resistor")
            lines.append(f"R{name_of('R')} {node} {gnd} {value_of(1.0 / y.real)}")
        if abs(y.imag) > SHUNT_FLOOR:
            if y.imag > 0:
                lines.append(f"C{name_of('C')} {node} {gnd} {value_of(y.imag / omega)}")
            else:
                lines.append(f"L{name_of('L')} {node} {gnd} "
                             f"{value_of(-1.0 / (omega * y.imag))}")

    def _write_series(self, lines, name_of, value_of, node_a, node_b, z, omega, notes):
        """Append the elements realizing a series impedance z = R + jX between
        `node_a` and `node_b`: a resistor, and an inductor (X > 0) or a
        capacitor (X < 0). Parts below SERIES_FLOOR are numerical zeros; a
        plain connection is kept with a 0 Ohm resistor when both are."""
        resistor = abs(z.real) > SERIES_FLOOR
        reactive = abs(z.imag) > SERIES_FLOOR
        if resistor and z.real < 0:
            notes.append(f"negative series resistance between {node_a} and "
                         f"{node_b} ({z.real:+.3e} Ohm): written as a "
                         "negative resistor")
        if resistor and reactive:
            mid = f"n{name_of('n')}"
            lines.append(f"R{name_of('R')} {node_a} {mid} {value_of(z.real)}")
            node_a = mid
            self._write_reactance(lines, name_of, value_of, node_a, node_b,
                                  z.imag, omega)
        elif resistor:
            lines.append(f"R{name_of('R')} {node_a} {node_b} {value_of(z.real)}")
        elif reactive:
            self._write_reactance(lines, name_of, value_of, node_a, node_b,
                                  z.imag, omega)
        else:
            lines.append(f"R{name_of('R')} {node_a} {node_b} 0")

    def _write_reactance(self, lines, name_of, value_of, node_a, node_b,
                         reactance, omega):
        """Append the element realizing a pure reactance between `node_a` and
        `node_b`: an inductor (X > 0) or a capacitor (X < 0)."""
        if reactance > 0:
            lines.append(f"L{name_of('L')} {node_a} {node_b} "
                         f"{value_of(reactance / omega)}")
        else:
            lines.append(f"C{name_of('C')} {node_a} {node_b} "
                         f"{value_of(-1.0 / (omega * reactance))}")

    def _copy_netlist_to_spice(self, simulator, netlist, subckt):
        """Copy the netlist into the destination folder, under a stable name a
        testbench can include: <destination>/<netlist_name>.ngcir for ngspice,
        <destination>/<netlist_name>.inc for vacask - `netlist_name` names the
        delivered copy (set by the parent entity of the simulator interface),
        and defaults to `model_basename` (or the result stem). The destination
        is `netlist_dir` when it is set (created when missing), else the
        nearest spice folder above the simulation folder - with a warning, and
        no copy, when none is found. The copy's top-level subckt is renamed to
        `netlist_name` - on its .subckt/.ends lines only - and one space is
        put between the name and its pin list. The netlist is self-contained
        (primitive elements only, no includes): the copy stands alone."""
        if self.netlist_dir:
            spice_dir = os.path.abspath(os.path.expanduser(self.netlist_dir))
            os.makedirs(spice_dir, exist_ok=True)   # an explicit destination is created
        else:
            # the nearest spice folder above the simulation folder
            spice_dir = ''
            folder = os.path.dirname(os.path.abspath(netlist))
            for _level in range(5):
                folder = os.path.normpath(os.path.join(folder, '..'))
                if os.path.isdir(os.path.join(folder, 'spice')):
                    spice_dir = os.path.join(folder, 'spice')
                    break
            if not spice_dir:
                self.print_log(type='W', msg=f"no spice folder above {os.path.dirname(netlist)} "
                                             f"- the {simulator} netlist is not copied (set "
                                             "self.netlist_dir to give the destination)")
                return None
        cellname = self.netlist_name or self.model_basename \
            or os.path.splitext(os.path.basename(netlist))[0]
        suffix = ".ngcir" if simulator == "ngspice" else ".inc"
        target = os.path.join(spice_dir, cellname + suffix)
        renamed = False         # the copy's top-level subckt renamed to the cellname?
        try:
            if os.path.islink(target) or os.path.exists(target):
                self.print_log(type='W', msg=f"replacing the existing {target} with the netlist copy")
                os.remove(target)
            with open(netlist, encoding="utf-8") as handle:
                text = handle.read()
            # rename the top-level subckt to the cellname on its definition
            # and .ends lines only, so the rest of the file (header comments,
            # the recorded Y-parameters) stays as it is
            lines = text.splitlines(keepends=True)
            for index, line in enumerate(lines):
                if re.match(r"\s*\.subckt\b", line, re.IGNORECASE) \
                        or re.match(r"\s*\.ends\b", line, re.IGNORECASE):
                    renamed_line = re.sub(rf"\b{re.escape(subckt)}\b",
                                          lambda _match: cellname, line)
                    if renamed_line != line:
                        renamed = True
                    lines[index] = renamed_line
            text = "".join(lines)
            # make sure one space separates the cellname from the pin list
            text = re.sub(rf"(^\s*\.subckt\s+{re.escape(cellname)})[ \t]*\(",
                          r"\1 (", text, flags=re.IGNORECASE | re.MULTILINE)
            with open(target, "w", encoding="utf-8") as out:
                out.write(text)
        except OSError as error:
            self.print_log(type='W', msg=f"could not copy the netlist to {target}: {error}")
            return None
        self.print_log(type='I', msg=f"  netlist copied to {target} from "
                                     f"{os.path.basename(netlist)}"
                                     + (" (top-level subckt renamed to the cellname)"
                                        if renamed else ""))
        return target

    # --------------------------------------------------------- run/main --

    def main(self):
        '''Guideline. Isolate python processing to main method.

        Runs the whole flow: make_em_setup and run_sim, then make_netlist
        when `circuit` is set, and assigns the result paths to the output
        'Z'.
        '''
        results = self.run_sim()
        if self.circuit:
            results = dict(results, netlists=self.make_netlist())
        if self.par:
            self.queue.put(results)
        self.IOS.Members['Z'].Data = results

    def run(self, *arg):
        '''Guideline: Define model dependencies of executions in `run` method.

        With model 'py': make the setup and run the openEMS simulation.
        '''
        if len(arg) > 0:
            self.par = True      # flag for parallel processing
            self.queue = arg[0]  # multiprocessing.queue as the first argument
        if self.model == 'py':
            self.main()
