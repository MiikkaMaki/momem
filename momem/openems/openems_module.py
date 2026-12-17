"""
========
openems_module
========

The openEMS (FDTD) backend of the momem entity's openems interface: the
openEMS workflow modules of the PDK (the workflow folder given by
`workflow_dir` - no default is assumed) read the stackup XML and the GDS,
build the
FDTD model from explicit port definitions, excite every port in turn, and
post-process the S-parameters of all port pairs into a Touchstone file -
with the 2-port differential inductor point metrics (L, Q, R) as a bonus.

The ports are explicit (`ports`, a list of the workflow's simulation_port
keyword arguments as dicts) - the openEMS workflow has no net-label port
placement, no PDK device replacement, no wrapper netlist and no result
viewer, and the Gaussian excitation samples the frequency range linearly:
the openems interface top level warns about all of these when they are
steered at this backend.

Direct usage (the momem openems interface is the normal entry point):

    from momem.openems.openems_module import openems_module
    sim = openems_module()
    sim.gdsfile = 'my_layout.gds'
    sim.workflow_dir = 'pdk_openems_workflow'    # the openEMS workflow folder of the PDK
    sim.stackupfile = 'pdk_openems_stackup.xml'  # the openEMS stackup XML of the PDK
    sim.ports = [ {'portnumber': 1, 'voltage': 1, 'port_Z0': 50,
                   'source_layernum': 1, 'from_layername': 'GND',
                   'to_layername': 'Metal1', 'direction': 'z'}, ... ]
    # (layer names and numbers as defined by the openEMS stackup of the PDK)
    sim.fstart, sim.fstop, sim.numfreq = 0, 10e9, 401
    sim.run_sim()                       # -> sim.results, sim.em_metrics

Fixes over the prototype this module is built from:
- one layout property (`gdsfile`; the prototype set input_gds but read
  gds_filename) and one preview property (`preview`; the prototype set
  preview but read preview_only)
- the $PDK_ROOT/$PDK workflow paths are expanded with os.path.expandvars
  (os.path.abspath never expands environment variables, so the imports and
  the stackup path of the prototype only worked from the workflow folder)
- the openEMS imports are deferred to the run: the entity imports without
  openEMS installed, and the palace backend does not need it
- the ports are the `ports` definitions, not hardcoded two-port
  differential-inductor ports; the S-parameters are extracted for every
  port pair and written as .sNp, and the L/Q/R point metrics run when there
  are exactly two ports (at `f_target`, not a hardcoded 10 GHz)

Initially written by Miikka Mäki miikka.maki@aalto.fi, 2026.
Ported into the momem entity from the em_methods entity, 2026.
Built on the openEMS solver (www.openems.de) and the IHP Open PDK workflow
modules.
"""

import os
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


class openems_module(thesdk):
    '''openEMS FDTD simulation of a layout: explicit ports on the layer
    stack, a Gaussian excitation on a linear frequency grid, Touchstone
    output and 2-port inductor point metrics.'''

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
        self.workflow_dir = ''   # The PDK's openEMS workflow folder
                                 # (required: no default is assumed)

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
        self.inductor_metrics = True  # 2-port differential L, Q, R point metrics
        self.f_target = 10e9          # Frequency of the point metrics, Hz

        # -- results --
        self.model_basename = 'em_model'
        self.sim_path = ''            # Simulation folder (default: <outdir>/<model_basename>)
        self.results = []             # Touchstone files of the run
        self.em_metrics = {}          # The 2-port point metrics (L, Q, R at f_target)
        self.em_result = {}           # Raw info of the run (paths, ports)
        self._log_warned = False      # The log-sweep warning, once per instance

        if len(arg) >= 1:
            parent = arg[0]
            self.copy_propval(parent, self.proplist)
            self.parent = parent

        self.init()

    def init(self):
        pass  # Currently nothing to add

    # The property names of the prototype, kept as aliases
    @property
    def gds_filename(self):
        """Alias of `gdsfile` (the prototype read the layout under this name)."""
        return self.gdsfile

    @gds_filename.setter
    def gds_filename(self, value):
        self.gdsfile = value

    @property
    def preview_only(self):
        """Alias of `preview` (the prototype read the preview flag under this name)."""
        return self.preview

    @preview_only.setter
    def preview_only(self, value):
        self.preview = value

    # ------------------------------------------------------------ imports --

    def _workflow(self):
        """(openEMS class, workflow modules) of the PDK's openEMS workflow
        folder given by `workflow_dir`. No default is assumed: the folder
        must name the openEMS workflow of the PDK in use. The imports are
        deferred to the run, so the entity imports without openEMS
        installed."""
        if not self.workflow_dir:
            raise ValueError(
                "no openEMS workflow folder - set self.workflow_dir to the "
                "openEMS workflow folder of the PDK; no default is assumed")
        workflow = os.path.abspath(os.path.expanduser(os.path.expandvars(self.workflow_dir)))
        if not os.path.isdir(workflow):
            raise FileNotFoundError(
                f"no openEMS workflow folder: {workflow} (set self.workflow_dir "
                "to the openEMS workflow folder of the PDK)")
        if workflow not in sys.path:
            sys.path.append(workflow)
        try:
            from openEMS import openEMS
        except ImportError as error:
            raise ImportError(f"the openEMS Python bindings are needed: {error}") from None
        import modules.util_stackup_reader as stackup_reader
        import modules.util_gds_reader as gds_reader
        import modules.util_utilities as utilities
        import modules.util_simulation_setup as simulation_setup
        import modules.util_meshlines as util_meshlines
        return dict(openEMS=openEMS, stackup_reader=stackup_reader,
                    gds_reader=gds_reader, utilities=utilities,
                    simulation_setup=simulation_setup, meshlines=util_meshlines)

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
        There is no .simcfg equivalent on this side: the ports, the stackup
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
                                     f"{self.numfreq} points\n  results in {self.sim_path}")
        return self.em_result

    # ------------------------------------------------------------- run --

    def run_sim(self, timeout=None):
        '''Simulate the layout with openEMS: read the stackup and the GDS,
        size the FDTD mesh from the wavelength at `fstop` in dielectric and
        the cells per wavelength, excite every port in turn
        (util_simulation_setup), then post-process: the S-parameters of all
        port pairs into a Touchstone file, and with exactly two ports the
        differential inductor point metrics L, Q, R at `f_target`.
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
        active = [definition for definition in self._sorted_ports()
                  if float(definition.get('voltage', 1)) != 0]
        if not active:
            raise ValueError("no port has a non-zero voltage: nothing to excite")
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
                              excited_ports=[int(d['portnumber']) for d in active])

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
        S = np.array([[tools['utilities'].calculate_Sij(response, excitation, f,
                                                        self.sim_path, simulation_ports)
                       for excitation in numbers] for response in numbers])
        if numbers != list(range(1, len(numbers) + 1)):
            self.print_log(type='W', msg=f"port numbers {numbers} are not 1..{len(numbers)}: "
                                         "the Touchstone file assumes the order they are "
                                         "written in")
        snp_name = os.path.join(self.sim_path,
                                self.model_basename + f".s{len(numbers)}p")
        tools['utilities'].write_snp(S, f, snp_name)
        self.results = [snp_name]
        self.print_log(type='I', msg="S-parameters:\n  " + "\n  ".join(self.results))

        # the 2-port differential inductor point metrics
        self.em_metrics = {}
        if len(numbers) == 2 and self.inductor_metrics:
            self._inductor_metrics(tools['utilities'], f, numbers, simulation_ports)
        elif self.inductor_metrics:
            self.print_log(type='W', msg=f"the inductor point metrics run with exactly "
                                         f"two ports (got {len(numbers)}) - skipped")

        data = {'sim_path': self.sim_path, 'results': self.results,
                'metrics': self.em_metrics, 'data_paths': data_paths}
        self.IOS.Members['Z'].Data = data
        return data

    def _inductor_metrics(self, utilities, f, numbers, simulation_ports):
        """The differential inductor point metrics of a 2-port run: the
        series L, series R and Q of the differential mode at `f_target`,
        with the DC values and the peak Q (Z parameters of the ports)."""
        z11 = utilities.calculate_Zij_2port(numbers[0], numbers[0], f, self.sim_path,
                                            simulation_ports)
        z21 = utilities.calculate_Zij_2port(numbers[1], numbers[0], f, self.sim_path,
                                            simulation_ports)
        z12 = utilities.calculate_Zij_2port(numbers[0], numbers[1], f, self.sim_path,
                                            simulation_ports)
        z22 = utilities.calculate_Zij_2port(numbers[1], numbers[1], f, self.sim_path,
                                            simulation_ports)

        zdiff = z11 - z12 - z21 + z22
        omega = 2 * np.pi * f
        with np.errstate(divide='ignore', invalid='ignore'):
            Qdiff = zdiff.imag / zdiff.real
            Ldiff = zdiff.imag / omega
            Rdiff = zdiff.real

        above = np.flatnonzero(np.asarray(f) >= self.f_target)
        if not above.size:
            self.print_log(type='W', msg=f"f_target {self.f_target:g} Hz is above fstop "
                                         f"{self.fstop:g} Hz - no point metrics")
            return
        findex = int(above[0])
        self.em_metrics = {'frequency': float(f[findex]),
                           'L': float(Ldiff[findex]), 'Q': float(Qdiff[findex]),
                           'R': float(Rdiff[findex]),
                           'L_dc': float(Ldiff[1]), 'R_dc': float(Rdiff[0]),
                           'Q_peak': float(max(Qdiff))}

        self.print_log(type='I', msg="\nDifferential inductor parameters\n" +
                       "\n".join(f"frequency [GHz]: {f[findex] / 1e9:.3f}",
                                 f"series L  [nH] : {Ldiff[findex] * 1e9:.3f}",
                                 f"series R  [Ohm]: {Rdiff[findex]:.3f}",
                                 f"Q factor       : {Qdiff[findex]:.2f}",
                                 "----------------------",
                                 f"L_DC      [nH] : {Ldiff[1] * 1e9:.3f}",
                                 f"R_DC      [Ohm]: {Rdiff[0]:.3f}",
                                 f"peak Q         : {max(Qdiff):.2f}"))

    # --------------------------------------------------------- run/main --

    def main(self):
        '''Guideline. Isolate python processing to main method.

        Runs the whole flow: make_em_setup and run_sim, and assigns the
        result paths to the output 'Z'.
        '''
        results = self.run_sim()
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
