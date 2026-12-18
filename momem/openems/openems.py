"""
=======
openems
=======
openEMS EM-field simulation interface package for TheSyDeKick.

Drives the open-source openEMS FDTD solver through the gds2openEMS
workflow modules (the pip package gds2openEMS), in the same manner as the
ads and emx interfaces of
this entity:
the parent entity (momem) selects this simulator with model='openems', and
run_momem() calls run() of this class. The Touchstone result is delivered
into the entity simulation folder as <result_filenames>.s<N>p, from where
the momem entity's read_simulation_results() picks it up.

The simulation flow (run):

1. check_environment_variables - the openEMS Python bindings and the
   gds2openEMS package that provides the workflow modules (both required:
   `pip install gds2openEMS` brings the package, the bindings come with
   openEMS itself). The PDK-dependent stackup XML carries no default: it
   is required explicitly (simcmd or environment variable) and checked in
   run().
2. set_simulation_options - the momem_simcmd of the parent: the frequency
   sweep (swpstart/swpstop/swpstep, as in the ads and emx interfaces; the
   FDTD excitation is Gaussian, so the samples are linear), the explicit
   port definitions on the layer stack (openems_ports), the stackup XML,
   the FDTD mesh controls, and the layout (gdsfile - required, no default
   is assumed).
3. execute_openems_simulation - the FDTD model from the stackup, the GDS
   and the port definitions, every port excited in turn, the S-parameters
   of all port pairs post-processed into a Touchstone file - with the
   point metrics of the port set (the Z/Y matrices at f_target, and for
   one or two ports the series device equivalent L or C, R, Q) as a bonus.
4. make_netlist - optional SPICE equivalent circuit (ngspice, vacask) when
   the simcmd requests one (circuit): the Y-parameters of the result at
   f_target as a self-contained subckt, delivered into the spice folder of
   the entity.
5. copy_results - the Touchstone file to
   <momemsimpath>/<result_filenames>.s<N>p.

Differences to the other simulators of this entity, by the nature of the
openEMS workflow: the ports are always the explicit openems_ports
definitions (the workflow has no net-label port placement, so pins/pin_dirs
do not apply), there is no PDK device replacement (the equivalent-circuit
netlist is the EM result alone, no PDK device models at the ports), and
there is no result viewer.

The solver-dependent work is done by momem.openems.openems_module. This
class is the momem-style adapter: it maps
the momem_simcmd parameters and the entity properties onto the module,
runs the flow, and copies the results where the entity looks for them.

Initially written by Miikka Mäki miikka.maki@aalto.fi, 2026.
"""
import os
import sys
from abc import *
from thesdk import *
from momem.openems.openems_module import openems_module

import numpy as np
import shutil
import re


class openems(thesdk):
    """This class is used as instance in momem_simulator property of
    momem class when self.model='openems'. Contains simulator dependent
    definitions.

    Parameters
    ----------
    parent: object, None (mandatory to define). TheSyDeKick parent entity object for this simulator class.

    **kwargs :
       None


    """
    def __init__(self, parent=None, **kwargs):
        if parent == None:
            self.print_log(type='F', msg="Parent of simulator module not given")
        else:
            self.parent = parent

        # -- inputs --
        self._gdsfile = ''       # Externally given layout (simcmd gdsfile)
        self._stackup = ''       # The openEMS stackup XML of the PDK
        self._cell = ''          # Top cell (default: the only top cell)
        self.ports = []          # Explicit port definitions (dicts with portnumber,
                                 # voltage, port_Z0, source_layernum, from_layername,
                                 # to_layername, direction)

        # -- frequency sweep (Gaussian excitation on a linear grid) --
        self.fstart = 0          # Sweep start frequency, Hz
        self.fstop = 10e9        # Sweep stop frequency, Hz
        self.numfreq = 401       # Number of sweep points
        self.fsweeptype = 'linear'   # A log sweep warns and runs linear

        # -- FDTD mesh and solver --
        self.margin = 200        # Simulation boundary margin around the layout, um
        self.boundaries = ['PEC', 'PEC', 'PEC', 'PEC', 'PEC', 'PEC']
        self.cells_per_wavelength = 20
        self.energy_limit = -50
        self.refined_cellsize = 1.0
        self.merge_polygon_size = 1.0
        self.preprocess = False  # Merge nearby polygons when reading the GDS
        self.preview = False     # Structure preview only, no solver run
        self.f_target = 10e9     # Frequency of the point metrics, Hz
        self.point_metrics = 'auto'  # 'none', 'z' or 'auto' ('inductor': legacy
                                     # alias of 'auto')
        self.reciprocity = False  # Symmetric 2-port: only the first port is
                                  # excited, S12 := S21 and S22 := S11
        self.timeout = 3600.0

        # -- equivalent circuit netlist --
        self.circuit = ''        # ngspice or vacask ('': no netlist)
        self.netlist_dir = ''    # Destination folder of the netlist copy
        self.netlists = []       # Netlist files make_netlist wrote

        # -- results --
        self.model_basename = ''  # Basename of the results (default: result_filenames)
        self.sim_path = ''        # Simulation folder of the run
        self.results = []         # Touchstone .sNp files of the run
        self.em_metrics = {}      # The point metrics (Z/Y at f_target, plus the
                                  # 1-2 port device equivalent)
        self.em_result = {}       # Raw result dict of the run

    @property
    def stackup(self):
        '''String

        Path to the openEMS stackup XML of the PDK. No default is assumed:
        it is resolved from the stackup given in the simcmd, the
        OPENEMS_STACKUP environment variable, or an explicitly set
        property - the simulation fails without it.
        '''
        if not hasattr(self, '_stackup'):
            self._stackup = ''
        if not self._stackup:
            self._stackup = os.environ.get('OPENEMS_STACKUP', '')
        return self._stackup
    @stackup.setter
    def stackup(self, value):
        self._stackup = value

    @property
    def gdsfile(self):
        '''String

        The layout to simulate (GDS). No default is assumed: it is resolved
        from the gdsfile of the simcmd, or the gdsfile attribute of the
        parent entity - the simulation fails without it.
        '''
        if not hasattr(self, '_gdsfile'):
            self._gdsfile = ''
        return self._gdsfile
    @gdsfile.setter
    def gdsfile(self, value):
        self._gdsfile = value

    @property
    def em_module(self):
        '''The openEMS simulation module (momem.openems.openems_module) doing
        the solver-dependent work, with this simulator class as its parent.
        '''
        if not hasattr(self, '_em_module'):
            self._em_module = openems_module(self)
        return self._em_module

    def check_environment_variables(self):
        '''
        Checks the environment this simulator runs in: the openEMS
        Python bindings and the gds2openEMS package (the workflow modules)
        have to be importable. The PDK-dependent stackup XML carries no
        default: it is required explicitly (simcmd or environment variable)
        and checked in run().
        '''
        try:
            import openEMS  # noqa: F401
        except ImportError:
            self.print_log(type='F',
                    msg='The openEMS Python bindings are needed (import openEMS failed). '
                        'Install them into the Python this entity runs in.')
        try:
            import gds2openEMS  # noqa: F401
        except ImportError:
            self.print_log(type='F',
                    msg='The gds2openEMS package is needed (import gds2openEMS failed). '
                        'Install it into the Python this entity runs in: '
                        'pip install gds2openEMS.')

    def set_simulation_options(self, **kwargs):
        ''' Automatically called function to set the simulation settings from
        the momem_simcmd of the parent.

        The frequency plan follows the swpstart/swpstop/swpstep convention of
        the ads and emx interfaces (an explicit swpvalues list degrades to
        min..max with len(swpvalues) linear samples: the FDTD excitation is
        Gaussian). The ports are the explicit openems_ports definitions -
        with port_Z0 filled from impedance where a definition omits it.
        pins/pin_dirs only apply to Palace (the openEMS workflow has no
        net-label port placement). circuit requests the SPICE equivalent
        circuit after the run ('ngspice' or 'vacask'; the Palace wrapper
        netlist with the PDK device models does not apply - the openEMS
        workflow has no device replacement). reciprocity assumes a symmetric
        2-port: only the first port is excited and the S-matrix is completed
        (S12 := S21, S22 := S11). The layout (gdsfile) and the
        stackup are required - no defaults are assumed (the gdsfile
        attribute of the parent entity is accepted for the layout). The
        workflow modules come from the gds2openEMS package.
        '''
        members = list(self.parent.simcmd_bundle.Members.values())
        if not members:
            self.print_log(type='F',
                    msg='No momem_simcmd in the simcmd_bundle of the parent. Fix and run again.')
        if len(members) > 1:
            self.print_log(type='W',
                    msg=f'{len(members)} momem_simcmd objects found, using the first one.')
        val = members[0]

        # -- frequency plan --
        if len(val.swpvalues) > 0:
            self.print_log(type='W',
                    msg='Sweep values not supported for openEMS: the Gaussian excitation '
                        'samples min..max linearly with len(swpvalues) points.')
            self.fstart = min(float(v) for v in val.swpvalues)
            self.fstop = max(float(v) for v in val.swpvalues)
            self.numfreq = len(val.swpvalues)
        elif any((val.swpstop == None, val.swpstep == None)):
            self.print_log(type='F',
                    msg='Sweep stop and step values not given to momem_simcmd. Fix and run again.')
        else:
            self.fstart = val.swpstart
            self.fstop = val.swpstop
            self.numfreq = int(np.round(val.swpstop / val.swpstep)) + 1
        self.fsweeptype = getattr(val, 'fsweeptype', 'linear')

        # -- layout, stackup and ports --
        if not self._gdsfile:
            # precedence: an explicitly set gdsfile, then the simcmd, then
            # the gdsfile attribute of the parent entity
            if getattr(val, 'gdsfile', ''):
                self._gdsfile = val.gdsfile
            elif getattr(self.parent, 'gdsfile', ''):
                self._gdsfile = self.parent.gdsfile
        if getattr(val, 'stackup', ''):
            self._stackup = val.stackup
        self.ports = [dict(definition) for definition in val.openems_ports]
        for definition in self.ports:
            definition.setdefault('port_Z0', float(val.impedance))
        if not self.ports:
            self.print_log(type='F',
                    msg='No ports given to momem_simcmd. The openEMS ports are explicit '
                        'definitions on the layer stack (openems_ports: dicts with '
                        'portnumber, voltage, port_Z0, source_layernum, from_layername, '
                        'to_layername, direction). Fix and run again.')
        if getattr(val, 'pins', []) or getattr(val, 'pin_dirs', []):
            self.print_log(type='W',
                    msg='pins/pin_dirs only apply to Palace: the openEMS workflow has '
                        'no net-label port placement - define openems_ports instead.')

        # -- geometry, mesh and solver --
        self.margin = float(val.margin) if val.margin is not None else 200
        self.boundaries = list(val.boundaries)
        self.cells_per_wavelength = float(val.cells_per_wavelength)
        self.energy_limit = float(val.energy_limit)
        self.refined_cellsize = float(val.refined_cellsize)
        self.merge_polygon_size = float(val.merge_polygon_size)
        self.preprocess = bool(val.preprocess)
        self.preview = bool(val.preview)
        self.f_target = float(val.f_target)
        self.point_metrics = getattr(val, 'point_metrics', 'auto')
        self.reciprocity = bool(getattr(val, 'reciprocity', False))
        self.timeout = float(val.timeout)
        self.model_basename = self.parent.result_filenames

        # -- equivalent circuit netlist (delivered like the Palace one) --
        self.circuit = getattr(val, 'circuit', '')
        # The final netlist is delivered into the spice folder of the parent
        # entity (<entitypath>/spice) unless the simcmd names another
        # destination.
        self.netlist_dir = getattr(val, 'netlist_dir', '') \
            or (os.path.join(self.parent.entitypath, 'spice')
                if getattr(self.parent, 'entitypath', '') else '')

    def execute_openems_simulation(self):
        '''Automatically called function to execute the openEMS simulation:
        the FDTD model from the stackup, the GDS and the port definitions,
        every port excited in turn, and the S-parameters of all port pairs
        post-processed into a Touchstone file.
        '''
        mod = self.em_module
        mod.gdsfile = self.gdsfile
        mod.cell = self._cell
        mod.outdir = self.parent.momemsimpath
        # the simulation output lands directly in the simulation folder of
        # the parent entity: the Touchstone is written to
        # <momemsimpath>/<result_filenames>.s<N>p
        mod.sim_path = self.parent.momemsimpath
        mod.model_basename = self.model_basename or self.parent.result_filenames
        mod.stackupfile = self.stackup
        mod.ports = list(self.ports)
        mod.fstart, mod.fstop, mod.numfreq = self.fstart, self.fstop, self.numfreq
        mod.fsweeptype = self.fsweeptype
        mod.margin = self.margin
        mod.boundaries = list(self.boundaries)
        mod.cells_per_wavelength = self.cells_per_wavelength
        mod.energy_limit = self.energy_limit
        mod.refined_cellsize = self.refined_cellsize
        mod.merge_polygon_size = self.merge_polygon_size
        mod.preprocess = self.preprocess
        mod.preview = self.preview
        mod.f_target = self.f_target
        mod.point_metrics = self.point_metrics
        mod.reciprocity = self.reciprocity
        mod.timeout = self.timeout
        mod.circuit = self.circuit
        mod.netlist_dir = self.netlist_dir
        mod.netlist_name = getattr(self.parent, 'name', '')
        data = mod.run_sim()
        self.sim_path = mod.sim_path
        self.results = list(mod.results)
        self.em_metrics = dict(mod.em_metrics)
        self.em_result = dict(mod.em_result)
        return data

    def make_netlist(self, simulator=None):
        ''' The SPICE equivalent circuit of the EM result (ngspice or
        vacask): the Y-parameters of the Touchstone at f_target synthesized
        into a self-contained subckt of primitive elements. The subckt has
        one pin per port (p<portnumber>), and its ground is the SPICE node
        0 - the GND layer the ports of the run are referenced to. The final
        netlist is delivered into the spice folder of the parent entity
        (netlist_dir; default: <entitypath>/spice) as <parent name>.ngcir
        for ngspice, <parent name>.inc for vacask - the top-level subckt of
        the copy is renamed to the same name, so the file the testbench
        includes instantiates the cell it names.
        '''
        mod = self.em_module
        netlists = mod.make_netlist(simulator=simulator or self.circuit)
        self.netlists = list(netlists or [])
        return self.netlists

    def copy_results_to_simpath(self):
        ''' Copies the Touchstone result into the entity simulation folder as
        <result_filenames>.s<N>p, from where the momem entity's
        read_simulation_results() reads it.
        '''
        if not self.results:
            self.print_log(type='F',
                    msg='No Touchstone result found - run the simulation first '
                        '(a preview run computes no S-parameters).')
        snp = self.results[0]
        match = re.search(r'\.s(\d+)p$', os.path.basename(snp))
        suffix = f'.s{match.group(1)}p' if match else '.sp'
        target = os.path.join(self.parent.momemsimpath,
                              f'{self.parent.result_filenames}{suffix}')
        if os.path.abspath(snp) != os.path.abspath(target):
            shutil.copyfile(snp, target)
            self.print_log(type='I', msg=f'Copied {snp} to {target}')
        self.results = [target]
        if self.em_metrics:
            self.print_log(type='I',
                    msg=f'Point metrics (at {self.em_metrics.get("frequency", 0):g} Hz): '
                        f'{self.em_metrics}')
        return target

    def run(self):
        """Externally called function to execute openEMS simulation."""
        self.check_environment_variables()
        self.set_simulation_options()
        if not self.stackup:
            self.print_log(type='F',
                    msg='No stackup for openEMS: give the openEMS stackup XML in the '
                        'simcmd (stackup) or in the OPENEMS_STACKUP environment variable. '
                        'No default is assumed.')
        if not os.path.isfile(os.path.expanduser(self.gdsfile)):
            self.print_log(type='F',
                    msg=f'No layout: {self.gdsfile!r} is not a file. Give the layout '
                        'GDS in the simcmd (gdsfile) or as the gdsfile of the parent '
                        'entity. No default is assumed.')
        self.execute_openems_simulation()
        if self.circuit:
            self.make_netlist(self.circuit)
        self.copy_results_to_simpath()
