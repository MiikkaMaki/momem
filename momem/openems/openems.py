"""
=======
openems
=======
openEMS EM-field simulation interface package for TheSyDeKick.

Drives the open-source openEMS FDTD solver through the openEMS workflow
modules of the PDK (the workflow folder given by `workflowdir` - no
default is assumed), in the same manner as the ads and emx interfaces of
this entity:
the parent entity (momem) selects this simulator with model='openems', and
run_momem() calls run() of this class. The Touchstone result is delivered
into the entity simulation folder as <result_filenames>.s<N>p, from where
the momem entity's read_simulation_results() picks it up.

The simulation flow (run):

1. check_environment_variables - the openEMS Python bindings. The
   PDK-dependent inputs (the openEMS workflow folder, the stackup XML)
   carry no defaults: they are required explicitly (simcmd or environment
   variable) and checked in run().
2. set_simulation_options - the momem_simcmd of the parent: the frequency
   sweep (swpstart/swpstop/swpstep, as in the ads and emx interfaces; the
   FDTD excitation is Gaussian, so the samples are linear), the explicit
   port definitions on the layer stack (openems_ports), the stackup XML,
   the FDTD mesh controls, and the layout (gdsfile, when it is not
   extracted from Virtuoso).
3. generate_gds - the layout: an externally given GDS, or extracted from
   Virtuoso with strmout like the emx interface does (needs VIRTUOSO_DIR,
   TECHLIB and LAYERMAP_PATH).
4. execute_openems_simulation - the FDTD model from the stackup, the GDS
   and the port definitions, every port excited in turn, the S-parameters
   of all port pairs post-processed into a Touchstone file - with the
   2-port differential inductor point metrics (L, Q, R) as a bonus.
5. copy_results - the Touchstone file to
   <momemsimpath>/<result_filenames>.s<N>p.

Differences to the other simulators of this entity, by the nature of the
openEMS workflow: the ports are always the explicit openems_ports
definitions (the workflow has no net-label port placement, so pins/pin_dirs
do not apply), there is no PDK device replacement or wrapper netlist (the
Touchstone result is the deliverable), and there is no result viewer.

The solver-dependent work is done by momem.openems.openems_module, ported
from the em_methods entity. This class is the momem-style adapter: it maps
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
import subprocess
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
        self._cell = ''          # Top cell (default: the only top cell, or cellname
                                 # when the GDS is extracted from Virtuoso)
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
        self.f_target = 10e9     # Frequency of the L/Q/R point metrics, Hz
        self.timeout = 3600.0

        # -- results --
        self.model_basename = ''  # Basename of the results (default: result_filenames)
        self.sim_path = ''        # Simulation folder of the run
        self.results = []         # Touchstone .sNp files of the run
        self.em_metrics = {}      # The 2-port point metrics (L, Q, R at f_target)
        self.em_result = {}       # Raw result dict of the run

    @property
    def pin_attribute_num(self):
        '''
        Pin attribute number for the GDS and simulation. Has to be the same
        for the gds and the simulation.
        '''
        if not hasattr(self, '_pin_attribute_num'):
            self._pin_attribute_num = 2
        return self._pin_attribute_num

    @property
    def techlib(self):
        '''
        String

        Name of the PDK technology library used for the designs.
        Defaults to environment variable os.environ["TECHLIB"].
        '''
        if not hasattr(self, '_techlib'):
            self._techlib = f'{os.environ["TECHLIB"]}'
        return self._techlib
    @techlib.setter
    def techlib(self, value):
        self._techlib = value

    @property
    def layermappath(self):
        '''
        String

        Path to the PDK layer map. Defaults to environment variable
        os.environ["LAYERMAP_PATH"].
        '''
        if not hasattr(self, '_layermappath'):
            self._layermappath = f'{os.environ["LAYERMAP_PATH"]}'
        return self._layermappath
    @layermappath.setter
    def layermappath(self, value):
        self._layermappath = value

    @property
    def workflowdir(self):
        '''String

        Path to the PDK's openEMS workflow folder (the folder holding the
        workflow modules). No default is assumed: it is resolved from an
        explicitly set property, the OPENEMS_WORKFLOW environment variable,
        or the workflowdir given in the simcmd - the simulation fails
        without it.
        '''
        if not hasattr(self, '_workflowdir'):
            self._workflowdir = ''
        if not self._workflowdir:
            given = os.environ.get('OPENEMS_WORKFLOW', '')
            if given:
                self._workflowdir = os.path.abspath(
                    os.path.expanduser(os.path.expandvars(given)))
        return self._workflowdir
    @workflowdir.setter
    def workflowdir(self, value):
        self._workflowdir = os.path.abspath(os.path.expanduser(os.path.expandvars(value)))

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

        The layout to simulate. An externally given GDS (set via the simcmd
        gdsfile or this property), or the GDS generated into the simulation
        folder with generate_gds() (the strmout extraction from Virtuoso,
        like the emx interface does).
        '''
        if not hasattr(self, '_gdsgenerated'):
            self._gdsgenerated = False
        if self._gdsfile:
            return self._gdsfile
        return f'{self.parent.momemsimpath}/{self.parent.result_filenames}.gds'
    @gdsfile.setter
    def gdsfile(self, value):
        self._gdsfile = value

    @property
    def gdscmd(self):
        '''
        GDS extraction command (used for simulating the design), as in the
        emx interface.

        Can not be set externally, and parsed from other variables:
        libname, cellname, techlib, layermappath, pin_attribute_num
        '''
        if not hasattr(self, '_gdscmd'):
            self._gdscmd = f'cd {os.environ["VIRTUOSO_DIR"]} && strmout -library {self.parent.libname} -strmFile {self.parent.momemsimpath}/{self.parent.result_filenames}.gds \
                    -rundir {os.environ["VIRTUOSO_DIR"]} -topCell {self.parent.cellname} -view layout -techLib {self.techlib} -layermap {self.layermappath} \
                    -logFile {self.parent.momemsimpath}/strmOut.log -summaryFile {self.parent.momemsimpath}/gds_summary.log -verbose -pinAttNum {self.pin_attribute_num}'
        return self._gdscmd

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
        Python bindings have to be importable. The PDK-dependent inputs
        (the openEMS workflow folder, the stackup XML) carry no defaults:
        they are required explicitly (simcmd or environment variable) and
        checked in run().
        '''
        try:
            import openEMS  # noqa: F401
        except ImportError:
            self.print_log(type='F',
                    msg='The openEMS Python bindings are needed (import openEMS failed). '
                        'Install them into the Python this entity runs in.')

    def generate_gds(self):
        '''
        Method to generate the GDS file with strmout, like the emx interface
        does. Sets cell to the extracted top cell (parent.cellname).
        '''
        self.print_log(type='I',
                msg=f"Running external command {self.gdscmd}")
        subprocess.check_output(self.gdscmd, shell=True)
        self._gdsgenerated = True
        self._cell = self.parent.cellname

    def set_simulation_options(self, **kwargs):
        ''' Automatically called function to set the simulation settings from
        the momem_simcmd of the parent.

        The frequency plan follows the swpstart/swpstop/swpstep convention of
        the ads and emx interfaces (an explicit swpvalues list degrades to
        min..max with len(swpvalues) linear samples: the FDTD excitation is
        Gaussian). The ports are the explicit openems_ports definitions -
        with port_Z0 filled from impedance where a definition omits it.
        pins/pin_dirs only apply to Palace (the openEMS workflow has no
        net-label port placement), and no wrapper netlist is written.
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
        if getattr(val, 'gdsfile', ''):
            self._gdsfile = val.gdsfile
        if getattr(val, 'stackup', ''):
            self._stackup = val.stackup
        if getattr(val, 'workflowdir', ''):
            self._workflowdir = val.workflowdir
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
        self.timeout = float(val.timeout)
        self.model_basename = self.parent.result_filenames

        # -- features the openEMS workflow does not have --
        if getattr(val, 'circuit', ''):
            self.print_log(type='W',
                    msg='The openEMS interface does not write a circuit wrapper netlist '
                        '(no PDK device replacement) - the Touchstone result is the '
                        'deliverable.')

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
        mod.model_basename = self.model_basename or self.parent.result_filenames
        mod.workflow_dir = self.workflowdir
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
        mod.timeout = self.timeout
        data = mod.run_sim()
        self.sim_path = mod.sim_path
        self.results = list(mod.results)
        self.em_metrics = dict(mod.em_metrics)
        self.em_result = dict(mod.em_result)
        return data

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
        """Externally called function to generate a gds and
        execute openEMS simulation."""
        self.check_environment_variables()
        self.set_simulation_options()
        if not self.workflowdir:
            self.print_log(type='F',
                    msg='No openEMS workflow folder: give it in the simcmd '
                        '(workflowdir) or in the OPENEMS_WORKFLOW environment '
                        'variable. No default is assumed.')
        if not self.stackup:
            self.print_log(type='F',
                    msg='No stackup for openEMS: give the openEMS stackup XML in the '
                        'simcmd (stackup) or in the OPENEMS_STACKUP environment variable. '
                        'No default is assumed.')
        if not os.path.isfile(os.path.expanduser(self.gdsfile)):
            self.generate_gds()
        self.execute_openems_simulation()
        self.copy_results_to_simpath()
